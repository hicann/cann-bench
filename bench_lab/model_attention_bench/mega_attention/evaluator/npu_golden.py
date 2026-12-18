"""Readable split NPU baseline for the variable-length MegaAttentionDsl cases.

The five projection weights arrive as FRACTAL_NZ.  The built-in MX
``npu_quant_matmul`` expects x2 in [K, N] orientation with E8M0 scales in
[K/64, N, 2].  ``prepare`` performs that one-time conversion outside the timed
call; ``run`` only consumes prepared weights and per-call inputs.
"""
from types import SimpleNamespace

import torch
import torch_npu

import reference_ops as ref


def _nd(weight):
    return torch_npu.npu_format_cast(weight, 2)


def _kn(weight):
    nd = _nd(weight)
    return torch_npu.npu_format_cast(
        nd.view(torch.uint8).transpose(-2, -1).contiguous().view(nd.dtype), 29
    )


def _scale_kn(scale):
    return scale.view(torch.uint8).transpose(0, 1).contiguous().view(scale.dtype)


def mhc(a, residual, comb, branch, mix, previous, fn, scales, bases, gamma, *, branch_first=False):
    comb = comb.float()
    residual_float = residual.float()
    if branch_first:
        # The Window codec is sensitive to FP32 FMA ties before MXFP8.
        r = ref.post(residual, comb, branch, mix, branch_first=True).to(residual.device)
    else:
        r = comb[:, 0, :, None] * residual_float[:, 0, None, :]
        for i in range(1, 4):
            r = torch.addcmul(r, comb[:, i, :, None], residual_float[:, i, None, :])
        r = torch.addcmul(r, mix[..., None], branch[:, None].float())
    r = r.bfloat16()
    flat = r.flatten(1).float()
    m = (flat @ fn.T) * torch.rsqrt(flat.square().mean(-1, keepdim=True) + 1e-20)
    pre = (m[:, :4] * scales[0] + bases[:4]).sigmoid() + 1e-6
    post = 2 * (m[:, 4:8] * scales[1] + bases[4:8]).sigmoid()
    comb = (m[:, 8:] * scales[2] + bases[8:]).reshape(-1, 4, 4).softmax(-1) + 1e-6
    comb = comb / (comb.sum(-2, keepdim=True) + 1e-6)
    for _ in range(19):
        comb = comb / (comb.sum(-1, keepdim=True) + 1e-6)
        comb = comb / (comb.sum(-2, keepdim=True) + 1e-6)
    parts = previous[..., None] * r.float()
    y = (((parts[:, 0] + parts[:, 1]) + parts[:, 2]) + parts[:, 3]).bfloat16().float()
    y = (y * torch.rsqrt(y.square().mean(-1, keepdim=True) + 1e-20) * gamma).bfloat16()
    return r, y, pre, post, comb


def project(x, weight_kn, scale_kn, *args, **kwargs):
    q, pertoken = torch_npu.npu_dynamic_mx_quant(x.contiguous(), dst_type=292)
    return torch_npu.npu_quant_matmul(
        q,
        weight_kn,
        scale_kn.view(torch.uint8),
        pertoken_scale=pertoken.view(torch.uint8),
        output_dtype=torch.bfloat16,
        scale_dtype=torch_npu.float8_e8m0fnu,
        pertoken_scale_dtype=torch_npu.float8_e8m0fnu,
        group_sizes=[1, 1, 32],
    )


def _gather(cache, table, idx, topk, lengths, batch):
    k = idx.shape[1]
    device = idx.device
    valid = (
        (idx >= 0)
        & (idx < lengths[batch, None])
        & (torch.arange(k, device=device) < topk[:, None])
    )
    logical = torch.where(valid, idx, 0).long()
    pages = table[batch[:, None], logical // 128].long()
    rows = cache[pages, logical % 128]
    return ref.dequantize_fp8(rows).squeeze(2), ~valid


def chain(inputs, quantize=ref.quantize_fp8):
    a = SimpleNamespace(**inputs)
    r, x, pre, post, comb = mhc(
        a,
        a.residual,
        a.comb_res_mix,
        a.x,
        a.post_mix,
        a.previous_mix,
        a.fn,
        a.mix_scales,
        a.mix_bases,
        a.rmsnorm_weight,
        branch_first=True,
    )
    # The WqB quantizer consumes the same BF16 values as the public output.
    qr = ref._rms_reference(
        project(x, a.wqa, a.descale_wqa), a.norm_weight_qr
    ).bfloat16()
    q = project(qr, a.wqb, a.descale_wqb).reshape(-1, 64, 512)
    q = ref._rope_cpu(q, a.rope_cos[:, None], a.rope_sin[:, None])
    kv = ref._rms_reference(project(x, a.wkv, a.descale_wkv), a.norm_weight_kv).bfloat16()
    kv = ref._rope_cpu(kv, a.rope_cos, a.rope_sin)
    slots = a.cache_index.long()
    a.kv_cache[slots // 128, slots % 128] = quantize(kv[:, None, None, :])[:, 0]
    # Count completed requests for each row without copying NPU offsets to the host.
    rows = torch.arange(q.shape[0], device=q.device, dtype=torch.int32)
    batch = (rows[:, None] >= a.cu_seqlens_q[None, 1:]).sum(dim=1).long()
    win, mw = _gather(
        a.kv_cache,
        a.ori_block_table,
        a.ori_sparse_indices,
        a.ori_topk_length,
        a.cache_seqlens,
        batch,
    )
    cmp, mc = _gather(
        a.cmp_kv,
        a.cmp_block_table,
        a.cmp_sparse_indices,
        a.cmp_topk_length,
        a.cmp_cache_seqlens,
        batch,
    )
    attn = ref._attention_reference(
        q,
        torch.cat((win, cmp), 1),
        torch.cat((mw, mc), 1),
        a.sinks.reshape(1, 64),
    )
    rotated = ref._rope_cpu(
        attn, a.ep_rope_cos[:, None], -a.ep_rope_sin[:, None]
    ).reshape(-1, 8, 4096)
    y = torch.cat(
        [project(rotated[:, g], a.woa[g], a.descale_woa[g], True) for g in range(8)],
        1,
    ).bfloat16()
    y = project(y, a.wob, a.descale_wob, True).bfloat16()
    r, y, pre, post, comb = mhc(
        a,
        r,
        comb,
        y,
        post,
        pre,
        a.mhc2_fn,
        a.mhc2_scales,
        a.mhc2_bases,
        a.mhc2_gamma,
    )
    return qr, r, post, comb, y, pre


def prepare(inputs, reference_weights=None):
    reference_weights = reference_weights or {}
    inputs = {**inputs, **{name: value.to(inputs["x"].device) for name, value in reference_weights.items()}}
    fixed = {
        "wqa": _kn(inputs["wqa"]),
        "wqb": _kn(inputs["wqb"]),
        "wkv": _kn(inputs["wkv"]),
        "descale_wqa": _scale_kn(inputs["descale_wqa"]),
        "descale_wqb": _scale_kn(inputs["descale_wqb"]),
        "descale_wkv": _scale_kn(inputs["descale_wkv"]),
        "woa": _nd(inputs["woa"]),
        "wob": _nd(inputs["wob"]),
        "descale_woa": inputs["descale_woa"],
        "descale_wob": inputs["descale_wob"],
    }
    fixed["woa"] = [
        torch_npu.npu_format_cast(g.contiguous().clone(), 29)
        for g in fixed["woa"].unbind()
    ]
    fixed["wob"] = torch_npu.npu_format_cast(fixed["wob"], 29)

    def quantize_cpu(x):
        return ref.quantize_fp8(x.cpu()).to(x.device)

    def run(data):
        values = {**data, **fixed}
        return chain(values, quantize_cpu)

    return run


def baseline(inputs, reference_weights=None):
    return prepare(inputs, reference_weights)(inputs)
