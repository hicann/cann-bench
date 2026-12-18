#!/usr/bin/python3
# coding=utf-8

"""MegaAttentionDsl 算子 Torch Golden 参考实现与公开用例输入构造

双缓存稀疏注意力解码（CMP 压缩比为 2）的单 kernel 融合：前段 mHC、MXFP8 投影、RoPE、
Window 写回、双页表稀疏 MLA、输出投影和后段 mHC。
公式:
    R'[j] = BF16(post_mix[j]*x + sum_i comb_res_mix[i,j]*residual[i])
    m = (fn @ flatten(R')) * rsqrt(mean(flatten(R')^2) + hc_norm_eps)
    pre = sigmoid(m[:4]*mix_scales[0] + mix_bases[:4]) + hc_pre_eps
    post = 2*sigmoid(m[4:8]*mix_scales[1] + mix_bases[4:8])
    comb = sinkhorn(m[8:]*mix_scales[2] + mix_bases[8:], sinkhorn_eps, num_sinkhorn_iters)
    x_norm = rmsnorm(sum_j previous_mix[j]*R'[j], rmsnorm_weight)
    qr_norm = rmsnorm(WqA(x_norm), norm_weight_qr)
    q = RoPE(WqB(qr_norm), rope_sin, rope_cos)
    kv = RoPE(rmsnorm(WKV(x_norm), norm_weight_kv), rope_sin, rope_cos)
    kv_cache_out[cache_index[t]] = mx_fp8(kv[t])       # 其余行与输入 kv_cache 相同
    V = concat(valid_window(kv_cache_out), valid_cmp(cmp_kv))  # 每个 Query 保留重复项
    scores = q @ V^T / sqrt(512)
    attn = (exp(scores) @ V) / (sum(exp(scores), axis=-1, keepdims=True) + exp(sinks[..., None]))
    # 无有效记录时输出零向量。分块和舍入顺序见 desc.md
    y = WoB(WoA(RoPE^-1(attn)))
    (y_ffn, new_residual2, new_post_mix2, new_comb_res_mix2, new_previous_mix2) = mhc(y, R', pre, post, comb)

``mega_attention_dsl`` 的签名与 ``proto.yaml`` 的 schema 一致，返回六个规格输出和
更新后的 Window ``kv_cache_out``；计算在输入的 CPU 副本上完成，不修改调用方的张量。
``softmax_scale``、``block_stride``、``row_stride``、``storage_bytes`` 和 ``mhc2_quant_mode``
是固定属性，本参考只实现其默认值的语义。
``get_input`` 按输入形状及 ``history``、``variant`` 属性构造公开用例的耦合输入，并替换评测框架按 shape 生成的占位张量。
"""

from random import Random
from types import SimpleNamespace
from typing import Optional

import torch

D = 512
FP8_DATA, FP8_SCALE, FP8_RECORD = 512, 32, 544
SEED = 20267387
PAGE_SIZE = 128
VARIANTS = ("full", "pages", "mask", "identity", "quarter")
INPUT_NAMES = (
    "x", "residual", "previous_mix", "post_mix", "comb_res_mix", "fn", "mix_scales",
    "mix_bases", "rmsnorm_weight", "wqa", "wqb", "wkv", "descale_wqa", "descale_wqb",
    "descale_wkv", "norm_weight_qr", "norm_weight_kv", "rope_sin", "rope_cos",
    "cache_index", "kv_cache", "ori_sparse_indices", "ori_block_table", "ori_topk_length",
    "sinks", "cmp_kv", "cmp_sparse_indices", "cmp_block_table", "cmp_topk_length",
    "cu_seqlens_q", "metadata", "woa", "wob", "descale_woa", "descale_wob", "ep_rope_sin",
    "ep_rope_cos", "mhc2_fn", "mhc2_scales", "mhc2_bases", "mhc2_gamma", "seqused_q",
    "cache_seqlens", "cmp_cache_seqlens",
)


def _pack_page(data: torch.Tensor, scale: torch.Tensor, record: int) -> torch.Tensor:
    blocks, page = data.shape[:2]
    return torch.cat((data, scale), -1).reshape(blocks, page, 1, record)


def quantize_fp8(x: torch.Tensor) -> torch.Tensor:
    """BF16/FP32 [..., 512] -> uint8 [..., 544], per-row data followed by scales."""
    if x.ndim != 4 or x.shape[-2:] != (1, D):
        raise ValueError("expected [blocks,page,1,512]")
    y = x.squeeze(-2).float()
    groups = y.reshape(*y.shape[:-1], 16, 32)
    amax = groups.abs().amax(-1).clamp_min(1e-4)
    s = torch.exp2(torch.ceil(torch.log2(amax / 448.0)))
    q = (groups / s[..., None]).clamp(-448, 448)
    data = q.reshape(*y.shape).to(torch.float8_e4m3fn).view(torch.uint8)
    return _pack_page(data, s.to(torch.bfloat16).view(torch.uint8), FP8_RECORD)


def _planes(
    cache: torch.Tensor, data_bytes: int, scale_bytes: int
) -> tuple[torch.Tensor, torch.Tensor]:
    blocks, page, heads, record = cache.shape
    if heads != 1 or record != data_bytes + scale_bytes or cache.dtype != torch.uint8:
        raise ValueError("cache shape/dtype mismatch")
    rows = cache.reshape(blocks, page, record)
    return rows[..., :data_bytes], rows[..., data_bytes:]


def dequantize_fp8(cache: torch.Tensor) -> torch.Tensor:
    data, scales = _planes(cache, FP8_DATA, FP8_SCALE)
    v = data.view(torch.float8_e4m3fn).float().reshape(*data.shape[:2], 16, 32)
    s = scales.contiguous().view(torch.bfloat16).float()
    return (v * s[..., None]).reshape(*data.shape[:2], 1, D).to(torch.bfloat16)


def _mx_round(x):
    """Independent CPU projection quantization: exponent bits, groups of 32."""
    grouped = x.float().reshape(*x.shape[:-1], -1, 32)
    amax = grouped.abs().amax(-1)
    # For finite positive FP32, these are the biased exponent bits; zero=0.
    biased = torch.where(amax > 0, torch.floor(torch.log2(amax)) + 127, 0)
    exponent = (biased - 8).clamp_min(0) - 127
    scale = torch.exp2(exponent)
    q = (grouped / scale[..., None]).clamp(-448, 448).to(torch.float8_e4m3fn)
    return (q.float() * scale[..., None]).reshape_as(x)


def _rope_cpu(x, cos, sin):
    y = x.float().clone()
    even, odd = y[..., -64::2].clone(), y[..., -63::2].clone()
    y[..., -64::2] = even * cos - odd * sin
    y[..., -63::2] = even * sin + odd * cos
    return y.to(torch.bfloat16)


def _rms_reference(accumulator, gamma, eps=1e-20):
    """Round the completed FP32 projection to BF16 before FP32 RMS math."""
    rounded = accumulator.to(torch.bfloat16).float()
    return (
        rounded * torch.rsqrt(rounded.square().mean(-1, keepdim=True) + eps) * gamma
    )


def _attention_reference(q, gathered, invalid, sink):
    """Apply the task's 128-KV online softmax and BF16 PV rounding."""
    if gathered.shape[1] == 0:
        return torch.zeros_like(q, dtype=torch.bfloat16)

    q = q.float()
    score_scale = q.shape[-1] ** -0.5
    sink = sink[:, :, None].float()
    enabled = sink != float("-inf")
    maximum = torch.where(enabled, sink, -1e30)
    denominator = enabled.to(maximum.dtype)
    numerator = torch.zeros_like(q)
    block_size = 128

    for start in range(0, gathered.shape[1], block_size):
        end = start + block_size
        masked = invalid[:, start:end]
        kv = gathered[:, start:end, :].float().masked_fill(masked[..., None], 0)
        score = (q @ kv.transpose(1, 2)) * score_scale
        score = score.masked_fill(masked[:, None, :], float("-inf"))

        new_maximum = torch.maximum(maximum, score.amax(-1, keepdim=True))
        rescale = torch.exp(maximum.masked_fill(maximum == float("inf"), 0) - new_maximum)
        exp = torch.exp(score - new_maximum)
        denominator = denominator * rescale + exp.sum(-1, keepdim=True)

        # Round the exponentials before PV, then normalize the FP32 result.
        pv = exp.bfloat16().float() @ kv
        numerator = numerator * rescale + pv
        maximum = new_maximum

    # All-masked rows have a zero numerator, including with a disabled sink.
    denominator = denominator.masked_fill(denominator == 0, 1.0)
    return (numerator / denominator).bfloat16()


def cpu(value):
    return value.cpu().double()


def coefficients(residual, weight, scale, base, *, norm_eps=1e-20, pre_eps=1e-6, sinkhorn_eps=1e-6, iterations=20):
    flat = residual.double().flatten(1)
    mix = (flat @ cpu(weight).t()) * torch.rsqrt(flat.square().mean(-1, keepdim=True) + norm_eps)
    scale, base = cpu(scale), cpu(base)
    pre = torch.sigmoid(mix[:, :4] * scale[0] + base[:4]) + pre_eps
    post = 2 * torch.sigmoid(mix[:, 4:8] * scale[1] + base[4:8])
    comb = torch.softmax((mix[:, 8:] * scale[2] + base[8:]).reshape(-1, 4, 4), -1) + sinkhorn_eps
    comb /= comb.sum(-2, keepdim=True) + sinkhorn_eps
    for _ in range(iterations-1):
        comb /= comb.sum(-1, keepdim=True) + sinkhorn_eps
        comb /= comb.sum(-2, keepdim=True) + sinkhorn_eps
    return pre, post, comb


def norm(residual, pre, gamma, eps=1e-20):
    mixed = (residual.double() * pre[..., None]).sum(1).bfloat16().double()
    return (mixed * torch.rsqrt(mixed.square().mean(-1, keepdim=True) + eps)
            * cpu(gamma)).bfloat16().double()


def _mhc_post(residual, comb, branch, mix, *, branch_first=False):
    """Reference FP32 fused multiply-add order at the BF16 residual boundary."""
    r, c, x, m = (cpu(value) for value in (residual, comb, branch, mix))
    if branch_first:
        result = (m[..., None] * x[:, None, :]).float()
        first = 0
    else:
        result = (c[:, 0, :, None] * r[:, 0, None, :]).float()
        first = 1
    for i in range(first, 4):
        result = (result.double() + c[:, i, :, None] * r[:, i, None, :]).float()
    if not branch_first:
        result = (result.double() + m[..., None] * x[:, None, :]).float()
    return result.bfloat16()


def _query_offsets(tokens, batch_size):
    """Balance query rows across requests. Only the generator assumes this split."""
    if batch_size < 1 or tokens < batch_size:
        raise ValueError("expected batch_size > 0 and tokens >= batch_size")
    return [(b * tokens + batch_size // 2) // batch_size for b in range(batch_size + 1)]


def _history_lengths(batch_size, history):
    if history < 0:
        raise ValueError("history must be nonnegative")
    return [max(0, history - (37 * b) % 257) for b in range(batch_size)]


def _make_indices(counts, histories):
    """Allocate only the pages touched by the rolling window and the live CMP prefix."""
    page = PAGE_SIZE
    ends = [h + n for h, n in zip(histories, counts)]
    width = (max(ends) + page - 1) // page
    cmp_width = max(1, (max(ends) // 2 + page - 1) // page)
    ori_block_table = [[0] * width for _ in counts]
    cmp_block_table = [[0] * cmp_width for _ in counts]
    rng = Random(20267390)
    cache_index, ori_sparse_indices, cmp_sparse_indices = [], [], []
    next_win = next_cmp = 1
    for b, (start, end) in enumerate(zip(histories, ends)):
        lo = max(0, start - 127) // page
        hi = (end + page - 1) // page
        ori_block_table[b][lo:hi] = range(next_win, next_win + hi - lo)
        next_win += hi - lo
        live = (end // 2 + page - 1) // page
        cmp_block_table[b][:live] = range(next_cmp, next_cmp + live)
        next_cmp += live
        for pos in range(start, end):
            cache_index.append(ori_block_table[b][pos // page] * page + pos % page)
            window = list(range(max(0, pos - 127), pos + 1))
            visible = (pos + 1) // 2
            compressed = rng.sample(range(visible), min(visible, 512))
            ori_sparse_indices.append(window + [-1] * (128 - len(window)))
            cmp_sparse_indices.append(compressed + [-1] * (512 - len(compressed)))
    return (cache_index, ori_sparse_indices, ori_block_table, cmp_sparse_indices,
            cmp_block_table, next_win, next_cmp)


def _mx_encode_weight(x):
    groups = x.float().reshape(x.shape[0], -1, 32)
    maximum = groups.abs().amax(-1)
    biased = torch.where(maximum > 0, torch.floor(torch.log2(maximum)) + 127, 0)
    exponent = (biased - 8).clamp_min(0)
    values = (groups / torch.exp2(exponent - 127)[..., None]).clamp(-448, 448)
    return (values.flatten(1).to(torch.float8_e4m3fn),
            exponent.to(torch.uint8).reshape(x.shape[0], -1, 2).view(torch.float8_e8m0fnu))


def _weights(ng):
    rng = torch.Generator().manual_seed(2026)
    wa = (torch.randn(ng, 1024, 4096, generator=rng) * 0.3).bfloat16()
    wb = (torch.randn(5120, ng * 1024, generator=rng) * 0.2).bfloat16()
    qa, sa = _mx_encode_weight(wa.flatten(0, 1))
    qb, sb = _mx_encode_weight(wb)
    return qa.reshape(ng, 1024, 4096), qb, sa.reshape(ng, 1024, 64, 2), sb


def make_inputs(seed=SEED, *, tokens=95, batch_size=15, history=102397):
    """数值输入由固定 seed 的公开生成器产生，页表、逻辑读索引和物理写槽三者互相耦合。"""
    offsets = _query_offsets(tokens, batch_size)
    counts = [end - start for start, end in zip(offsets, offsets[1:])]
    histories = _history_lengths(batch_size, history)
    cache_lens = [h + n for h, n in zip(histories, counts)]
    (cache_index, ori_sparse_indices, ori_block_table, cmp_sparse_indices,
     cmp_block_table, win_pages, cmp_pages) = _make_indices(counts, histories)
    generator = torch.Generator().manual_seed(seed)

    def randn(*shape, scale=1.0):
        return torch.randn(*shape, generator=generator) * scale

    def rand(*shape):
        return torch.rand(*shape, generator=generator)

    residual = randn(tokens, 4, 5120, scale=0.5).bfloat16()
    x = randn(tokens, 5120, scale=0.2).bfloat16()
    previous_post = rand(tokens, 4)
    previous_comb = torch.softmax(randn(tokens, 4, 4), -1)
    previous_pre = rand(tokens, 4)
    attn_fn = randn(24, 20480, scale=20480**-0.5)
    ffn_fn = randn(24, 20480, scale=20480**-0.5)
    attn_scale = torch.full((3,), 0.1)
    ffn_scale = torch.full((3,), 0.1)
    attn_base = randn(24, scale=0.1)
    ffn_base = randn(24, scale=0.1)
    attn_gamma = (rand(5120) + 0.5).bfloat16()
    ffn_gamma = (rand(5120) + 0.5).bfloat16()
    qgamma = rand(1, 1280) + 0.5
    kvgamma = rand(1, 512) + 0.5
    weights = [randn(n, k, scale=0.05).to(torch.float8_e4m3fn)
               for n, k in ((1280, 5120), (32768, 1280), (512, 5120))]
    qscales = [torch.full((n, k // 64, 2), 125, dtype=torch.uint8).view(torch.float8_e8m0fnu)
               for n, k in ((1280, 5120), (32768, 1280), (512, 5120))]
    theta = randn(tokens, 32)
    cos, sin = theta.cos(), theta.sin()

    sink = randn(1, 64)

    wa, wb, sa, sb = _weights(8)
    # Quantize in bounded chunks, then repeat the seed pages for long histories.
    win = quantize_fp8(randn(min(win_pages, 33), 128, 1, 512, scale=0.1).bfloat16())
    seed_pages = min(cmp_pages, 384)
    cmp = torch.cat([quantize_fp8(randn(min(24, seed_pages - i), 128, 1, 512, scale=0.13).bfloat16())
                     for i in range(0, seed_pages, 24)])

    def tensor(value, dtype=torch.int32):
        return torch.tensor(value, dtype=dtype)

    def pool(raw, pages):
        result = raw.repeat((pages + len(raw) - 1) // len(raw), 1, 1, 1)[:pages].contiguous()
        result[0].zero_()
        return result

    def output_weight(w):
        return w.view(torch.uint8).transpose(-2, -1).contiguous().view(w.dtype)

    def scales(s):
        return s.view(torch.uint8).transpose(-3, -2).contiguous().view(s.dtype)

    window_idx = tensor(ori_sparse_indices)
    cmp_idx = tensor(cmp_sparse_indices)
    return dict(
        x=x, residual=residual, previous_mix=previous_pre,
        post_mix=previous_post, comb_res_mix=previous_comb, fn=attn_fn,
        mix_scales=attn_scale, mix_bases=attn_base, rmsnorm_weight=attn_gamma,
        wqa=weights[0], wqb=weights[1], wkv=weights[2], descale_wqa=qscales[0],
        descale_wqb=qscales[1], descale_wkv=qscales[2], norm_weight_qr=qgamma, norm_weight_kv=kvgamma,
        rope_sin=sin, rope_cos=cos, cache_index=tensor(cache_index, torch.int64), kv_cache=pool(win, win_pages),
        ori_sparse_indices=window_idx, ori_block_table=tensor(ori_block_table),
        ori_topk_length=(window_idx >= 0).sum(1, dtype=torch.int32), sinks=sink, cmp_kv=pool(cmp, cmp_pages),
        cmp_sparse_indices=cmp_idx, cmp_block_table=tensor(cmp_block_table),
        cmp_topk_length=(cmp_idx >= 0).sum(1, dtype=torch.int32), cu_seqlens_q=tensor(offsets), metadata=None,
        woa=output_weight(wa), wob=output_weight(wb), descale_woa=scales(sa), descale_wob=scales(sb),
        ep_rope_sin=sin, ep_rope_cos=cos, mhc2_fn=ffn_fn, mhc2_scales=ffn_scale,
        mhc2_bases=ffn_base, mhc2_gamma=ffn_gamma, seqused_q=tensor(counts),
        cache_seqlens=tensor(cache_lens), cmp_cache_seqlens=tensor([n // 2 for n in cache_lens]),
    )


def cpu_inputs(inputs):
    return {name: value.detach().cpu().clone() if isinstance(value, torch.Tensor) else value
            for name, value in inputs.items()}


def projection(x, weight, scales, output_transposed=False):
    if output_transposed:
        weight = weight.transpose(-2, -1)
        scales = scales.transpose(-3, -2)
    n, k = weight.shape
    scale = torch.exp2(scales.contiguous().view(torch.uint8).reshape(n, -1).float() - 127)
    w = (weight.float().reshape(n, -1, 32) * scale[..., None]).reshape(n, k)
    return (_mx_round(x).double() @ w.double().T).float()


def front(residual, comb, branch, mix, previous, fn, scales, bases, gamma, *, branch_first=False,
          hc_norm_eps=1e-20, hc_pre_eps=1e-6, sinkhorn_eps=1e-6, num_sinkhorn_iters=20, norm_eps=1e-20):
    residual = _mhc_post(residual, comb, branch, mix, branch_first=branch_first)
    pre, post, comb = coefficients(
        residual, fn, scales, bases,
        norm_eps=hc_norm_eps, pre_eps=hc_pre_eps, sinkhorn_eps=sinkhorn_eps,
        iterations=num_sinkhorn_iters,
    )
    return residual.bfloat16(), norm(residual, previous.double(), gamma, norm_eps).bfloat16(), pre.float(), post.float(), comb.float()


def _request_ids(offsets, counts, tokens):
    if (counts.ndim != 1 or not counts.numel() or offsets.shape != (counts.numel() + 1,)
            or offsets[0] != 0 or offsets[-1] != tokens
            or not torch.equal(offsets.diff(), counts) or (counts < 1).any()):
        raise ValueError("inconsistent cu_seqlens_q, seqused_q or query shape")
    return torch.bucketize(torch.arange(tokens), offsets[1:], right=True)


def gather(cache, table, idx, topk, lengths, batch):
    k = idx.shape[1]
    device = idx.device
    valid = (idx >= 0) & (idx < lengths[batch, None]) & (torch.arange(k, device=device) < topk[:, None])
    logical = torch.where(valid, idx, 0).long()
    pages = table[batch[:, None], logical // 128].long()
    rows = cache[pages, logical % 128]
    return dequantize_fp8(rows).squeeze(2), ~valid


def chain(inputs, *, hc_norm_eps=1e-20, hc_pre_eps=1e-6, sinkhorn_eps=1e-6,
          num_sinkhorn_iters=20, rmsnorm_eps=1e-20, norm_eps=1e-20):
    """Compose the six outputs; ``inputs["kv_cache"]`` receives the Window write."""
    a = SimpleNamespace(**inputs)
    batch = _request_ids(a.cu_seqlens_q, a.seqused_q, a.x.shape[0])
    mhc_eps = dict(hc_norm_eps=hc_norm_eps, hc_pre_eps=hc_pre_eps, sinkhorn_eps=sinkhorn_eps,
                   num_sinkhorn_iters=num_sinkhorn_iters, norm_eps=norm_eps)
    r, x, pre, post, comb = front(
        a.residual, a.comb_res_mix, a.x, a.post_mix, a.previous_mix,
        a.fn, a.mix_scales, a.mix_bases, a.rmsnorm_weight, branch_first=True, **mhc_eps,
    )
    qr = _rms_reference(projection(x, a.wqa, a.descale_wqa), a.norm_weight_qr, rmsnorm_eps).bfloat16()
    q = projection(qr, a.wqb, a.descale_wqb).bfloat16().reshape(-1, 64, 512)
    q = _rope_cpu(q, a.rope_cos[:, None], a.rope_sin[:, None])
    kv = _rms_reference(projection(x, a.wkv, a.descale_wkv), a.norm_weight_kv, rmsnorm_eps).bfloat16()
    kv = _rope_cpu(kv, a.rope_cos, a.rope_sin)
    slots = a.cache_index.long()
    a.kv_cache[slots // 128, slots % 128] = quantize_fp8(kv[:, None, None, :])[:, 0]
    win, mw = gather(a.kv_cache, a.ori_block_table, a.ori_sparse_indices, a.ori_topk_length,
                     a.cache_seqlens, batch)
    cmp, mc = gather(a.cmp_kv, a.cmp_block_table, a.cmp_sparse_indices, a.cmp_topk_length,
                     a.cmp_cache_seqlens, batch)
    attn = _attention_reference(q, torch.cat((win, cmp), 1), torch.cat((mw, mc), 1), a.sinks.reshape(1, 64))
    rotated = _rope_cpu(attn, a.ep_rope_cos[:, None], -a.ep_rope_sin[:, None]).reshape(-1, 8, 4096)
    y = torch.cat([projection(rotated[:, g], a.woa[g], a.descale_woa[g], True) for g in range(8)], 1).bfloat16()
    y = projection(y, a.wob, a.descale_wob, True).bfloat16()
    r, y, pre, post, comb = front(
        r, comb, y, post, pre,
        a.mhc2_fn, a.mhc2_scales, a.mhc2_bases, a.mhc2_gamma, **mhc_eps,
    )
    return qr.bfloat16(), r, post, comb, y, pre


def vary(data, variant):
    """Apply the transform of one public case to the coupled inputs."""
    if variant == "pages":
        for prefix, key in (("ori", "kv_cache"), ("cmp", "cmp_kv")):
            pool = data[key]
            pool[1:].copy_(pool[1:].flip([0]))
            tab = data[prefix + "_block_table"]
            tab.copy_(torch.where(tab > 0, len(pool) - tab, tab))
            if prefix == "ori":
                slot = data["cache_index"]
                slot.copy_((len(pool) - slot // 128) * 128 + slot % 128)
    elif variant == "mask":
        for prefix in ("ori", "cmp"):
            idx = data[prefix + "_sparse_indices"]
            valid = data[prefix + "_topk_length"]
            idx[valid > 2, 2] = idx[valid > 2, 0]
            idx[:, 4] = -1
            valid[::3].clamp_max_(8)
    elif variant in ("identity", "quarter"):
        for prefix in ("", "ep_"):
            data[prefix + "rope_cos"].fill_(int(variant == "identity"))
            data[prefix + "rope_sin"].fill_(int(variant == "quarter"))


def get_input(x: torch.Tensor, *, seqused_q: torch.Tensor, history: int,
              variant: str = "full", **kwargs) -> list:
    """构造公开用例的耦合输入，替换评测框架按 shape 生成的占位张量。

    页表、逻辑读索引、物理写槽、Window/CMP 缓存和 MX 权重互相耦合，无法随机生成。
    从 x 和 seqused_q 的首维读取 T 和 B，按 history 和固定 seed 重建全部输入，按 ``variant`` 应用用例变换，并按 ``proto.yaml``
    的输入顺序返回；张量放置在 ``x`` 所在设备，``metadata`` 固定为 None。
    """
    if variant not in VARIANTS:
        raise ValueError(f"variant must be one of {VARIANTS}, got {variant!r}")
    if x.ndim != 2 or x.shape[1] != 5120:
        raise ValueError("expected x shape [T, 5120]")
    if seqused_q.ndim != 1:
        raise ValueError("expected seqused_q shape [B]")
    data = make_inputs(tokens=x.shape[0], batch_size=seqused_q.numel(), history=history)
    vary(data, variant)
    return [
        value.to(x.device) if isinstance(value, torch.Tensor) else value
        for value in (data[name] for name in INPUT_NAMES)
    ]


def mega_attention_dsl(
    x: torch.Tensor,
    residual: torch.Tensor,
    previous_mix: torch.Tensor,
    post_mix: torch.Tensor,
    comb_res_mix: torch.Tensor,
    fn: torch.Tensor,
    mix_scales: torch.Tensor,
    mix_bases: torch.Tensor,
    rmsnorm_weight: torch.Tensor,
    wqa: torch.Tensor,
    wqb: torch.Tensor,
    wkv: torch.Tensor,
    descale_wqa: torch.Tensor,
    descale_wqb: torch.Tensor,
    descale_wkv: torch.Tensor,
    norm_weight_qr: torch.Tensor,
    norm_weight_kv: torch.Tensor,
    rope_sin: torch.Tensor,
    rope_cos: torch.Tensor,
    cache_index: torch.Tensor,
    kv_cache: torch.Tensor,
    ori_sparse_indices: torch.Tensor,
    ori_block_table: torch.Tensor,
    ori_topk_length: torch.Tensor,
    sinks: torch.Tensor,
    cmp_kv: torch.Tensor,
    cmp_sparse_indices: torch.Tensor,
    cmp_block_table: torch.Tensor,
    cmp_topk_length: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    metadata: Optional[torch.Tensor],
    woa: torch.Tensor,
    wob: torch.Tensor,
    descale_woa: torch.Tensor,
    descale_wob: torch.Tensor,
    ep_rope_sin: torch.Tensor,
    ep_rope_cos: torch.Tensor,
    mhc2_fn: torch.Tensor,
    mhc2_scales: torch.Tensor,
    mhc2_bases: torch.Tensor,
    mhc2_gamma: torch.Tensor,
    seqused_q: torch.Tensor,
    cache_seqlens: torch.Tensor,
    cmp_cache_seqlens: torch.Tensor,
    hc_norm_eps: float = 1e-20,
    hc_pre_eps: float = 1e-6,
    sinkhorn_eps: float = 1e-6,
    num_sinkhorn_iters: int = 20,
    rmsnorm_eps: float = 1e-20,
    norm_eps: float = 1e-20,
    softmax_scale: float = 0.0,
    block_stride: int = 0,
    row_stride: int = 0,
    storage_bytes: int = 0,
    mhc2_quant_mode: int = 0,
) -> tuple:
    """
    MegaAttentionDsl golden reference：六个规格输出与更新后的 Window

    公式:
        R'[j] = BF16(post_mix[j]*x + sum_i comb_res_mix[i,j]*residual[i])
        m = (fn @ flatten(R')) * rsqrt(mean(flatten(R')^2) + hc_norm_eps)
        pre = sigmoid(m[:4]*mix_scales[0] + mix_bases[:4]) + hc_pre_eps
        post = 2*sigmoid(m[4:8]*mix_scales[1] + mix_bases[4:8])
        comb = sinkhorn(m[8:]*mix_scales[2] + mix_bases[8:], sinkhorn_eps, num_sinkhorn_iters)
        x_norm = rmsnorm(sum_j previous_mix[j]*R'[j], rmsnorm_weight)
        qr_norm = rmsnorm(WqA(x_norm), norm_weight_qr)
        q = RoPE(WqB(qr_norm), rope_sin, rope_cos)
        kv = RoPE(rmsnorm(WKV(x_norm), norm_weight_kv), rope_sin, rope_cos)
        kv_cache_out[cache_index[t]] = mx_fp8(kv[t])       # 其余行与输入 kv_cache 相同
        V = concat(valid_window(kv_cache_out), valid_cmp(cmp_kv))  # 每个 Query 保留重复项
        scores = q @ V^T / sqrt(512)
        attn = (exp(scores) @ V) / (sum(exp(scores), axis=-1, keepdims=True) + exp(sinks[..., None]))
        # 无有效记录时输出零向量。分块和舍入顺序见 desc.md
        y = WoB(WoA(RoPE^-1(attn)))
        (y_ffn, new_residual2, new_post_mix2, new_comb_res_mix2, new_previous_mix2) = mhc(y, R', pre, post, comb)

    Args:
        x: [T, 5120] BF16，传入分支激活
        residual: [T, 4, 5120] BF16，四路残差
        previous_mix: [T, 4] FP32，上一层的 pre 系数
        post_mix: [T, 4] FP32，上一层的 post 系数
        comb_res_mix: [T, 4, 4] FP32，上一层的 comb 系数
        fn: [24, 20480] FP32，前段 mHC 系数投影权重
        mix_scales: [3] FP32，前段 mHC 三段缩放
        mix_bases: [24] FP32，前段 mHC 偏置
        rmsnorm_weight: [5120] BF16，前段 mHC 的 RMSNorm gamma
        wqa: [1280, 5120] E4M3FN，WqA 权重
        wqb: [32768, 1280] E4M3FN，WqB 权重
        wkv: [512, 5120] E4M3FN，WKV 权重
        descale_wqa: [1280, 80, 2] E8M0，WqA 的 MX 尺度
        descale_wqb: [32768, 20, 2] E8M0，WqB 的 MX 尺度
        descale_wkv: [512, 80, 2] E8M0，WKV 的 MX 尺度
        norm_weight_qr: [1, 1280] FP32，Q-down 归一化权重
        norm_weight_kv: [1, 512] FP32，KV 归一化权重
        rope_sin: [T, 32] FP32，正向 RoPE 正弦
        rope_cos: [T, 32] FP32，正向 RoPE 余弦
        cache_index: [T] INT64，展平后的物理 Window 写槽
        kv_cache: [P, 128, 1, 544] UINT8，FP8 Window 缓存池
        ori_sparse_indices: [T, 128] INT32，Window 的请求内逻辑位置
        ori_block_table: [B, W] INT32，Window 页表
        ori_topk_length: [T] INT32，每个 Query 的有效 Window 列数
        sinks: [1, 64] FP32，每头 sink
        cmp_kv: [Q, 128, 1, 544] UINT8，只读的 FP8 CMP 缓存池
        cmp_sparse_indices: [T, 512] INT32，CMP 的请求内逻辑位置
        cmp_block_table: [B, C] INT32，CMP 页表
        cmp_topk_length: [T] INT32，每个 Query 的有效 CMP 列数
        cu_seqlens_q: [B+1] INT32，每个请求的 Query 前缀和
        metadata: 占位参数，固定为 None
        woa: [8, 4096, 1024] E4M3FN，WoA 权重
        wob: [8192, 5120] E4M3FN，WoB 权重
        descale_woa: [8, 64, 1024, 2] E8M0，WoA 的 MX 尺度
        descale_wob: [128, 5120, 2] E8M0，WoB 的 MX 尺度
        ep_rope_sin: [T, 32] FP32，逆 RoPE 正弦
        ep_rope_cos: [T, 32] FP32，逆 RoPE 余弦
        mhc2_fn: [24, 20480] FP32，后段 mHC 系数投影权重
        mhc2_scales: [3] FP32，后段 mHC 三段缩放
        mhc2_bases: [24] FP32，后段 mHC 偏置
        mhc2_gamma: [5120] BF16，后段 mHC 的 RMSNorm gamma
        seqused_q: [B] INT32，每个请求的 Query 数
        cache_seqlens: [B] INT32，每个请求的 Window 逻辑长度
        cmp_cache_seqlens: [B] INT32，每个请求的 CMP 逻辑长度
        hc_norm_eps: mHC 系数投影的 RMSNorm epsilon
        hc_pre_eps: pre 系数的下限增量
        sinkhorn_eps: Sinkhorn 每次归一化分母的增量
        num_sinkhorn_iters: Sinkhorn 归一化轮数
        rmsnorm_eps: Q-down 与 KV 归一化的 epsilon
        norm_eps: 混合激活 RMSNorm 的 epsilon
        softmax_scale: 固定为 0.0，注意力缩放取 1/sqrt(512)
        block_stride: 固定为 0，缓存属性由输入布局推导
        row_stride: 固定为 0，缓存属性由输入布局推导
        storage_bytes: 固定为 0，缓存属性由输入布局推导
        mhc2_quant_mode: 固定为 0，y_ffn 为 BF16

    Returns:
        qr_norm: [T, 1280] BF16，归一化后的 Q-down
        new_residual2: [T, 4, 5120] BF16，更新后的四路残差
        new_post_mix2: [T, 4] FP32，供后续层使用的 post 系数
        new_comb_res_mix2: [T, 4, 4] FP32，供后续层使用的 comb 系数
        y_ffn: [T, 5120] BF16，FFN 的输入激活
        new_previous_mix2: [T, 4] FP32，供后续层使用的 pre 系数
        kv_cache_out: [P, 128, 1, 544] UINT8，写入 cache_index 指定行后的 Window
    """
    fixed_attrs = {
        "softmax_scale": softmax_scale, "block_stride": block_stride,
        "row_stride": row_stride, "storage_bytes": storage_bytes,
        "mhc2_quant_mode": mhc2_quant_mode,
    }
    if any(value != 0 for value in fixed_attrs.values()):
        raise ValueError(f"only default fixed attributes are supported: {fixed_attrs}")
    if metadata is not None:
        raise ValueError("metadata must be None")
    if isinstance(num_sinkhorn_iters, bool) or not isinstance(num_sinkhorn_iters, int) or num_sinkhorn_iters < 1:
        raise ValueError("num_sinkhorn_iters must be a positive integer")
    inputs = dict(
        x=x, residual=residual, previous_mix=previous_mix, post_mix=post_mix,
        comb_res_mix=comb_res_mix, fn=fn, mix_scales=mix_scales, mix_bases=mix_bases,
        rmsnorm_weight=rmsnorm_weight, wqa=wqa, wqb=wqb, wkv=wkv, descale_wqa=descale_wqa,
        descale_wqb=descale_wqb, descale_wkv=descale_wkv, norm_weight_qr=norm_weight_qr,
        norm_weight_kv=norm_weight_kv, rope_sin=rope_sin, rope_cos=rope_cos,
        cache_index=cache_index, kv_cache=kv_cache, ori_sparse_indices=ori_sparse_indices,
        ori_block_table=ori_block_table, ori_topk_length=ori_topk_length, sinks=sinks,
        cmp_kv=cmp_kv, cmp_sparse_indices=cmp_sparse_indices, cmp_block_table=cmp_block_table,
        cmp_topk_length=cmp_topk_length, cu_seqlens_q=cu_seqlens_q, metadata=metadata,
        woa=woa, wob=wob, descale_woa=descale_woa, descale_wob=descale_wob,
        ep_rope_sin=ep_rope_sin, ep_rope_cos=ep_rope_cos, mhc2_fn=mhc2_fn,
        mhc2_scales=mhc2_scales, mhc2_bases=mhc2_bases, mhc2_gamma=mhc2_gamma,
        seqused_q=seqused_q, cache_seqlens=cache_seqlens, cmp_cache_seqlens=cmp_cache_seqlens,
    )
    data = cpu_inputs(inputs)
    outputs = chain(
        data, hc_norm_eps=hc_norm_eps, hc_pre_eps=hc_pre_eps, sinkhorn_eps=sinkhorn_eps,
        num_sinkhorn_iters=num_sinkhorn_iters, rmsnorm_eps=rmsnorm_eps, norm_eps=norm_eps,
    )
    return (*outputs, data["kv_cache"])
