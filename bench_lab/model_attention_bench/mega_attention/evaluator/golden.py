"""Independent CPU composition. Input weights use the public logical axes."""
from types import SimpleNamespace
import torch
import reference_ops as ref


def cpu_inputs(inputs, *, reference_weights):
    data = {}
    for name, value in inputs.items():
        if name in reference_weights:
            data[name] = reference_weights[name]
        elif isinstance(value, torch.Tensor):
            data[name] = value.detach().cpu().clone()
        else:
            data[name] = value
    return data


def projection(x, weight, scales, output_transposed=False):
    if output_transposed:
        weight = weight.transpose(-2, -1)
        scales = scales.transpose(-3, -2)
    n, k = weight.shape
    scale = torch.exp2(scales.contiguous().view(torch.uint8).reshape(n,-1).float()-127)
    w = (weight.float().reshape(n,-1,32) * scale[...,None]).reshape(n,k)
    return (ref._mx_round(x).double() @ w.double().T).float()


def front(a, residual, comb, branch, mix, previous, fn, scales, bases, gamma, *, branch_first=False):
    residual = ref.post(residual, comb, branch, mix, branch_first=branch_first)
    pre, post, comb = ref.coefficients(residual, fn, scales, bases)
    return residual.bfloat16(), ref.norm(residual, previous.double(), gamma).bfloat16(), pre.float(), post.float(), comb.float()


def gather(cache, table, idx, topk, lengths, batch):
    k = idx.shape[1]
    device = idx.device
    valid = (idx >= 0) & (idx < lengths[batch,None]) & (torch.arange(k,device=device) < topk[:,None])
    logical = torch.where(valid, idx, 0).long()
    pages = table[batch[:,None],logical//128].long()
    rows = cache[pages,logical%128]
    return ref.dequantize_fp8(rows).squeeze(2), ~valid


def chain(inputs, project=projection, mhc=front, quantize=ref.quantize_fp8):
    a = SimpleNamespace(**inputs)
    r, x, pre, post, comb = mhc(a,a.residual,a.comb_res_mix,a.x,a.post_mix,a.previous_mix,
                                a.fn,a.mix_scales,a.mix_bases,a.rmsnorm_weight, branch_first=True)
    # The WqB quantizer consumes the same BF16 values as the public output.
    qr = ref._rms_reference(project(x,a.wqa,a.descale_wqa),a.norm_weight_qr).bfloat16()
    q = project(qr,a.wqb,a.descale_wqb).bfloat16().reshape(-1,64,512)
    q = ref._rope_cpu(q,a.rope_cos[:,None],a.rope_sin[:,None])
    kv = ref._rms_reference(project(x,a.wkv,a.descale_wkv),a.norm_weight_kv).bfloat16()
    kv = ref._rope_cpu(kv,a.rope_cos,a.rope_sin)
    slots = a.cache_index.long()
    a.kv_cache[slots//128,slots%128] = quantize(kv[:,None,None,:])[:,0]
    batch = torch.repeat_interleave(torch.arange(a.seqused_q.numel()), a.seqused_q.long())
    win,mw = gather(a.kv_cache,a.ori_block_table,a.ori_sparse_indices,a.ori_topk_length,a.cache_seqlens,batch)
    cmp,mc = gather(a.cmp_kv,a.cmp_block_table,a.cmp_sparse_indices,a.cmp_topk_length,a.cmp_cache_seqlens,batch)
    attn = ref._attention_reference(q,torch.cat((win,cmp),1),torch.cat((mw,mc),1),a.sinks.reshape(1,64))
    rotated = ref._rope_cpu(attn,a.ep_rope_cos[:,None],-a.ep_rope_sin[:,None]).reshape(-1,8,4096)
    y = torch.cat([project(rotated[:,g],a.woa[g],a.descale_woa[g],True) for g in range(8)],1).bfloat16()
    y = project(y,a.wob,a.descale_wob,True).bfloat16()
    r,y,pre,post,comb = mhc(a,r,comb,y,post,pre,a.mhc2_fn,a.mhc2_scales,a.mhc2_bases,a.mhc2_gamma)
    return qr,r,post,comb,y,pre


def golden(inputs, *, reference_weights):
    data = cpu_inputs(inputs, reference_weights=reference_weights)
    return chain(data), data["kv_cache"]
