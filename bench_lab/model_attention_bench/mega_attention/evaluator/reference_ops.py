import torch
D=512
FP8_DATA,FP8_SCALE,FP8_RECORD=512,32,544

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
    import torch

    grouped = x.float().reshape(*x.shape[:-1], -1, 32)
    amax = grouped.abs().amax(-1)
    # For finite positive FP32, these are the biased exponent bits; zero=0.
    biased = torch.where(amax > 0, torch.floor(torch.log2(amax)) + 127, 0)
    exponent = (biased - 8).clamp_min(0) - 127
    scale = torch.exp2(exponent)
    q = (grouped / scale[..., None]).clamp(-448, 448).to(torch.float8_e4m3fn)
    return (q.float() * scale[..., None]).reshape_as(x)

def _rope_cpu(x, cos, sin):
    import torch

    y = x.float().clone()
    even, odd = y[..., -64::2].clone(), y[..., -63::2].clone()
    y[..., -64::2] = even * cos - odd * sin
    y[..., -63::2] = even * sin + odd * cos
    return y.to(torch.bfloat16)

def _rms_reference(accumulator, gamma):
    """Round the completed FP32 projection to BF16 before FP32 RMS math."""
    import torch

    rounded = accumulator.to(torch.bfloat16).float()
    return (
        rounded * torch.rsqrt(rounded.square().mean(-1, keepdim=True) + 1e-20) * gamma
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
def post(residual, comb, branch, mix, *, branch_first=False):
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
