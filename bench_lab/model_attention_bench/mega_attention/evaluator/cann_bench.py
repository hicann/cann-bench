"""cann-bench 风格精度判定（MERE/MARE + 值域兜底 + 同精度参考）。

本模块只保留任务需要的最小实现，但判定顺序和阈值语义对齐
cann-bench ``src/kernel_eval/utils/compare.py``：

1. 整体 MERE < threshold 且 MARE < 10*threshold 直接通过；
2. 否则拆成正常值域 / 小值域 / 相消位置：
   - 正常值域：候选 MARE/MERE 与同精度参考的比值 <= 5 / 1.5；
   - 小值域：ErrorCount_npu / max(ErrorCount_native, 1) <= 2；
   - 相消位置：ErrorCount_npu / max(ErrorCount_native, 1) <= 2；
3. 三者全部通过才算通过。

与 cann-bench 一样，golden 先截断到输出 dtype（golden_truncated），
NPU 和同精度参考都以它为共同基准，避免把 dtype 舍入本身算成错误。
"""

from __future__ import annotations

import math
from typing import Any, Dict, Iterable, List, Optional, Sequence

import torch

# cann-bench 默认阈值表。
THRESHOLDS: Dict[str, float] = {
    "float16": 2**-10,
    "bfloat16": 2**-7,
    "float32": 2**-13,
    "float64": 2**-13,
    "hifloat32": 2**-11,
    "float8_e4m3fn": 2**-3,
    "float8_e5m2": 2**-2,
    "int8": 0,
    "int16": 0,
    "int32": 0,
    "int64": 0,
    "uint8": 0,
    "uint16": 0,
    "uint32": 0,
    "uint64": 0,
}
SMALL_VALUE_THRESHOLDS: Dict[str, float] = {
    "float16": 2**-11,
    "bfloat16": 2**-8,
    "float32": 2**-14,
    "float64": 2**-14,
    "hifloat32": 2**-12,
    "float8_e4m3fn": 2**-4,
    "float8_e5m2": 2**-3,
}
SMALL_VALUE_ERROR_THRESHOLDS: Dict[str, float] = {
    "float16": 2**-16,
    "bfloat16": 2**-16,
    "float32": 2**-30,
    "float64": 2**-30,
    "hifloat32": 2**-28,
    "float8_e4m3fn": 2**-6,
    "float8_e5m2": 2**-5,
}
CANCEL_BOUNDARY_THRESHOLDS: Dict[str, float] = {
    "float32": 2**-8,
    "float64": 2**-8,
    "float16": 2**-5,
    "bfloat16": 2**-3,
    "hifloat32": 2**-8,
    "float8_e4m3fn": 2**-1,
    "float8_e5m2": 2**-0,
}
CANCEL_ZERO_THRESHOLDS: Dict[str, float] = {
    "float32": 2**-8,
    "float64": 2**-8,
    "float16": 2**-5,
    "bfloat16": 2**-3,
    "hifloat32": 2**-8,
    "float8_e4m3fn": 2**-1,
    "float8_e5m2": 2**-0,
}

NORMAL_MARE_RATIO_LIMIT = 5.0
NORMAL_MERE_RATIO_LIMIT = 1.5

# 任务当前的门限是 0.004 / 99%。保留一份 task profile：
# 判定方法换成 cann-bench，误差预算保持不动，便于区分“方法变化”和“预算变化”。
PROFILES = {
    "cann_bench": None,
    "task": {
        "float16": 0.004,
        "bfloat16": 0.004,
        "float32": 0.004,
        "float64": 0.004,
        "hifloat32": 0.004,
        "float8_e4m3fn": 0.004,
        "float8_e5m2": 0.004,
    },
}


class CompareFailure(Exception):
    pass


def _dtype_key(t: torch.Tensor) -> str:
    return str(t.dtype).replace("torch.", "").lower()


def _threshold(dtype: str, profile: Optional[Dict[str, float]]) -> float:
    if profile is not None:
        if dtype in profile:
            return float(profile[dtype])
        return float(profile.get("float32", 2**-13))
    return float(THRESHOLDS.get(dtype, THRESHOLDS["float32"]))


def _small(dtype: str) -> float:
    return float(SMALL_VALUE_THRESHOLDS.get(dtype, SMALL_VALUE_THRESHOLDS["float32"]))


def _small_error(dtype: str) -> float:
    return float(
        SMALL_VALUE_ERROR_THRESHOLDS.get(dtype, SMALL_VALUE_ERROR_THRESHOLDS["float32"])
    )


def _cancel_boundary(dtype: str) -> float:
    return float(
        CANCEL_BOUNDARY_THRESHOLDS.get(dtype, CANCEL_BOUNDARY_THRESHOLDS["float32"])
    )


def _cancel_zero(dtype: str) -> float:
    return float(CANCEL_ZERO_THRESHOLDS.get(dtype, CANCEL_ZERO_THRESHOLDS["float32"]))


def _ratio(numerator: float, denominator: float, floor: float) -> Optional[float]:
    if not math.isfinite(numerator) or not math.isfinite(denominator):
        return None
    if numerator == 0 and denominator == 0:
        return 1.0
    denom = max(denominator, floor)
    if denom <= 0:
        return None
    ratio = numerator / denom
    return ratio if math.isfinite(ratio) else None


def _ratio_ok(ratio: Optional[float], limit: float) -> bool:
    return (
        ratio is not None
        and math.isfinite(ratio)
        and (
            ratio <= limit
            or math.isclose(ratio, limit, rel_tol=1e-12, abs_tol=0.0)
        )
    )


def compare_tensor(
    actual: torch.Tensor,
    oracle: torch.Tensor,
    native: Optional[torch.Tensor],
    *,
    name: str,
    profile: Optional[Dict[str, float]] = None,
) -> Dict[str, Any]:
    """Compare one output using the cann-bench decision order."""
    actual_contiguous = actual.is_contiguous()
    actual = actual.detach().cpu()
    oracle = oracle.detach().cpu()
    if native is not None:
        native = native.detach().cpu()

    if tuple(actual.shape) != tuple(oracle.shape):
        return {
            "name": name,
            "passed": False,
            "error": f"shape mismatch: actual={tuple(actual.shape)} oracle={tuple(oracle.shape)}",
        }
    if actual.dtype != oracle.dtype:
        return {
            "name": name,
            "passed": False,
            "error": f"dtype mismatch: actual={actual.dtype} oracle={oracle.dtype}",
            "dtype": _dtype_key(actual),
        }
    if native is not None and tuple(native.shape) != tuple(oracle.shape):
        return {
            "name": name,
            "passed": False,
            "error": f"native shape mismatch: native={tuple(native.shape)} oracle={tuple(oracle.shape)}",
        }
    if not actual_contiguous:
        return {
            "name": name,
            "passed": False,
            "error": "candidate output is not contiguous",
        }

    dtype = _dtype_key(actual)
    threshold = _threshold(dtype, profile)
    small_threshold = _small(dtype)
    small_error = _small_error(dtype)
    cancel_boundary = _cancel_boundary(dtype)
    cancel_zero = _cancel_zero(dtype)

    if not bool(torch.isfinite(actual).all()):
        return {
            "name": name,
            "passed": False,
            "error": "candidate output contains NaN/Inf",
            "dtype": dtype,
            "threshold": threshold,
        }

    # 与 cann-bench 一致：golden 先截断到输出 dtype，再升到 FP64 做共同基准。
    golden_truncated = oracle.to(actual.dtype).double()
    actual_fp64 = actual.double()
    if native is not None:
        native_fp64 = native.to(actual.dtype).double()
    else:
        native_fp64 = golden_truncated

    # 整数输出：精确/绝对差。
    if not actual.is_floating_point():
        if torch.equal(actual, oracle.to(actual.dtype)):
            return {
                "name": name,
                "passed": True,
                "dtype": dtype,
                "threshold": threshold,
                "mismatch_count": 0,
                "total_count": int(actual.numel()),
            }
        diff = torch.abs(actual.long() - oracle.to(actual.dtype).long())
        count = int((diff > max(threshold, 0)).sum())
        return {
            "name": name,
            "passed": count == 0,
            "dtype": dtype,
            "threshold": threshold,
            "mismatch_count": count,
            "total_count": int(actual.numel()),
            "max_abs_error": float(diff.max()) if diff.numel() else 0.0,
        }

    # NaN/Inf 位置和符号必须一致；本任务实际输出还要求有限，故在前面已单独检查。
    nan_actual = torch.isnan(actual_fp64)
    nan_golden = torch.isnan(golden_truncated)
    if not torch.equal(nan_actual, nan_golden):
        return {
            "name": name,
            "passed": False,
            "error": "NaN position mismatch",
            "dtype": dtype,
            "threshold": threshold,
        }
    inf_actual = torch.isinf(actual_fp64)
    inf_golden = torch.isinf(golden_truncated)
    if not torch.equal(inf_actual, inf_golden):
        return {
            "name": name,
            "passed": False,
            "error": "Inf position mismatch",
            "dtype": dtype,
            "threshold": threshold,
        }
    both_inf = inf_actual & inf_golden
    if bool(both_inf.any()) and not torch.equal(
        torch.sign(actual_fp64[both_inf]), torch.sign(golden_truncated[both_inf])
    ):
        return {
            "name": name,
            "passed": False,
            "error": "Inf sign mismatch",
            "dtype": dtype,
            "threshold": threshold,
        }

    diff = (actual_fp64 - golden_truncated).abs()
    golden_abs = torch.abs(golden_truncated)
    relative_error = diff / (golden_abs + 1e-7)
    valid = ~(torch.isnan(relative_error) | torch.isinf(relative_error) | both_inf)
    valid_count = int(valid.sum())
    total_count = int(actual.numel())

    if valid_count == 0:
        return {
            "name": name,
            "passed": True,
            "dtype": dtype,
            "threshold": threshold,
            "mere": 0.0,
            "mare": 0.0,
            "total_count": total_count,
        }

    def masked_mean_max(values: torch.Tensor, mask: torch.Tensor):
        selected = values[mask]
        if selected.numel() == 0:
            return 0.0, 0.0
        return float(selected.mean()), float(selected.max())

    mere, mare = masked_mean_max(relative_error, valid)
    max_abs = float(diff[valid].max()) if valid_count else 0.0
    mean_abs = float(diff[valid].mean()) if valid_count else 0.0
    mare_threshold = 10.0 * threshold
    base = {
        "name": name,
        "dtype": dtype,
        "threshold": threshold,
        "mare_threshold": mare_threshold,
        "mere": mere,
        "mare": mare,
        "max_abs_error": max_abs,
        "mean_abs_error": mean_abs,
        "total_count": total_count,
        "valid_count": valid_count,
    }

    # 1) 整体相对误差快速通过。
    if mere < threshold and mare < mare_threshold:
        base["passed"] = True
        base["accepted_by"] = "overall"
        return base

    mismatch_mask = valid & (relative_error > mare_threshold)
    mismatch_count = int(mismatch_mask.sum())

    # 2) 小值域 / 相消 / 正常值域。
    small_mask = valid & (golden_abs < small_threshold)
    small_total = int(small_mask.sum())
    small_npu = int((small_mask & (diff > small_error)).sum())

    # 同精度参考相对 golden_truncated 的误差，使用同一组 mask。
    native_diff = (native_fp64 - golden_truncated).abs()
    native_relative_error = native_diff / (golden_abs + 1e-7)
    native_small = int((small_mask & (native_diff > small_error)).sum())
    small_passed = (
        True
        if small_total == 0
        else (small_npu / max(native_small, 1)) <= 2
    )

    output_near_zero = torch.abs(actual_fp64) < cancel_zero
    golden_in_cancel = (golden_abs < cancel_boundary) & (
        golden_abs >= small_threshold
    )
    cancel_mask = valid & output_near_zero & golden_in_cancel
    cancel_total = int(cancel_mask.sum())
    cancel_npu = int((cancel_mask & (relative_error > mare_threshold)).sum())
    cancel_native = int(
        (cancel_mask & (native_relative_error > mare_threshold)).sum()
    )
    cancel_passed = (
        True
        if cancel_total == 0
        else (cancel_npu / max(cancel_native, 1)) <= 2
    )

    normal_mask = valid & ~small_mask & ~cancel_mask
    normal_mere, normal_mare = masked_mean_max(relative_error, normal_mask)
    normal_total = int(normal_mask.sum())
    normal_ratio_floor = small_threshold
    default_threshold = THRESHOLDS.get(dtype, THRESHOLDS["float32"])
    if 0 < threshold < default_threshold:
        normal_ratio_floor *= threshold / default_threshold
    normal_mare_ratio = normal_mere_ratio = None
    if normal_total:
        if normal_mere < threshold and normal_mare < mare_threshold:
            normal_passed = True
        elif native is not None:
            native_mere, native_mare = masked_mean_max(
                native_relative_error, normal_mask
            )
            if not math.isfinite(native_mare) or not math.isfinite(native_mere):
                normal_passed = False
            else:
                normal_mare_ratio = _ratio(
                    normal_mare, native_mare, normal_ratio_floor
                )
                normal_mere_ratio = _ratio(
                    normal_mere, native_mere, normal_ratio_floor
                )
                normal_passed = _ratio_ok(
                    normal_mare_ratio, NORMAL_MARE_RATIO_LIMIT
                ) and _ratio_ok(normal_mere_ratio, NORMAL_MERE_RATIO_LIMIT)
        else:
            normal_passed = normal_mare <= mare_threshold
    else:
        normal_passed = True

    passed = normal_passed and small_passed and cancel_passed
    base.update(
        {
            "passed": passed,
            "mismatch_count": mismatch_count,
            "normal_total_count": normal_total,
            "normal_mere": normal_mere,
            "normal_mare": normal_mare,
            "normal_mare_ratio": normal_mare_ratio,
            "normal_mere_ratio": normal_mere_ratio,
            "normal_passed": normal_passed,
            "small_value_threshold": small_threshold,
            "small_value_total_count": small_total,
            "small_value_error_count": small_npu,
            "small_value_native_error_count": native_small,
            "small_value_passed": small_passed,
            "cancel_boundary": cancel_boundary,
            "cancel_zero": cancel_zero,
            "cancel_total_count": cancel_total,
            "cancel_error_count": cancel_npu,
            "cancel_native_error_count": cancel_native,
            "cancel_passed": cancel_passed,
        }
    )
    if not passed:
        reasons = []
        if not normal_passed:
            reasons.append("normal")
        if not small_passed:
            reasons.append("small_value")
        if not cancel_passed:
            reasons.append("cancel")
        base["reason"] = "failed: " + ", ".join(reasons)
    return base


def compare_outputs(
    actual: Sequence[torch.Tensor],
    oracle: Sequence[torch.Tensor],
    native: Optional[Sequence[torch.Tensor]],
    names: Sequence[str],
    *,
    profile: Optional[Dict[str, float]] = None,
) -> Dict[str, Any]:
    if len(actual) != len(oracle) or len(actual) != len(names):
        return {
            "passed": False,
            "error": f"output count mismatch: actual={len(actual)} oracle={len(oracle)} names={len(names)}",
            "outputs": {},
        }
    if native is not None and len(native) != len(oracle):
        return {
            "passed": False,
            "error": f"native output count mismatch: native={len(native)} oracle={len(oracle)}",
            "outputs": {},
        }
    outputs: Dict[str, Any] = {}
    all_passed = True
    for index, name in enumerate(names):
        result = compare_tensor(
            actual[index],
            oracle[index],
            None if native is None else native[index],
            name=name,
            profile=profile,
        )
        outputs[name] = result
        all_passed = all_passed and bool(result.get("passed"))
    return {"passed": all_passed, "outputs": outputs}


def format_output(result: Dict[str, Any]) -> str:
    name = result.get("name", "?")
    if not result.get("passed"):
        reason = result.get("error") or result.get("reason") or "failed"
        return f"{name:10s} FAIL {reason}"
    accepted = result.get("accepted_by", "fallback")
    return (
        f"{name:10s} PASS ({accepted}) "
        f"mere={result.get('mere', 0):.6e} mare={result.get('mare', 0):.6e}"
    )
