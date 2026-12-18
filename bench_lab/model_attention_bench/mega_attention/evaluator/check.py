"""Run a variable-length case and report every output/state check.

The default precision contract uses the NPU split reference with per-output
relative RMS and hit rate, and bytewise Window/CMP checks. The CPU oracle and
CANN-Bench comparison profiles are available for diagnosis.
"""
import argparse
import importlib
import inspect
import json
import os
import sys
from pathlib import Path

sys.path.append(os.getcwd())

import torch

from cann_bench import PROFILES, compare_outputs, format_output
from golden import golden as cpu_golden
from inputs import make_inputs
from npu_golden import prepare
from precision import compare_output
from reference import run as run_reference

OUTPUT_NAMES = ("qr_norm", "residual", "post", "comb", "y_ffn", "pre")
ATTRS = {
    "hc_norm_eps": 1e-20,
    "hc_pre_eps": 1e-6,
    "sinkhorn_eps": 1e-6,
    "num_sinkhorn_iters": 20,
    "rmsnorm_eps": 1e-20,
    "norm_eps": 1e-20,
    "softmax_scale": 0.0,
    "block_stride": 0,
    "row_stride": 0,
    "storage_bytes": 0,
    "mhc2_quant_mode": 0,
}


class CorrectnessFailure(SystemExit):
    pass


def returns_window(fn):
    """A cann-bench-style candidate declares the schema inputs, including ``kv_cache``."""
    return "kv_cache" in inspect.signature(fn).parameters


def _clone_case(data, window, cmp_value):
    return {**data, "kv_cache": window.clone(), "cmp_kv": cmp_value.clone()}


def _changed_bytes(actual, expected):
    if expected is None:
        return None
    if tuple(actual.shape) != tuple(expected.shape) or actual.dtype != expected.dtype:
        return None
    return int((actual != expected).sum())


def _legacy_check(actual, expected):
    rows = {}
    failures = []
    for name, value, reference in zip(OUTPUT_NAMES, actual, expected):
        rows[name] = compare_output(name, value, reference)
        row = rows[name]
        if not row["passed"]:
            failures.append(name)
        print(f"{name:10s} {row}", flush=True)
    return rows, failures


def check(
    fn,
    variant="full",
    *,
    tokens=95,
    batch_size=15,
    history=102397,
    report=None,
    standard="optimize_mega",
):
    if report is None:
        report = {"outputs": {}}
    reference_weights = {}
    report.update(tokens=tokens, batch_size=batch_size, history=history)
    data = make_inputs(tokens=tokens, batch_size=batch_size, history=history,
                       variant=variant, reference_weights=reference_weights)
    initial_window = data["kv_cache"].clone()
    initial_cmp = data["cmp_kv"].clone()

    # Independent CPU oracle is only needed for the diagnostic profiles.
    oracle_out = oracle_window = None
    if standard not in ("optimize_mega", "legacy"):
        oracle_data = _clone_case(data, initial_window, initial_cmp)
        oracle_out, oracle_window = cpu_golden(
            oracle_data, reference_weights=reference_weights
        )
        oracle_out = tuple(value.detach().cpu() for value in oracle_out)
        oracle_window = oracle_window.detach().cpu()

    # 2) NPU split reference: same-precision native reference.
    native_data = _clone_case(data, initial_window, initial_cmp)
    native_run = prepare(native_data, reference_weights)
    native_out = tuple(value.detach().cpu() for value in native_run(native_data))
    native_window = native_data["kv_cache"].detach().cpu()

    # 3) Candidate on the same initial state.
    candidate_data = _clone_case(data, initial_window, initial_cmp)
    explicit_window = fn is not run_reference and returns_window(fn)
    if fn is run_reference:
        out = fn(candidate_data, reference_weights=reference_weights)
    elif explicit_window:
        # The schema expects logical ND weights on the same device as x.
        device = candidate_data["x"].device
        candidate_data.update({name: weight.to(device) for name, weight in reference_weights.items()})
        out = fn(**candidate_data, **ATTRS)
    else:
        out = fn(candidate_data)
    if len(out) != (7 if explicit_window else 6):
        raise AssertionError(f"expected {7 if explicit_window else 6} outputs")

    # Keep candidate outputs on their original device/layout so contiguity
    # checks happen before any device-to-host copy.
    actual = tuple(out[:6])

    failures = []
    if standard in ("optimize_mega", "legacy"):
        rows, output_failures = _legacy_check(actual, native_out)
        report["outputs"] = rows
        report["standard"] = "optimize_mega"
        report["profile"] = "optimize_mega"
        failures.extend(output_failures)
    else:
        profile_name = "task" if standard == "task" else "cann_bench"
        result = compare_outputs(
            actual,
            oracle_out,
            native_out,
            OUTPUT_NAMES,
            profile=PROFILES[profile_name],
        )
        report["outputs"] = result["outputs"]
        report["standard"] = "cann_bench"
        report["profile"] = profile_name
        if "error" in result:
            report["error"] = result["error"]
        for name in OUTPUT_NAMES:
            row = result["outputs"].get(name, {})
            print(format_output(row), flush=True)
            if not row.get("passed"):
                failures.append(name)

    # 4) Cache bytes: still a network-contract check, not a numeric tolerance.
    window_actual = (out[6] if explicit_window else candidate_data["kv_cache"]).detach().cpu()
    initial_cmp_cpu = initial_cmp.detach().cpu()
    window_ok = (
        tuple(window_actual.shape) == tuple(native_window.shape)
        and window_actual.dtype == native_window.dtype
        and torch.equal(window_actual, native_window)
    )
    cmp_ok = torch.equal(candidate_data["cmp_kv"].detach().cpu(), initial_cmp_cpu)
    window_oracle_ok = (
        tuple(window_actual.shape) == tuple(oracle_window.shape)
        and window_actual.dtype == oracle_window.dtype
        and torch.equal(window_actual, oracle_window)
        if oracle_window is not None
        else None
    )
    report["cache"] = {
        "window_matches_native": window_ok,
        "window_matches_oracle": window_oracle_ok,
        "cmp_unchanged": cmp_ok,
        "window_changed_bytes_vs_native": _changed_bytes(window_actual, native_window),
        "window_changed_bytes_vs_oracle": _changed_bytes(window_actual, oracle_window),
    }
    print(
        f"{'Window':10s} native={window_ok} oracle={window_oracle_ok} "
        f"changed={report['cache']['window_changed_bytes_vs_native']}",
        flush=True,
    )
    print(f"{'CMP':10s} {cmp_ok}", flush=True)
    if not window_ok:
        failures.append("Window")
    if not cmp_ok:
        failures.append("CMP")

    if failures:
        raise CorrectnessFailure("check failed: " + ", ".join(failures))
    print("PASS", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--tokens", type=int, default=95, help="Total query rows, at least B")
    parser.add_argument("--batch-size", type=int, default=15, help="Number of requests B")
    parser.add_argument("--history", type=int, default=102397, help="Maximum history per request (>=0)")
    parser.add_argument("entry", nargs="?", default="reference:run")
    parser.add_argument(
        "--case",
        choices=["full", "pages", "mask", "identity", "quarter"],
        default="full",
    )
    parser.add_argument(
        "--standard",
        choices=["optimize_mega", "cann_bench", "task", "legacy"],
        default="optimize_mega",
        help="optimize_mega: task RMS/hit contract; cann_bench and task: diagnostic MERE/MARE profiles; "
        "legacy: alias for optimize_mega",
    )
    parser.add_argument("--result-json", type=Path, help="Write machine-readable correctness evidence")
    parser.add_argument(
        "--force-pr-profile",
        action="store_true",
        help="Diagnostic on a 950DT board: select the 950PR schedule. "
        "Do not use for official 950PR measurements.",
    )
    args = parser.parse_args()
    _original_device_name = None
    if args.force_pr_profile:
        _original_device_name = torch.npu.get_device_name
        torch.npu.get_device_name = lambda *a, **k: "Ascend950PR"
    report = {"schema_version": 2, "case": args.case, "outputs": {}}
    try:
        module, function = args.entry.split(":")
        check(
            getattr(importlib.import_module(module), function),
            args.case,
            tokens=args.tokens,
            batch_size=args.batch_size,
            history=args.history,
            report=report,
            standard=args.standard,
        )
    except CorrectnessFailure as error:
        report.update(status="checks_failed", error=str(error))
        raise
    except (Exception, SystemExit) as error:
        report.update(status="execution_error", error=f"{type(error).__name__}: {error}")
        if isinstance(error, SystemExit):
            raise RuntimeError("Candidate terminated evaluation") from error
        raise
    else:
        report["status"] = "passed"
    finally:
        if _original_device_name is not None:
            torch.npu.get_device_name = _original_device_name
        if args.result_json:
            args.result_json.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
