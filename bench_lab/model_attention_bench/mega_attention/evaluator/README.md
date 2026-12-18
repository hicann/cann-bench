# Correctness evaluator

This directory provides standalone device diagnostics for the sibling `task/` pack. It is evaluation material and must not be imported by the candidate implementation. It requires PyTorch, torch_npu and a compatible Ascend NPU; the public CPU reference in `task/golden.py` needs only PyTorch.

- `golden.py`: independent CPU composition; the **oracle** for the cann-bench-style check.
- `npu_golden.py`: split NPU reference for the six outputs and Window, with the FP8 cache encoder and explicitly rounded FP32 FMA executed on CPU; the **native** same-precision reference.
- `cann_bench.py`: cann-bench-style MERE/MARE checker (normal-region native ratio, small-value/cancellation ErrorCount).
- `reference_ops.py`: math and cache codec helpers used by the reference.
- `inputs.py`: packs logical inputs loaded from the sibling `task/` pack for the Ascend backend.
- `check.py`: full public-case check; six outputs + Window/CMP bytes.
- `reference.py`: split reference entry used to self-check the evaluator.

Self-check:

```bash
cd evaluator
python check.py reference:run --tokens 95
```

Check a candidate from the candidate source directory:

```bash
cd <candidate-dir>
python <materials-root>/evaluator/check.py <module>:<function> --case full --batch-size 17 --tokens 97 --history 8191
```

The default `--standard optimize_mega` compares the six outputs with the
NPU reference using the contract in `task/desc.md`. The shared
local `precision.py` implements the 0.004 relative RMS and 0.99 hit-rate thresholds.
Window and CMP are checked separately at byte granularity.

`--standard task` and `--standard cann_bench` run the MERE/MARE diagnostic
profiles with an independent CPU oracle and a same-precision NPU reference.
`--standard legacy` is an alias for the default RMS/hit-rate check.

The candidate entry supports two interfaces. A candidate whose function
declares the schema inputs by name, including `kv_cache`, is called as
`fn(**inputs, **attrs)` with the logical ND projection weights and must
return seven tensors; the seventh is the updated Window. Any other
candidate is called as `compute(data)`, must return the six outputs and
update `data["kv_cache"]` in place.

The input generator keeps CPU copies of the five logical ND weights for
the reference before packing the candidate weights to FRACTAL_NZ. These copies stay
inside the evaluator and avoid device NZ-to-ND conversion.

For the fourteen public cases, pass the following arguments to `check.py`.
Run each listed variant with `--case`.

| Cases | Shape arguments | Variants |
| --- | --- | --- |
| 1–5 | `--batch-size 15 --tokens 95 --history 102397` (default) | full, pages, mask, identity, quarter |
| 6–10 | `--batch-size 17 --tokens 97 --history 8191` | full, pages, mask, identity, quarter |
| 11 | `--batch-size 17 --tokens 95 --history 102397` | full |
| 12 | `--batch-size 1 --tokens 1 --history 1024` | full |
| 13 | `--batch-size 15 --tokens 95 --history 127` | full |
| 14 | `--batch-size 3 --tokens 37 --history 0` | full |

`--history` sets the maximum history length, including zero.
Each request has at least one query. Rows with fewer visible candidates use
shorter TopK prefixes and pad the remaining indices with `-1`. Individual requests can have
different histories and query counts. The generator sizes both page tables
and FP8 pools from these lengths. Each cache record occupies 544 bytes.
The report includes batch size, total query rows and maximum history. Add
`--result-json <path>` to write a versioned result containing the case, status,
per-output metrics and cache checks. Status is `passed`, `checks_failed` or
`execution_error`. Exit code 0 indicates a passing check. The output directory
must exist.

Window/CMP remain bytewise checks: cache bytes are a network contract, not
a floating-point reduction order. `reference:run` compares the native
reference against itself, so it exercises the harness but is not an
independent accuracy test.

This command reports numerical and cache correctness. Single launch, in-place
index/page-table changes between graph replays and formal device timing follow
[`desc.md`](../task/desc.md).

The task pack remains in `bench_lab`; this checker does not register it in the main suite or provide a measured performance baseline. Relative RMS is `rms(actual - golden) / rms(golden)`; for an all-zero reference only an exact zero output passes. Nonfinite outputs and shape/dtype mismatches fail.
