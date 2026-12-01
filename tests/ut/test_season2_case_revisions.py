"""Regression checks for Season2 public case revisions (no NPU required)."""

import csv
import importlib.util
import json
import math
from pathlib import Path

import torch
import yaml

from kernel_eval.data.data_generator import DataGenerator

ROOT = Path(__file__).resolve().parents[2]
USS_DIR = ROOT / "tasks/level2/unsorted_segment_sum"
CSA_DIR = ROOT / "tasks/level5/compressed_sparse_attention_core"


def _load_cases(path: Path):
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    return raw["cases"] if isinstance(raw, dict) else raw


def _load_golden(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_unsorted_segment_sum_case14_csv_yaml_alignment_and_uniqueness():
    cases = _load_cases(USS_DIR / "cases.yaml")
    assert [c["case_id"] for c in cases] == list(range(1, 21))

    with (USS_DIR / "cases.csv").open(encoding="utf-8", newline="") as f:
        exported = {int(row["case_id"]): row for row in csv.DictReader(f)}

    for case in cases:
        row = exported[case["case_id"]]
        for field in ("input_shape", "dtype", "attrs", "value_range"):
            assert json.dumps(json.loads(row[field]), sort_keys=True) == json.dumps(
                case[field], sort_keys=True
            ), f"case {case['case_id']} mismatch on {field}"
        assert row["note"] == case["note"]

    def _recipe(case):
        return json.dumps(
            {k: case[k] for k in ("input_shape", "dtype", "attrs", "value_range")},
            sort_keys=True,
        )

    c14 = next(c for c in cases if c["case_id"] == 14)
    assert sum(_recipe(c14) == _recipe(other) for other in cases) == 1


def test_unsorted_segment_sum_case14_high_entropy_and_workload_preservation():
    cases = _load_cases(USS_DIR / "cases.yaml")
    c14 = next(c for c in cases if c["case_id"] == 14)

    data_shape, ids_shape = c14["input_shape"]
    num_segments = c14["attrs"]["num_segments"]
    data_vr, ids_vr = c14["value_range"]

    assert data_shape == [11, 7, 3, 13, 1013]
    assert ids_shape == [11]
    assert c14["dtype"] == ["bfloat16", "int32"]
    assert num_segments == 11
    assert data_vr == [-1, 1]
    assert ids_vr == [0, 10]

    # Exact input/output element count preserved (3 * 7 * 11 * 13 * 1013 = 3,042,039)
    assert math.prod(data_shape) == 3042039
    assert num_segments * math.prod(data_shape[1:]) == 3042039

    # Discrete segment_ids state space expanded from 3^3 = 27 to 11^11 = 285,311,670,611
    state_space = (ids_vr[1] - ids_vr[0] + 1) ** ids_shape[0]
    assert state_space >= 10**10

    # Verify DataGenerator produces 16 distinct segment_ids without collision
    gen = DataGenerator()
    seen_ids = set()
    for seed in range(16):
        g = torch.Generator().manual_seed(1000 + seed)
        ids = gen.generate_input_tensor(ids_shape, "int32", ids_vr, generator=g)
        assert ids.dtype == torch.int32 and list(ids.shape) == ids_shape
        assert int(ids.min()) >= 0 and int(ids.max()) < num_segments
        seen_ids.add(tuple(ids.tolist()))
    assert len(seen_ids) == 16

    # Execute CPU golden across independent seeds and assert non-zero distinct outputs
    mod = _load_golden(USS_DIR / "golden.py", "uss_case14_golden")
    outputs = []
    for seed in (14, 15):
        g = torch.Generator().manual_seed(seed)
        data = gen.generate_input_tensor(data_shape, "bfloat16", data_vr, generator=g)
        ids = gen.generate_input_tensor(ids_shape, "int32", ids_vr, generator=g)
        assert float(data.float().std()) > 0.0
        out = mod.unsorted_segment_sum(data, ids, num_segments=num_segments)
        assert out.dtype == torch.bfloat16
        assert list(out.shape) == [num_segments, *data_shape[1:]]
        assert torch.isfinite(out).all()
        assert (out != 0).any()
        outputs.append(out)
    assert not torch.equal(outputs[0], outputs[1])


def test_csa_case5_nonempty_shapes_csv_alignment_and_golden():
    cases = _load_cases(CSA_DIR / "cases.yaml")
    assert [c["case_id"] for c in cases] == list(range(1, 21))

    with (CSA_DIR / "cases.csv").open(encoding="utf-8", newline="") as f:
        exported = {int(row["case_id"]): row for row in csv.DictReader(f)}

    for case in cases:
        row = exported[case["case_id"]]
        for field in ("input_shape", "dtype", "attrs", "value_range"):
            assert json.dumps(json.loads(row[field]), sort_keys=True) == json.dumps(
                case[field], sort_keys=True
            ), f"csa case {case['case_id']} mismatch on {field}"
        assert row["note"] == case["note"]

    def _recipe(case):
        return json.dumps(
            {k: case[k] for k in ("input_shape", "dtype", "attrs", "value_range")},
            sort_keys=True,
        )

    c5 = next(c for c in cases if c["case_id"] == 5)
    assert sum(_recipe(c5) == _recipe(other) for other in cases) == 1
    assert c5["input_shape"] == [[1, 4, 1, 8], [1, 1, 8], [1, 4, 8], [1, 4, 1], [1]]
    assert all(d > 0 for shape in c5["input_shape"] for d in shape)
    assert c5["attrs"] == {"query_start": 0, "scaleValue": -1.0}
    assert c5["value_range"][3] == [-1, -1]

    mod = _load_golden(CSA_DIR / "golden.py", "csa_case5_golden")
    gen = DataGenerator()
    outputs = []
    for seed in (5, 6):
        g = torch.Generator().manual_seed(seed)
        raw_inputs = [
            gen.generate_input_tensor(sh, dt, vr, generator=g)
            for sh, dt, vr in zip(c5["input_shape"], c5["dtype"], c5["value_range"])
        ]
        prepared = mod.get_input(*raw_inputs, **c5["attrs"])
        assert all(t.untyped_storage().nbytes() > 0 for t in prepared)
        assert (prepared[3] == -1).all()

        out = mod.compressed_sparse_attention_core(*prepared, **c5["attrs"])
        oracle_in = [
            t.double() if t.is_floating_point() else t for t in prepared
        ]
        oracle = mod.compressed_sparse_attention_core_oracle(*oracle_in, **c5["attrs"])
        assert out.dtype == torch.float32
        assert list(out.shape) == [1, 4, 1, 8]
        assert torch.isfinite(out).all() and (out != 0).any()
        torch.testing.assert_close(out.double(), oracle, rtol=1e-4, atol=1e-5)
        outputs.append(out)
    assert not torch.equal(outputs[0], outputs[1])
