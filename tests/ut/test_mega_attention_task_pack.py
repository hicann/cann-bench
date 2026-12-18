"""CPU contract checks for the MegaAttention incubating task pack."""

import csv
import importlib.util
import inspect
import json
from pathlib import Path

import pytest
import torch
import yaml

ROOT = Path(__file__).resolve().parents[2]
PACK = ROOT / "bench_lab/model_attention_bench/mega_attention"


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


golden = load("mega_task_golden", PACK / "task/golden.py")
precision = load("mega_precision", PACK / "evaluator/precision.py")


# B, T, maximum history, Window/CMP table widths and physical page counts.
SHAPES = [
    (15, 95, 102397, 801, 401, 33, 6003),
    (17, 97, 8191, 65, 33, 37, 547),
    (17, 95, 102397, 801, 401, 37, 6802),
    (1, 1, 1024, 9, 4, 3, 5),
    (15, 95, 127, 2, 1, 19, 16),
    (3, 37, 0, 1, 1, 4, 4),
]
PUBLIC_CASES = [(spec, v) for spec in SHAPES[:2] for v in golden.VARIANTS]
PUBLIC_CASES.extend((spec, "full") for spec in SHAPES[2:])


def resolve_shape(info, spec):
    b, tokens, _, w, c, p, q = spec
    dims = {"B+1": b + 1, "B": b, "T": tokens, "W": w, "C": c, "P": p, "Q": q}
    shape = info["shape"]
    for key, value in dims.items():
        shape = shape.replace(key, str(value))
    return json.loads(shape)


def test_schema_and_cases_agree():
    proto = yaml.safe_load((PACK / "task/proto.yaml").read_text(encoding="utf-8"))["operator"]
    schema = torch._C.parse_schema(proto["schema"])
    assert proto["name"] == "MegaAttentionDsl"
    assert schema.name == golden.mega_attention_dsl.__name__
    assert [a.name for a in schema.arguments] == list(inspect.signature(golden.mega_attention_dsl).parameters)
    assert [i["name"] for i in proto["inputs"]] == list(golden.INPUT_NAMES)
    assert str(schema.arguments[30].type) == "Optional[Tensor]"
    defaults = {attr["name"]: attr["default"] for attr in proto["attrs"]}
    assert defaults == {a.name: a.default_value for a in schema.arguments[len(golden.INPUT_NAMES):]}
    assert [out.name for out in schema.returns] == [out["name"] for out in proto["outputs"]]
    cases = yaml.safe_load((PACK / "task/cases.yaml").read_text(encoding="utf-8"))["cases"]
    with (PACK / "task/cases.csv").open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert len(cases) == len(rows) == len(PUBLIC_CASES)
    for number, (case, row) in enumerate(zip(cases, rows), 1):
        for key in ("input_shape", "dtype", "attrs", "value_range"):
            assert case[key] == json.loads(row[key])
        assert case["operator"] == row["operator"] == proto["name"]
        assert case["case_id"] == int(row["case_id"]) == number
        assert case["note"] == row["note"]
        spec, variant = PUBLIC_CASES[number - 1]
        _, tokens, history, _, _, _, cmp_pages = spec
        assert case["attrs"] == {**defaults, "variant": variant, "history": history}
        assert case["input_shape"][0] == [tokens, 5120]
        assert case["input_shape"][25] == [cmp_pages, 128, 1, 544]
        assert len(case["input_shape"]) == len(case["dtype"]) == len(golden.INPUT_NAMES)
        assert case["input_shape"][30] is case["dtype"][30] is None
        for info, shape, dtype in zip(proto["inputs"], case["input_shape"], case["dtype"]):
            if info["name"] != "metadata":
                assert shape == resolve_shape(info, spec)
                assert dtype in info["dtype"]


@pytest.mark.parametrize("spec,variant", PUBLIC_CASES)
def test_generated_inputs_match_contract(spec, variant):
    size, tokens, history, _, _, win_pages, _ = spec
    # One full public fixture per case also exercises FP8 encoders and page remapping.
    values = golden.get_input(torch.empty(tokens, 5120, dtype=torch.bfloat16),
                              seqused_q=torch.empty(size, dtype=torch.int32), history=history, variant=variant)
    proto = yaml.safe_load((PACK / "task/proto.yaml").read_text(encoding="utf-8"))["operator"]
    for info, value in zip(proto["inputs"], values):
        if info["name"] == "metadata":
            assert value is None
        else:
            assert list(value.shape) == resolve_shape(info, spec)
            assert str(value.dtype).removeprefix("torch.") in info["dtype"]
    data = dict(zip(golden.INPUT_NAMES, values))
    slot = data["cache_index"]
    assert slot.unique().numel() == tokens
    assert ((slot >= 128) & (slot < win_pages * 128)).all()
    indices = data["ori_sparse_indices"]
    table = data["ori_block_table"]
    counts = data["seqused_q"]
    offsets = data["cu_seqlens_q"]
    assert offsets[0] == 0 and offsets[-1] == tokens
    assert torch.equal(offsets.diff(), counts)
    assert counts.max() - counts.min() <= 1
    histories = torch.clamp(history - (37 * torch.arange(size)) % 257, min=0)
    assert torch.equal(data["cache_seqlens"], histories + counts)
    assert torch.equal(data["cmp_cache_seqlens"], (histories + counts) // 2)
    batch = torch.arange(size).repeat_interleave(counts)
    assert torch.equal(golden._request_ids(offsets, counts, tokens), batch)
    positions = histories[batch] + torch.arange(tokens) - offsets[batch]
    visible = positions + 1
    win_lengths = visible.clamp_max(128)
    cmp_lengths = (visible // 2).clamp_max(512)
    newest = indices[torch.arange(tokens), win_lengths - 1]
    assert torch.equal(newest, positions)
    if variant != "mask":
        assert torch.equal(data["ori_topk_length"], win_lengths)
        assert torch.equal(data["cmp_topk_length"], cmp_lengths)
        assert torch.equal(indices >= 0, torch.arange(128) < win_lengths[:, None])
        assert torch.equal(data["cmp_sparse_indices"] >= 0, torch.arange(512) < cmp_lengths[:, None])
    cmp_indices = data["cmp_sparse_indices"]
    assert ((cmp_indices >= -1) & (cmp_indices < (positions[:, None] + 1) // 2)).all()
    for prefix, key in (("ori", "kv_cache"), ("cmp", "cmp_kv")):
        page_table = data[prefix + "_block_table"]
        logical = data[prefix + "_sparse_indices"]
        pages = page_table[batch[:, None], logical.clamp_min(0).long() // 128]
        assert (pages[logical >= 0] > 0).all()
        used = page_table[page_table > 0].sort().values
        assert torch.equal(used, torch.arange(1, len(data[key])))
        cache = data[key]
        assert cache.shape[-1] == golden.FP8_RECORD == 544
        assert not cache[0].any()
        sample = cache[1:2, :4]
        decoded = golden.dequantize_fp8(sample)
        assert torch.isfinite(decoded).all() and decoded.abs().max() > 0
        assert torch.equal(golden.dequantize_fp8(golden.quantize_fp8(decoded)), decoded)
    reads = table[batch, newest.long() // 128] * 128 + newest % 128
    assert torch.equal(reads, slot)


@pytest.mark.parametrize("size,tokens,history", [(1, 1, 1024), (3, 14, 2046), (7, 56, 4097), (23, 113, 65535)])
def test_request_mapping_generalizes(size, tokens, history):
    offsets = torch.tensor(golden._query_offsets(tokens, size), dtype=torch.int32)
    counts = offsets.diff()
    batch = golden._request_ids(offsets, counts, tokens)
    assert torch.equal(batch, torch.arange(size).repeat_interleave(counts))
    histories = golden._history_lengths(size, history)
    slots, indices, table, *_ = golden._make_indices(counts.tolist(), histories)
    assert len(set(slots)) == tokens
    for b, row, slot in zip(batch.tolist(), indices, slots):
        assert table[b][row[-1] // 128] * 128 + row[-1] % 128 == slot


def test_unbalanced_requests_cross_pages():
    counts = torch.tensor([1, 8, 2])
    offsets = torch.tensor([0, 1, 9, 11])
    assert golden._request_ids(offsets, counts, 11).tolist() == [0] + [1] * 8 + [2] * 2
    slots, _, table, _, cmp_table, p, q = golden._make_indices(counts.tolist(), [1024, 2045, 1280])
    assert slots[3] % 128 == 127 and slots[4] % 128 == 0
    assert len(table[0]) == 17 and len(cmp_table[0]) == 9
    assert p == 1 + 2 + 3 + 2 and q == 1 + 4 + 9 + 6


def test_empty_compressed_prefix():
    slots, window, table, cmp_idx, cmp_table, p, q = golden._make_indices([1], [0])
    assert slots == [128] and table == [[1]] and p == 2
    assert window == [[0] + [-1] * 127]
    assert cmp_idx == [[-1] * 512] and cmp_table == [[0]] and q == 1


def test_fp8_record_layout():
    values = torch.ones(1, 1, 1, 512, dtype=torch.bfloat16)
    record = golden.quantize_fp8(values)
    assert (record[..., :512].view(torch.float8_e4m3fn).float() == 256).all()
    assert (record[..., 512:].view(torch.bfloat16) == 1 / 256).all()
    assert torch.equal(golden.dequantize_fp8(record), values)


def test_invalid_request_boundaries():
    for size, tokens in ((0, 0), (3, 2), (1, 0)):
        with pytest.raises(ValueError):
            golden._query_offsets(tokens, size)
    with pytest.raises(ValueError, match="history"):
        golden._history_lengths(1, -1)
    offsets = torch.tensor(golden._query_offsets(95, 15))
    with pytest.raises(ValueError, match="cu_seqlens_q"):
        golden._request_ids(offsets, offsets.diff().roll(1), 95)


@pytest.mark.parametrize("field", ["softmax_scale", "block_stride", "row_stride", "storage_bytes", "mhc2_quant_mode", "metadata", "num_sinkhorn_iters"])
def test_unsupported_attributes_fail_before_computing(field):
    kwargs = dict.fromkeys(golden.INPUT_NAMES)
    kwargs[field] = 1 if field != "num_sinkhorn_iters" else 0
    with pytest.raises(ValueError):
        golden.mega_attention_dsl(**kwargs)


def test_precision_contract():
    g = torch.ones(1000)
    assert precision.compare_output("y", g, g)["passed"]
    assert not precision.compare_output("y", g + 0.01, g)["passed"]
    bad = g.clone()
    bad[0] = float("nan")
    assert not precision.compare_output("y", bad, g)["passed"]
    assert not precision.compare_output("y", g.double(), g)["passed"]
    z = torch.zeros(1000)
    assert precision.compare_output("y", z, z)["passed"]
    assert not precision.compare_output("y", z + 1e-6, z)["passed"]


def test_sink_contributes_only_to_denominator():
    # Two identical zero logits and a zero sink give each record weight 1/3.
    q = torch.zeros(1, 1, 512)
    kv = torch.full((1, 3, 512), 3.0)
    kv[:, 2] = 99
    invalid = torch.tensor([[False, False, True]])
    sink = torch.zeros(1, 1)
    out = golden._attention_reference(q, kv, invalid, sink)
    assert torch.equal(out, torch.full_like(out, 2.0))
    invalid.fill_(True)
    assert not golden._attention_reference(q, kv, invalid, sink).any()


def test_unknown_variant_rejected():
    with pytest.raises(ValueError, match="variant"):
        golden.get_input(torch.empty(0), seqused_q=torch.empty(1), history=1024, variant="unknown")
def test_cann_bench_small_value_native_uses_absolute_error():
    cb = load("mega_eval_cann_bench", PACK / "evaluator/cann_bench.py")
    # Values inside small-value domain for float32 (|golden| < 2**-14),
    # with native absolute error <= 2**-30 (0 native errors) while native
    # relative error > 2**-30 (~1e-4), and candidate error > 2**-30.
    oracle = torch.full((16,), 1e-6, dtype=torch.float32)
    native = oracle + 1e-10  # abs err 1e-10 < 2**-30 (~9.31e-10); rel err ~9.1e-5 >> 2**-30
    actual = oracle + 5e-7   # abs err 5e-7 > 2**-30 on all 16 elements
    res = cb.compare_tensor(actual, oracle, native, name="small")
    assert res["small_value_native_error_count"] == 0
    assert res["small_value_error_count"] == 16
    assert not res["small_value_passed"]
    assert not res["passed"]


def test_cann_bench_checks_dtype_and_contiguity_before_cpu():
    cb = load("mega_eval_cann_bench_checks", PACK / "evaluator/cann_bench.py")
    oracle = torch.ones((4, 4), dtype=torch.bfloat16)
    upcast = oracle.float()
    dtype_res = cb.compare_tensor(upcast, oracle, oracle, name="y")
    assert not dtype_res["passed"]
    assert "dtype mismatch" in dtype_res["error"]

    class NonContiguousTensorProxy:
        def __init__(self, tensor):
            self._t = tensor

        def is_contiguous(self):
            return False

        def detach(self):
            return self

        def cpu(self):
            # Simulate a device-to-host copy that returns a contiguous tensor.
            return self._t.contiguous()

    contig_res = cb.compare_tensor(NonContiguousTensorProxy(oracle), oracle, oracle, name="y")
    assert not contig_res["passed"]
    assert "not contiguous" in contig_res["error"]


def test_check_handles_window_shape_mismatch_without_crashing(monkeypatch):
    import sys
    import types

    eval_dir = str(PACK / "evaluator")
    monkeypatch.syspath_prepend(eval_dir)
    if "torch_npu" not in sys.modules:
        monkeypatch.setitem(sys.modules, "torch_npu", types.ModuleType("torch_npu"))
    for mod in ("check", "inputs", "npu_golden", "reference", "reference_ops", "cann_bench", "precision", "golden"):
        monkeypatch.delitem(sys.modules, mod, raising=False)
    eval_check = load("mega_eval_check", PACK / "evaluator/check.py")

    expected = torch.zeros((2, 128, 1, 544), dtype=torch.uint8)
    wrong_shape = torch.zeros((1, 128, 1, 544), dtype=torch.uint8)
    wrong_dtype = torch.zeros((2, 128, 1, 544), dtype=torch.int8)
    assert eval_check._changed_bytes(wrong_shape, expected) is None
    assert eval_check._changed_bytes(wrong_dtype, expected) is None
    assert eval_check._changed_bytes(expected, expected) == 0

    base_out = tuple(torch.ones((2, 4), dtype=torch.float32) for _ in range(6))
    dummy_data = {
        "x": torch.zeros((2, 4), dtype=torch.bfloat16),
        "kv_cache": expected.clone(),
        "cmp_kv": expected.clone(),
    }
    monkeypatch.setattr(eval_check, "make_inputs", lambda **kwargs: {k: v.clone() for k, v in dummy_data.items()})
    monkeypatch.setattr(eval_check, "prepare", lambda data, ref_w=None: (lambda d: base_out))

    def bad_window_candidate(kv_cache, **kwargs):
        return (*base_out, wrong_shape)

    report = {"outputs": {}}
    with pytest.raises(eval_check.CorrectnessFailure, match="Window"):
        eval_check.check(bad_window_candidate, report=report, standard="optimize_mega")
    assert report["cache"]["window_matches_native"] is False
    assert report["cache"]["window_changed_bytes_vs_native"] is None


def test_npu_golden_prepare_and_baseline_default_reference_weights():
    import ast
    src = (PACK / "evaluator/npu_golden.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    funcs = {node.name: node for node in tree.body if isinstance(node, ast.FunctionDef)}
    prep = funcs["prepare"]
    base = funcs["baseline"]
    assert [a.arg for a in prep.args.args] == ["inputs", "reference_weights"]
    assert len(prep.args.defaults) == 1
    assert [a.arg for a in base.args.args] == ["inputs", "reference_weights"]
    assert len(base.args.defaults) == 1
