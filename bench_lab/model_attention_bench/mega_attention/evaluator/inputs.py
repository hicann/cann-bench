"""Ascend input adapter for the shared MegaAttention logical workload."""

from functools import lru_cache
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

import torch
import torch_npu

TASK_SPEC = Path(__file__).resolve().parents[1] / "task"
WEIGHTS = ("wqa", "wqb", "wkv", "woa", "wob")


@lru_cache(maxsize=1)
def _public_reference(path):
    spec = spec_from_file_location("_mega_logical_inputs", path / "golden.py")
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def make_inputs(seed=20267387, *, tokens=95, batch_size=15, history=102397, variant="full",
                reference_weights=None, task_spec=TASK_SPEC):
    """Prepare ABI buffers and keep the original logical weights for the judge."""
    task = _public_reference(task_spec.resolve())
    if variant not in task.VARIANTS:
        raise ValueError(f"unknown case: {variant}")
    data = task.make_inputs(seed, tokens=tokens, batch_size=batch_size, history=history)
    task.vary(data, variant)
    if reference_weights is not None:
        reference_weights.update((name, data[name]) for name in WEIGHTS)
    copies = {}
    packed = {}
    for name, value in data.items():
        if isinstance(value, torch.Tensor):
            if id(value) not in copies:
                copies[id(value)] = value.npu()
            value = copies[id(value)]
            if name in WEIGHTS:
                value = torch_npu.npu_format_cast(value, 29)
        packed[name] = value
    return packed
