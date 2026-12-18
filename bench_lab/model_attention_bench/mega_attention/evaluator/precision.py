"""Standalone implementation of the precision contract in task/desc.md."""

import torch


def compare_output(name, actual, golden):
    """Check relative RMS and element hit rate; reject nonfinite values."""
    row = {"name": name, "passed": False}
    if actual.shape != golden.shape or actual.dtype != golden.dtype:
        row["error"] = "output shape or dtype differs from reference"
        return row
    a = actual.detach().cpu().double()
    g = golden.detach().cpu().double()
    if a.numel() == 0 or not (torch.isfinite(a).all() and torch.isfinite(g).all()):
        row["error"] = "output must be nonempty and finite"
        return row
    error = a - g
    rms = error.square().mean().sqrt().item()
    reference_rms = g.square().mean().sqrt().item()
    relative_rms = rms / reference_rms if reference_rms else (0.0 if rms == 0 else float("inf"))
    hit_rate = (error.abs() <= (1 + g.abs()) / 64).double().mean().item()
    row.update(relative_rms=relative_rms, hit_rate=hit_rate,
               passed=relative_rms <= 0.004 and hit_rate >= 0.99)
    return row
