"""NPU split reference entry used to self-check the evaluator."""
from npu_golden import prepare


def run(data, *, reference_weights):
    return prepare(data, reference_weights)(data)
