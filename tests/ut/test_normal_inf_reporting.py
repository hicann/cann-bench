#!/usr/bin/python3
# coding=utf-8

# ----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software; you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------------------------------------

"""正常域 Inf 首个失败结果、短路行为及报告展示。"""

import json
import math
from html import escape

import pytest
import torch

from kernel_eval.checkers.relative_error_checker import RelativeErrorChecker
from kernel_eval.report.html_generator import render_html_report
from kernel_eval.report.report_generator import (
    EvalReport,
    EvalResult,
    OperatorReport,
    ReportGenerator,
    normal_inf_failure_details,
)
from kernel_eval.utils import compare as comparison
from kernel_eval.utils.thresholds import get_threshold


def _failed_accuracy():
    maximum = torch.finfo(torch.float32).max
    return RelativeErrorChecker().check(
        [
            torch.ones(1),
            torch.tensor([maximum, 0.0, -maximum]),
            torch.tensor([-maximum]),
        ],
        [
            torch.ones(1).double(),
            torch.full((3,), maximum).double(),
            torch.tensor([maximum]).double(),
        ],
        dtype="float32",
        threshold=get_threshold("float32"),
        native_outputs=[
            torch.ones(1),
            torch.full((3,), math.inf),
            torch.tensor([math.inf]),
        ],
    )


def _report(accuracy):
    case = EvalResult(
        rel_path="level1/test",
        operator="test",
        case_id="inf_case",
        status="failed",
        accuracy=accuracy,
    )
    return EvalReport(
        framework_version="test",
        tasks_version="test",
        eval_code="inf_failure",
        timestamp="test",
        device="cpu",
        total_operators=1,
        total_cases=1,
        passed_cases=0,
        failed_cases=1,
        overall_score=0.0,
        operators=[
            OperatorReport(
                rel_path=case.rel_path,
                operator=case.operator,
                total_cases=1,
                failed_cases=1,
                cases=[case],
            )
        ],
        summary={"pass_rate": 0.0},
    )


def test_metadata_uses_largest_ratio_of_the_per_output_first_failures():
    accuracy = _failed_accuracy()
    result = accuracy.to_dict()
    outputs = result["output_results"]

    assert not accuracy.passed
    assert "normal_inf_first_failure" not in result["metadata"]
    assert "normal_inf_failure_site" not in result["metadata"]
    assert outputs[0]["normal_inf_failure_site"] is None
    assert outputs[1]["normal_inf_failure_site"] == {
        "index": 1,
        "ratio": pytest.approx(2**14),
        "ratio_limit": comparison._NORMAL_MARE_RATIO_LIMIT,
    }
    last_ratio = outputs[2]["normal_inf_failure_site"]["ratio"]
    assert last_ratio > outputs[1]["normal_inf_failure_site"]["ratio"]
    assert result["metadata"]["normal_inf_failure_ratio"] == last_ratio
    assert all("normal_inf_first_failure" not in output for output in outputs)
    assert "index=1, ratio=16384" in accuracy.format_all_outputs()
    json.dumps(result, allow_nan=False)


@pytest.mark.parametrize(
    "ratios, expected",
    [([math.nan, 8.0], 8.0), ([8.0, math.inf], "inf"), ([math.nan] * 2, "nan")],
)
def test_nonfinite_ratios_are_aggregated_and_remain_strict_json(
    monkeypatch, ratios, expected
):
    failures = iter(comparison._NormalInfFailure(0, ratio) for ratio in ratios)
    monkeypatch.setattr(
        comparison, "_normal_inf_reference_failure", lambda *args: next(failures)
    )
    result = comparison.compare_tensors(
        [torch.tensor([2.0])] * 2,
        [torch.tensor([1.0])] * 2,
        native_output=[torch.tensor([math.inf])] * 2,
    ).to_dict()

    assert result["normal_inf_failure_ratio"] == expected
    json.dumps(result, allow_nan=False)


def test_first_failure_stops_before_later_chunks(monkeypatch):
    from torch.utils._python_dispatch import TorchDispatchMode

    monkeypatch.setattr(comparison, "_MASKED_CHUNK", 2)
    maximum = torch.finfo(torch.float32).max
    golden = torch.full((6,), maximum, dtype=torch.float64)
    native = torch.full((6,), math.inf)
    floor = 2**-14
    errors = torch.tensor(
        [0.0] + [(comparison._NORMAL_MARE_RATIO_LIMIT + 1) * floor] * 5
    )
    reference_storages = {golden.data_ptr(), native.data_ptr()}
    visited = []

    class Watch(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            if (
                func == torch.ops.aten.index.Tensor
                and args[0].data_ptr() in reference_storages
            ):
                indices = args[1][0]
                assert int(indices.max()) < 2, (
                    "later chunks must not be read after failure"
                )
                visited.append(indices.tolist())
            return func(*args, **(kwargs or {}))

    with Watch():
        failure = comparison._normal_inf_reference_failure(
            errors,
            golden,
            native,
            torch.ones(6, dtype=torch.bool),
            torch.float32,
            floor,
        )

    assert failure.index == 1
    assert len(visited) == 2


def test_nonfinite_failure_ratio_remains_strict_json():
    maximum = torch.finfo(torch.float32).max
    failure = comparison._normal_inf_reference_failure(
        torch.tensor([1e308], dtype=torch.float64),
        torch.tensor([maximum], dtype=torch.float64),
        torch.tensor([math.inf]),
        torch.tensor([True]),
        torch.float32,
        0.0,
    )
    assert failure.to_dict()["ratio"] == "inf"
    json.dumps(failure.to_dict(), allow_nan=False)


def test_failure_just_above_limit_is_not_rounded_to_limit_in_report():
    floor = 2**-14
    limit = comparison._NORMAL_MARE_RATIO_LIMIT
    error = torch.nextafter(
        torch.tensor([limit * floor], dtype=torch.float64),
        torch.tensor([math.inf], dtype=torch.float64),
    )
    maximum = torch.finfo(torch.float32).max
    failure = comparison._normal_inf_reference_failure(
        error,
        torch.tensor([maximum], dtype=torch.float64),
        torch.tensor([math.inf]),
        torch.tensor([True]),
        torch.float32,
        floor,
    )
    assert failure.ratio > limit
    detail = normal_inf_failure_details(
        {"output_results": [{"index": 0, "normal_inf_failure_site": failure.to_dict()}]}
    )[0]
    assert repr(failure.ratio) in detail
    assert repr(failure.ratio) in failure.format_error()


@pytest.mark.parametrize("native", [torch.tensor([1.0]), torch.tensor([math.nan])])
def test_no_point_failure_has_no_report_entry(native):
    result = comparison.compare_tensors(
        torch.tensor([100.0]), torch.tensor([1.0]), native_output=native
    )
    assert result.normal_inf_failure_ratio is None
    assert normal_inf_failure_details(result.to_dict()) == []


def test_point_decision_payload_and_report_share_runtime_limit(monkeypatch):
    limit = 8.0
    monkeypatch.setattr(comparison, "_NORMAL_MARE_RATIO_LIMIT", limit)
    maximum = torch.finfo(torch.float32).max
    floor = 2**-14
    args = (
        torch.tensor([maximum], dtype=torch.float64),
        torch.tensor([math.inf]),
        torch.tensor([True]),
        torch.float32,
        floor,
    )
    assert (
        comparison._normal_inf_reference_failure(
            torch.tensor([limit * floor]).double(), *args
        )
        is None
    )
    failure = comparison._normal_inf_reference_failure(
        torch.tensor([(limit + 1) * floor]).double(), *args
    )
    details = normal_inf_failure_details(
        {"output_results": [{"index": 0, "normal_inf_failure_site": failure.to_dict()}]}
    )
    assert failure.to_dict()["ratio_limit"] == limit
    assert "MARE 比值阈值 8" in details[0]


@pytest.mark.parametrize("reference_invalid", [False, True])
def test_markdown_and_html_show_first_point_ratio(
    tmp_path, monkeypatch, reference_invalid
):
    monkeypatch.setenv("CANN_BENCH_SCORE_WEIGHTS", "2")
    accuracy = _failed_accuracy().to_dict()
    report = _report(accuracy)
    if reference_invalid:
        report.summary["reference_invalid_cases"] = 1
    template = tmp_path / "template.html"
    template.write_text("<!DOCTYPE html><html><body>", encoding="utf-8")

    markdown = ReportGenerator(
        output_dir=tmp_path, eval_code="inf_failure"
    )._generate_markdown_content(report)
    html = render_html_report(report, setup_info={}, index_path=str(template))

    details = normal_inf_failure_details(accuracy)
    assert len(details) == 2
    assert "输出 1，展平索引 1，首个失败误差比值=16384" in details[0]
    for detail in details:
        assert detail in markdown
        assert escape(detail) in html
    assert "正常域 Inf 逐点比对失败" in html


@pytest.mark.parametrize(
    "accuracy", [None, {}, {"metadata": {}}, {"passed": False, "mare": 1.0}]
)
def test_legacy_reports_do_not_invent_point_failure(accuracy):
    assert normal_inf_failure_details(accuracy) == []


def test_report_uses_aggregate_when_per_output_results_are_absent():
    accuracy = _failed_accuracy().to_dict()
    ratio = accuracy["metadata"]["normal_inf_failure_ratio"]
    accuracy.pop("output_results")
    assert normal_inf_failure_details(accuracy) == [f"正常域 Inf 最大失败误差比值={ratio}"]


def test_html_failure_section_escapes_case_and_operator(tmp_path):
    report = _report(_failed_accuracy().to_dict())
    injected = '<img src=x onerror="alert(1)">'
    report.operators[0].operator = injected
    report.operators[0].cases[0].case_id = injected
    template = tmp_path / "template.html"
    template.write_text("<html><body>")
    html = render_html_report(report, setup_info={}, index_path=str(template))
    assert injected not in html
    assert escape(injected) in html
