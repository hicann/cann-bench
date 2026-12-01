#!/usr/bin/python3
# coding=utf-8

# ----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software; you can redistribute it and/or modify it under
# the terms and conditions of the CANN Open Software License Agreement
# Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS FILE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------------------------------------

"""RmsNorm Golden 实现（torch，对齐 torch.nn.functional.rms_norm）。

计算 RMS (均方根) 归一化:
    y = x / sqrt(mean(x^2) + eps) * gamma

参考 PyTorch API: torch.nn.functional.rms_norm
    https://docs.pytorch.org/docs/stable/generated/torch.nn.functional.rms_norm.html
参考论文: Root Mean Square Layer Normalization
    https://arxiv.org/abs/1910.07467

手动以 fp32 累加计算，避免 F.rms_norm 在 fp16 大值域下的溢出/全零 bug
（F.rms_norm 对 fp16 输入 |x|>256 时内部 x^2 上溢，返回全零）。
与 kernel 侧 fp32 域计算路径一致，消除 1-ULP 舍入差异。

支持 dtype: float16, float32（端侧 kirin9030 聚焦 dtype 子集）。
输出与 x 同 shape 同 dtype。

统一接口:
    golden(x, gamma, epsilon=1e-6, **kw) -> torch.Tensor
    rms_norm(...)                         # 顶层 schema 同名入口别名
    output_shape(shape, attrs) -> tuple   # 输入 shape -> 输出 shape
"""

from __future__ import annotations

import torch


def golden(
    x: torch.Tensor,
    gamma: torch.Tensor,
    epsilon: float = 1e-6,
    **kw,
) -> torch.Tensor:
    """计算 RMS (均方根) 归一化。

    Args:
        x: 输入张量，shape (..., D)，最后一维 D 为归一化维度
        gamma: 缩放参数，shape (D,)，与输入最后一维大小相同
        epsilon: 数值稳定性参数，防止除零，默认 1e-6

    Returns:
        RMS 归一化后的张量，shape 与 dtype 与输入相同
    """
    # 手动以 fp32 累加计算，避免 F.rms_norm 在 fp16 大值域下的溢出/全零 bug。
    # 计算路径与 kernel 侧（fp32 域计算 x*rstd*gamma 后饱和 cast 回 fp16）一致。
    x_fp32 = x.float()
    gamma_fp32 = gamma.float()
    mean_sq = x_fp32.pow(2).mean(dim=-1, keepdim=True)
    rstd = torch.rsqrt(mean_sq + epsilon)
    y_fp32 = x_fp32 * rstd * gamma_fp32
    return y_fp32.to(x.dtype)


def rms_norm(
    x: torch.Tensor,
    gamma: torch.Tensor,
    epsilon: float = 1e-6,
    **kw,
) -> torch.Tensor:
    """schema 同名入口别名（与 golden() 等价，满足 tasks 交付契约）。"""
    return golden(x, gamma, epsilon=epsilon, **kw)


def output_shape(shape: tuple, attrs: dict) -> tuple:
    """RmsNorm 输出 shape 与输入 x 一致。

    注意：此函数针对 x 的 shape 调用；若传入 (x_shape, gamma_shape) 之类的组合，
    调用方应只传 x 的 shape。
    """
    return tuple(shape)
