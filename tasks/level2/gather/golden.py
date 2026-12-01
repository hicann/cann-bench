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

"""Gather Golden 实现（torch，对齐 torch.gather 语义）。

沿 dim 维按 index 逐元素提取，输出 shape 与 index.shape 一致。
公式: output[i_0,...,i_{n-1}] = x[i_0,...,i_{dim-1}, index[i_0,...,i_{n-1}], i_{dim+1},...,i_{n-1}]
      （第 dim 维替换为 index 给出的下标，其余维度保留索引位置）

支持 dtype:
    x:     float16, float32, int8, int32（端侧 kirin9030 聚焦 dtype 子集，不支持 bfloat16/int64）
    index: int8, int32（端侧不支持 int64 index）
输出 dtype 与 x 一致。

统一接口（适配 cann-bench-inner rl_tool 通道）：
    golden(x, index, dim=0, **kw) -> torch.Tensor
    gather(x, index, dim=0, **kw) -> torch.Tensor  # schema 同名入口别名
    output_shape(shape, attrs) -> tuple            # 便利钩子（框架不直接调用）
"""

from __future__ import annotations

import torch


def golden(x: torch.Tensor, index: torch.Tensor, dim: int = 0, **kw) -> torch.Tensor:
    """沿 dim 维按 index 逐元素提取（torch.gather 语义）。

    Args:
        x: 输入张量（数据源），dtype ∈ {float16, float32, int8, int32}
        index: 索引张量，需与 x 维度数相同；除 dim 维外，shape 各维不大于 x；
               元素值需在 [0, x.shape[dim]) 范围内；dtype ∈ {int8, int32}
        dim: gather 维度索引，默认 0

    Returns:
        输出张量，shape 与 index 完全一致，dtype 与 x 一致
    """
    # torch.gather requires int64 index on CPU (PyTorch < 2.8);
    # cast to int64 for CPU golden computation only.
    # On NPU, torch.gather accepts int32/int64 directly,
    # and the custom kernel also handles both — avoid redundant Cast.
    if index.dtype != torch.int64 and index.device.type == 'cpu':
        index = index.long()
    y = torch.gather(x, dim, index)
    return y


def gather(x: torch.Tensor, index: torch.Tensor, dim: int = 0, **kw) -> torch.Tensor:
    """schema 同名入口别名（与 golden() 等价，满足 tasks 交付契约）。"""
    return golden(x, index, dim=dim, **kw)


def output_shape(shape, attrs: dict) -> tuple:
    """输出 shape（便利钩子，框架不直接调用）。

    两种形式：
      - ((x_shape, index_shape), attrs) → 返回 index_shape
      - (index_shape, attrs) → 返回 index_shape
    Gather 输出 shape == index.shape。
    """
    if len(shape) == 2 and isinstance(shape[0], (list, tuple)):
        # 二元组 (x_shape, index_shape)
        return tuple(int(d) for d in shape[1])
    return tuple(int(d) for d in shape)
