#!/usr/bin/python3
# coding=utf-8

# ----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------------------------------------


"""Transpose Python Golden 实现（Kirin 端侧，numpy 双通路）。

既是算子规格的精确表达，也是 golden 数据生成器。
Kirin 规格：x 为 2~4 维（维度不超过 4 维），dtype ∈ {float16, int16, int8}。

统一接口：
    golden(x, perm) -> np.ndarray
    output_shape(shape, attrs) -> tuple
"""

from __future__ import annotations

import numpy as np

# Kirin 端侧规格：输入维度不超过 4 维（2~4 维）。
_MAX_DIM = 4
_MIN_DIM = 2


def _normalize_perm(perm, ndim: int):
    """校验并归一化 perm：长度等于 ndim，且为 [0, ndim) 的一个排列。"""
    perm = [int(p) for p in perm]
    if len(perm) != ndim:
        raise ValueError(f"perm length {len(perm)} != ndim {ndim}")
    if sorted(perm) != list(range(ndim)):
        raise ValueError(f"perm {perm} is not a permutation of range({ndim})")
    return perm


def golden(x: np.ndarray, perm, **kw) -> np.ndarray:
    """对 tensor 的任意维度进行调换：y[i0, ..., in-1] = x[j0, ..., jn-1]，j[perm[k]] = i[k]。

    等价于 y.shape[i] = x.shape[perm[i]]。

    Args:
        x: 输入 tensor，2~4 维，dtype ∈ {float16, int16, int8}
        perm: 维度置换顺序，长度等于 x.ndim，是 [0, x.ndim) 的一个排列

    Returns:
        转置后的 tensor，dtype 与输入一致（纯搬运，位模式逐位不变）
    """
    ndim = x.ndim
    if not _MIN_DIM <= ndim <= _MAX_DIM:
        raise ValueError(f"expect {_MIN_DIM}~{_MAX_DIM}D input, got {ndim}D")
    p = _normalize_perm(perm, ndim)

    # 纯搬运：直接在原 dtype 上重排，不做任何算术运算与 dtype 提升，
    # 保证位模式（含 NaN payload、±Inf、±0）逐位不变。
    return np.transpose(x, p)


def output_shape(shape, attrs):
    """输入物理 shape + attrs -> 输出 shape：out[i] = in[perm[i]]。"""
    shape = tuple(int(s) for s in shape)
    perm = _normalize_perm(attrs["perm"], len(shape))
    return tuple(shape[p] for p in perm)


def transpose(x, perm, **kw):
    """schema 同名入口别名（与 golden() 等价，满足 tasks 交付契约）。"""
    return golden(x, perm, **kw)
