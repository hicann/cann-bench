#!/usr/bin/python3
# coding=utf-8

# ----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software; you can redistribute it and/or modify it under
# the terms and conditions of the CANN Open Software License Agreement
# Version 2.0 (the "License").
# You may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.huawei.com
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS, WITHOUT
# WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ----------------------------------------------------------------------------------------------------------
"""MatmulS8 Golden 实现（numpy 2D 矩阵乘 s8@s8→s32）。

语义：y[M,N] = A @ B，其中 A = x1 物理布局 [M,K]，B = x2 物理布局 [K,N]。

输入 int8，输出 int32：与 kernel cube s8 Multiply + s32 累加精确一致
（整数运算无舍入，shape_range 约束保证 K%32 对齐、K ≤ 2048 时 |y| < 2^25 不会溢出 s32）。

统一接口（适配 cann-bench-inner rl_tool 通道）：
    golden(x1, x2, **attrs) -> np.ndarray           # x1[M,K] @ x2[K,N] → y[M,N] int32
    matmul_s8(x1, x2, **attrs) -> np.ndarray        # schema 同名入口别名
    output_shape(shape, attrs) -> tuple              # 输入 shape → 输出 shape（便利钩子）
"""

from __future__ import annotations

import numpy as np


def golden(
    x1: np.ndarray,
    x2: np.ndarray,
    **kw,
) -> np.ndarray:
    """2D 矩阵乘 golden（s8@s8→s32）。

    x1 物理布局 [M,K]，x2 物理布局 [K,N]。
    全程 int32 累加（与 cube s32 累加一致）：整数运算精确无舍入且无溢出——
    s8×s8 部分积 |ab| ≤ 128×127 < 2^14，K ≤ 2048 → max|y| < 2^25 << int32 max。

    Args:
        x1: 物理布局 [M,K]，int8
        x2: 物理布局 [K,N]，int8

    Returns:
        y [M,N]，int32
    """
    assert x1.dtype == np.int8 and x2.dtype == np.int8, (
        f"MatmulS8 只支持 int8 输入，got {x1.dtype}/{x2.dtype}"
    )
    a = x1
    b = x2
    assert a.shape[1] == b.shape[0], (
        f"K mismatch: x1 {a.shape} vs x2 {b.shape}"
    )
    # 全程 int32 累加; s8xs8 K≤2048 max|Z| < 2^25 << int32 max, 无溢出
    a_i32 = a.astype(np.int32)
    b_i32 = b.astype(np.int32)
    c = np.matmul(a_i32, b_i32).astype(np.int32)
    return c


def matmul_s8(
    x1: np.ndarray,
    x2: np.ndarray,
    **kw,
) -> np.ndarray:
    """schema 同名入口别名（与 golden() 等价，满足 tasks 交付契约）。"""
    return golden(x1, x2, **kw)


def output_shape(shape, attrs: dict = None) -> tuple:
    """输入 shape → 输出 shape（便利钩子，框架不直接调用）。

    两种形式：
      - ((x1_shape, x2_shape), attrs) → 从二元组推 (M, N)
      - (x1_shape, attrs) → 需 attrs 含 "N"
    """
    if len(shape) == 2 and isinstance(shape[0], (list, tuple)):
        x1_shape, x2_shape = shape
        return (int(x1_shape[0]), int(x2_shape[1]))
    if attrs and "N" in attrs:
        return (int(shape[0]), int(attrs["N"]))
    raise ValueError("output_shape 需要 (x1_shape, x2_shape) 二元组或 attrs['N']")
