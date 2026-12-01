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


"""SpaceToDepth Python Golden 实现（双通路之一）。

既是算子规格的精确表达，也是 golden 数据生成器。
统一接口：
    golden(x, **attrs) -> np.ndarray
"""

from __future__ import annotations

import numpy as np


def golden(
    x: np.ndarray, block_size: int, data_format: str = "NCHW", **kw
) -> np.ndarray:
    """SpaceToDepth NCHW 重排（DCR 通道顺序，与 ONNX SpaceToDepth 一致）。

    输入 [N,C,H,W]，输出 [N, C*bs², H/bs, W/bs]。
    通道排列（DCR）：c_out = h_local * (bs * C) + w_local * C + c
        即 c 变化最快，w_local 次之，h_local 最慢。

    Args:
        x: 输入 tensor，dtype ∈ {float32, float16}
        block_size: 空间块大小（>=1，整除 H/W）
        data_format: 仅支持 "NCHW"

    Returns:
        重排后的 tensor，dtype 与输入一致
    """
    assert data_format == "NCHW", f"only NCHW supported, got {data_format}"
    bs = block_size
    N, C, H, W = x.shape
    assert H % bs == 0 and W % bs == 0, f"H={H}, W={W} must be divisible by bs={bs}"

    outC = C * bs * bs
    outH = H // bs
    outW = W // bs

    # 纯重排：直接在原 dtype 上 reshape/transpose，不做任何算术运算与 dtype 提升，
    # 保证位模式（含 NaN payload、±Inf、±0）逐位不变。
    y = x.reshape(N, C, outH, bs, outW, bs)
    # transpose 到 [N, outH, outW, h_local, w_local, C]，使 C 内层（c_out = h*bs*C + w*C + c）
    y = y.transpose(0, 2, 4, 3, 5, 1)
    # flatten [h_local, w_local, C] → outC
    y = y.reshape(N, outH, outW, outC)
    # 转回 [N, outC, outH, outW]
    return y.transpose(0, 3, 1, 2)


def output_shape(shape, attrs):
    """计算输出 shape 。"""
    N, C, H, W = shape
    bs = attrs["block_size"]
    return (N, C * bs * bs, H // bs, W // bs)


def space_to_depth(x, block_size, data_format="NCHW", **kw):
    """schema 同名入口别名（与 golden() 等价，满足 tasks 交付契约）。"""
    return golden(x, block_size, data_format=data_format, **kw)
