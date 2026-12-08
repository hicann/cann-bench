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

"""
输入池管理模块单元测试

测试对象：kernel_eval.eval.input_pool
核心功能：
1. InputPool 类 - 输入池管理
2. InputPoolConfig 配置
3. create_input_pool 便捷函数
"""

import pytest
import torch

from kernel_eval.eval.input_pool import (
    InputPool,
    InputPoolConfig,
    CallInputPool,
    create_input_pool,
)


def _detect_test_device() -> str:
    """选择 UT 运行后端：优先 NPU，不可用时回退 CPU。

    input_pool 内部 clone 优先走 cann_bench_utils 的自定义算子
    cann_bench_copy，该算子只注册了 NPU（PrivateUse1）实现，
    因此 NPU 可用时测试张量必须创建在 NPU 上。
    """
    try:
        import torch_npu  # noqa: F401
        if torch.npu.is_available():
            return "npu:0"
    except Exception:
        pass
    return "cpu"


DEVICE = _detect_test_device()

try:
    import cann_bench_utils  # noqa: F401
    _HAS_CANN_BENCH_UTILS = True
except ImportError:
    _HAS_CANN_BENCH_UTILS = False

# 已安装 cann_bench_utils 但 NPU 不可用时，clone 会命中只有 NPU 实现的
# cann_bench_copy，CPU 张量无法运行；此时对涉及输入池 clone 的用例显式
# skip（带原因，不静默吞掉），配置类等纯 CPU 逻辑用例仍照常执行。
requires_pool_backend = pytest.mark.skipif(
    _HAS_CANN_BENCH_UTILS and DEVICE == "cpu",
    reason=(
        "cann_bench_utils 已安装，其 clone 走自定义算子 cann_bench_copy（仅注册 NPU 实现）；"
        "当前环境 NPU 不可用（torch.npu.is_available()=False），无法在后端为 CPU 时运行。"
        "请在 NPU 环境通过 scripts/run_test.sh 运行（脚本默认导出 ASCEND_RT_VISIBLE_DEVICES=0），"
        "或先 export ASCEND_RT_VISIBLE_DEVICES=0 再执行 pytest。"
    ),
)


def _randn(*args, **kwargs):
    kwargs.setdefault("device", DEVICE)
    return torch.randn(*args, **kwargs)


def _randint(*args, **kwargs):
    kwargs.setdefault("device", DEVICE)
    return torch.randint(*args, **kwargs)


def _ones(*args, **kwargs):
    kwargs.setdefault("device", DEVICE)
    return torch.ones(*args, **kwargs)


def _zeros(*args, **kwargs):
    kwargs.setdefault("device", DEVICE)
    return torch.zeros(*args, **kwargs)


class TestInputPoolConfig:
    """InputPoolConfig 数据类测试"""

    def test_default_config(self):
        """默认配置"""
        config = InputPoolConfig()
        assert config.max_pool_size == 8
        assert config.max_memory_mb == 512

    def test_custom_config(self):
        """自定义配置"""
        config = InputPoolConfig(max_pool_size=16, max_memory_mb=1024)
        assert config.max_pool_size == 16
        assert config.max_memory_mb == 1024


@requires_pool_backend
class TestInputPool:
    """InputPool 类测试"""

    def test_basic_creation(self):
        """基本创建"""
        inputs = [_randn(2, 3)]
        pool = InputPool(inputs, pool_size=4)
        assert pool.size() == 4

    def test_get_next_returns_clone(self):
        """get_next 返回 clone"""
        inputs = [_randn(2, 3)]
        pool = InputPool(inputs, pool_size=2)

        item1 = pool.get_next()
        item2 = pool.get_next()

        # 应为不同的 clone
        assert item1[0].data_ptr() != inputs[0].data_ptr()
        assert item2[0].data_ptr() != inputs[0].data_ptr()

    def test_rotation(self):
        """轮换使用"""
        inputs = [_randn(2, 3)]
        pool = InputPool(inputs, pool_size=2)

        # 获取多次，应轮换
        items = [pool.get_next() for _ in range(6)]
        # 2 个 clone，获取 6 次，应循环使用
        # 第 0 次和第 2 次应使用同一 clone
        assert items[0][0].data_ptr() == items[2][0].data_ptr()
        # 第 1 次和第 3 次应使用同一 clone
        assert items[1][0].data_ptr() == items[3][0].data_ptr()

    def test_nested_inputs(self):
        """嵌套输入"""
        inputs = [
            _randn(2, 3),
            [_randn(1, 2), _randn(3, 4)],
        ]
        pool = InputPool(inputs, pool_size=2)
        item = pool.get_next()
        assert isinstance(item[1], list)
        assert len(item[1]) == 2

    def test_memory_limit(self):
        """内存限制"""
        # 创建大张量
        large_tensor = _randn(1000, 1000)  # ~4MB
        inputs = [large_tensor]

        # 设置较小内存限制
        config = InputPoolConfig(max_memory_mb=10)  # 10MB 限制
        pool = InputPool(inputs, pool_size=8, config=config)

        # 内存限制应减少实际池大小
        # 4MB * 8 = 32MB > 10MB，实际池大小应减少
        assert pool.size() < 8

    def test_max_pool_size_limit(self):
        """池大小限制"""
        inputs = [_randn(2, 3)]
        config = InputPoolConfig(max_pool_size=4)
        pool = InputPool(inputs, pool_size=10, config=config)
        # 请求 10 但限制为 4
        assert pool.size() == 4

    def test_empty_inputs_min_pool_size(self):
        """空 inputs + pool_size=0: pool 最小 clamp 为 1，get_next 返回空列表"""
        pool = InputPool([], pool_size=0)
        assert pool.size() == 1
        result = pool.get_next()
        # 空 inputs 产生空的克隆列表
        assert result == []

    def test_clear_pool_raises_on_get_next(self):
        """clear 后 pool 为空，get_next 抛 RuntimeError"""
        inputs = [_randn(2, 3)]
        pool = InputPool(inputs, pool_size=2)
        assert pool.size() == 2
        pool.clear()
        with pytest.raises(RuntimeError):
            pool.get_next()

    def test_clear_pool(self):
        """清空池"""
        inputs = [_randn(2, 3)]
        pool = InputPool(inputs, pool_size=2)
        assert pool.size() == 2
        pool.clear()
        assert pool.size() == 0
        assert pool.idx == 0

    def test_len_method(self):
        """len 方法"""
        inputs = [_randn(2, 3)]
        pool = InputPool(inputs, pool_size=4)
        assert len(pool) == 4

    def test_single_pool_size(self):
        """单个池大小"""
        inputs = [_randn(2, 3)]
        pool = InputPool(inputs, pool_size=1)
        assert pool.size() == 1
        item1 = pool.get_next()
        item2 = pool.get_next()
        # 单个 clone，每次返回相同
        assert item1[0].data_ptr() == item2[0].data_ptr()

    def test_preserves_dtype(self):
        """保持 dtype"""
        inputs = [
            _randn(2, 3, dtype=torch.float16),
            _randint(0, 10, (2, 3), dtype=torch.int32),
        ]
        pool = InputPool(inputs, pool_size=2)
        item = pool.get_next()
        assert item[0].dtype == torch.float16
        assert item[1].dtype == torch.int32

    def test_mixed_empty_and_non_empty_inputs(self):
        """同一输入池混有空张量与非空张量：空张量可 clone，非空张量内容一致且仍是独立存储"""
        inputs = [_zeros(0, 3), _randn(2, 3)]
        pool = InputPool(inputs, pool_size=2)

        for _ in range(4):  # 轮换两轮，两次都会命中空张量与非空张量
            item = pool.get_next()
            assert item[0].numel() == 0
            assert item[0].shape == (0, 3)
            assert item[1].shape == (2, 3)
            assert torch.equal(item[1].cpu(), inputs[1].cpu())
            assert item[1].data_ptr() != inputs[1].data_ptr()


@requires_pool_backend
class TestCreateInputPool:
    """create_input_pool 函数测试"""

    def test_basic_creation(self):
        """基本创建"""
        inputs = [_randn(2, 3)]
        pool = create_input_pool(inputs, warmup=3, repeat=5)
        # pool_size = warmup + repeat = 8
        assert pool.size() == 8

    def test_with_memory_limit(self):
        """带内存限制"""
        inputs = [_randn(100, 100)]  # ~40KB
        pool = create_input_pool(inputs, warmup=5, repeat=10, max_memory_mb=1)
        # 40KB * 15 = 600KB < 1MB，应正常创建 15 个
        # 但 max_pool_size 默认为 warmup+repeat
        assert pool.size() <= 15

    def test_warmup_repeat_zero(self):
        """预热和重复为零"""
        inputs = [_randn(2, 3)]
        pool = create_input_pool(inputs, warmup=0, repeat=0)
        # pool_size = 0，至少创建 1 个
        assert pool.size() >= 1

    def test_returns_input_pool(self):
        """返回 InputPool 实例"""
        inputs = [_randn(2, 3)]
        pool = create_input_pool(inputs, warmup=2, repeat=3)
        assert isinstance(pool, InputPool)


@requires_pool_backend
class TestInputPoolMemoryEstimation:
    """输入池内存估算测试"""

    def test_estimate_tensor_memory(self):
        """估算张量内存"""
        # float32: 4 bytes per element
        tensor = _randn(1000, 1000, dtype=torch.float32)  # 4MB
        inputs = [tensor]
        pool = InputPool(inputs, pool_size=1)

        # 内存估算应正确
        # 池大小 1 * 4MB < 512MB，应正常创建
        assert pool.size() == 1

    def test_estimate_nested_memory(self):
        """估算嵌套张量内存"""
        inputs = [
            _randn(500, 500),  # 1MB
            [_randn(500, 500), _randn(500, 500)],  # 2MB
        ]
        pool = InputPool(inputs, pool_size=1)
        # 总 ~3MB
        assert pool.size() == 1

    def test_mixed_types_memory(self):
        """混合类型内存估算"""
        inputs = [
            _randn(1000, 1000),  # float32 tensor
            42,  # scalar (不计入内存)
            "string",  # string (不计入内存)
        ]
        pool = InputPool(inputs, pool_size=1)
        # 只有 tensor 计入内存
        assert pool.size() == 1


@requires_pool_backend
class TestInputPoolIntegration:
    """输入池集成测试"""

    def test_performance_measurement_scenario(self):
        """性能测量场景"""
        inputs = [_randn(10, 10)]
        pool = create_input_pool(inputs, warmup=3, repeat=5)

        # 模拟性能测量循环
        for i in range(8):  # warmup + repeat
            cloned_inputs = pool.get_next()
            # 模拟算子执行
            output = cloned_inputs[0] * 2
        # 循环完成后池应仍在工作
        assert pool.size() > 0

    def test_different_tensors_in_pool(self):
        """池中不同张量"""
        inputs = [
            _randn(2, 3),
            _randn(4, 5),
        ]
        pool = InputPool(inputs, pool_size=2)
        item = pool.get_next()
        # 应 clone 所有输入张量
        assert len(item) == 2
        assert item[0].shape == (2, 3)
        assert item[1].shape == (4, 5)

    def test_pool_rotation_correctness(self):
        """池轮换正确性"""
        inputs = [_randn(2, 3)]
        pool = InputPool(inputs, pool_size=3)

        # 获取 9 次，应循环 3 次
        ptrs = []
        for _ in range(9):
            item = pool.get_next()
            ptrs.append(item[0].data_ptr())

        # 第 0, 3, 6 次应相同
        assert ptrs[0] == ptrs[3] == ptrs[6]
        # 第 1, 4, 7 次应相同
        assert ptrs[1] == ptrs[4] == ptrs[7]
        # 第 2, 5, 8 次应相同
        assert ptrs[2] == ptrs[5] == ptrs[8]


@requires_pool_backend
class TestCallInputPool:
    """CallInputPool（args+kwargs 调用级轮换）测试 —— issue #71 性能阶段防 data_ptr 缓存"""

    def test_size_respects_pool_size(self):
        pool = CallInputPool((_randn(2, 3),), {}, pool_size=4)
        assert len(pool) == 4

    def test_get_next_returns_clone_values_equal(self):
        """get_next 返回 clone：值逐位相等，但张量对象/地址不同。"""
        x = _randn(4, 5)
        pool = CallInputPool((x,), {}, pool_size=2)
        (a0,), _ = pool.get_next()
        assert torch.equal(a0, x)          # 值相等
        assert a0.data_ptr() != x.data_ptr()  # 是 clone，非原张量

    def test_rotation_changes_data_ptr(self):
        """池大小 >= 2 时，相邻两次调用的张量地址不同（data_ptr 缓存会 miss）。"""
        pool = CallInputPool((_randn(2, 3),), {}, pool_size=2)
        (a0,), _ = pool.get_next()
        (a1,), _ = pool.get_next()
        (a2,), _ = pool.get_next()
        assert a0.data_ptr() != a1.data_ptr()  # 相邻不同
        assert a0.data_ptr() == a2.data_ptr()  # 环形复用（0 与 2 同槽）

    def test_kwargs_tensors_cloned_attrs_shared(self):
        """kwargs 中张量被 clone；非张量 attr 按引用共享、值不变。"""
        w = _randn(3, 3)
        pool = CallInputPool((), {"weight": w, "dim": -1, "scale": 1.5}, pool_size=2)
        _, kw = pool.get_next()
        assert torch.equal(kw["weight"], w)
        assert kw["weight"].data_ptr() != w.data_ptr()  # 张量 clone
        assert kw["dim"] == -1 and kw["scale"] == 1.5    # attr 原样

    def test_nested_list_tensors_cloned(self):
        """嵌套于 list 的张量也被 clone（如 grouped 类算子的张量列表入参）。"""
        t = _randn(2, 2)
        pool = CallInputPool((), {"tensors": [t]}, pool_size=2)
        _, kw = pool.get_next()
        assert torch.equal(kw["tensors"][0], t)
        assert kw["tensors"][0].data_ptr() != t.data_ptr()

    def test_memory_cap_shrinks_pool(self):
        """大张量在内存上限下自动收缩池大小（避免 OOM）。"""
        # 4x1024x1024 float32 ≈ 16MB/份；上限 10MB → 池收缩为 1
        big = _randn(4, 1024, 1024)
        cfg = InputPoolConfig(max_memory_mb=10)
        pool = CallInputPool((big,), {}, pool_size=8, config=cfg)
        assert len(pool) == 1

    def test_clear_then_get_next_raises(self):
        pool = CallInputPool((_randn(2, 3),), {}, pool_size=2)
        pool.clear()
        with pytest.raises(RuntimeError):
            pool.get_next()

    def test_func_call_with_rotated_args_kwargs(self):
        """模拟 perf 路径：func(*args, **kwargs) 每步喂入不同地址、值一致的输入。"""
        seen_ptrs = []

        def fake_op(x, *, bias):
            seen_ptrs.append(x.data_ptr())
            return x + bias

        x = _ones(2, 2)
        bias = _zeros(2, 2)
        pool = CallInputPool((x,), {"bias": bias}, pool_size=2)
        outs = []
        for _ in range(4):
            a, kw = pool.get_next()
            outs.append(fake_op(*a, **kw))
        # 相邻步地址不同 → data_ptr 缓存失效
        assert seen_ptrs[0] != seen_ptrs[1]
        # 结果数值与原输入一致
        for o in outs:
            assert torch.equal(o, x)