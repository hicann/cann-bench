# TopK 算子 API 描述

## 1. 算子简介

返回 k 个最大或最小的元素及其索引。

**开发目标**：Kirin 端侧 NPU（AscendC 直调 kernel）。

**主要应用场景**：
- 推荐系统中选取得分最高的 k 个候选项
- 分类任务中获取 Top-K 预测类别及其置信度
- 搜索与排序场景中的部分排序加速
- MoE（Mixture of Experts）路由中选取 Top-K 专家

**算子特征**：
- 难度等级：L3（SortSelect）
- 单输入双输出（值和索引），支持 1-4 维输入，支持沿指定维度选取最大或最小的 k 个元素

## 2. 算子定义

### 数学公式

$$
y, idx = \text{topk}(x, k, dim)
$$

沿指定维度 dim 对输入张量 x 进行部分排序，返回前 k 个最大值（当 largest=true）或前 k 个最小值（当 largest=false）及其对应的索引。

## 3. 接口规范

### 算子原型

```python
cann_bench.top_k(Tensor x, int k, int dim, bool largest) -> (Tensor y, Tensor idx)
```

### 输入参数说明

| 参数 | 类型 | 默认值 | 描述 |
|------|------|--------|------|
| x | Tensor | 必选 | 输入张量，支持 1-4 维，dtype 为 float16 |
| k | int | 必选 | 返回的 topk 数量（取值范围：1 <= k <= dim_size） |
| dim | int | 必选 | 排序维度（取值范围：-ndim ~ ndim-1） |
| largest | bool | true | 是否返回最大值（false 时返回最小值） |

### 输出

| 参数 | Shape | dtype | 描述 |
|------|-------|-------|------|
| y | 与输入相同，但 dim 维大小变为 k | 与输入 x 相同 | 输出张量，topk 值 |
| idx | 与 y 相同 | int32 | 输出索引张量（始终为 int32） |

### 数据类型

| 输入 dtype | 输出 dtype（y） | 输出 dtype（idx） |
|-----------|---------------|-----------------|
| float16 | float16 | int32 |

### 规则与约束

- 输入支持 1-4 维张量，dtype 为 float16
- k 的取值范围为 1 <= k <= 指定维度的大小
- dim 支持负数索引，取值范围为 -ndim ~ ndim-1
- 当 largest=true 时返回最大的 k 个元素，largest=false 时返回最小的 k 个元素
- 输出 shape 与输入相同，仅 dim 维度大小变为 k
- 并列（tie）行为：当第 k 名存在相等值时，选取哪些/哪个索引**不作保证**（`torch.topk` 在并行路径下即为非确定行为，已实测验证）；计分按序无关方式判定——`values` 多重集须一致，`indices` 仅验证合法性（所指元素须满足 top-k 条件）

### 支持范围

输入 tensor 各维度与参数的支持范围：

| 维度 / 参数 | 范围 | 备注 |
|---|---|---|
| `ndim`（输入维度数） | 1 ~ 4 | cases.csv 实测 1D / 2D / 3D / 4D |
| `x.shape[i]`（各维大小） | 1 ~ 2^23 | cases.csv 实测 2 ~ 8388608（1D 最大 8388608（case 21）；2D 最大单维 8193（case 18: [255, 8193]）；高维如 4D 最大 4001（case 12: [3, 7, 13, 4001]）） |
| `numel(x)`（总元素数） | 1 ~ 2^26（含上界） | cases.csv 实测 ~163K ~ 67.1M（case 4 / 6 恰为 2^26） |
| `k` | 1 ~ min(2048, x.shape[dim]) | cases.csv 实测 7 ~ 2000 |
| `dim` | -ndim ~ ndim-1 | cases.csv 实测 0 / 1 / 2 / -1；支持负数索引 |
| `largest` | {true, false} | cases.csv 实测 true / false 均覆盖 |
| `x.dtype` | float16 | cases.csv 实测 float16 |

约束：`k` 必须满足 `1 ≤ k ≤ min(2048, x.shape[dim])`；`dim` 必须在 `[-ndim, ndim-1]` 范围内；输出 `y` shape 与 `x` 相同但 `y.shape[dim] = k`，`idx` 与 `y` shape 一致且 dtype 固定为 int32。

`cases.csv` 的 `note` 记录规模档位（S/M/L）、对齐与否、维度、k / dim 与取值特征；档位划分与
Transpose 一致：S < 1e6 元素，M ∈ [1e6, 8e6)，L ≥ 8e6（十进制百万）。`note` 中的「对齐」指
最内维元素字节数是否为 32 字节整数倍。

## 4. 精度要求

采用[生态算子精度标准](https://gitcode.com/cann/opbase/blob/master/docs/zh/ops_precision_standard/experimental_standard.md)进行验证。

**误差指标**：

1. 平均相对误差（MERE）：采样点中相对误差平均值

   $$
   \text{MERE} = \text{avg}(\frac{\text{abs}(actual - golden)}{\text{abs}(golden)+\text{1e-7}})
   $$

2. 最大相对误差（MARE）：采样点中相对误差最大值

   $$
   \text{MARE} = \max(\frac{\text{abs}(actual - golden)}{\text{abs}(golden)+\text{1e-7}})
   $$

**通过标准**：

| 数据类型 | FLOAT16 |
|----------|---------|
| **通过阈值(Threshold)** | 2^-10 |

当平均相对误差 MERE < Threshold，最大相对误差 MARE < 10 * Threshold 时判定为通过。


## 5. 标准 Golden 代码

```python
import torch

"""
TopK算子Torch Golden参考实现

返回k个最大或最小的元素及其索引
公式: y, idx = topk(x, k, dim)

Kirin 规格：x 为 1-4 维 float16，输出 y 为 float16、idx 为 int32。
"""
def top_k(
    x: torch.Tensor, k: int, dim: int, largest: bool = True
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    返回k个最大或最小的元素及其索引
    
    公式: y, idx = topk(x, k, dim)
    
    Args:
        x: 输入张量 (1-4维, float16)
        k: 返回的topk数量 (取值范围: 1 <= k <= dim_size)
        dim: 排序维度 (取值范围: -ndim ~ ndim-1)
        largest: 是否返回最大值 (false时返回最小值)
    
    Returns:
        y: topk 值 (float16)
        idx: topk 索引 (int32)
    """

    values, indices = torch.topk(x, k=k, dim=dim, largest=largest)
    return values, indices.to(torch.int32)
```

## 6. 额外信息

### 算子调用示例

```python
import torch
import cann_bench

x = torch.randn(1024, 1024, dtype=torch.float16, device="npu")
y, idx = cann_bench.top_k(x, 10, -1, True)  # 每行取最大的10个元素

x = torch.randn(2, 8, 256, 256, dtype=torch.float16, device="npu")
y, idx = cann_bench.top_k(x, 10, -1, False)  # 每行取最小的10个元素
```
