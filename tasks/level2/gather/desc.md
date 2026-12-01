# Gather 算子 API 描述

## 1. 算子简介

Gather：沿指定 `dim` 维按 `index` 逐元素取值（PyTorch `torch.gather` 语义）。

**开发平台**：Kirin 端侧 NPU。

**主要应用场景**：
- LLM embedding lookup / 位置编码索引
- 注意力机制中的索引选取（如 KV-cache 按位置取值）
- 稀疏取值、top-k 选取后的 gather 回填

**算子特征**：
- 难度等级：L2（IndexGather）
- 双输入（x 和 index）单输出，按 index 指定的下标沿 dim 维提取
- 输出 shape 与 index.shape 完全一致，dtype 与 x 一致
- index 元素值须在 `[0, x.shape[dim])` 范围内
- 参考实现目录：`level2/gather/`（`golden.py` 为 Python torch 实现）

## 2. 算子定义

### 数学公式

沿 `dim` 维按 `index` 逐元素提取：

$$
\text{output}[i_0, \ldots, i_{n-1}] = x[i_0, \ldots, i_{\text{dim}-1}, \text{index}[i_0, \ldots, i_{n-1}], i_{\text{dim}+1}, \ldots, i_{n-1}]
$$

即第 `dim` 维替换为 `index` 给出的下标，其余维度保留索引位置。

**规则与约束**：
- `x` 与 `index` 维度数相同
- `index.shape` 除 `dim` 维外，其余各维大小不大于 `x` 对应维
- `index` 元素值须在 `[0, x.shape[dim])` 范围内
- 输出 shape 与 `index.shape` 完全一致
- 输出 dtype 与 `x` 一致

## 3. 接口规范

### 算子原型

```
REG_OP(Gather)
.INPUT(x, TensorType({ DT_FLOAT16, DT_FLOAT32, DT_INT8, DT_INT32 }))
.INPUT(index, TensorType({ DT_INT8, DT_INT32 }))
.OUTPUT(y, TensorType({ DT_FLOAT16, DT_FLOAT32, DT_INT8, DT_INT32 }))
.ATTR(dim, AttrValue::INT { 0 })
.OP_END()
```

### 接口签名

```
signature: gather(x: Tensor[...], index: Tensor[...] int, dim: int = 0) -> Tensor[...]
```

### 输入参数说明

| 参数 | 类型 | 默认值 | 描述 |
|------|------|--------|------|
| x | Tensor | 必选 | 输入张量（数据源） |
| index | Tensor | 必选 | 索引张量，与 x 同维度数；元素值 ∈ [0, x.shape[dim]) |
| dim | int | 0 | gather 维度索引，支持负数 |

### 输出

| 参数 | Shape | dtype | 描述 |
|------|-------|-------|------|
| y | 与 index 相同 | 与 x 一致 | gather 结果 |

### 数据类型

| x dtype | index dtype | y dtype |
|---------|------------|---------|
| float16 | int8 / int32 | float16 |
| float32 | int8 / int32 | float32 |
| int8    | int8 / int32 | int8 |
| int32   | int8 / int32 | int32 |

> 端侧 kirin9030 聚焦 fp16/fp32/int8/int32 数据 dtype + int8/int32 索引 dtype
> （端侧推理常见组合），不支持 bfloat16/int64。

### 属性

| 属性 | 类型 | 范围 / 取值 | 描述 |
|------|------|-------------|------|
| dim | int64 | `[-rank, rank-1]` | gather 维度索引，默认 0 |

### 支持范围（shape_range）

`shape_range` 是范围，kernel 必须支持范围内所有合法 shape，不是只支持某一个典型 shape。
开发完成后会使用范围内的多个 shape + 多个 dtype 测试。

```yaml
inputs:
  x:
    ndim: 1-5
    dims:
      D_i:
      - 1
      - 8192
    total_elements:
    - 1
    - 8388608
  index:
    ndim: 1-5         # 与 x 同维度数
    dims:
      D_i:            # 除 dim 维外，<= x 对应维
      - 1
      - 8192
    total_elements:
    - 1
    - 8388608
    constraints:
    - index.ndim == x.ndim
    - index.shape[i] <= x.shape[i] for i != dim
    - 0 <= index[j] < x.shape[dim]
attrs:
  dim:
    range: [-rank, rank-1]
```

对应支持范围：
- x 维度数 1-5，各维大小 ∈ [1, 8192]
- index 与 x 同维度数；除 dim 维外各维 <= x 对应维；dim 维大小 ∈ [1, x.shape[dim]]
- 输出 shape == index.shape
- 总元素数（x + index）∈ [2, 2^23]（8388608）
- dim ∈ [-rank, rank-1]

## 4. 精度要求

采用生态算子精度标准进行验证。

**误差指标**：

1. 平均相对误差（MERE）：采样点中相对误差平均值
2. 最大相对误差（MARE）：采样点中相对误差最大值

**通过标准**：

| 数据类型 | FLOAT16 | FLOAT32 | INT8 | INT32 |
|----------|---------|---------|------|-------|
| **通过阈值(Threshold)** | 2^-10 | 2^-13 | 0 | 0 |

当平均相对误差 MERE < Threshold，最大相对误差 MARE < 10 * Threshold 时判定为通过。
整数 dtype（int8/int32）为逐元素精确取值（atol=0）。

## 5. 标准 Golden 参考

- 参考实现：`level2/gather/golden.py`（Python torch 实现）
- 契约：`golden(x, index, dim=0, **kw)`；顶层别名 `gather(...)`；输出与 index 同 shape、与 x 同 dtype
- 辅助钩子：`output_shape(shape, attrs)`
- 直接调用 PyTorch 原生 `torch.gather`；CPU 上 index 需 cast 为 int64（仅 golden 计算用，kernel 不做此 cast）
- kernel 输出必须与 golden 在 MERE/MARE 阈值范围内一致

## 6. 额外信息

### 数据构造提示

- 端侧推理常见 shape：2D `[S, D]`（如 embedding lookup `[seq_len, hidden]`）、
  3D `[B, S, D]`、4D `[B, H, S, D]`
- index 元素值须在 `[0, x.shape[dim])` 范围内，value_range 第二项给出 index 上界
- 值域覆盖小值域（[-0.1, 0.1]）、中值域、大值域（[-1000, 1000]）
- 特殊值覆盖 inf（传播）、nan（传播）、零值
- int8 index 适用于小范围索引（如 head 维、batch 维），int32 index 适用于大范围索引（如 seq 维）

### 端侧与云侧差异

- 云侧参考 `tasks/level2/gather` 支持 bfloat16/int64、最大 2^30 元素；
  端侧 kirin9030 聚焦 fp16/fp32/int8/int32 数据 + int8/int32 索引、最大 2^23 元素的轻量推理 shape
