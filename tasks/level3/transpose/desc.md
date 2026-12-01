# Transpose 算子 API 描述

## 1. 算子简介

对 tensor 的任意维度进行调换：按 `perm` 指定输出各维对应输入张量的哪一维。

**开发目标**：Kirin 端侧 NPU（AscendC 直调 kernel）。

**主要应用场景**：
- 深度学习中数据格式转换（如 NCHW 与 NHWC 之间的转换）
- 注意力机制中对 Q、K、V 矩阵进行维度交换（BSHD → BHSD）
- 矩阵运算前的维度调整（如 2D 矩阵转置）

**算子特征**：
- 难度等级：L3（LayoutTransform）
- 纯重排算子：无任何算术运算，输出位模式与输入逐位一致（含 NaN payload、±Inf、±0）
- 单输入单输出，输入 **2~4 维（不超过 4 维）**，通过 `perm` 参数指定维度置换顺序
- 性能为访存受限（读 + 写全量数据），2D 转置的访存局部性最差，是主要优化点

## 2. 算子定义

### 数学公式

$$
y[i_0, ..., i_{n-1}] = x[j_0, ..., j_{n-1}], \quad j_{\text{perm}[k]} = i_k
$$

其中 `perm` 为维度置换顺序数组，指定输出张量各维度对应输入张量的哪一维。输入索引需按
`j[perm[k]] = i[k]` 放回相应维度；例如 `perm=[2, 0, 1]` 时，`y[i0, i1, i2] = x[i1, i2, i0]`。

等价表述：`y.shape[i] = x.shape[perm[i]]`；`y` 与 `x` 都按行主序连续存储，kernel 可按
`y.shape` 推导两侧 strides 后做多级循环搬运。

### 规则与约束

- **输入维度 2 ~ 4 维**（Kirin 端侧规格，**不支持 5 维及以上**；1 维转置恒等，不纳入评测）
- `perm` 数组长度必须等于输入维度数，且为 `[0, ndim)` 的一个排列（互不重复）
- 输出 shape 为输入 shape 按 `perm` 重排的结果，即 `output_shape[i] = input_shape[perm[i]]`
- 输出 dtype 与输入 dtype 一致；**dtype 仅支持 float16、int16、int8**
- 纯搬运：无算术运算、无舍入、无类型提升，输出与输入位模式逐位一致
- 输入按行主序连续存储，无 padding、无广播；`perm` 允许取恒等排列（输出即输入拷贝）

## 3. 接口规范

### 算子原型

```
REG_OP(Transpose)
.INPUT(x, TensorType({ DT_FLOAT16, DT_INT16, DT_INT8 }))
.OUTPUT(y, TensorType({ DT_FLOAT16, DT_INT16, DT_INT8 }))
.REQUIRED_ATTR(perm, ListInt)
.OP_END()
```

### 接口签名

```
signature: transpose(x: Tensor[2~4D], perm: int[]) -> Tensor[perm 重排后的 shape]
```

### 输入参数说明

| 参数 | 类型 | 默认值 | 描述 |
|------|------|--------|------|
| x | Tensor | 必选 | 输入张量，2~4 维，dtype ∈ {float16, int16, int8} |
| perm | int[] | 必选 | 维度置换顺序，长度等于 `x.ndim`，是 `[0, x.ndim)` 的一个排列 |

### 输出

| 参数 | Shape | dtype | 描述 |
|------|-------|-------|------|
| y | `y.shape[i] = x.shape[perm[i]]` | 与输入 x 相同 | 转置结果，位模式与输入逐位一致 |

### 数据类型

| 输入 dtype | 输出 dtype |
|-----------|-----------|
| float16 | float16 |
| int16 | int16 |
| int8 | int8 |

### 属性

| 属性 | 类型 | 范围 / 取值 | 描述 |
|------|------|-------------|------|
| perm | int[] | 长度 = `x.ndim` 的 `[0, ndim)` 排列 | 维度置换顺序 |

### 支持范围（shape_range）

`shape_range` 是范围，kernel 必须支持范围内所有合法 shape，不是只支持某一个典型 shape。
开发完成后会使用范围内的多个 shape + 多个 dtype 测试。

```yaml
inputs:
  x:
    ndim: 2~4
    dims:
    - 1
    - 8192
    total_elements:
    - 32768
    - 33554432
    constraints:
    - perm 长度等于 x.ndim
    - dims 与 total_elements 需同时满足
    - perm 是 [0, x.ndim) 的一个排列（互不重复）
    - y.shape[i] == x.shape[perm[i]]
    - 输出 dtype 与输入一致
```

对应支持范围：
- 维度数：`ndim ∈ [2, 4]`（Kirin 规格上限 4 维；tasks 主榜的 5~8 维用例不纳入本评测集）
- 每一维大小：`1 ~ 8192`（含 1009 / 1013 / 1023 / 1024 / 2048 / 2049 / 4097 / 513 / 8191 等对齐与非对齐值）
- 总元素数：`[32768, 33554432]`（min=128×256，max=4096×8192）
- 单维大小与总元素数需**同时满足**：如 `[8192, 8192]` 单维合法，但 numel = 67,108,864 超出上界，
  不在支持范围内
- `perm`：任意合法排列；cases.csv 实测覆盖 2D `[1,0]`、3D `[2,0,1]` / `[0,2,1]` / `[2,1,0]`、
  4D `[0,2,1,3]` / `[0,2,3,1]` / `[0,3,1,2]` / `[0,1,3,2]`
- dtype：`float16` / `int16` / `int8`
- `note` 中的「对齐」指**输出**最内维元素字节数是否为 32 字节整数倍（转置后行宽常与输入不同，
  如 case 19 输入对齐但输出不对齐）
- cases.csv 的 `note` 记录规模档位（S/M/L）、dtype、对齐与否、维度、perm 语义与特殊值，
  档位划分：S < 1e6 元素，M ∈ [1e6, 8e6)，L ≥ 8e6（十进制百万）

## 4. 精度要求

| dtype | atol | rtol |
|-------|------|------|
| float16 | 0.0 | 0.0 |
| int16 | 0.0 | 0.0 |
| int8 | 0.0 | 0.0 |

纯重排算子，输出必须与 golden **逐位精确一致**：float16 按字节比较（`+0.0` / `-0.0`、
NaN payload、±Inf 均须原样保留），int16 / int8 按整数完全相等比较。

## 5. 标准 Golden 参考

- 参考实现：`kirin_cases_bench/level3/transpose/golden.py`（Python numpy 实现）
- 契约：`golden(x, perm)`；输出 shape 为 `x.shape` 按 `perm` 重排，dtype 与输入一致
- 辅助钩子：`output_shape(shape, attrs)` / schema 同名别名 `transpose(x, perm)`
- kernel 输出必须与 golden 逐位一致（无容差）

## 6. 额外信息

### 算子调用示例

```python
import torch
import cann_bench

# 2D 矩阵转置（float16）
x = torch.randn(1024, 1024, dtype=torch.float16, device="npu")
y = cann_bench.transpose(x, [1, 0])

# 4D NCHW 转 NHWC（int8）
x = torch.randint(-128, 128, (4, 128, 64, 64), dtype=torch.int8, device="npu")
y = cann_bench.transpose(x, [0, 2, 3, 1])

# 3D 循环置换（int16）
x = torch.randint(-1000, 1000, (2, 128, 4096), dtype=torch.int16, device="npu")
y = cann_bench.transpose(x, [2, 0, 1])
```
