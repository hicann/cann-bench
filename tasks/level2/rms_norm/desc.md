# RmsNorm 算子 API 描述

## 1. 算子简介

计算 RMS (均方根) 归一化。

**开发目标**：Kirin 端侧 NPU（AscendC 直调 kernel，经 rl_tool 通道评测，平台 kirin9030）。

**主要应用场景**：

- 大语言模型中的归一化层（LLaMA、Gemma 等使用 RMSNorm 替代 LayerNorm）
- Transformer 架构中的预归一化（Pre-Norm）
- 相比 LayerNorm 省去均值计算，推理效率更高

**算子特征**：

- 难度等级：L2（Normalization）
- 双输入（x 和 gamma）单输出，涉及平方、均值、开方、除法、乘法等多步计算
- 沿最后一维进行归一化，gamma 为可学习的缩放参数
- 参考实现目录：`operators/rms_norm/`（`golden.py` 为 Python torch 实现）

## 2. 算子定义

### 数学公式

**基本公式**：

$$
y = \frac{x}{\sqrt{\text{mean}(x^2) + \epsilon}} \cdot \gamma
$$

展开为：

$$
y_i = \frac{x_i}{\sqrt{\frac{1}{D}\sum_{j=1}^{D}x_j^2 + \epsilon}} \cdot \gamma_i
$$

其中：

- `D` 为最后一维的大小（归一化维度）
- `epsilon` 为数值稳定性参数，防止除零
- `gamma` 为逐元素的缩放参数，shape 为 (D,)
- 与 LayerNorm 不同，RMSNorm 不计算均值，也没有偏置（beta）参数

**规则与约束**：

- x 的 shape 为 (..., D)，gamma 的 shape 为 (D,)，其中 D 为最后一维大小
- gamma 的 dtype 需与 x 一致
- epsilon 为正数，通常取 1e-6 或 1e-5
- 数值稳定性：fp16/bf16 输入应由 F.rms_norm 内部以 fp32 累加，避免 |x|>256 时 x^2 上溢

## 3. 接口规范

### 算子原型

```
REG_OP(RmsNorm)
.INPUT(x, TensorType({ DT_FLOAT16, DT_FLOAT32 }))
.INPUT(gamma, TensorType({ DT_FLOAT16, DT_FLOAT32 }))
.OUTPUT(y, TensorType({ DT_FLOAT16, DT_FLOAT32 }))
.ATTR(epsilon, AttrValue::FLOAT { 1e-6 })
.OP_END()
```

### 接口签名

```
signature: rms_norm(x: Tensor[..., D], gamma: Tensor[D], epsilon: float = 1e-6) -> Tensor[..., D]
```

### 输入参数说明

| 参数    | 类型   | 默认值 | 描述                                     |
| ------- | ------ | ------ | ---------------------------------------- |
| x       | Tensor | 必选   | 输入张量 (..., D)，最后一维为归一化维度  |
| gamma   | Tensor | 必选   | 缩放参数，shape 为 (D,)，dtype 与 x 一致 |
| epsilon | float  | 1e-6   | 数值稳定性参数，须为正数                 |

### 输出

| 参数 | Shape         | dtype         | 描述               |
| ---- | ------------- | ------------- | ------------------ |
| y    | 与输入 x 相同 | 与输入 x 相同 | RMS 归一化后的张量 |

### 数据类型

| x dtype | gamma dtype | 输出 dtype |
| ------- | ----------- | ---------- |
| float16 | float16     | float16    |
| float32 | float32     | float32    |

> 端侧 kirin9030 聚焦 fp16/fp32 两种 dtype（端侧推理常见组合），不强制要求 bfloat16。
> fp16 输入时 kernel 应以 fp32 累加 mean(x^2)，避免上溢。

### 属性

| 属性    | 类型  | 范围 / 取值    | 描述                             |
| ------- | ----- | -------------- | -------------------------------- |
| epsilon | float | `[1e-12, 1]` | 数值稳定性参数，常用 1e-6 / 1e-5 |

### 支持范围（shape_range）

`shape_range` 是范围，kernel 必须支持范围内所有合法 shape，不是只支持某一个典型 shape。
开发完成后会使用范围内的多个 shape + 多个 dtype 测试。

```yaml
inputs:
  x:
    ndim: 2-4
    dims:
      S:                # 前导维度乘积 (N0*N1*...)
      - 1
      - 65536
      D:                # 最后一维 / 归一化维度
      - 2
      - 8192
    total_elements:
    - 2
    - 8388608
    constraints:
    - gamma.shape == (D,)
  gamma:
    ndim: 1
    dims:
      D:
      - 2
      - 8192
attrs:
  epsilon:
    range: [1.0e-12, 1.0]
```

对应支持范围：

- x 维度数 2-4，前导维度乘积 S ∈ [1, 65536]，归一化维度 D ∈ [2, 8192]
- 总元素数 ∈ [2, 2^23]（8388608）
- gamma shape 必须为 (D,)，dtype 与 x 一致
- epsilon ∈ [1e-12, 1]

## 4. 精度要求

采用[生态算子精度标准](https://gitcode.com/cann/opbase/blob/master/docs/zh/ops_precision_standard/experimental_standard.md)进行验证。

**误差指标**：

1. 平均相对误差（MERE）：采样点中相对误差平均值
2. 最大相对误差（MARE）：采样点中相对误差最大值

**通过标准**：

| 数据类型                      | FLOAT16 | FLOAT32 |
| ----------------------------- | ------- | ------- |
| **通过阈值(Threshold)** | 2^-10   | 2^-13   |

当平均相对误差 MERE < Threshold，最大相对误差 MARE < 10 * Threshold 时判定为通过。

> fp16 输入时 kernel 须以 fp32 累加 mean(x^2) 以避免上溢，并满足上述精度阈值。

## 5. 标准 Golden 参考

- 参考实现：`level2/rms_norm/golden.py`（Python torch 实现）
- 契约：`golden(x, gamma, epsilon=1e-6, **kw)`；顶层别名 `rms_norm(...)`；输出与 x 同 shape/dtype
- 辅助钩子：`output_shape(shape, attrs)`
- 直接调用 PyTorch 原生 `torch.nn.functional.rms_norm`；fp16/bf16 输入由其内部以 fp32 累加
- kernel 输出必须与 golden 在 MERE/MARE 阈值范围内一致

## 6. 额外信息

### 数据构造提示

- 端侧推理常见 shape：2D `[S, D]`（如 [128, 768]）、3D `[B, S, D]`（如 [1, 128, 1024]）、
  4D `[B, H, S, D]`（如 [1, 4, 128, 1024]）
- gamma 通常初始化为全 1 或小值域随机
- 值域覆盖小值域（[-0.1, 0.1] 下溢边界）、中值域、大值域（[-100, 100] 测试 fp16 上溢保护）
- epsilon 覆盖 1e-6（默认）、1e-5、1e-8（小 epsilon 下溢边界）

### 端侧与云侧差异

- 云侧参考 `tasks/level2/rms_norm` 支持 2-8 维、bfloat16、最大 2^30 元素、D 最大 16384；
  端侧 kirin9030 聚焦 2-4D、fp16/fp32、最大 2^23 元素、D 最大 8192 的轻量推理 shape
