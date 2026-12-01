# MatmulS8 算子 API 描述

## 1. 算子简介

MatmulS8：INT8 矩阵乘（s8@s8→s32，纯整数 GEMM，无 scale/dequant 后处理）。
`y[M,N] = A @ B`，无转置属性，仅支持 NN（A=[M,K] @ B=[K,N]）。

**开发平台**：Kirin 端侧 NPU。

**算子特征**：
- 难度等级：L3（Contraction）
- 端侧 kirin9030 聚焦 LLM Linear 层推理 shape：单核、L0A/L0B 32KB、L0C 64KB、
  UB 128KB、无 L2、Cube MAC 16×8×16
- x1 物理布局 [M,K]，x2 物理布局 [K,N]，即 y = x1 @ x2
- 输入 int8，输出 y 为 int32：cube 整数累加（s32），**精确无舍入**，atol=0 逐元素验收
- 对齐：K 保证 32 对齐（int8 cube fractal K0=32，比 fp16 的 16 更严），
  N 保证 16 对齐（Cube N0 fractal）；M 任意（含质数/非对齐）
- 参考实现目录：`level3/matmul_s8/`（`golden.py` 为 numpy 实现）

## 2. 算子定义

```
y[M, N] = A @ B
A = x1：[M, K] int8
B = x2：[K, N] int8
y：      [M, N] int32（纯整数累加，无 scale/dequant）
```

| 张量 | shape | dtype | 说明 |
|------|-------|-------|------|
| x1 | `[M, K]` | int8 | 左矩阵 A |
| x2 | `[K, N]` | int8 | 右矩阵 B |
| y | `[M, N]` | int32 | 矩阵乘结果 |

### 精度依据

- s8×s8 部分积 `|ab| ≤ 128×127 < 2^14`
- K ≤ 2048 时 `max|y| < 2^25`
- 远小于 int32 上界（2^31-1 ≈ 2.1e9）——全程 int32 累加**无溢出、无舍入**
- kernel 输出与 golden 的整数累加**逐元素精确一致**，验收 atol=0

### 对齐约束

- **K 必须 32 对齐**（int8 cube fractal K0=32 硬约束）
- **N 必须 16 对齐**（Cube N0 fractal 硬约束）
- **M 任意**（含质数/非对齐值）

## 3. 接口规范

### 算子原型

```
REG_OP(MatmulS8)
.INPUT(x1, TensorType({ DT_INT8 }))
.INPUT(x2, TensorType({ DT_INT8 }))
.OUTPUT(y, TensorType({ DT_INT32 }))
.OP_END()
```

### 接口签名

```
signature: matmul_s8(x1: Tensor[M,K] int8, x2: Tensor[K,N] int8) -> Tensor[M,N] int32
```

### 输入参数说明

| 参数 | 类型 | 默认值 | 描述 |
|------|------|--------|------|
| x1 | Tensor | 必选 | 左矩阵 A `[M, K]` int8 |
| x2 | Tensor | 必选 | 右矩阵 B `[K, N]` int8 |

### 输出

| 参数 | Shape | dtype | 描述 |
|------|-------|-------|------|
| y | `[M, N]` | int32 | 矩阵乘结果（cube 整数累加，精确无舍入） |

### 数据类型

| x1 | x2 | y |
|----|----|---|
| int8 | int8 | int32 |

### 属性

无。本算子不支持转置（无 transpose 属性），只有 NN 一种组合。

### 支持范围（shape_range）

`shape_range` 是范围，kernel 必须支持范围内所有合法 shape，不是只支持某一个典型 shape。
开发完成后会使用范围内的多个 shape 测试。

```yaml
inputs:
  x1:
    ndim: 2
    dims:
      M:
      - 16
      - 2048
      K:
      - 32
      - 2048
      - step 32
    total_elements:
    - 256
    - 4194304
    constraints:
    - K % 32 == 0
  x2:
    ndim: 2
    dims:
      K:
      - 32
      - 2048
      - step 32
      N:
      - 16
      - 2048
      - step 16
    total_elements:
    - 256
    - 4194304
    constraints:
    - K % 32 == 0
    - N % 16 == 0
```

对应支持范围：
- M∈[16, 2048]（任意，含质数/非对齐值）
- K∈[32, 2048]，step 32（K%32==0 硬约束）
- N∈[16, 2048]，step 16（N%16==0 硬约束）
- 输入总元素（x1+x2）∈[512, 8388608]

## 4. 精度要求

| dtype | atol | rtol |
|-------|------|------|
| int8 | 0.0 | 0.0 |

**逐元素精确比对**：kernel 输出必须与 golden 完全一致（整数运算无舍入，atol=0）。

## 5. 标准 Golden 参考

- 参考实现：`level3/matmul_s8/golden.py`（Python numpy 实现）
- 契约：`golden(x1, x2)`；辅助钩子 `output_shape(shape, attrs)`
- golden 接收 `x1[M,K]` 和 `x2[K,N]`，做 int32 matmul
- kernel 输出必须与 golden 在 atol/rtol 范围内一致

### 数据构造提示

- 输入 int8 取值域 `[-128, 127]`，随机均匀即可；无特殊边界值要求。
- 精度依据：s8×s8 部分积 |ab| ≤ 128×127 < 2^14，K ≤ 2048 时 max|y| < 2^25，
  远小于 int32 上界——全程 int32 累加无溢出、无舍入，kernel 输出与 golden
  的整数累加逐元素精确一致，验收 atol=0 逐元素相等。

## 6. 额外信息

### 验证方式

使用 simulator 验证小 shape 用例（每个用例限时 10 分钟）。充分验证多种小 shape 后，
大 shape 若与小 shape 具有同样的执行分支（只是循环次数更多），则不用验证。

### 用例覆盖

25 个用例，覆盖：
- **LLM 典型 shape**：decode（M=16/32 小 M）×5、prefill（M=128/256/512/1024/2048）×6
- **对齐边界**：K=32 下界、K=2048 上界、N=16 下界、N=2048 上界、M=16 下界、M=2048 上界
- **M 非对齐/质数**：17、33、127、257、511、1009、1023、2047
- **方阵**：32×32×32、1024×1024×1024、2048×2048×2048
- **极瘦/极宽**：16×2048×16（极窄输出）、2048×32×2048（短 K 高 M）
