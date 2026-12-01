# SpaceToDepth 算子 API 描述

## 1. 算子简介

将 4D NCHW 张量的空间块重排到通道维：`[N,C,H,W] -> [N, C*bs², H/bs, W/bs]`。

**开发目标**：Kirin 端侧 NPU（AscendC 直调 kernel）。

**主要应用场景**：
- 目标检测 backbone 的下采样头（如 YOLO 系列的 Focus/SPP 前置切片）
- 空间信息注入通道维的布局变换（替代 strided conv 的前置重排）

**算子特征**：
- 难度等级：L2（LayoutTransform）
- 纯重排算子：无任何算术运算，输出位模式与输入逐位一致（fp16 亦逐位相等）
- 单输入单输出，4D NCHW；性能为访存受限（读+写全量数据）

## 2. 算子定义

沿 H/W 切 `bs×bs` 块搬到 C 维。输出通道排列为 **DCR 序**（与 ONNX SpaceToDepth 一致）：

```
c_out = h_local * (bs * C) + w_local * C + c        # c 变化最快，w_local 次之，h_local 最慢
y[n, c_out, h_out, w_out] = x[n, c, h_out*bs + h_local, w_out*bs + w_local]
```

即先把 `[N,C,H,W]` 视作 `[N,C,outH,bs,outW,bs]`，转置为 `[N,outH,outW,h,w,C]` 后把末三维拍平成 outC：

```
outC = C * bs^2,  outH = H / bs,  outW = W / bs
```

**规则与约束**：
- `H` 与 `W` 必须被 `block_size` 整除
- 纯重排：无算术运算、无舍入；输出 dtype 与输入一致，位模式逐位一致
- `data_format` 当前仅支持 `"NCHW"`

## 3. 接口规范

### 算子原型

```
REG_OP(SpaceToDepth)
.INPUT(x, TensorType({ DT_FLOAT, DT_FLOAT16 }))
.OUTPUT(y, TensorType({ DT_FLOAT, DT_FLOAT16 }))
.REQUIRED_ATTR(block_size, AttrValue::INT)
.ATTR(data_format, AttrValue::STR { "NCHW" })
.OP_END()
```

### 接口签名

```
signature: space_to_depth(x: Tensor[N,C,H,W], block_size: int, data_format: str = 'NCHW') -> Tensor[N, C*bs², H/bs, W/bs]
```

### 输入参数说明

| 参数 | 类型 | 默认值 | 描述 |
|------|------|--------|------|
| x | Tensor | 必选 | 输入张量，4D `[N,C,H,W]`，dtype ∈ {float32, float16} |
| block_size | int64 | 必选 | 空间块大小 bs，取值 `[2,8]` |
| data_format | str | "NCHW" | 数据布局，当前仅支持 "NCHW" |

### 输出

| 参数 | Shape | dtype | 描述 |
|------|-------|-------|------|
| y | `[N, C*bs², H/bs, W/bs]` | 与 x 一致 | 重排结果，位模式与输入逐位一致 |

### 数据类型

| 输入 dtype | 输出 dtype |
|-----------|-----------|
| float32 | float32 |
| float16 | float16 |

### 属性

| 属性 | 类型 | 范围 / 取值 | 描述 |
|------|------|-------------|------|
| block_size | int | `[2,8]`（用例实际取值见 cases.yaml/cases.csv） | 空间块大小 bs |
| data_format | str | `["NCHW"]` | 数据布局（当前仅 NCHW） |

### 支持范围（shape_range）

`shape_range` 是范围，kernel 必须支持范围内所有合法 shape，不是只支持某一个典型 shape。
开发完成后会使用范围内的多个 shape + 多个 dtype 测试。

```yaml
inputs:
  x:
    ndim: 4
    dims:
      N:
      - 1
      - 8
      C:
      - 1
      - 64
      H:
      - 16
      - 480
      W:
      - 16
      - 480
    total_elements:
    - 2048
    - 117964800
    constraints:
    - C % 8 == 0
    - H % block_size == 0
    - W % block_size == 0
```

对应支持范围：
- 4D NCHW：`N∈[1,8]`，`C%8==0`，`H/W∈[16,480]`
- `H % block_size == 0` 且 `W % block_size == 0`
- 总元素数 ∈ [2048, 117964800]（min=1×8×16×16，max=8×64×480×480）

## 4. 精度要求

| dtype | atol | rtol |
|-------|------|------|
| float32 | 1e-6 | 1e-6 |
| float16 | 1e-3 | 1e-3 |

纯重排算子输出应与输入逐位一致（阈值仅为比对兜底）。

## 5. 标准 Golden 参考

- 参考实现：`kirin_cases_bench/level2/space_to_depth/golden.py`（Python numpy 实现）
- 契约：`golden(x, block_size, data_format="NCHW")`；输出 DCR 序、与输入同 dtype
- kernel 输出必须与 golden 在 atol/rtol 范围内一致

## 6. 额外信息
