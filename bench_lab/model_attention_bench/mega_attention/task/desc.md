# MegaAttentionDsl 算子 API 描述

## 1. 算子简介

本算子用于稀疏注意力解码，直接使用上游选出的压缩 KV 索引。每次解码将新生成的 `T` 条 KV 写回 Window，再为每个 Query 从 Window 和 CMP 两个缓存池合计读取最多 640 条记录，完成输出投影和残差混合。整条链路——前段 mHC、MXFP8 投影、RoPE、Window 写回、双页表稀疏 MLA、输出投影和后段 mHC——在**一个 kernel** 内完成。

| 唯一性能计分场景 | 规格 |
| --- | --- |
| 任务 | 双缓存稀疏注意力解码（CMP 压缩比为 2） |
| 输入 | 单 rank，`B=15`，`T=95`，每个请求有 6 或 7 行 Query，最长历史为 102397 个 token |
| 投影 | WqA、WqB、WKV、WoA、WoB 均为 MXFP8 A8W8，逻辑权重及 MX 尺度由用例提供 |
| RoPE | 前后均使用 FP32 `[T,32]` 紧凑系数，每行 32 对正弦、余弦作用于 64 个旋转维度 |
| 稀疏 KV | Window 33 页、CMP 6003 页，每页 128 行。每个 Query 有效 Window/CMP TopK 均为 `128/512` |
| 输出 | 6 个张量及更新后的 Window `kv_cache_out`。`mhc2_quant_mode=0`，FFN 接收 BF16，router/FusedMatmul 在计时边界之外 |

**主要应用场景**：

- 复用上游压缩 KV 索引的低延迟解码
- 以单个 kernel 承载注意力及其前后处理的推理引擎

**算子特征**：

- 难度等级：L5（FusedComposite）
- 四十四输入（激活、残差与系数、5 组 MXFP8 权重及尺度、两个量化缓存池、两张页表及索引）七输出（6 个规格输出和更新后的 Window）
- 融合两段 mHC、5 次 MXFP8 矩阵投影、正向与逆向 RoPE、Window 量化写回、分页 Gather 与反量化、带每头 sink 的稀疏 softmax attention
- 64 个注意力头共享同一组稀疏 KV；每个 Query 从两个缓存池读取最多 640 条记录
- 更新后的 Window 由第 7 个输出 `kv_cache_out` 显式返回，接口不约定原地修改

**为何是 L5**：大权重搬运、分页 Gather 以及 Cube 和 Vector 之间的等待共同决定整核延迟，任何一处的 tiling、布局或同步改动都会连锁影响其余阶段的驻留假设；页表、索引、TopK 长度和写槽都是运行时输入，同一组缓冲区更换内容后输出必须随之更新。

## 2. 算子定义

### 阶段

| 阶段 | 必须完成的计算 |
| --- | --- |
| 前段 mHC | `MhcPost` 合并上一分支和四路残差，`HcPre` 生成本层 pre/post/comb 系数，并用传入的 `previous_mix` 混合四路残差。对混合结果依次做 RMSNorm 和 DynamicMxQuant |
| Attention Prologue | WqA 产生 1280 维 Q-down，归一化得到公开输出 `qr_norm`，对其做 MX 量化并经 WqB 得到 64 个 Q 头。WKV 产生 512 维 KV。Q 和归一化后的 KV 做正向 RoPE，KV 量化后写入 `kv_cache_out` 中 `cache_index` 指定的物理槽 |
| 稀疏 MLA | 逐 Query 解析两张页表。读取并反量化 Window 与 CMP 记录，完成 QK、带每头 sink 的 softmax 和 PV。同次调用写入的 Window 行必须对引用该行的 Query 可见 |
| Attention Epilogue | 对 MLA 输出做逆 RoPE 和 MX 量化。WoA 将每组 8 个头的 4096 维投影到 1024 维，8 组拼成 8192 维，再做 MX 量化，经过 WoB 投影到 5120 维 |
| 后段 mHC | 用前段生成的 post/comb 合并 Attention 输出与残差，再用前段生成的 pre 混合新的四路残差，经 FFN RMSNorm 产生 `y_ffn`。同时生成供后续层使用的 post、comb 和 pre |

### 数学定义

记传入分支为 `x`，四路残差为 `R`。

**(1) 前段 mHC**

$$
R'[j] = \mathrm{BF16}\left(post[j] \cdot x + \sum_i comb[i,j] \cdot R[i]\right)
$$

当前混合激活为 $\mathrm{BF16}\left(\sum_j previous\_mix[j] \cdot R'[j]\right)$。前后两段使用各自的 `fn`、scale、base 和 gamma。前段进入 MXFP8 前，FP32 累加从 `post[j]·x` 开始，并按 `i=0,1,2,3` 执行 FP32 FMA。每条 FMA 只舍入一次，四路残差在累加完成后再舍入为 BF16。

令 `r=flatten(R')`，系数投影为：

$$
m = (fn \,\circ\, r) \,/\, \sqrt{\mathrm{mean}(r^2) + hc\_norm\_eps}
$$

前 4 路为 `sigmoid(m[:4]·scale[0]+base[:4])+hc_pre_eps`，中间 4 路为 `2·sigmoid(m[4:8]·scale[1]+base[4:8])`。最后 16 路经 `m[8:]·scale[2]+base[8:]` 后排成 4×4，先行 softmax 加 `sinkhorn_eps` 并按列归一化，再做 `num_sinkhorn_iters-1` 轮先行后列归一化。每次归一化的分母均加 `sinkhorn_eps`。

**(2) 投影与 RoPE**

五个投影均为 MXFP8 A8W8：投影输入激活通过 DynamicMxQuant 得到 `float8_e4m3fn`，权重为 `float8_e4m3fn`，MX 尺度为连续 ND 的 `float8_e8m0fnu`，沿 K 每 32 个元素一组。

- WqA 产生 1280 维 Q-down，经 RMSNorm 得到公开输出 `qr_norm`，对其做 MX 量化并经 WqB 得到 64 个 Q 头。
- WKV 产生 512 维 KV，归一化后与 Q 一起做正向 RoPE。

正向 RoPE 对每个头末尾 64 维的相邻偶、奇元素操作。第 `k` 列的 `(cos,sin)` 将 `(u,v)` 变为 `(u·cos−v·sin, v·cos+u·sin)`。逆向在核内反转正弦符号。其余 448 维直接传递。

**(3) Window 写回**

`kv_cache_out` 在输入 `kv_cache` 的基础上，把 `cache_index[t]` 指定的物理行替换为量化后的 `kv[t]`：

$$
kv\_cache\_out = kv\_cache,\qquad kv\_cache\_out[cache\_index[t]] = \mathrm{quantize}(kv[t])
$$

写槽之外的字节与输入逐字节相同。同次调用写入的 Window 行必须对引用该行的 Query 可见。

**(4) 稀疏 MLA**

对头 `h` 的有效 KV 记录 `vᵢ`，令 `sᵢ = dot(qₕ,vᵢ)/sqrt(512)`。注意力输出为：

$$
o_h = \frac{\sum_i \exp(s_i) \cdot v_i}{\exp(sinks[h]) + \sum_i \exp(s_i)}
$$

采用数值稳定的 softmax。PV 接收舍入为 BF16 的指数项，分母及 PV 累加保持 FP32，最终 Attention 输出舍入为 BF16。CPU Golden 先处理 Window，再处理 CMP，每 128 列更新一次在线 softmax。设备实现可自行选择分块和归约树。重复索引按出现次数贡献，屏蔽项从分子和分母同时移除。有效项为空时该头的 Attention 输出为零。

**(5) Attention Epilogue 与后段 mHC**

对 MLA 输出做逆 RoPE 和 MX 量化。WoA 将每组 8 个头的 4096 维投影到 1024 维，8 组拼成 8192 维，再做 MX 量化，经过 WoB 投影到 5120 维。随后用前段生成的 post/comb 合并 Attention 输出与残差，再用前段生成的 pre 混合新的四路残差，经 FFN RMSNorm 产生 `y_ffn`，同时生成供后续层使用的 post、comb 和 pre。

### 双页表与缓存

`B` 是请求数，`T` 是本次调用的 Query 总行数。`W`、`C` 分别是 Window、CMP 页表的列数，`P`、`Q` 分别是两个物理缓存池的页数（含保留页 0）。这些维度均从实际输入读取。每个请求的历史长度为 `H[b] = cache_seqlens[b] - seqused_q[b]`，第 `t` 行的位置为 `position_ids[t] = H[b] + t - cu_seqlens_q[b]`。

对 Query `t`，请求号 `b` 满足 `cu_seqlens_q[b] <= t < cu_seqlens_q[b+1]`。从运行时输入读取请求边界，不能假设所有请求等长。对任一候选逻辑位置 `i`，使用该路页表计算 `p=table[b,i//128]`、`r=i%128`，读取 `cache[p,r,0,:]`。Window 和 CMP 分别用自己的页表和 TopK，读取只发生在有效列前缀内。`cache_index[t]` 已是物理行号，写回时直接取 `divmod(cache_index[t],128)`。

| 缓存记录 | 内容与量化 |
| --- | --- |
| Window，每行 544 字节 | 前 512 字节为 E4M3FN，后 32 字节为 16 个 BF16 scale。每 32 个值一组，写入 scale 为 `2**ceil(log2(max(amax,1e-4)/448))` |
| CMP，每行 544 字节 | 与 Window 相同的 FP8 编码，输入只读。压缩比 2 指逻辑位置的采样比例，两个池的记录宽度相同 |

两个缓存池均保留物理页 0。评测输入只将已分配且可见的记录作为有效候选。CMP 的逻辑位置还须小于 `(position_ids[t]+1)//2`。数据生成器在算子入口前把无效候选规范成 `-1`。逐 Query TopK 表示有效列前缀长度，`cache_seqlens` 表示每个请求的逻辑 KV 长度。有效物理地址须由提交的算子在调用内解析。

### 数值示例

**Window 读和写。** 用例 1 的第一个 Query 位于 `102397`。首个读索引为 `102270=798×128+126`，页表将逻辑页 798 映射到物理页 1，读取 `[1,126,0,:]`。当前行在逻辑页 799，映射到物理页 2，写槽为 `381=2×128+125`。最后一个 Window 候选读取这条新记录。

**CMP 读与因果边界。** 同一 Query 的 CMP 可见上界是 `102398//2=51199`。若候选含 `257=2×128+1`，且 `cmp_block_table[0,2]=3`，则读取 CMP 的 `[3,1,0,:]`。候选 51199 已到达该行的排他上界，应屏蔽。

## 3. 接口规范

### 算子原型

```python
mega_attention_dsl(Tensor x, Tensor residual, Tensor previous_mix, Tensor post_mix, Tensor comb_res_mix, Tensor fn, Tensor mix_scales, Tensor mix_bases, Tensor rmsnorm_weight, Tensor wqa, Tensor wqb, Tensor wkv, Tensor descale_wqa, Tensor descale_wqb, Tensor descale_wkv, Tensor norm_weight_qr, Tensor norm_weight_kv, Tensor rope_sin, Tensor rope_cos, Tensor cache_index, Tensor kv_cache, Tensor ori_sparse_indices, Tensor ori_block_table, Tensor ori_topk_length, Tensor sinks, Tensor cmp_kv, Tensor cmp_sparse_indices, Tensor cmp_block_table, Tensor cmp_topk_length, Tensor cu_seqlens_q, Tensor? metadata, Tensor woa, Tensor wob, Tensor descale_woa, Tensor descale_wob, Tensor ep_rope_sin, Tensor ep_rope_cos, Tensor mhc2_fn, Tensor mhc2_scales, Tensor mhc2_bases, Tensor mhc2_gamma, Tensor seqused_q, Tensor cache_seqlens, Tensor cmp_cache_seqlens, float hc_norm_eps=1e-20, float hc_pre_eps=1e-6, float sinkhorn_eps=1e-6, int num_sinkhorn_iters=20, float rmsnorm_eps=1e-20, float norm_eps=1e-20, float softmax_scale=0.0, int block_stride=0, int row_stride=0, int storage_bytes=0, int mhc2_quant_mode=0) -> (Tensor qr_norm, Tensor new_residual2, Tensor new_post_mix2, Tensor new_comb_res_mix2, Tensor y_ffn, Tensor new_previous_mix2, Tensor kv_cache_out)
```

### 输入参数说明

| 参数 | 类型 | 必选 | dtype | shape | 描述 |
|------|------|------|-------|-------|------|
| `x` | Tensor | 是 | bfloat16 | [T, 5120] | 传入分支激活 |
| `residual` | Tensor | 是 | bfloat16 | [T, 4, 5120] | 四路残差 |
| `previous_mix` | Tensor | 是 | float32 | [T, 4] | 上一层的 pre 系数 |
| `post_mix` | Tensor | 是 | float32 | [T, 4] | 上一层的 post 系数 |
| `comb_res_mix` | Tensor | 是 | float32 | [T, 4, 4] | 上一层的 comb 系数 |
| `fn` | Tensor | 是 | float32 | [24, 20480] | 前段 mHC 系数投影权重 |
| `mix_scales` | Tensor | 是 | float32 | [3] | 前段 mHC 三段缩放 |
| `mix_bases` | Tensor | 是 | float32 | [24] | 前段 mHC 偏置 |
| `rmsnorm_weight` | Tensor | 是 | bfloat16 | [5120] | 前段 mHC 的 RMSNorm gamma |
| `wqa` | Tensor | 是 | float8_e4m3fn | [1280, 5120] | WqA 权重，MX 尺度为 E8M0，沿 K 每 32 个元素一组 |
| `wqb` | Tensor | 是 | float8_e4m3fn | [32768, 1280] | WqB 权重 |
| `wkv` | Tensor | 是 | float8_e4m3fn | [512, 5120] | WKV 权重 |
| `descale_wqa` | Tensor | 是 | float8_e8m0fnu | [1280, 80, 2] | WqA 的 MX 尺度 |
| `descale_wqb` | Tensor | 是 | float8_e8m0fnu | [32768, 20, 2] | WqB 的 MX 尺度 |
| `descale_wkv` | Tensor | 是 | float8_e8m0fnu | [512, 80, 2] | WKV 的 MX 尺度 |
| `norm_weight_qr` | Tensor | 是 | float32 | [1, 1280] | Q-down 归一化权重 |
| `norm_weight_kv` | Tensor | 是 | float32 | [1, 512] | KV 归一化权重 |
| `rope_sin` | Tensor | 是 | float32 | [T, 32] | 正向 RoPE 正弦，每行 32 个系数作用于 64 个旋转维度 |
| `rope_cos` | Tensor | 是 | float32 | [T, 32] | 正向 RoPE 余弦 |
| `cache_index` | Tensor | 是 | int64 | [T] | 展平后的物理 Window 写槽 |
| `kv_cache` | Tensor | 是 | uint8 | [P, 128, 1, 544] | Window 缓存池，每行 544 字节，前 512 字节为 E4M3FN，后 32 字节为 16 个 BF16 scale；更新结果由 kv_cache_out 返回，允许在该张量上直接写入 |
| `ori_sparse_indices` | Tensor | 是 | int32 | [T, 128] | Window 的请求内逻辑位置，无效候选为 -1 |
| `ori_block_table` | Tensor | 是 | int32 | [B, W] | Window 页表，表项为物理页号 |
| `ori_topk_length` | Tensor | 是 | int32 | [T] | 每个 Query 的有效 Window 列数 |
| `sinks` | Tensor | 是 | float32 | [1, 64] | 每个头的 sink |
| `cmp_kv` | Tensor | 是 | uint8 | [Q, 128, 1, 544] | CMP 缓存池，每行 544 字节，前 512 字节为 E4M3FN，后 32 字节为 16 个 BF16 scale；只读 |
| `cmp_sparse_indices` | Tensor | 是 | int32 | [T, 512] | CMP 的请求内逻辑位置，无效候选为 -1 |
| `cmp_block_table` | Tensor | 是 | int32 | [B, C] | CMP 页表，表项为物理页号 |
| `cmp_topk_length` | Tensor | 是 | int32 | [T] | 每个 Query 的有效 CMP 列数 |
| `cu_seqlens_q` | Tensor | 是 | int32 | [B+1] | 每个请求的 Query 前缀和 |
| `metadata` | Tensor | 否 | - | - | 占位参数，本任务固定为 None |
| `woa` | Tensor | 是 | float8_e4m3fn | [8, 4096, 1024] | WoA 权重，每组 8 个头的 4096 维投影到 1024 维 |
| `wob` | Tensor | 是 | float8_e4m3fn | [8192, 5120] | WoB 权重 |
| `descale_woa` | Tensor | 是 | float8_e8m0fnu | [8, 64, 1024, 2] | WoA 的 MX 尺度 |
| `descale_wob` | Tensor | 是 | float8_e8m0fnu | [128, 5120, 2] | WoB 的 MX 尺度 |
| `ep_rope_sin` | Tensor | 是 | float32 | [T, 32] | 逆 RoPE 正弦 |
| `ep_rope_cos` | Tensor | 是 | float32 | [T, 32] | 逆 RoPE 余弦 |
| `mhc2_fn` | Tensor | 是 | float32 | [24, 20480] | 后段 mHC 系数投影权重 |
| `mhc2_scales` | Tensor | 是 | float32 | [3] | 后段 mHC 三段缩放 |
| `mhc2_bases` | Tensor | 是 | float32 | [24] | 后段 mHC 偏置 |
| `mhc2_gamma` | Tensor | 是 | bfloat16 | [5120] | 后段 mHC 的 RMSNorm gamma |
| `seqused_q` | Tensor | 是 | int32 | [B] | 每个请求的 Query 数 |
| `cache_seqlens` | Tensor | 是 | int32 | [B] | 每个请求的 Window 逻辑 KV 长度 |
| `cmp_cache_seqlens` | Tensor | 是 | int32 | [B] | 每个请求的 CMP 逻辑 KV 长度 |

| 属性 | 类型 | 必选 | 默认值 | 描述 |
|------|------|------|--------|------|
| `hc_norm_eps` | float | 否 | `1e-20` | mHC 系数投影的 RMSNorm epsilon |
| `hc_pre_eps` | float | 否 | `1e-06` | pre 系数的下限增量 |
| `sinkhorn_eps` | float | 否 | `1e-06` | Sinkhorn 每次归一化分母的增量 |
| `num_sinkhorn_iters` | int | 否 | `20` | Sinkhorn 归一化轮数 |
| `rmsnorm_eps` | float | 否 | `1e-20` | Q-down 与 KV 归一化的 epsilon |
| `norm_eps` | float | 否 | `1e-20` | 混合激活 RMSNorm 的 epsilon |
| `softmax_scale` | float | 否 | `0.0` | 固定为 0.0，注意力缩放取 1/sqrt(512) |
| `block_stride` | int | 否 | `0` | 固定为 0，缓存属性由输入布局推导 |
| `row_stride` | int | 否 | `0` | 固定为 0，缓存属性由输入布局推导 |
| `storage_bytes` | int | 否 | `0` | 固定为 0，缓存属性由输入布局推导 |
| `mhc2_quant_mode` | int | 否 | `0` | 固定为 0，y_ffn 为 BF16 |

### 输出

| 名称 | dtype | shape | 描述 |
|------|-------|-------|------|
| `qr_norm` | bfloat16 | [T, 1280] | 归一化后的 Q-down |
| `new_residual2` | bfloat16 | [T, 4, 5120] | 更新后的四路残差 |
| `new_post_mix2` | float32 | [T, 4] | 供后续层使用的 post 系数 |
| `new_comb_res_mix2` | float32 | [T, 4, 4] | 供后续层使用的 comb 系数 |
| `y_ffn` | bfloat16 | [T, 5120] | FFN 的输入激活 |
| `new_previous_mix2` | float32 | [T, 4] | 供后续层使用的 pre 系数 |
| `kv_cache_out` | uint8 | [P, 128, 1, 544] | 写入 cache_index 指定行后的 Window；写槽之外逐字节等于调用前的 kv_cache，允许与输入 kv_cache 共享存储 |

### 数据类型

| 输入 | dtype | 对应的输出 dtype |
|------|------|------------------|
| `x`、`residual`、`rmsnorm_weight`、`mhc2_gamma` | bfloat16 | `qr_norm`、`new_residual2`、`y_ffn` 为 bfloat16 |
| `previous_mix`、`post_mix`、`comb_res_mix`、`fn`、`mix_scales`、`mix_bases`、`norm_weight_qr`、`norm_weight_kv`、`rope_sin`、`rope_cos`、`sinks`、`ep_rope_sin`、`ep_rope_cos`、`mhc2_fn`、`mhc2_scales`、`mhc2_bases` | float32 | `new_post_mix2`、`new_comb_res_mix2`、`new_previous_mix2` 为 float32 |
| `wqa`、`wqb`、`wkv`、`woa`、`wob` | float8_e4m3fn | - |
| `descale_wqa`、`descale_wqb`、`descale_wkv`、`descale_woa`、`descale_wob` | float8_e8m0fnu | - |
| `kv_cache`、`cmp_kv` | uint8 | `kv_cache_out` 为 uint8 |
| `ori_sparse_indices`、`ori_block_table`、`ori_topk_length`、`cmp_sparse_indices`、`cmp_block_table`、`cmp_topk_length`、`cu_seqlens_q`、`seqused_q`、`cache_seqlens`、`cmp_cache_seqlens` | int32 | - |
| `cache_index` | int64 | - |
| `metadata` | 固定为 None | - |

### 规则与约束

- 单次调用在一个设备 kernel 内完成整个计算及 Window 写回
- 本次调用使用的索引、页表、掩码和写槽均是动态输入。同一组缓冲区更换内容后再执行，输出应对应更新后的输入
- 六个规格输出具有表中规定的 shape、dtype、顺序和值域
- `kv_cache_out` 的写槽遵循量化编码，其他字节与调用前的 `kv_cache` 逐字节相同；允许直接在 `kv_cache` 上写入并将它作为 `kv_cache_out` 返回，`cmp_kv` 不得被修改
- 读索引和写槽来自本次调用的输入，有效物理地址由算子在调用内解析
- Attention 缩放为 `1/sqrt(512)`
- `softmax_scale`、`block_stride`、`row_stride`、`storage_bytes` 和 `mhc2_quant_mode` 为固定属性，只支持默认值；算子不对违反上述约定的输入负责

### 支持范围

| 维度 / 参数 | 范围 | 备注 |
|---|---|---|
| `B`、`T` | `B ≥ 1`，`T ≥ B` | 每个请求至少 1 行，`cu_seqlens_q` 从 0 起，相邻差等于 `seqused_q`，末项为 `T` |
| 注意力头数、头维 | 64、512 | 固定 |
| Window / CMP 页数 | `P` / `Q` | 每页 128 行，两个池分别按实际所需页数分配 |
| 每个 Query 的 Window / CMP TopK | 0–128 / 0–512 | 性能用例取满 TopK |
| `cache_seqlens` / `cmp_cache_seqlens` | `L[b]` / `L[b] // 2` | `L[b] = H[b] + seqused_q[b]`，每个请求的历史长度 `H[b] ≥ 0` |
| dtype | 见“数据类型” | 各输入 dtype 固定 |

## 4. 精度要求

本题的独立设备验收口径如下，公开评测入口为 [evaluator/check.py](../evaluator/check.py)：

- 六个规格输出与 NPU 拆分参考逐项比较，每项要求相对 RMS ≤ 0.004 且命中率 ≥ 0.99。命中指 `|actual - golden| <= (1 + |golden|) / 64`
- `kv_cache_out` 与参考 Window 逐字节一致，不设数值容差
- 输入 `cmp_kv` 在调用前后逐字节一致

## 5. 标准 Golden 代码

参考实现见同目录的 [golden.py](golden.py)，仅依赖 PyTorch（须支持 `float8_e4m3fn` 和 `float8_e8m0fnu`），不依赖 NPU 或外部 Harness。

- `mega_attention_dsl`：与 `proto.yaml` 的 schema 对应的 CPU 参考，返回七个张量，不修改输入。
- `get_input`：从 `x`、`seqused_q` 的形状读取 `T`、`B`，按 `history` 和 `variant` 构造输入。这两个生成参数均不传给算子。
- `make_inputs` / `vary`：公开输入生成与用例变换，可用于本地自检。

Golden 实现中的中间计算采用 FP64/FP32，并在规格要求的 BF16、FP8 和缓存编码边界舍入。设备实现的精度及性能仍须在目标 NPU 上验证。

## 6. 测试用例与验收

### 公开用例

公开用例覆盖以下六组形状。`S` 是本批最长历史序列的长度，对应 `attrs.history`。用例 11 与用例 1 的 `T` 和 `S` 相同，用于检查实现能否独立处理 batch 的变化。用例 13 保持用例 1 的 `B` 和 `T` 不变，只缩短历史序列。

| case_id | B | T | S | W / C | P / Q | 变体 |
|---|---:|---:|---:|---|---|---|
| 1–5 | 15 | 95 | 102397 | 801 / 401 | 33 / 6003 | 下表五种 |
| 6–10 | 17 | 97 | 8191 | 65 / 33 | 37 / 547 | 下表五种 |
| 11 | 17 | 95 | 102397 | 801 / 401 | 37 / 6802 | full |
| 12 | 1 | 1 | 1024 | 9 / 4 | 3 / 5 | full，单请求单行 |
| 13 | 15 | 95 | 127 | 2 / 1 | 19 / 16 | full，短历史和不足额 TopK |
| 14 | 3 | 37 | 0 | 1 / 1 | 4 / 4 | full，零历史，每个请求 12 或 13 行 |

| case_id（T=95 / T=97） | variant | 输入构造 | 用途 |
|---|---|---|---|
| 1 / 6 | full | 使用全部可见候选（上限为 128 / 512），Query 读取本次刚写回的 Window 行 | 两组均验正确性，仅用例 1 计时 |
| 2 / 7 | pages | 逆序排列两个池的非零物理页并搬移对应记录，重新映射写槽 | 验证逻辑与物理地址解耦 |
| 3 / 8 | mask | 两路索引均将第 2 列改为第 0 列的值、第 4 列设为 `-1`，行号为 3 的倍数时 TopK 改为 8（下标从 0 开始） | 验证重复项和掩码 |
| 4 / 9 | identity | `(cos,sin)=(1,0)` | 验证恒等旋转 |
| 5 / 10 | quarter | `(cos,sin)=(0,1)` | 验证四分之一转 |

### 输入生成与公平性

`make_inputs` 使用固定 seed 20267387 生成激活、系数、RoPE 和 FP8 权重。两个缓存池按需循环填充量化页，各自清零物理页 0。以下规则仅用于输入生成，算子需要从运行时输入读取边界、长度和页号。

- 请求号 `b` 从 0 开始，`cu_seqlens_q[b] = (b*T + B//2) // B`，相邻差为 `seqused_q[b]`。历史长度 `H[b] = max(0, S - (37*b)%257)`。
- 令 `pages(n) = (n+127)//128`。页表宽度为 `W = pages(max(L))`、`C = max(1, pages(max(L)//2))`。每个池从物理页 1 起按请求顺序连续分配，未分配的表项为 0。
- Window 只分配逻辑页区间 `[max(0, H[b]-127)//128, pages(L[b]))`。令 `p = position_ids[t]`，读取候选 `[max(0, p-127), p]`，写槽为 `ori_block_table[b, p//128]*128 + p%128`。
- CMP 为每个请求分配 `pages(L[b]//2)` 页。用同一个 `Random(20267390)` 逐行从 `range((p+1)//2)` 无放回采样 `min(512, (p+1)//2)` 项，保留采样顺序。
- 两路均将实际候选数写入对应的 TopK 长度，剩余列填 `-1`。没有可见 CMP 记录时，该行的 CMP 长度为 0，不参与注意力计算。

页表、逻辑读索引、物理写槽、两个 FP8 缓存池和 MX 权重互相耦合。`cases.yaml` 的 `value_range` 均为 `[0, 0]`，框架生成的占位张量仅提供形状和设备。`get_input` 重建全部输入后应用 `variant`。

### 本地复现

在题目目录中运行以下代码。将 `case_id` 设为 1 到 14 可复现对应的公开用例。

```python
import csv
import json
import torch
import golden

case_id = 1
with open("cases.csv", encoding="utf-8", newline="") as stream:
    case = next(row for row in csv.DictReader(stream) if int(row["case_id"]) == case_id)
attrs = json.loads(case["attrs"])
shapes = dict(zip(golden.INPUT_NAMES, json.loads(case["input_shape"])))
x = torch.empty(shapes["x"], dtype=torch.bfloat16)
counts = torch.empty(shapes["seqused_q"], dtype=torch.int32)
inputs = golden.get_input(x, seqused_q=counts, history=attrs.pop("history"), variant=attrs.pop("variant"))
outputs = golden.mega_attention_dsl(*inputs, **attrs)
for tensor in outputs:
    print(tuple(tensor.shape), tensor.dtype)
```

### 设备验收与计时边界

1. 按 [独立检查器说明](../evaluator/README.md) 对十四个用例逐一运行 `--standard optimize_mega`，保存六项误差、Window 字节比较和 CMP 只读检查结果。相对 RMS 为误差的 RMS 除以参考值的 RMS。参考值全零时要求逐元素为零。形状、类型不匹配或出现非有限值均判失败。
2. 对用例 1–3 和 6–8 两组分别在同一组设备缓冲区中依次装入 `full`、`pages`、`mask` 的初始数据，复用同一执行图，每次与对应参考比较。每次重放前恢复输入缓存，避免沿用上一次写回的结果。
3. 仅对用例 1 计时。用设备 trace 确认一次调用只启动一个计算 kernel，包含页表解析、全部投影、注意力、两段 mHC 和 Window 写回。输入构造、缓存恢复和结果校验在计时区间外。记录设备型号、软件版本、预热与重复次数、同步方式和基线来源。

### 退化与组合关系

- `(cos,sin)=(1,0)` 时正向与逆向 RoPE 均为恒等映射；`(cos,sin)=(0,1)` 时为四分之一转，逆向 RoPE 取反正弦后与之互逆
- `variant=pages` 只重排物理页，逻辑读索引不变，六个规格输出与相同 B、T、S 的 `variant=full` 相同
- `new_previous_mix2`、`new_post_mix2` 和 `new_comb_res_mix2` 是供后续层使用的 pre、post 和 comb 系数，对应下一层的 `previous_mix`、`post_mix` 和 `comb_res_mix`

### 当前发布条件

本题仍位于 `bench_lab`，未注册到正式 `tasks/suite_manifest.json`。上述独立验收与通用 CANN-Bench 的默认误差检查、性能计分不是同一入口；不能仅凭 `cases.yaml` 中的 note 自动排除正确性用例的性能计分。正式纳入题集前须配置对应检查与计分策略，并补充目标硬件的实测基线和性能下界。
