# DeepSeek V4 Pro 融合算子实现方案

本文档梳理本仓库中"融合算子"的完整实现链路：

1. `inference/kernel.py` 中 6 个 TileLang 真实融合 kernel 的算法与设计；
2. `inference/model.py` 中调用这些 kernel 的融合模式（量化+GEMM、Inplace QDQ、Hadamard+Quant、Linear+Sinkhorn 等）；
3. 建模工具 `modeling/fake_kernels.py` 如何在 CPU 上"伪造"这些融合算子供 FX 追踪；
4. `modeling/tracer.py` 如何从 ATen 节点序列**反向识别**回融合算子，并以 `modeling/flops.py` 的简化模型给出 FLOPs。

---

## 1. 概览：本仓库中"融合算子"的两层含义

在本仓库里，"融合算子"同时指两件事：

| 层 | 实体 | 文件 | 含义 |
|---|---|---|---|
| 运行时 | TileLang JIT kernel | `inference/kernel.py` | 单个 CUDA kernel 内把多步逻辑合并执行，避免 HBM 来回搬运 |
| 建模 | 高层 Operator 节点 | `modeling/tracer.py` `_group_aten_nodes` | 把 `make_fx` 展开出来的 ATen 序列重新识别为 1 个高层算子，附 FLOPs/形状/dtype |

两层是镜像关系：建模层用 FakeTensor stub 让 `inference/model.py` 可以在纯 CPU 上 trace 通过；trace 之后再用模式匹配把碎掉的 ATen 节点合回原本的融合算子，让分析与 GPU 真实算子一一对应。

整体调用关系：

```
inference/model.py (Block / Attention / MoE / Compressor / Indexer / MTPBlock)
        │ 直接 import
        ▼
inference/kernel.py  ←─────────  fake_kernels.install_fake_kernels()
   (6 个 @tilelang.jit                  monkey-patch sys.modules["kernel"]
    kernel + python wrapper)            为纯 CPU 的 FakeTensor stub
                                                │
                          tracer.create_model() → make_fx + FakeTensorMode
                                                │
                                                ▼
                          ATen FX graph (~250–300 nodes / Block)
                                                │
                          tracer._group_aten_nodes()
                                                │
                                                ▼
                          高层 Operator 序列 (~80–280 个 / Block，记 FLOPs)
                                                │
                                                ▼
                          forward.build_forward_graph() / parallel.apply_parallel()
                                                │
                                                ▼
                          ComputationGraph（embedding → 61 Block → MTP → norm → head）
```

---

## 2. 真实融合 kernel（`inference/kernel.py`）

6 个 kernel 都用同一套 TileLang 模式：`@tilelang.jit(pass_configs=…)` 装饰一个返回 `T.prim_func` 的工厂函数；`pass_configs` 始终关闭 warp specialized 与 TMA lower（参见 `kernel.py:9–12`），以便统一目标硬件行为。Python 端再包一个轻量 `def fn(...) -> Tensor` 完成 contiguous 检查、`out` 申请、并把 `(M, N)`/`(N, K)` 等运行时维度交给 JIT 实例化。

下表是 6 个 kernel 的"融合点"概览（融合点 = 一次 kernel 调用替代多少次独立 CUDA 启动）：

| Kernel | 入口 | 融合的子步骤 | 关键设计 |
|---|---|---|---|
| `act_quant_kernel` | `kernel.py:41` | absmax → scale 计算 → clamp/分块写回（可选 QDQ）| 32×128 块、`fast_round_scale` 用位操作做 `2^ceil(log2)` |
| `fp4_quant_kernel` | `kernel.py:128` | 同上，输出 FP4，scale 强制 E8M0 | block=32、最小 amax = `6·2^-126` 防下溢 |
| `fp8_gemm_kernel` | `kernel.py:203` | `A_fp8 × B_fp8` GEMM + per-128 双侧 scale 校正 | **双累加器**、4 阶段流水 |
| `fp4_gemm_kernel` | `kernel.py:441` | 在 kernel 内 FP4→FP32→FP8 转换 + FP8 GEMM + 非对称 scale | act 每 128 一组，weight 每 32 一组，`n_sub=4` |
| `sparse_attn_kernel` | `kernel.py:276` | gather KV by topk_idxs → Q·KVᵀ → online softmax → ·V | FlashAttention 风格，含 attn_sink 偏置；头数 < 16 时 pad 到 16 |
| `hc_split_sinkhorn_kernel` | `kernel.py:371` | 单条 `mixes` 向量切 pre/post/comb → Sinkhorn 归一化 20 轮 | `comb` 先 softmax + eps，再交替行/列归一 |

下面逐个展开这些 kernel 内部的"融合点"。

### 2.1 `act_quant` — BF16 → FP8 块量化（`kernel.py:41–125`）

单 kernel 内顺次完成：

```
load X[blk_m=32, group_size=128] → shared
amax_local = reduce_absmax(x, dim=1)          # 行级 absmax
amax = max(amax, 1e-4)
s = round_scale ? fast_round_scale(amax)      # MXFP：scale 为 2 的幂
                : amax / 448                  # 一般 FP8：amax / fp8_max
if inplace:                                   # QAT 模拟：QDQ 回 BF16
    y = bf16( fp8(clamp(x/s, ±448)) * s )
else:                                         # 真量化：直接写 FP8
    y = clamp(x/s, ±448)
write S, Y
```

* `inplace=True` 会把"量化→反量化"两步在同一 kernel 内做完，用于训练/推理时模拟 FP8 的舍入而对外仍呈 BF16；这是 `Compressor` 与 `Attention.forward` 写 KV 时使用的路径（见 §3.2）。
* `round_scale` 来自 `scale_fmt=="ue8m0"`：在 NVIDIA MXFP 路径中将 scale 限制为 2 的幂，使 `fp8_e4m3 × e8m0` 解码无浮点乘法。
* `fast_round_scale` 用 `fast_log2_ceil`/`fast_pow2`（`kernel.py:22–37`）通过 IEEE-754 位操作避免 `log/ceil` intrinsic，是 kernel 级的小融合。

### 2.2 `fp4_act_quant` — BF16 → FP4 块量化（`kernel.py:128–200`）

结构与 `act_quant` 相同，但：

* `block_size=32`，更细 scale 粒度；
* scale 强制 `E8M0`，因此始终走 `fast_round_scale`；
* 最小 amax 提到 `6·2^-126`，防止 FP4 下溢；
* 输出 dtype 是 `float4_e2m1fn_x2`，每 byte 含两个 FP4。

### 2.3 `fp8_gemm` — FP8 act × FP8 weight GEMM（`kernel.py:203–273`）

```
T.use_swizzle(panel_size=10)         # 优化 L2 命中
T.clear(C_local); T.clear(C_local_accum)
for k in T.Pipelined(K // 128, num_stages=4):
    load A_shared[32,128], B_shared[128,128]
    Scale_B = scales_b[bx, k]
    for i: Scale_C[i] = scales_a[by+i, k] * Scale_B   # 寄存器中合并 A·B scale
    T.gemm(A_shared, B_shared, C_local, transpose_B=True)  # FP8×FP8 累加到 FP32
    C_local_accum += C_local * Scale_C                # 二级累加器
    T.clear(C_local)
write C_shared → C
```

**关键融合设计**

* **双累加器**：`C_local` 累加纯 FP8 乘积（无 scale），`C_local_accum` 累加 scale 校正后的结果。这样在 K 维流水里不会每步都乘 scale，避免精度下降。
* **scale 提前合并**：`Scale_A·Scale_B` 在寄存器中合并为单一 `Scale_C[i]`，每个 `(i,j)` 元素只乘一次。
* **panel swizzle**：用 panel_size=10 改善 (M,N) 块的 L2 复用模式。

输出 dtype 在 Python wrapper 中由 `torch.get_default_dtype()` 决定（一般是 BF16），因此 `linear()` 的 `act_quant + fp8_gemm` 链路对调用者呈现"BF16 in、BF16 out"的接口（见 §3.1）。

### 2.4 `fp4_gemm` — FP8 act × FP4 weight GEMM（`kernel.py:441–536`）

与 `fp8_gemm` 同形态，差异：

* `block_K = weight_group_size = 32`，每个 K 子块 = 32（与 weight scale 粒度一致）；
* 入参 B 是 `[N, K//2]` 的 `float4_e2m1fn_x2`，物理上每 byte 两个 FP4；
* **kernel 内做 FP4→FP8 转换**：`B_shared[i,j] = T.Cast(FP8, T.Cast(FP32, B_fp4_shared[i,j]))`。先转 FP32 再转 FP8 是为了避开 C++ 重载歧义（注释 `kernel.py:494`）。
* **非对称 scale**：act scale 每 128 一组（用 `k // n_sub`，`n_sub=4`），weight scale 每 32 一组（直接用 `k`）。
* 流水阶段 `num_stages=2`（vs FP8 的 4），因为 FP4→FP8 cast 增加了 in-kernel 计算开销。

最终累加：`C_local_accum += C_local * scale_a[i] * scale_b[j]`（每 j 列也乘一次 weight scale，因为 weight scale 是 per-N 而非 per-block）。

### 2.5 `sparse_attn` — 索引稀疏注意力 + 在线 softmax（`kernel.py:276–368`）

调用形态 `sparse_attn(q, kv, attn_sink, topk_idxs, softmax_scale)`：

```
T.clear(acc_o); T.clear(sum_exp); T.fill(scores_max, -inf)
copy q[by, bx, :, :] → q_shared

for t in T.Pipelined(num_blocks=ceil(topk/64), num_stages=2):
    idxs[i] = topk_idxs[by, bx, t*64+i]   (越界=−1)
    kv_shared[i, :] = kv[by, idxs[i], :] if idxs!=-1 else 0
    acc_s = (idxs==-1 ? -inf : 0)
    T.gemm(q_shared, kv_shared, acc_s, transpose_B=True)   # Q·KVᵀ
    acc_s *= softmax_scale
    save scores_max_prev; reduce_max → scores_max
    scores_scale = exp(scores_max_prev − scores_max)
    acc_s = exp(acc_s − scores_max)
    sum_exp = sum_exp · scores_scale + reduce_sum(acc_s)
    acc_o *= scores_scale
    T.gemm(acc_s_cast, kv_shared, acc_o)                    # acc_s·KV

# attn_sink：一个可学习的 per-head bias 加进分母
sum_exp += exp(attn_sink − scores_max)
o = acc_o / sum_exp
```

融合点：`gather(KV) → Q·KVᵀ → online softmax(running max + sum) → softmax·KV` 全部在单 kernel 完成，无 attention 中间张量落 HBM。`-1` 索引的统一处理（`kv=0`、`acc_s=-inf`）使变长 topk 也能在固定 64 块内并行。

`attn_sink` 是 DeepSeek V4 引入的可学习 bias：在分母里加 `exp(attn_sink_h − max)`，等价于"在每个 head 上插入一个虚拟 token 作为注意力的兜底汇聚点"。

### 2.6 `hc_split_sinkhorn` — Hyper-Connection 系数提取 + Sinkhorn（`kernel.py:371–438`）

输入 `mixes: [n, mix_hc]`，其中 `mix_hc = (2 + hc) * hc`（`hc=4` 时 = 24）。融合在一个 kernel 内：

```
拷 mixes[i, :] → mixes_shared

# 切三个语义子向量
pre[i,j]    = sigmoid( mixes[j]            * scale[0] + base[j] ) + eps     # 4 个
post[i,j]   = 2 * sigmoid( mixes[j+hc]     * scale[1] + base[j+hc] )        # 4 个
comb[j,k]   = mixes[j*hc + k + 2*hc]       * scale[2] + base[…]              # 16 个

# Sinkhorn 初始化：comb = softmax(comb, dim=-1) + eps
row_max = max(comb, dim=1)
comb = exp(comb − row_max)
row_sum = sum(comb, dim=1); comb = comb / row_sum + eps
col_sum = sum(comb, dim=0); comb = comb / (col_sum + eps)

# 19 轮交替归一
for _ in 19:
    row_sum = sum(comb, 1); comb /= row_sum + eps
    col_sum = sum(comb, 0); comb /= col_sum + eps

write pre, post, comb
```

融合点：把"线性变换 → sigmoid/2·sigmoid/直线 → softmax 初始 → 20 轮 Sinkhorn"压成一个 64 线程 kernel；20 轮迭代之间无 HBM 写回。

---

## 3. `inference/model.py` 中的调用层融合模式

kernel 之上还有"逻辑融合"——上游 Python 函数刻意把多个 kernel **总是一起调用**。这些组合是建模层最终需要识别的高层算子边界。

### 3.1 `linear()`：act_quant + (fp8_gemm | fp4_gemm) 一体（`model.py:108–120`）

```python
def linear(x, weight, bias=None):
    if weight.dtype == torch.float4_e2m1fn_x2:
        x, s = act_quant(x, block_size, scale_fmt, scale_dtype)
        return fp4_gemm(x, s, weight, weight.scale, scale_dtype)
    elif weight.dtype == torch.float8_e4m3fn:
        x, s = act_quant(x, block_size, scale_fmt, scale_dtype)
        return fp8_gemm(x, s, weight, weight.scale, scale_dtype)
    else:
        return F.linear(x, weight)
```

调用层把 BF16 的 `x` 在 GPU 上先做一次 FP8 块量化，再交给 FP8/FP4 GEMM。这正是"act_quant 必须紧贴 GEMM"的来源——量化输出 `x_fp8 + scale_a` 直接喂给 GEMM 的 scale 参数。

由此衍生出的所有 `Linear` 子类（`ColumnParallelLinear`、`RowParallelLinear`）在 forward 中都走 `linear()`，因此本仓库每个权重 GEMM 都伴随一次激活量化。

### 3.2 KV 写入的 inplace QDQ（`Compressor.forward` `model.py:362–377`、`Attention.forward` `model.py:506`）

```python
# Compressor 路径，分两支
if self.rotate:
    kv = rotate_activation(kv)             # Hadamard
    fp4_act_quant(kv, fp4_block_size, True)  # inplace QDQ → kv 仍是 BF16
else:
    act_quant(kv[..., :-rd], 64, scale_fmt, scale_dtype, True)  # 仅 non-rope 维做 QDQ
```

`inplace=True` 让 kernel 直接把"量化→反量化"做完写回原 BF16 buffer，从而：

* RoPE 维（最后 `rope_head_dim=64`）保持精度；
* 非 RoPE 维以 FP8 精度落 KV cache，达到 QAT 模拟；
* 调用方不再多一层"FP8 buffer 与 BF16 buffer 同存"。

`Attention.forward` 走 `act_quant(kv[..., :-rd], 64, …, True)`（`model.py:506`），block_size 用 64 而不是 128，是为了适配 `head_dim=512 − rope_head_dim=64 = 448` 的非 128 倍数（448/64=7）。

### 3.3 Hadamard 旋转 + 量化（`rotate_activation` `model.py:247–251`）

```python
def rotate_activation(x):
    from fast_hadamard_transform import hadamard_transform
    return hadamard_transform(x, scale=x.size(-1) ** -0.5)
```

`Indexer` 在 `q` 上调用 `rotate_activation` + `fp4_act_quant(q, 32, True)`（`model.py:414–416`）；`Compressor.rotate=True` 路径同样这么做（`model.py:368–370`）。Hadamard 把信息打散到所有维度，使后续 FP4 量化损失更均匀，是一对常见的"先 Hadamard 后量化"组合。`fast_hadamard_transform` 不是本仓库自带 kernel，而是外部库；建模层在 §4.2 的 stub 中绕过它。

### 3.4 `Block.hc_pre`：F.linear + Sinkhorn + 加权和（`model.py:673–681`）

```python
def hc_pre(self, x, hc_fn, hc_scale, hc_base):
    x = x.flatten(2).float()
    rsqrt = torch.rsqrt(x.square().mean(-1, keepdim=True) + self.norm_eps)
    mixes = F.linear(x, hc_fn) * rsqrt                                 # GEMM + RMSNorm 主体
    pre, post, comb = hc_split_sinkhorn(mixes, hc_scale, hc_base, …)   # 自定义 fused kernel
    y = torch.sum(pre.unsqueeze(-1) * x.view(shape), dim=2)           # hc 维加权和
    return y.to(dtype), post, comb
```

完整的高层算子是"4×dim → 24 维 mixes → 在线生成路由系数（pre/post/comb）→ 取 hc 维加权和"。这是 Hyper-Connection 的"reduce hc 副本到 1"步骤；`hc_post` 反向把 1 → hc 副本。

### 3.5 `Indexer`：rotate + fp4_quant + einsum + topk + sparse_attn 的上游（`model.py:402–433`）

```python
q = self.wq_b(qr)                              # FP8/FP4 GEMM
apply_rotary_emb(q[..., -rd:], freqs_cis)
q = rotate_activation(q)                       # Hadamard
fp4_act_quant(q, fp4_block_size, True)         # inplace QDQ
self.compressor(x, start_pos)                  # 自带 fp4 simulate 的 KV 压缩
weights = self.weights_proj(x) * scale         # 另一个 FP8/FP4 GEMM
index_score = einsum("bshd,btd->bsht", q, kv_cache)
index_score = (index_score.relu_() * weights.unsqueeze(-1)).sum(dim=2)
topk_idxs = index_score.topk(...)              # 选出后续 sparse_attn 的 KV 索引
```

这一段未做成单 kernel，但它生产 sparse_attn 的 `topk_idxs`；建模时分裂成多个 ATen 算子，也对应 §4.3/§5 中的 `indexer_*` GEMM 命名。

---

## 4. CPU 建模侧的伪融合算子（`modeling/fake_kernels.py`）

`install_fake_kernels()` 在 `import inference.model` 之前完成 3 件事（`fake_kernels.py:21–39`）：

1. 创建一个伪 `kernel` 模块并塞进 `sys.modules["kernel"]`，提供 6 个返回 FakeTensor 的 stub；
2. 如果 `fast_hadamard_transform` 不存在，注入一个返回 `empty_like(x)` 的占位；
3. 把 `torch.distributed` 的 `is_initialized/get_world_size/get_rank/all_reduce/all_gather` 全部 patch 成 world_size=1 的 no-op，使 `Linear/Attention` 的 `if world_size > 1` 路径不走 dist 调用。

### 4.1 6 个 fake kernel 的设计要点（`fake_kernels.py:41–101`）

| Fake fn | 形状/dtype 维持 | 是否进入 ATen | 备注 |
|---|---|---|---|
| `_fake_act_quant` | `y: fp8`, `s: scale_dtype`，shape 与 GPU 版一致 | 否 — 仅 `new_empty` | 通过 2 个 `aten.new_empty.default` 在图里露面，供 §5 识别 |
| `_fake_fp4_act_quant` | `y: fp4`, `s: e8m0` | 否 | 同上 |
| `_fake_fp8_gemm` | 输出 `[*, N]` | **是** — 走 `torch.mm` | 把 `(M,K)·(K,N) → (M,N)` 落成 `aten.mm.default`，保留正确 M/N/K |
| `_fake_fp4_gemm` | 同上 | **是** | 与 fp8 共用形式 |
| `_fake_sparse_attn` | `empty_like(q)` | 否 | 不进入 FLOPs；建模层另用解析公式补 |
| `_fake_hc_split_sinkhorn` | 3 个 `new_empty`，最后一个形状 `[B,S,hc,hc]` | 否 | 通过 3 连 `new_empty` 让 §5 识别为 sinkhorn |

这是整个建模链路最关键的设计取舍：

* **GEMM 必须走 `torch.mm`**，因为它们是主要 FLOPs 来源。`make_fx` 只会捕获到 `aten.mm.default`，我们用输出形状 `(N,K)` 反查命名（见 §5）。
* **量化/sinkhorn 不走 mm，只用 `new_empty`**，因为它们在图里只起"标识符"作用——FLOPs 用解析公式估算（见 §6），形状/dtype 已由 fake 张量准确给出。

### 4.2 `fast_hadamard_transform` 占位（`fake_kernels.py:104–115`）

`rotate_activation` 在 trace 时若没装 `fast_hadamard_transform` 包，就会拿到一个返回 `empty_like(x)` 的占位。Hadamard 自身在建模中不算 FLOPs，不影响图结构。

### 4.3 distributed 的 no-op patch（`fake_kernels.py:118–153`）

* `dist.is_initialized()` 强制返回 True、`world_size=1`、`rank=0`；
* `dist.all_reduce` no-op、`dist.all_gather` 复制。

这让 `RowParallelLinear`、`ParallelEmbedding`、`Indexer.forward` 中的 `if world_size > 1: dist.all_reduce(…)` 走伪路径——TP/EP 通信不在 trace 时插入，而由 `parallel.apply_parallel()` 在图构建后按 `--tp/--ep` 注入（见 §6.4）。

---

## 5. 反向识别：从 ATen 节点恢复融合算子（`modeling/tracer.py`）

### 5.0 整体流程

入口是 `trace_block()`（`tracer.py:538–552`）：

```python
def trace_block(model, layer_id, B=2, S=128, start_pos=0):
    block = model.layers[layer_id]
    def block_forward(x, input_ids):
        return block.forward(x, start_pos=start_pos, input_ids=input_ids)
    fake_x   = torch.empty(B, S, hc_mult, dim, dtype=torch.bfloat16)
    fake_ids = torch.randint(0, 129280, (B, S))
    traced = make_fx(block_forward)(fake_x, fake_ids)   # ← FX trace
    return _build_graph_from_traced(traced, f"layer_{layer_id}")
```

`make_fx` 在 `FakeTensorMode` 下执行 `block_forward`，产出一个 `GraphModule`，其 `.graph` 包含 ~250–300 个 ATen 节点（每个节点 `.meta["val"]` 存有 FakeTensor，带正确 shape/dtype）。

接着 `_build_graph_from_traced()`（`tracer.py:569–598`）做三件事：

```python
def _build_graph_from_traced(traced, graph_name):
    _reset_gemm_counters()                              # 1. 重置每 Block 的计数器
    all_nodes = [n for n in traced.graph.nodes
                 if n.op not in ("placeholder", "output")]
    groups = _group_aten_nodes(all_nodes)               # 2. 核心：模式匹配
    cfg = ComputationGraph(name=graph_name)
    seen_names = {}
    for g in groups:                                    # 3. 组装 Operator 对象
        name = g["name"]
        if name in seen_names:
            seen_names[name] += 1
            name = f"{name}_{seen_names[name]}"         # 同名消岐加后缀
        else:
            seen_names[name] = 0
        op = Operator(name=name, op_type=g["op_type"], ...)
        cfg.add_op(op)
    return cfg
```

**为什么要 `_reset_gemm_counters()`**：`_gemm_seq_counters` 和 `_rmsnorm_counter` 是全局变量，用调用顺序区分同形 GEMM/RMSNorm 名字。每次 trace 新 Block 前必须归零，否则第二层的计数会接续第一层，导致命名错误。

---

### 5.1 `_group_aten_nodes`：单遍线性扫描 + 优先级匹配

函数体是一个 `while i < len(nodes)` 的主循环（`tracer.py:240–381`），每轮对当前节点 `nodes[i]` 先取 ATen 算子名：

```python
def _get_aten_name(node) -> str:
    if node.op == "call_function":
        return str(node.target)   # → "aten.mm.default" 等
    elif node.op == "call_method":
        return node.target
    elif node.op == "get_attr":
        return "get_attr"
    return node.op
```

之后按**固定优先级**逐条尝试匹配，命中则 `append` 一个 group dict 并 **跳过已消耗的节点**（`i += n`），未命中才继续往下走：

```
优先级 1  GEMM 单节点      → _make_gemm_op()
优先级 2  RMSNorm 4 节点序列
优先级 3  new_empty 连续段  → quant 或 sinkhorn
优先级 4  RoPE 滑窗
优先级 5  单节点计算算子    → silu / softmax / topk 等
优先级 6  _OVERHEAD_OPS    → 跳过（不产生 group）
优先级 7  兜底              → 原样分类保留
```

每种模式命中后都 `continue` 回到循环顶，因此各模式之间完全互斥，不会重叠消费同一节点。

---

### 5.2 模式 1：GEMM 单节点（`tracer.py:248–252`）

```python
if op_name in ("aten.mm.default", "aten.bmm.default",
               "aten.addmm.default", "aten.linear.default"):
    groups.append(_make_gemm_op(node, len(groups)))
    i += 1
    continue
```

**`_make_gemm_op` 如何提取 M / N / K**（`tracer.py:431–458`）：

```python
def _make_gemm_op(node, idx):
    shape = _node_shape(node)      # 输出形状，如 [256, 65536]
    M = shape[0]                   # 行数
    N = shape[-1]                  # 列数（= 权重输出维）
    K = 0
    for a in node.args:            # 遍历输入参数
        if isinstance(a, torch.fx.Node):
            a_shape = _node_shape(a)
            if a_shape:
                K = a_shape[-1]    # 第一个 Tensor 参数的最后维 = 缩并维
                break
    flops = gemm_flops(M, N, K)    # 2*M*N*K
    name  = _name_gemm(N, K, idx)  # 按 (N,K) 查表命名
    return {"name": name, "op_type": OP_COMPUTE, "sub_type": "gemm",
            "shape": shape, "flops": flops, "params": {"M":M,"N":N,"K":K}, ...}
```

`_node_shape(node)` 读取 `node.meta["val"].shape`，这是 `make_fx` 在 FakeTensorMode 下传播形状的结果，始终准确。

**GEMM 命名的两级策略**（`tracer.py:463–503`）：

```python
_GEMM_NAME_MAP = {          # 形状全局唯一的 GEMM，直接查表
    (1536, 7168): "wq_a",
    (65536, 1536): "wq_b",
    (512, 7168):  "wkv",
    (1024, 4096): "wo_a",
    (7168, 16384):"wo_b",
    (24, 28672):  "hc_fn",
    (384, 7168):  "gate",
    (8192, 1536): "indexer_wq_b",
    (64, 7168):   "indexer_proj",
    (7168, 7168): "mtp_proj",
}

_GEMM_SEQUENCES = {         # 同形多义 GEMM，按调用顺序给名字
    (512, 7168):  ["attn_wkv", "compress_wkv"],
    (1024, 7168): ["compress_wkv_4", "compress_wgate"],
    (256, 7168):  ["indexer_compress_wkv", "indexer_compress_wgate"],
    (3072, 7168): ["expert_w1", "expert_w3"] * 400 + ["shared_w1", "shared_w3"],
    (7168, 3072): ["expert_w2"] * 400 + ["shared_w2"],
}
_gemm_seq_counters: dict[tuple, int] = {}   # 全局，trace 每层前 reset

def _name_gemm(N, K, idx):
    key = (N, K)
    if key in _GEMM_SEQUENCES:
        count = _gemm_seq_counters.get(key, 0)
        _gemm_seq_counters[key] = count + 1
        return _GEMM_SEQUENCES[key][count]   # 按序号取
    if key in _GEMM_NAME_MAP:
        return _GEMM_NAME_MAP[key]
    return f"gemm_{N}x{K}"                  # 兜底
```

以 MoE 专家 GEMM 为例：一个 Block 包含 N_experts 个路由专家 + 1 个共享专家，每个专家有 `(w1, w3, w2)` 三个 GEMM，它们的形状都是 `(3072, 7168)` 或 `(7168, 3072)`。`_GEMM_SEQUENCES` 里预填了 `["expert_w1","expert_w3"]*400 + ["shared_w1","shared_w3"]`，计数器从 0 递增，第 0 次命中取 `expert_w1`，第 1 次取 `expert_w3`，第 2 次取 `expert_w1`（下一个专家），以此类推，最后两次取 `shared_w1/shared_w3`。

---

### 5.3 模式 2：RMSNorm 四节点序列（`tracer.py:254–270`）

`RMSNorm.forward`（`model.py:191–196`）的核心路径：

```python
x = x.float()
var = x.square().mean(-1, keepdim=True)   # pow + mean
x = x * torch.rsqrt(var + self.eps)       # add + rsqrt
return (self.weight * x).to(dtype)
```

FX 展开后在节点序列里留下：

```
aten.pow.Tensor_Scalar   (x.square() = x ** 2)
aten.mean.dim            (mean(-1))
aten.add.Tensor          (var + eps)
aten.rsqrt.default       (rsqrt)
```

匹配代码：

```python
# tracer.py:255–270
if op_name == "aten.pow.Tensor_Scalar" and i + 3 < len(nodes):
    next3 = [_get_aten_name(nodes[i+j]) for j in range(1, 4)]
    if next3 == ["aten.mean.dim", "aten.add.Tensor", "aten.rsqrt.default"]:
        shape = _node_shape(node)       # pow 节点输出形状，如 [2, 128, 28672]
        n = prod(shape)                 # 全部元素数
        groups.append({
            "name":    _name_rmsnorm(shape[-1]),   # 按出现序赋名
            "op_type": OP_NORM, "sub_type": "rms_norm",
            "flops":   rmsnorm_flops(n),            # 4*n
            "nodes":   nodes[i:i+4],               # 消耗 4 个节点
        })
        i += 4
        continue
```

检查时只看**紧邻的 3 个后继节点**是否精确匹配，不允许中间插入其它算子。这个约束与 `RMSNorm.forward` 展开后的节点排列完全一致（norm 没有分支）。

**RMSNorm 按出现顺序赋名**（`tracer.py:515–535`）：

```python
_RMMSNORM_NAMES = [
    "hc_pre_norm",      # hc_pre 里的 rsqrt，dim=28672
    "attn_norm",        # Block.attn_norm，dim=7168
    "q_norm",           # Attention.q_norm，dim=1536
    "kv_norm",          # Attention.kv_norm，dim=512
    "compress_norm",    # Compressor.norm，dim=512 或 1024
    "indexer_kv_norm",  # Indexer 内 Compressor.norm，dim=128
    "hc_post_norm",     # hc_post 里的 rsqrt（如有）
    "hc_pre_norm_ffn",  # FFN 前 hc_pre，dim=28672
    "ffn_norm",         # Block.ffn_norm，dim=7168
]
_rmsnorm_counter = 0

def _name_rmsnorm(dim):
    global _rmsnorm_counter
    idx = _rmsnorm_counter
    _rmsnorm_counter += 1
    return _RMMSNORM_NAMES[idx] if idx < len(_RMMSNORM_NAMES) else f"rmsnorm_{dim}"
```

`hc_pre` 的实现（`model.py:677`）同样含 `square().mean()`，因此它也会命中此模式，被赋名 `hc_pre_norm`（序号 0）。后续的 `attn_norm`、`q_norm` 等才是真正的 `RMSNorm` 模块。名字列表是按 Block.forward → Attention.forward → Compressor 的实际调用顺序排列的，调整 RMSNorm 命中顺序时需同步调整此列表。

---

### 5.4 模式 3：`new_empty` 连续段 → quant / sinkhorn（`tracer.py:272–306`）

fake_kernels 里，`act_quant` / `fp4_act_quant` 通过两个 `new_empty` 申请 `(y, s)` 输出缓冲，`hc_split_sinkhorn` 通过三个 `new_empty` 申请 `(pre, post, comb)`。`make_fx` 将这些 `new_empty` 调用保留在图中，成为识别量化/sinkhorn 的唯一指纹。

```python
# tracer.py:272–306
if op_name == "aten.new_empty.default":
    # 向前数连续的 new_empty 个数
    count, j = 0, i
    while j < len(nodes) and _get_aten_name(nodes[j]) == "aten.new_empty.default":
        count += 1
        j += 1
    if count >= 2:
        shapes = [_node_shape(nodes[i+k]) for k in range(count)]
        # 判断是 sinkhorn 还是 quant
        if count == 3 and len(shapes[2]) == 4 and shapes[2][-1] == shapes[2][-2]:
            # sinkhorn：第 3 个 empty 是 [B,S,hc,hc]（最后两维相等）
            hc = shapes[0][-1]
            B, S = shapes[0][0], shapes[0][1]
            groups.append({
                "name":    f"sinkhorn_hc{hc}",
                "op_type": OP_COMPUTE, "sub_type": "sinkhorn",
                "flops":   sinkhorn_flops(B*S, hc, 20),
                "nodes":   nodes[i:j],
            })
        else:
            # act_quant / fp4_act_quant：2 个 empty = (y, scale)
            y_shape = shapes[0]
            n = prod(y_shape)
            groups.append({
                "name":    f"quant_{y_shape[-1]}",
                "op_type": OP_QUANT, "sub_type": "fp8_quant",
                "flops":   quant_flops(n, 128),
                "nodes":   nodes[i:j],
            })
        i = j      # 一次性跳过所有 new_empty
        continue
```

**关键细节**：

* `new_empty` 必须**严格连续**（中间不能夹其它算子），否则计数停止。fake kernel 里 stub 确实只做 `new_empty`，不会插入中间算子，因此在 CPU trace 路径上这一点成立。
* sinkhorn 的判别条件 `shapes[2][-1] == shapes[2][-2]` 利用 `comb[B,S,hc,hc]` 方阵的唯一性，quant 的 `(y, s)` 形状最后一维绝不相等（y 是激活维，s 是 block 数）。
* `fp8_quant` 与 `fp4_quant` 在建模层统一归为 `OP_QUANT / "fp8_quant"`，dtype 留在 `shapes[0]` 的 `dtype` 字段，下游需精确区分时可查。

---

### 5.5 模式 4：RoPE 滑窗（`tracer.py:308–333`）

`apply_rotary_emb`（`model.py:232–244`）展开的节点序列：

```
view_as_complex   ←── 入口，触发滑窗
  _to_copy        (float 转换)
  view            (unflatten)
mul               (复数乘旋转因子)
  _conj           (inverse=True 时的共轭)
  clone
view_as_real      ←── 出口，收口
  flatten
  copy_
```

匹配代码：

```python
# tracer.py:308–333
if op_name == "aten.view_as_complex.default":
    end = i + 1
    while end < len(nodes):
        name = _get_aten_name(nodes[end])
        if name == "aten.view_as_real.default":
            end += 1
            break                          # 遇到出口，收口
        if name in ("aten.mul.Tensor", "aten.view.default",
                    "aten._conj.default", "aten.clone.default",
                    "aten._to_copy.default"):
            end += 1
            continue                       # 吸收中间节点
        break                              # 遇到非法节点，放弃
    if end > i + 2:                        # 至少含入口+mul+出口
        shape = _node_shape(node)
        n = prod(shape)
        groups.append({
            "name":    "rope",
            "op_type": OP_COMPUTE, "sub_type": "rope",
            "flops":   rope_flops(n),      # 6*n/2，复数乘每 pair 6 flops
            "nodes":   nodes[i:end],       # 含入口到出口
        })
        i = end
        continue
```

滑窗策略是**贪婪前向扫描**：从 `view_as_complex` 出发，只要下一个节点在白名单内就继续吸收，直到遇到 `view_as_real`（收口）或白名单外节点（放弃）。`end > i + 2` 保证至少消耗了 3 个节点（避免将孤立的 `view_as_complex` 误识别为 RoPE）。

一个 Block 里 RoPE 出现 3 次（`Attention.forward` 中 q/kv/o 各一次），都命中此模式，但 `seen_names` 会为后两次加 `_1`/`_2` 后缀。

---

### 5.6 模式 5：单节点计算算子（`tracer.py:335–359`）

```python
_SINGLE_OPS = {
    "aten.silu.default":     (OP_COMPUTE, "silu",         3),  # 3 flops/元素
    "aten._softmax.default": (OP_COMPUTE, "softmax",      3),
    "aten.softplus.default": (OP_COMPUTE, "softplus",     2),
    "aten.sqrt.default":     (OP_COMPUTE, "sqrt",         1),
    "aten.sigmoid.default":  (OP_COMPUTE, "sigmoid",      2),
    "aten.sigmoid.float":    (OP_COMPUTE, "sigmoid",      2),
    "aten.bincount.default": (OP_ROUTING, "expert_count", 0),   # 不计 FLOPs
    "aten.topk.default":     (OP_ROUTING, "topk",         0),
    "aten.clamp.default":    (OP_COMPUTE, "clamp",        1),
}
if op_name in _SINGLE_OPS:
    ot, st, flops_per_elem = _SINGLE_OPS[op_name]
    n = prod(_node_shape(node))
    groups.append({
        "name": st, "flops": n * flops_per_elem, ...
    })
    i += 1; continue
```

每个算子的 FLOPs 系数是固定的经验值（silu = 3 = exp+add+mul，sigmoid = 2 = exp+div，等）。`bincount`/`topk` 标记为 `OP_ROUTING`，FLOPs 不计入算力估算。

---

### 5.7 模式 6：开销算子直接跳过（`tracer.py:362–365`）

```python
_OVERHEAD_OPS = {
    "aten.view.default", "aten._unsafe_view.default", "aten.reshape.default",
    "aten.permute.default", "aten.t.default", "aten.transpose.int",
    "aten.unsqueeze.default", "aten.squeeze.default", "aten.expand.default",
    "aten.cat.default", "aten.slice.Tensor", "aten.split_with_sizes.default",
    "aten.repeat.default", "aten._to_copy.default", "aten.copy_.default",
    "aten.view_as_complex.default", "aten.view_as_real.default", "aten._conj.default",
    "aten.empty_like.default", "aten.new_empty.default", "aten.zeros_like.default",
    "aten.ones.default", "aten.scalar_tensor.default",
    "aten.arange.default", "aten.arange.start",
    "aten.alias.default", "aten.detach.default", "aten.clone.default",
    "aten.getitem", "aten.unbind.int", "aten.where.self",
    "aten.index.Tensor", "aten.index_put_.default",
    "aten.flatten.using_ints", "aten.unflatten.int",
    "aten.nonzero.default", "aten.floor_divide.default",
    "aten.gt.Tensor", "aten.ge.Tensor", "aten.eq.Scalar",
    "get_attr",
}
if op_name in _OVERHEAD_OPS:
    i += 1; continue    # 丢弃，不产生 group
```

注意 `view_as_complex`/`view_as_real`/`_conj` 同时出现在 `_OVERHEAD_OPS` 和 RoPE 白名单里——它们在 RoPE 滑窗模式命中时被"吸入"消耗，走不到 `_OVERHEAD_OPS` 这一行；只有 RoPE 模式放弃时才会到这里被静默丢弃。

---

### 5.8 模式匹配小结

```
nodes[i]
  ├─ mm/bmm/addmm/linear?  → GEMM（_make_gemm_op，(N,K)→name）
  ├─ pow + next3 = [mean, add, rsqrt]?  → RMSNorm（4节点→1，顺序命名）
  ├─ new_empty 连续段?
  │     ├─ count==3 且 shapes[2] 方阵?  → sinkhorn
  │     └─ count>=2?                    → quant
  ├─ view_as_complex?  → RoPE 滑窗（贪婪前向，至 view_as_real）
  ├─ _SINGLE_OPS?      → silu/softmax/topk 等（单节点）
  ├─ _OVERHEAD_OPS?    → 丢弃
  └─ 其它              → 原样分类保留
```

一遍线性扫描后，250–300 个 ATen 节点被压缩为 80–280 个高层 Operator，每个都带有 `op_type / sub_type / shape / dtype / flops / params`，成为 `ComputationGraph` 中的一个节点。

---

## 6. FLOPs / 内存 / 通信账本（`modeling/flops.py` + `modeling/forward.py`）

每个高层算子的 FLOPs 用解析公式给出（`flops.py:6–37`），不依赖 ATen 计数：

| 算子 | FLOPs 公式 | 解释 |
|---|---|---|
| `gemm` | `2·M·N·K` | 标准 GEMM |
| `rms_norm` | `4·n` | square + mean + rsqrt + scale，四次接触每元素 |
| `rope` | `6·n/2` | 复数乘法在每 pair 上做 6 flops |
| `quant`(fp8/fp4) | `3·n + n/block_size` | 每元素 absmax/div/clamp + 每块一次 scale |
| `sparse_attn` | `4·B·S·h·d·topk + 3·B·S·h·topk` | Q·KVᵀ 与 softmax·V 各 `2BShd·topk`，softmax `~3BSh·topk` |
| `swiglu` | `3·n` | silu(gate) + mul(up) |
| `sinkhorn` | `iters·4·n·hc²` | 每轮 row + col 两次归一，每元素被触 4 次 |

### 6.1 trace 维度与按 token 缩放

`forward.py:12` 固定 `_TRACE_B=2, _TRACE_S=128`（必须 ≤ window_size=128，避免 trace 进入 kv-cache 分支）。每个高层算子的 FLOPs 在 graph 拼装时按 `tokens_scale = (B*S) / (_TRACE_B*_TRACE_S)` 线性放大（`forward.py:31, 93`）：

```python
flops=int(op.flops * count * tokens_scale)
```

`count` 来自 `get_layer_representatives(config)`：61 个主层 + 1 个 MTP 共 5 类（`hash_hca / hash_csa / score_hca / score_csa / mtp_swa`），每类 trace 一次，按出现次数复制 FLOPs。

### 6.2 反向 ≈ 2× 前向

`backward.build_backward_graph()` 把每个 `Y = X·W` 拆成两个反向 GEMM (`grad_X = grad_Y · Wᵀ`, `grad_W = Xᵀ · grad_Y`)，因此整体反向 FLOPs ≈ 2× 正向。这是 trace 正确性的常用 sanity 不变量（见 `CLAUDE.md`）。

### 6.3 内存账本

`tensor_memory(shape, dtype)` 用 `DTYPE_SIZE` 表（`ops.py:6–18`）计算字节数；FP4 取 0.5 字节、E8M0/FP8 取 1 字节。每个 Operator 的 `memory_bytes` 仅记输出张量；中间 fragment 不计——这与 GPU 真 kernel 的"中间在 shared/register"语义一致。

### 6.4 通信算子的注入

`parallel.apply_parallel()` 不依赖 trace，而是在图构建后按 GEMM 名字判断：

* **column-parallel GEMM**：`wq_b / wo_a / indexer_wq_b / indexer_proj`（`parallel.py` 中的名字列表，匹配 `name == n` 或 `name.endswith("_" + n)`）；
* **row-parallel GEMM**：`wo_b`；
* PP 在 stage 边界插 `pp_send_*/pp_recv_*`（volume = `B·S·hc_mult·dim·2`）。

`ParallelHead.forward` 中的 `dist.all_gather`、`MoE` 中的 `dist.all_reduce` 在 trace 时被 fake dist 吃掉，`parallel.apply_parallel()` 视 TP/EP 数额外补出对应 `OP_COMM` 节点。

---

## 7. 一图汇总：融合算子端到端

```
                   ┌────────────────────────── 真实 kernel ──────────────────────────┐
                   │  act_quant  fp4_act_quant  fp8_gemm  fp4_gemm  sparse_attn      │
                   │                          hc_split_sinkhorn                      │
                   │            （TileLang JIT, in-kernel 流水/双累加/Hadamard）       │
                   └────────────────────────────────────────────────────────────────┘
                                                    │
inference/model.py                  use 'kernel' module
─────────────────────                          │
linear()       = act_quant + fp{8/4}_gemm      │  ← 总是成对调用
Compressor     = … + act_quant(inplace)        │
Attention      = … + sparse_attn               │
Block.hc_pre   = F.linear + sinkhorn + sum     │
                                                    │
                         install_fake_kernels()
                                                    ▼
                   ┌─────────────────── fake stubs (CPU/FakeTensor) ──────────────────┐
                   │  GEMM stub → torch.mm (留下 aten.mm.default)                     │
                   │  quant/sinkhorn stub → new_empty 链 (留下指纹)                   │
                   │  sparse_attn stub → empty_like (建模时不计 FLOPs)                │
                   │  fast_hadamard_transform → empty_like                            │
                   │  torch.distributed → no-op (world_size=1)                        │
                   └────────────────────────────────────────────────────────────────┘
                                                    │ make_fx + FakeTensorMode
                                                    ▼
                                ATen FX graph (~250–300 nodes / Block)
                                                    │ tracer._group_aten_nodes
                                                    ▼
                   ┌──────────────────── 高层 Operator (with FLOPs) ───────────────────┐
                   │ gemm(M,N,K)     (N,K)→ wq_a / wq_b / wkv / wo_a / wo_b / …       │
                   │ rms_norm        (pow→mean→add→rsqrt)                             │
                   │ rope            (view_as_complex … view_as_real)                 │
                   │ quant_<dim>     (new_empty×2)                                    │
                   │ sinkhorn_hc<hc> (new_empty×3, last square)                       │
                   │ silu/softmax/softplus/topk/bincount/swiglu …                     │
                   └────────────────────────────────────────────────────────────────┘
                                                    │ forward.build_forward_graph
                                                    │ + parallel.apply_parallel
                                                    │ + backward.build_backward_graph
                                                    ▼
                                    ComputationGraph (一阶段全模型图)
```

至此，`models/deepseek-v4-pro/` 下的"融合算子"在两个层面同时闭合：GPU 上 6 个 TileLang kernel 的真实融合行为，被 CPU 建模工具用 stub + 模式匹配等价地保留下来，既能在无 GPU 的环境里追踪图结构，又能与 `docs/deepseek_v4_kernel_analysis.md` 中给出的 per-op FLOPs 契约严格对齐。

## 参考

* `models/deepseek-v4-pro/inference/kernel.py` — 6 个 TileLang kernel
* `models/deepseek-v4-pro/inference/model.py` — kernel 调用模式（`linear` `Compressor` `Attention` `Block.hc_pre` 等）
* `models/deepseek-v4-pro/modeling/fake_kernels.py` — CPU 端的 fake stub
* `models/deepseek-v4-pro/modeling/tracer.py` — ATen → 高层 Operator 还原
* `models/deepseek-v4-pro/modeling/flops.py` — 解析 FLOPs 公式
* `models/deepseek-v4-pro/modeling/forward.py` — 整图组装与 `tokens_scale`
* `docs/deepseek_v4_kernel_analysis.md` — 6 kernel 的 per-op 详细分析（与本文互补）
* `docs/deepseek_v4_architecture.md` §9.1 — per-op FLOPs 契约
