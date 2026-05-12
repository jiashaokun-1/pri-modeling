# DeepSeek V4 Pro 扩容至 10T 参数量方案

## 背景

DeepSeek V4 Pro 当前规模为 **1.6T 总参数 / 49B 激活参数**。本文档:
1. 拆解当前配置对参数量的贡献
2. 列出每个 config 字段对总参/激活参的影响
3. 给出三种扩容到 ~10T 的方案,并配套生成对应的 `config.json` 文件

对应的三个 config 文件已写入:
- 方案 A: [`docs/config_10T_A.json`](config_10T_A.json) — 专家数主导
- 方案 B: [`docs/config_10T_B.json`](config_10T_B.json) — 宽-深-专家均衡(推荐)
- 方案 C: [`docs/config_10T_C.json`](config_10T_C.json) — 深度主导

每个 config 顶部的 `_meta` 块列出了相对 V4-Pro 的修改项;`modeling/config.py` 的加载器按显式键名读取,会忽略 `_meta`(注意 `inference/generate.py` 使用 `ModelArgs(**dict)` 加载,如果要走推理路径需先移除 `_meta` 字段)。

## 1. 参数量分布拆解(1.6T)

按当前 `config.json` 计算,**~97% 的参数都在 routed experts 上**:

| 模块 | 公式 | 当前值 | 参数量 | 占比 |
|------|------|--------|--------|------|
| Embedding | `vocab × dim` | 129280×7168 | 0.93B | 0.06% |
| Head | `vocab × dim` | 129280×7168 | 0.93B | 0.06% |
| Attention/层 | wq_a + wq_b + wkv + wo_a + wo_b | 见下 | ~241M | — |
| Attention(61 层) | ↑ × 61 | | ~14.7B | 0.9% |
| Compressor(61 层) | ~15M × 61(`ratio≠0`) | | ~0.9B | 0.06% |
| Indexer(30 层) | ~28M × 30(`ratio=4`) | | ~0.84B | 0.05% |
| Hyper-Connection | `(2+hc)·hc·hc·dim` × 双子块 × 61 | | ~0.08B | 0.005% |
| **Routed experts/层** | `E × 3 × dim × moe_inter` | 384×3×7168×3072 | **25.37B** | — |
| **Routed experts(61 层)** | ↑ × 61 | | **~1548B** | **97.4%** |
| Shared expert(61 层) | `1 × 3 × dim × moe_inter × 61` | | ~4.0B | 0.25% |
| MTP 块(≈1 个 layer) | | | ~25.7B | 1.6% |
| **合计** | | | **~1.59T** | ✓ |

Attention 单层细节:
- `wq_a`: `dim × q_lora_rank` = 7168×1536 = 11.0M
- `wq_b`: `q_lora_rank × n_heads × head_dim` = 1536×128×512 = 100.7M
- `wkv` (MQA 单头): `dim × head_dim` = 7168×512 = 3.67M
- `wo_a`: `o_groups × head_dim × o_lora_rank` = 16×512×1024 = 8.4M
- `wo_b`: `o_groups × o_lora_rank × dim` = 16×1024×7168 = 117.4M

激活参数 ≈ Attention(14.7B) + 6 个 routed expert(24.2B) + shared(4B) + 其它 ≈ 49B。

## 2. 各 config 字段对参数量的影响

| 字段 | 当前 | 含义 | 总参影响 | 激活参影响 |
|------|------|------|----------|------------|
| `vocab_size` | 129280 | 词表 | 线性(embed+head ≈ 1.86B) | 线性 |
| `dim` | 7168 | 隐藏维 | 线性(attn 多项+MoE 全部+embed/head) | 线性 |
| `n_layers` | 61 | 层数 | 线性(几乎全部 per-layer 项) | 线性 |
| `n_routed_experts` | 384 | 路由专家数 | **线性,主导项** | 几乎不变 |
| `n_activated_experts` | 6 | 激活专家数 | **0 影响** | 线性(主导激活) |
| `n_shared_experts` | 1 | 共享专家 | 线性(小) | 线性 |
| `moe_inter_dim` | 3072 | 专家中间维 | 线性(同主导项) | 线性 |
| `q_lora_rank` | 1536 | Q 低秩 | wq_a/wq_b 线性 | 同左 |
| `head_dim` | 512 | 单头维 | wq_b/wkv/wo_a 线性 | 同左 |
| `n_heads` | 128 | 注意力头数 | wq_b 线性 | 同左 |
| `o_groups` | 16 | O 分组 | wo_a/wo_b 线性 | 同左 |
| `o_lora_rank` | 1024 | O 低秩 | wo_a/wo_b 线性 | 同左 |
| `index_n_heads` | 64 | 索引头 | Indexer 线性 | 同左(仅 CSA 层) |
| `index_head_dim` | 128 | 索引头维 | Indexer 线性 | 同左 |
| `index_topk` | 1024 | 稀疏取数 | 0 影响参数 | 0 影响参数(仅 attn FLOPs) |
| `hc_mult` | 4 | HC 副本数 | 二次 `(2+hc)·hc·hc·dim`(极小) | 同左 |
| `n_hash_layers` | 3 | 前几层 hash | 0 影响 | 0 影响 |
| `compress_ratios` | list | 每层 KV 压缩比 | 0 影响参数(决定 CSA/HCA/SWA 分布) | 0 影响 |
| `rope_*`, `window_size`, `dtype` 等 | — | 训推策略 | 0 影响 | 0 影响 |

**结论**: 想扩参数量,真正起作用的旋钮只有 5 个 — `n_routed_experts`、`moe_inter_dim`、`n_layers`、`dim`、以及 Attention 低秩组(`q_lora_rank`/`head_dim`/`o_lora_rank`)。其中前 3 个是"杠杆";`dim` 改一动百;Attention 低秩参数无论怎么调,体量也就个位数 B。

## 3. 三种 1.6T → 10T 的扩容方案

需要 **6.25×** 总参数。主导项 `3·L·E·d·m` 必须把 `L·E·d·m` 的乘积放大 ~6×。下面三个方案按"激活成本"由低到高排。

### 方案 A: 专家数主导(激活成本最低)

| 参数 | 1.6T | 10T (A) | 倍数 |
|------|------|---------|------|
| `n_routed_experts` | 384 | **2048** | ×5.33 |
| `moe_inter_dim` | 3072 | **3584** | ×1.17 |
| `n_activated_experts` | 6 | **8** | ×1.33 |
| `dim` | 7168 | 7168 | — |
| `n_layers` | 61 | 61 | — |
| `q_lora_rank` | 1536 | 1536 | — |

- **总参**: `3·61·2048·7168·3584 ≈ 9.63T` routed + 其它 ≈ **~9.81T**
- **激活参**: routed 37.6B + shared 4.7B + attn 14.7B + 其它 ≈ **~61B**(×1.24)
- **优点**: 激活 FLOPs 仅 +35%,推理便宜;沿用 V3→V4-Pro 的演进路径(experts 暴涨、宽度微调);Attention 与 1.6T 完全一致,kernel/并行代码零改动。
- **缺点**: 2048 专家的 Top-8 路由稳定性需要验证;Gate 矩阵 `dim×E = 7168×2048` 比基线大 5.3×,要监控 routing collapse;`tid2eid`(hash 表)对 2048 出口的分布要重新设计。
- **EP 友好度**: 2048 / 64 = 32 专家/卡(EP=64),或 / 32 = 64/卡(EP=32),都好分。

### 方案 B: 宽-深-专家均衡(推荐起点)

| 参数 | 1.6T | 10T (B) | 倍数 |
|------|------|---------|------|
| `dim` | 7168 | **8192** | ×1.14 |
| `n_layers` | 61 | **96** | ×1.57 |
| `n_routed_experts` | 384 | **1024** | ×2.67 |
| `moe_inter_dim` | 3072 | **4096** | ×1.33 |
| `q_lora_rank` | 1536 | **2048** | ×1.33 |
| `n_heads` | 128 | **256** | ×2 |
| `n_activated_experts` | 6 | 6 | — |
| `head_dim` | 512 | 512 | — |

**总参分项核算**

| 项 | 公式 | 数值 |
|---|---|---|
| Routed experts | `3·L·E·d·m = 3·96·1024·8192·4096` | 9.90T |
| Per-layer attention | `wq_a + wq_b + wkv + wo_a + wo_b`,详见下 | 432.0M |
| → attention(97 层含 MTP) | `432.0M × 97` | 41.9B |
| Shared experts(97 层含 MTP) | `3·8192·4096 × 97` | 9.77B |
| Embedding + Head | `2 × 129280 × 8192` | 2.12B |
| Compressors / Indexers / HC | 见 §1 | ~3.5B |
| Routed MTP block | `3·1024·8192·4096` | 103.1B |
| **合计** | | **≈ 10.06T** |

per-layer attention 细分:
- `wq_a`: `8192 × 2048 = 16.78M`
- `wq_b`: `2048 × 256 × 512 = 268.43M` ← `n_heads=256` 的主要影响点
- `wkv`: `8192 × 512 = 4.19M`(MQA 单头,不受 `n_heads` 影响)
- `wo_a`: `16 × 512 × 1024 = 8.39M`(以 group 为粒度,与 `n_heads` 无关)
- `wo_b`: `16 × 1024 × 8192 = 134.22M`
- 合计 **432.0M/层**

**`n_heads` 128→256 增量推导**:
```
Δwq_b/层 = q_lora_rank × head_dim × Δn_heads
        = 2048 × 512 × 128 = 134.22M
Δ全模型  = 134.22M × (96 + 1 MTP) ≈ 13.02B
总参   : ~10.04T → ~10.05T (+0.13%,可视为持平)
```

- **激活参**: routed 58.0B + shared 9.77B + attn **41.9B**(原 28.9B + Δattn 13.0B,attention 全量激活) + 其它 ~3.5B ≈ **~113B**(×2.31,vs 1.6T 的 49B)
- **优点**: 各维度均匀放大,不在某一项走极端;`dim=8192` 是 128 的整倍,FP8/FP4 kernel tiling 友好;`n_layers=96` 因子分解友好,PP 可整除;routing 出口(1024)在 V3/V4 验证过的量级;`n_heads=256` 在 TP=8/16/32 下分别 32/16/8 头/卡,都整除。
- **缺点**: 改动面最大 — `compress_ratios` 要重铺到 97 项,PP/TP 切分要重设计,FLOPs/通信表都要重算。
- **`n_heads` 翻倍的非参数影响**:
  - `wq_b` GEMM 计算量翻倍(N: 65536 → 131072)
  - `sparse_attn` 计算量翻倍(Q tensor 形状 `[B,S,256,512]`)
  - KV cache 不变(MQA 仍是单头 KV;每个 KV head 现在被 256 个 query head 共享,带宽压力上升)
  - 256 头 / 16 group → 每 group 16 head 平均池化,池化方差略增,可能影响 wo_a 输入信号
- **训练时长**: 激活参 ×2.3,backward FLOPs ≈ 同比例;但 attention 段的计算占比明显抬升,长序列下尤为显著。

### 方案 C: 深度主导(reasoning 倾向)

| 参数 | 1.6T | 10T (C) | 倍数 |
|------|------|---------|------|
| `n_layers` | 61 | **192** | ×3.15 |
| `n_routed_experts` | 384 | **768** | ×2.0 |
| `moe_inter_dim` | 3072 | 3072 | — |
| `dim` | 7168 | 7168 | — |
| `n_activated_experts` | 6 | 6 | — |

- **总参**: `3·192·768·7168·3072 ≈ 9.74T` routed + 其它 ≈ **~9.86T** ✓
- **激活参**: routed 76B + shared 12.7B + attn 46.3B + 其它 ≈ **~142B**(×2.90)
- **优点**: 深度对长上下文 / chain-of-thought reasoning 有利;routing 表(768)和单专家尺寸都小,稳定性最好。
- **缺点**: 激活成本最高 — 每 token 要算 192 层 attention,长序列下 KV cache、Indexer top-k 都按层乘;PP=8/16 切分下每 stage 仍很厚;深度增加可能带来训练不稳定(梯度回传 192 层)。
- **训练时长**: 激活参 ×2.9,深度对应的训练 step time 也线性增长。

### 三方案对比

| 方案 | 总参 | 激活参 | 主要风险 | 建议场景 |
|------|------|--------|----------|----------|
| A 专家主导 | ~9.8T | ~61B | routing 稳定性 | 推理预算严控时 |
| **B 均衡(推荐)** | ~10.05T | ~113B | 工程改动面广,attn 计算翻倍 | 通用 baseline |
| C 深度主导 | ~9.9T | ~142B | 训练/推理算力 | reasoning 实验 |

## 4. 代码层联动改动

通用规则三方案都适用:

- [`inference/model.py`](../models/deepseek-v4-pro/inference/model.py) 不需要改 — 所有维度都从 `ModelArgs` 读取,经核查没有任何 `7168/3072/1536/61/384` 字面量。
- `compress_ratios` 规则:索引 0/1 = 128(HCA),索引 2 = 4(CSA),索引 3 起按奇/偶交替(奇→128, 偶→4),最后 1 项 = 0(MTP/SWA)。三个 config 已按此规则生成。
- [`docs/deepseek_v4_architecture.md`](deepseek_v4_architecture.md) §9.1 的 per-token FLOPs 表是 1.6T 的 ground-truth,扩容后需要重算(否则 backward ≈ 2× forward 的不变量自检会失效)。

### 4.1 方案 B 专项:细颗粒度改动清单

方案 B 改动的字段:`dim 7168→8192`、`q_lora_rank 1536→2048`、`moe_inter_dim 3072→4096`、`n_layers 61→96`、`n_routed_experts 384→1024`、`n_heads 128→256`、`compress_ratios 62→97`。这导致下列代码点必须联动修改(按必须性排序):

#### 🔴 必改 — 不改会产生错误命名/错误数字

**1. [`modeling/tracer.py:463-476`](../models/deepseek-v4-pro/modeling/tracer.py) — `_GEMM_NAME_MAP`**

这是把 ATen GEMM 节点的 `(N, K)` 形状映射回算子名的字典,字段全部硬编码。方案 B 下需要更新的条目:

| 原 `(N, K)` | 含义 | 新 `(N, K)` |
|---|---|---|
| `(1536, 7168)` | `wq_a` | `(2048, 8192)` |
| `(65536, 1536)` | `wq_b` | `(131072, 2048)`(N=`n_heads·head_dim`=256·512=131072) |
| `(512, 7168)` | `wkv` | `(512, 8192)` |
| `(7168, 16384)` | `wo_b` | `(8192, 16384)` |
| `(24, 28672)` | `hc_fn` | `(24, 32768)`(28672 = `hc_mult·dim` = 4·7168 → 4·8192) |
| `(384, 7168)` | `gate` | `(1024, 8192)` |
| `(3072, 7168)` | `expert_w` | `(4096, 8192)` |
| `(7168, 3072)` | `expert_w2` | `(8192, 4096)` |
| `(8192, 1536)` | `indexer_wq_b` | `(8192, 2048)`(N=index_n_heads·index_head_dim=64·128 不变) |
| `(64, 7168)` | `indexer_proj` | `(64, 8192)` |
| `(7168, 7168)` | `mtp_proj` | `(8192, 8192)` |

`(1024, 4096)` (wo_a) 不变,因为 `o_groups·o_lora_rank` 和 `o_groups·head_dim` 都没改。

不改的后果:`_name_gemm()` 找不到匹配会 fallback 到 `gemm_NxK`,功能不挂,但 Excel/summary 输出里所有 GEMM 都变成 `gemm_2048x8192` 这种通用名,无法按算子名做聚合分析。

**2. [`modeling/tracer.py:480-487`](../models/deepseek-v4-pro/modeling/tracer.py) — `_GEMM_SEQUENCES`**

同一形状在 block 内出现多次时按调用顺序消歧。方案 B 改动:

```python
_GEMM_SEQUENCES = {
    (512,  8192):  ["attn_wkv", "compress_wkv"],          # was (512, 7168)
    (1024, 8192):  ["compress_wkv_4", "compress_wgate"],  # was (1024, 7168)
    (256,  8192):  ["indexer_compress_wkv", "indexer_compress_wgate"],  # was (256, 7168)
    (4096, 8192):  ["expert_w1", "expert_w3"] * 1100 + ["shared_w1", "shared_w3"],  # was (3072, 7168), bump 400→1100
    (8192, 4096):  ["expert_w2"] * 1100 + ["shared_w2"],  # was (7168, 3072), bump 400→1100
}
```

`* 400` 的上界要拉到 `* 1100`,因为 routed experts 384→1024,跑满 capacity 时会触发 fallback 到 `expert_w3_400` 这种数字后缀名。注意 96 层 × 1024 专家 ≈ 98k 个 expert GEMM,只在 trace 单层时计数,所以 `* 1100` 已足够。

#### 🟡 建议改 — 不改不影响正确性,但留下隐患

**3. [`modeling/parallel.py:140`](../models/deepseek-v4-pro/modeling/parallel.py) — PP 通信 `hc_mult` 硬编码**

```python
hc_mult = 4  # from config   ← 注释承认是 config 项,但硬编码了
vol = B * S * hc_mult * dim * 2
```

方案 B 里 `hc_mult` 仍是 4,**不改也不会出错**。但代码风格隐患存在:应改为把 `ParallelConfig` 或 `dim, hc_mult` 一起传进 `_add_pp_comm_ops()`,或者在 `apply_parallel()` 调用处一并传入 `config.hc_mult`。

**4. [`modeling/tracer.py:548, 562`](../models/deepseek-v4-pro/modeling/tracer.py) — fake tensor 回退常量**

```python
fake_x = torch.empty(B, S, model.hc_mult, model.args.dim if hasattr(model, 'args') else 7168, ...)
```

回退分支 `7168` 只在 `model.args` 缺失时触发,实际运行不会走到。改为 `8192` 或干脆 `assert hasattr(model, 'args')` 都行。

#### 🟢 注释/文档级,看心情

**5. [`modeling/tracer.py:515-525`](../models/deepseek-v4-pro/modeling/tracer.py) — RMSNorm 命名表注释**

```python
"attn_norm",         # dim=7168    ← 应为 8192
"q_norm",            # dim=1536    ← 应为 2048
"ffn_norm",          # dim=7168    ← 应为 8192
```

`hc_pre_norm`/`hc_pre_norm_ffn` 注释为 `dim=28672`(=hc_mult·dim),方案 B 下变 32768。这些注释只是提示,RMSNorm 是按计数器命名的,代码逻辑不依赖。

#### ✅ 已验证无需改动

- [`modeling/config.py`](../models/deepseek-v4-pro/modeling/config.py) — 加载器完全参数化,只检查 `compress_ratios` 长度 = `n_layers + 1`(方案 B 已保证 97 项)。
- [`modeling/forward.py`](../models/deepseek-v4-pro/modeling/forward.py) — `dim`、`vocab`、`hc_mult` 全部从 config 读;`_TRACE_B=2, _TRACE_S=128` 与新 `dim` 无关,且 `window_size` 仍是 128,trace 边界条件不变。
- [`modeling/backward.py`](../models/deepseek-v4-pro/modeling/backward.py) — 纯结构性,镜像 forward,无形状假设。
- [`modeling/parallel.py`](../models/deepseek-v4-pro/modeling/parallel.py) `_is_column_parallel` / `_is_row_parallel` 白名单 — 用算子名匹配(`wq_b`、`wo_a`、`wo_b`、`indexer_wq_b`、`indexer_proj`),方案 B 没引入新算子名,沿用即可。
- [`modeling/serialize.py`](../models/deepseek-v4-pro/modeling/serialize.py) — Excel 输出按 op 数动态生成行;96 层 vs 61 层意味着 ~1.5× 行数,Excel 仍游刃有余。
- [`modeling/cli.py`](../models/deepseek-v4-pro/modeling/cli.py) — 参数全从 argparse / config 读;但 `--ep` 默认值 0(=tp)对 1024 专家仍合理,常用值建议设 `--ep 8/16/32/64`(1024 都能整除)。

### 4.2 跑通方案 B 的最小改动顺序

1. 把 `_GEMM_NAME_MAP` 和 `_GEMM_SEQUENCES` 改为按 `config` 动态构造 —— 推荐做法是把它们封进 `_build_gemm_naming(config)` 函数,在 `trace_block` 入口调用一次填充,这样 A/B/C 都通用。下面是参考实现骨架:

   ```python
   def _build_gemm_naming(c):
       d, q, m, n, hd, og, ol, idx_n, idx_d, E = (
           c.dim, c.q_lora_rank, c.moe_inter_dim, c.n_heads, c.head_dim,
           c.o_groups, c.o_lora_rank, c.index_n_heads, c.index_head_dim, c.n_routed_experts,
       )
       name_map = {
           (q, d): "wq_a",
           (n * hd, q): "wq_b",
           (hd, d): "wkv",
           (ol, hd * og // og): "wo_a",  # = (o_lora_rank, head_dim)
           (d, og * ol): "wo_b",
           ((2 + c.hc_mult) * c.hc_mult, c.hc_mult * d): "hc_fn",
           (E, d): "gate",
           (m, d): "expert_w",
           (d, m): "expert_w2",
           (idx_n * idx_d, q): "indexer_wq_b",
           (idx_n, d): "indexer_proj",
           (d, d): "mtp_proj",
       }
       seq = {
           (hd, d): ["attn_wkv", "compress_wkv"],
           (2 * hd, d): ["compress_wkv_4", "compress_wgate"],
           (idx_d * 2, d): ["indexer_compress_wkv", "indexer_compress_wgate"],
           (m, d): ["expert_w1", "expert_w3"] * (E + 100) + ["shared_w1", "shared_w3"],
           (d, m): ["expert_w2"] * (E + 100) + ["shared_w2"],
       }
       return name_map, seq
   ```

2. 重算 `docs/deepseek_v4_architecture.md` §9.1 的 per-token FLOPs 数字,可以直接用 `python -m modeling.cli --config inference/config_10T_B.json --batch-size 1 --seq-len 128 --output summary` 输出对账。
3. (可选)把 `parallel.py:140` 的 `hc_mult = 4` 改成读 config。

完成后,跑 `--output excel` 应该能得到与 1.6T 同样可读的算子名(`L0_wq_a` / `L_score_csa_expert_w1` 等),Excel 行数约 1.5×,体积 ~20MB 量级。

## 5. 验证建议

每个 config 都可以直接跑 `python -m modeling.cli --config <path> --output summary` 看:

1. **总参对账** — `Summary` 表的"params"列总和应落在 9.8T~10.0T 区间。
2. **激活对账** — 单 token 的激活参 = attn 全量 + shared 全量 + K/E × routed 全量,A/B/C 分别约为 61B/100B/142B。
3. **FLOPs 不变量** — `--direction both` 下 backward FLOPs ≈ 2× forward。如果偏差 > 10%,通常是某个 GEMM 的 M/N/K 在扩容后没正确更新。
4. **通信量** — 主要 AllReduce 的张量大小线性正比于 `dim`,方案 B 的 `dim` 增大 14%,通信也增 14%。

跑完 A/B/C 后对比 step time / 显存 / 通信,选最适合训练硬件预算的一个。
