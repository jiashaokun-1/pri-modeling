# DeepSeek V4 Pro 扩容至 10T 参数量方案

## 背景

DeepSeek V4 Pro 当前规模为 **1.6T 总参数 / 49B 激活参数**。本文档:
1. 拆解当前配置对参数量的贡献
2. 列出每个 config 字段对总参/激活参的影响
3. 给出三种扩容到 ~10T 的方案,并配套生成对应的 `config.json` 文件

对应的三个 config 文件已写入:
- 方案 A: [`models/deepseek-v4-pro/inference/config_10T_A.json`](../models/deepseek-v4-pro/inference/config_10T_A.json) — 专家数主导
- 方案 B: [`models/deepseek-v4-pro/inference/config_10T_B.json`](../models/deepseek-v4-pro/inference/config_10T_B.json) — 宽-深-专家均衡(推荐)
- 方案 C: [`models/deepseek-v4-pro/inference/config_10T_C.json`](../models/deepseek-v4-pro/inference/config_10T_C.json) — 深度主导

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
| `n_activated_experts` | 6 | 6 | — |
| `n_heads` | 128 | 128 | — |
| `head_dim` | 512 | 512 | — |

- **总参**: `3·96·1024·8192·4096 ≈ 9.90T` routed + 其它 ≈ **~10.04T** ✓
- **激活参**: routed 58B + shared 9.7B + attn 28.5B + 其它 ≈ **~100B**(×2.04)
- **优点**: 各维度均匀放大,不在某一项走极端;`dim=8192` 是 128 的整倍,FP8/FP4 kernel tiling 友好;`n_layers=96` 因子分解友好,PP 可整除;routing 出口(1024)在 V3/V4 验证过的量级。
- **缺点**: 改动面最大 — `compress_ratios` 要重铺到 97 项,PP/TP 切分要重设计,FLOPs/通信表都要重算。
- **训练时长**: 激活参 ×2,backward FLOPs ≈ 同比例,算力预算要相应放大。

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
| **B 均衡(推荐)** | ~10.0T | ~100B | 工程改动面广 | 通用 baseline |
| C 深度主导 | ~9.9T | ~142B | 训练/推理算力 | reasoning 实验 |

## 4. 代码层联动改动

如果要在这个仓库内跑性能建模,扩容后下列地方需要联动:

- [`inference/model.py`](../models/deepseek-v4-pro/inference/model.py) 里 `Transformer.get_layer_type(layer_id)` 依赖 `compress_ratios[layer_id]`,新层数下 list 必须铺到 `n_layers + 1` 项(含 MTP)。三个 config 已铺好。
- [`modeling/tracer.py`](../models/deepseek-v4-pro/modeling/tracer.py) 的 `_TRACE_B=2, _TRACE_S=128` 在新 `dim`、`head_dim`、`window_size` 下仍 ≤ window 即可继续工作。方案 B/C 改了 `dim`,要核实 fake tensor 内存承载。
- [`modeling/parallel.py`](../models/deepseek-v4-pro/modeling/parallel.py) 的列/行并行白名单不变,但 EP 分摊数 384→768/1024/2048 时 `--ep` 的常用值需重选;PP 切分对 `n_layers=96/192` 也要重算 bubble。
- [`docs/deepseek_v4_architecture.md`](deepseek_v4_architecture.md) §9.1 的 per-token FLOPs 表是当前 1.6T 的 ground-truth,扩容后需要为 10T 重算一份(否则 backward ≈ 2× forward 的不变量自检会失效)。
- `compress_ratios` 规则:索引 0/1 = 128(HCA),索引 2 = 4(CSA),索引 3 起按奇/偶交替(奇→128, 偶→4),最后 1 项 = 0(MTP/SWA)。三个 config 已按此规则生成。

## 5. 验证建议

每个 config 都可以直接跑 `python -m modeling.cli --config <path> --output summary` 看:

1. **总参对账** — `Summary` 表的"params"列总和应落在 9.8T~10.0T 区间。
2. **激活对账** — 单 token 的激活参 = attn 全量 + shared 全量 + K/E × routed 全量,A/B/C 分别约为 61B/100B/142B。
3. **FLOPs 不变量** — `--direction both` 下 backward FLOPs ≈ 2× forward。如果偏差 > 10%,通常是某个 GEMM 的 M/N/K 在扩容后没正确更新。
4. **通信量** — 主要 AllReduce 的张量大小线性正比于 `dim`,方案 B 的 `dim` 增大 14%,通信也增 14%。

跑完 A/B/C 后对比 step time / 显存 / 通信,选最适合训练硬件预算的一个。
