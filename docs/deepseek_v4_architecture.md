# DeepSeek V4 Pro 架构详解

## 1. 模型总览

| 属性 | V4-Pro | V4-Flash |
|------|--------|----------|
| 总参数量 | ~1.6T | ~284B |
| 激活参数量 | ~49B | ~13B |
| 层数 | 61 | 43 |
| 隐藏维度 (dim) | 7168 | 4096 |
| 词表大小 | 129280 | 129280 |
| 路由专家数 | 384 | 256 |
| 激活专家数 | 6 | 6 |
| 共享专家数 | 1 | 1 |
| MoE中间维度 | 3072 | 2048 |
| 注意力头数 | 128 | 64 |
| 头维度 | 512 | 256 |
| Q LoRA秩 | 1536 | 512 |
| O分组数 (o_groups) | 16 | 8 |
| O LoRA秩 | 1024 | 256 |
| Hyper-Connection倍数 | 4 | 4 |
| MTP块数 | 1 | 1 |

## 2. 核心创新点

### 2.1 Multi-head Latent Attention (MLA)
- **低秩Q投影**: `dim(7168) → q_lora_rank(1536) → n_heads×head_dim(128×512=65536)`
- **MQA KV**: 单头KV，`dim(7168) → head_dim(512)`，所有注意力头共享同一组KV
- **分组O投影**: 128头分为16组，每组做低秩投影 `head_dim(512) → o_lora_rank(1024) → dim(7168)`
- 相比V3的MLA，V4新增了分组O投影（o_groups），降低了O投影的计算量

### 2.2 Lightning Attention (稀疏注意力)
- **Indexer**: 学习式稀疏索引，通过FP4量化的QK评分选择top-k KV位置
  - 64个索引头，128维索引空间，index_topk=1024
  - 自带Compressor（含Hadamard旋转）构建索引KV
- **KV压缩**: 三种模式
  - SWA: ratio=0，纯滑动窗口（窗口大小128）
  - CSA: ratio=4，带重叠窗口的压缩稀疏注意力，使用Indexer
  - HCA: ratio=128，高压缩比注意力，使用简单索引
- **稀疏注意力核**: online softmax + attn_sink偏置，block大小64

### 2.3 Hyper-Connection (mHC)
- 维护 `hc_mult=4` 份隐藏状态副本，替代简单残差连接
- **hc_pre**: Sinkhorn归一化的加权求和，将4份副本归约为1份
- **hc_post**: 学习的后权重 + 组合矩阵，将1份扩展回4份
- Sinkhorn迭代次数: 20次
- 总参数开销: `(2 + hc_mult) × hc_mult × (hc_mult × dim)` = `24 × 28672` 每层每子块

### 2.4 Hash Routing
- 前3层使用 `token_id → expert` 查找表（`tid2eid`），路由完全确定
- 其余58层使用 SqrtSoftplus 评分 + bias 的Top-k路由
- 路由权重缩放: route_scale=2.5

### 2.5 Multi-Token Prediction (MTP)
- 1个MTP块，复用embed和head
- 输入: 下一token的embedding + 当前隐状态，经过RMSNorm + 线性投影后送入标准Block

## 3. 模型前向传播流程

```
输入 token_ids [B, S]
    │
    ▼
ParallelEmbedding (vocab分片, AllReduce)
    │  [B, S, dim=7168]
    ▼
expand → [B, S, hc_mult=4, dim=7168]
    │
    ▼
┌─────────────── ×61层 ────────────────┐
│ Block(layer_id):                       │
│   hc_pre (Sinkhorn) → [B,S,4,dim]→[B,S,dim] │
│   attn_norm (RMSNorm)                  │
│   Attention:                           │
│     wq_a: [B,S,dim]→[B,S,1536]       │
│     q_norm (RMSNorm)                   │
│     wq_b: [B,S,1536]→[B,S,128,512]   │
│     RoPE (64维)                        │
│     wkv: [B,S,dim]→[B,S,512]         │
│     kv_norm (RMSNorm)                  │
│     FP8仿真KV非RoPE维度               │
│     sparse_attn (window+compressed)    │
│     wo_a: einsum [B,S,16,1024]        │
│     wo_b: [B,S,16384]→[B,S,dim] + AllReduce │
│   hc_post → [B,S,dim]→[B,S,4,dim]    │
│   hc_pre (Sinkhorn)                    │
│   ffn_norm (RMSNorm)                   │
│   MoE:                                 │
│     Gate: [B,S,dim]→scores→top-6      │
│     6×Expert: w1+w3→SwiGLU→w2         │
│     AllReduce (EP)                     │
│     + shared_expert                    │
│   hc_post                              │
└───────────────────────────────────────┘
    │  [B, S, 4, dim]
    ▼
hc_head (Sigmoid加权归约) → [B, S, dim]
    │
    ▼
RMSNorm → ParallelHead (vocab分片, AllGather)
    │  logits [B, S, vocab_size]
    ▼
┌───── MTP(×1) ─────┐
│ embed(next_ids)    │
│ + h_proj(cur_h)    │
│ → Block → head    │
└────────────────────┘
```

## 4. 算子详细分解

### 4.1 Attention子层算子

| 算子 | 计算描述 | 输入维度 | 输出维度 | 数据类型 |
|------|----------|----------|----------|----------|
| wq_a | FP8 GEMM | [B,S,7168] | [B,S,1536] | FP8×BF16 |
| q_norm | RMSNorm | [B,S,1536] | [B,S,1536] | FP32计算 |
| wq_b | FP8 GEMM (ColParallel) | [B,S,1536] | [B,S,65536] | FP8×BF16 |
| RoPE(q) | 旋转位置编码 (64维) | [B,S,128,512] | [B,S,128,512] | BF16 |
| wkv | FP8 GEMM | [B,S,7168] | [B,S,512] | FP8×BF16 |
| kv_norm | RMSNorm | [B,S,512] | [B,S,512] | FP32计算 |
| FP8仿真 | act_quant(block=64) | [B,S,448] | [B,S,448] | BF16→FP8→BF16 |
| sparse_attn | 稀疏注意力核 | Q:[B,S,128,512], KV:[B,S,512] | [B,S,128,512] | BF16 |
| wo_a | einsum分组投影 | [B,S,16,512] | [B,S,16,1024] | BF16 |
| wo_b | BF16 GEMM (RowParallel) + AllReduce | [B,S,16384] | [B,S,7168] | BF16 |

### 4.2 MoE子层算子

| 算子 | 计算描述 | 输入维度 | 输出维度 | 数据类型 |
|------|----------|----------|----------|----------|
| Gate.score | FP32线性 | [B,S,7168] | [B,S,384] | FP32 |
| Gate.topk | Top-k选择 | [B,S,384] | [B,S,6] | FP32 |
| Expert.w1 | FP4 GEMM (per expert) | [T,7168] | [T,3072] | FP8×FP4 |
| Expert.w3 | FP4 GEMM (per expert) | [T,7168] | [T,3072] | FP8×FP4 |
| Expert.SwiGLU | silu(gate)*up + clamp(±10) | [T,3072] | [T,3072] | FP32 |
| Expert.w2 | FP4 GEMM (per expert) | [T,3072] | [T,7168] | FP8×FP4 |
| AllReduce | EP结果聚合 | [B,S,7168] | [B,S,7168] | FP32 |
| shared_expert | 同Expert但BF16权重 | [B,S,7168] | [B,S,7168] | FP8×BF16 |

> 注: T为每个expert分到的token数，总和为 B×S×6

### 4.3 Hyper-Connection算子

| 算子 | 计算描述 | 输入维度 | 输出维度 | 数据类型 |
|------|----------|----------|----------|----------|
| hc_fn线性 | FP32线性 | [B,S,4×7168=28672] | [B,S,24×28672] | FP32 |
| Sinkhorn | 20轮行列归一化 | [B,S,24,28672] | pre:[B,S,4], post:[B,S,4], comb:[B,S,4,4] | FP32 |
| hc_pre加权 | 加权求和 | [B,S,4,dim] | [B,S,dim] | FP32→BF16 |
| hc_post加权 | 加权求和+组合 | [B,S,dim],[B,S,4,dim] | [B,S,4,dim] | FP32→BF16 |

### 4.4 KV Compressor算子

| 算子 | 计算描述 | 输入维度 | 输出维度 | 数据类型 |
|------|----------|----------|----------|----------|
| wkv | FP32线性 | [B,S,7168] | [B,S,2×512] | FP32 |
| wgate | FP32线性 | [B,S,7168] | [B,S,2×512] | FP32 |
| softmax加权池化 | 按ratio分组加权求和 | [B,S,ratio,1024] | [B,S/ratio,1024] | FP32 |
| norm | RMSNorm | [B,S/ratio,512] | [B,S/ratio,512] | FP32 |
| RoPE | 旋转编码 | [B,S/ratio,64] | [B,S/ratio,64] | BF16 |
| FP8/FP4仿真 | 量化反量化 | [B,S/ratio,448/512] | [B,S/ratio,448/512] | BF16→FP8/FP4→BF16 |

### 4.5 Indexer算子

| 算子 | 计算描述 | 输入维度 | 输出维度 | 数据类型 |
|------|----------|----------|----------|----------|
| wq_b | FP8 GEMM (ColParallel) | [B,S,1536] | [B,S,8192] | FP8×BF16 |
| Hadamard旋转 | 快速Hadamard变换 | [B,S,64,128] | [B,S,64,128] | BF16 |
| FP4仿真 | 量化反量化 | [B,S,64,128] | [B,S,64,128] | BF16→FP4→BF16 |
| weights_proj | BF16线性 (ColParallel) | [B,S,7168] | [B,S,64] | BF16 |
| einsum评分 | Q×KV内积 | [B,S,64,128]×[B,T,128] | [B,S,64,T] | BF16 |
| topk | Top-k选择 | [B,S,T] | [B,S,1024] | FP32 |

> 注: Indexer自带一个Compressor (ratio=4, rotate=True, FP4量化)

## 5. 量化策略

### 5.1 整体方案

| 权重类型 | 存储格式 | 缩放格式 | 分块大小 | 说明 |
|----------|----------|----------|----------|------|
| Attention主权重 (wq_a, wq_b, wkv) | FP8 (E4M3) | UE8M0 | 128×128 | 标准FP8量化 |
| Expert权重 (w1, w2, w3) | FP4 (E2M1) | UE8M0 | 32 | 极低比特量化 |
| 共享Expert权重 | FP8 (E4M3) | UE8M0 | 128×128 | 同Attention |
| wo_a | BF16 | - | - | 分组低秩投影，BF16精度 |
| Embedding / Head | BF16/FP32 | - | - | 词表/输出层保持高精度 |
| Norm / Gate.bias | FP32 | - | - | 小参数，保持FP32精度 |
| Hyper-Connection | FP32 | - | - | 混合精度敏感 |

### 5.2 FP8量化 (act_quant)
- **激活值量化**: BF16→FP8(E4M3)，block_size=128
- **缩放因子**: UE8M0格式 (无偏移指数)，即 power-of-2 scale
- **MXFP模式**: round_scale=True时，scale强制为2的幂次
- **inplace模式**: 量化后立即反量化回BF16（QDQ仿真训练精度）
- **核实现**: tilelang JIT，32×128分块，共享内存+寄存器流水线

### 5.3 FP4量化 (fp4_act_quant / fp4_quant)
- **权重存储**: float4_e2m1fn_x2，每个byte存2个FP4值
- **缩放因子**: UE8M0格式，block_size=32
- **FP4范围**: [-6.0, 6.0]，查找表: {0, ±0.5, ±1, ±1.5, ±2, ±3, ±4, ±6}
- **Indexer激活**: 使用FP4仿真 (inplace=True)
- **核实现**: tilelang JIT，32×32分块

### 5.4 FP8 GEMM (fp8_gemm)
- **公式**: `C[M,N] = (A_fp8[M,K] × scale_a) × (B_fp8[N,K]^T × scale_b)`
- **A缩放**: [M, K//128]，每128个K元素一个scale
- **B缩放**: [N//128, K//128]，每128×128块一个scale
- **累积**: FP32累加器，先做FP8×FP8矩阵乘，再乘scale
- **流水线**: 4阶段，block_M=32, block_N=128, block_K=128
- **优化**: Swizzle布局提高L2 Cache利用率

### 5.5 FP4 GEMM (fp4_gemm)
- **公式**: `C[M,N] = (A_fp8[M,K] × scale_a) × (B_fp4[N,K]^T × scale_b)`
- **A缩放**: [M, K//128]，FP8激活每128个K元素一个scale
- **B缩放**: [N, K//32]，FP4权重每32个K元素一个scale
- **策略**: FP4→FP8 cast (通过FP32)，然后做FP8×FP8 GEMM，最后乘双scale
- **流水线**: 2阶段，block_M=32, block_N=128, block_K=32

### 5.6 FP4→FP8转换 (convert.py)
- 权重转换时可选将FP4(e2m1fn)转为FP8(e4m3fn)
- 按FP4 block_size=32分组，计算组内最大偏移量
- MAX_OFFSET_BITS=6 (保证 6.0×2^6=384 < FP8最大值448)
- 重缩放后的FP8权重 + FP8 scale存储

## 6. 并行策略

### 6.1 张量并行 (TP=8)

**列分片 (ColumnParallelLinear)** — 按输出维度切分:
- wq_b: [1536 → 128×512], 每卡 [1536 → 16×512]
- Indexer.wq_b: [1536 → 64×128], 每卡 [1536 → 8×128]
- Indexer.weights_proj: [7168 → 64], 每卡 [7168 → 8]
- wo_a: [128×512/16 → 16×1024], 每卡 [16×512/16 → 2×1024] = [512 → 2048]

**行分片 (RowParallelLinear)** — 按输入维度切分 + AllReduce:
- wo_b: [16×1024=16384 → 7168], 每卡 [2048 → 7168] + AllReduce

**词表分片 (ParallelEmbedding / ParallelHead)**:
- Embedding: 129280/8 = 16160词/卡，AllReduce合并
- Head: 129280/8 = 16160词/卡，AllGather合并logits

### 6.2 专家并行 (EP=8)

- 384专家 / 8卡 = 48专家/卡
- 每个expert的w1/w2/w3权重独立存储，按卡分片
- 前向: Gate选择top-6后，各卡处理本地expert，AllReduce汇总

### 6.3 MegaMoE融合核 (DeepGEMM PR#304)

单核融合:
```
EP Dispatch → FP8×FP4 GEMM(w1) → SwiGLU → FP8×FP4 GEMM(w2) → EP Gather
```
- NVLink通信与计算重叠
- 消除了6次独立GEMM调度的开销
- 适用于batch推理场景

## 7. 通信模式

| 通信操作 | 位置 | 数据量 (per card) | 触发条件 |
|----------|------|-------------------|----------|
| AllReduce | ParallelEmbedding | [B,S,7168]×FP32 | TP>1 |
| AllReduce | wo_b输出 | [B,S,7168]×FP32 | TP>1 |
| AllReduce | MoE专家结果 | [B,S,7168]×FP32 | EP>1 |
| AllReduce | Indexer评分 | [B,S,1024]×FP32 | TP>1 |
| AllGather | ParallelHead logits | [B,S,16160]×FP32 | TP>1 |

> 注: 在训练场景下，backward pass会产生额外的通信（AllReduce for gradient sync, All2All for EP gradient dispatch/gather）

## 8. 各层KV压缩配置

V4-Pro共61层，compress_ratios按层ID分配:

| 层范围 | 压缩比 | 模式 | Indexer |
|--------|--------|------|---------|
| Layer 0-1 | 128 | HCA | 无 (get_compress_topk_idxs) |
| Layer 2 | 4 | CSA | 有 (learned Indexer) |
| Layer 3 | 128 | HCA | 无 |
| Layer 4, 6, 8, ..., 58 | 4 | CSA | 有 |
| Layer 5, 7, 9, ..., 59 | 128 | HCA | 无 |
| Layer 60 | 0 | SWA | 无 (纯滑动窗口) |

规律: Layer 2开始交替4/128，最后一层为0（纯SWA）

## 9. 性能建模关键参数

### 9.1 计算量 (FLOPs) 估算要素

每Token每层的计算量 (不含通信):

**Attention:**
- wq_a: 2 × 7168 × 1536 = 22.0M
- wq_b: 2 × 1536 × 65536 = 201.3M
- wkv: 2 × 7168 × 512 = 7.3M
- sparse_attn: 2 × topk_tokens × 512 × 128 (视序列长度动态变化)
- wo_a (einsum): 2 × 512 × 1024 × 16 = 16.8M
- wo_b: 2 × 16384 × 7168 = 234.9M
- Attention小计: ~482M FLOPs/token

**MoE (per token, 6 experts activated):**
- Gate: 2 × 7168 × 384 = 5.5M
- 6×(w1+w3): 2 × 2 × 6 × 7168 × 3072 = 530.8M
- 6×(SwiGLU): 6 × 3072 ≈ 18K
- 6×(w2): 2 × 6 × 3072 × 7168 = 265.4M
- shared_expert(w1+w3+w2): 2 × 2 × 7168 × 3072 + 2 × 3072 × 7168 = 132.7M
- MoE小计: ~934M FLOPs/token

**Hyper-Connection (每层2次):**
- hc_fn线性: 2 × 2 × 28672 × 688128 ≈ 极大，需实际分析
- Sinkhorn: 20轮 × 4×4矩阵归一化 ≈ 极小

**单层总计**: ~1.4G FLOPs/token (不含HC和量化开销)
**61层总计**: ~86G FLOPs/token (前向)

**训练乘数**: Forward=1×, Backward≈2×, 总计 ≈ 3× Forward ≈ 258G FLOPs/token

### 9.2 内存占用估算

- Embedding: 129280 × 7168 × 2B (BF16) = 1.86GB
- Attention per layer:
  - wq_a: 7168×1536, FP8 ≈ 11MB
  - wq_b: 1536×65536, FP8 ≈ 96MB
  - wkv: 7168×512, FP8 ≈ 3.5MB
  - wo_a: 4096×16384, BF16 ≈ 128MB
  - wo_b: 16384×7168, FP8 ≈ 110MB
  - norms + attn_sink ≈ 0.1MB
  - 小计 ≈ 350MB/层
- MoE per layer:
  - 384 experts × (7168×3072 + 3072×7168 + 7168×3072) × 0.5B (FP4) ≈ 384 × 66MB = 25.3GB
  - shared_expert × 3 × 7168×3072 × 1B (FP8) ≈ 198MB
  - Gate: 384×7168 × 4B (FP32) ≈ 11MB
  - 小计 ≈ 25.5GB/层
- 61层 Attention: 61 × 350MB ≈ 21.4GB
- 61层 MoE: 61 × 25.5GB ≈ 1.56TB
- Head: 129280×7168×4B (FP32) ≈ 3.72GB
- **总权重 ≈ 1.59TB** (与~1.6T参数量吻合)
- KV Cache per token: 512 × 2B = 1KB (MQA单头KV)

### 9.3 通信量估算 (per token per layer, TP=8)

| 操作 | 通信量 | 频率 |
|------|--------|------|
| Embedding AllReduce | 7168 × 4B = 28KB | 1次/序列 |
| wo_b AllReduce | 7168 × 4B = 28KB | 每层 |
| MoE AllReduce | 7168 × 4B = 28KB | 每层 |
| Indexer AllReduce | ~1024 × 4B ≈ 4KB | ~29层(有Indexer的层) |
| Head AllGather | 129280 × 4B ≈ 508KB | 1次/序列 |

## 10. 与V3的关键差异

| 特性 | V3 | V4 |
|------|----|----|
| 注意力机制 | MLA | MLA + 分组O投影 |
| 残差连接 | 标准残差 | Hyper-Connection (mHC) |
| 稀疏注意力 | 无 | Lightning Indexer |
| KV压缩 | 无 | SWA/CSA/HCA三级压缩 |
| 专家路由 | Top-K Score | Hash(前3层) + Top-K Score |
| Expert量化 | 无明确FP4 | FP4权重 + UE8M0缩放 |
| MoE融合 | 分立GEMM | MegaMoE单核融合 |
| O投影 | 直接投影 | 分组低秩(wo_a+wo_b) |
| SwiGLU | 标准 | 带clamp限制(swiglu_limit=10) |
