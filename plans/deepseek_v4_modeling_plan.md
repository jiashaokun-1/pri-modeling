# DeepSeek V4 性能建模工具 — 实现计划

## 项目背景与目标

**背景**: 大模型（如DeepSeek V4）在不同硬件（H100、Ascend 910）上训练时，需要精确的算子级性能建模。核心需求是得到模型在指定并行策略下的完整计算图，包含每个算子的shape、dtype、FLOPs、通信量。

**目标**: 构建一个Python CLI工具，输入模型配置和并行参数(tp/dp/pp)，输出去重后的典型层在forward/backward阶段的算子序列和计算图。

## 去重后的层类型

61个主层 + 1个MTP块，去重后共5种典型层:

| 类型 | 层ID | 数量 | 路由 | KV压缩 | Indexer |
|------|------|------|------|--------|---------|
| hash_hca | 0, 1 | 2 | hash | ratio=128 | 无 |
| hash_csa | 2 | 1 | hash | ratio=4 | 有 |
| score_hca | 3,5,...,59 | 29 | score | ratio=128 | 无 |
| score_csa | 4,6,...,60 | 29 | score | ratio=4 | 有 |
| mtp_swa | MTP | 1 | score | ratio=0 | 无 |

## 目录结构

```
models/deepseek-v4-pro/
├── inference/          # 已有: 推理源码 (只读参考)
│   ├── config.json
│   ├── model.py
│   └── kernel.py
└── modeling/           # 新建: 建模工具
    ├── __init__.py
    ├── cli.py          # CLI入口
    ├── config.py       # 模型配置加载
    ├── ops.py          # Operator + TensorShape 数据类
    ├── graph.py        # ComputationGraph (DAG)
    ├── shapes.py       # Shape计算 (含并行后的shape)
    ├── flops.py        # FLOPs/内存开销模型
    ├── layers.py       # 5种典型层算子序列生成
    ├── forward.py      # Forward完整计算图
    ├── backward.py     # Backward计算图 (镜像forward)
    ├── parallel.py     # TP/DP/PP/EP并行策略应用
    └── serialize.py    # 输出格式化 (text/json/summary)
```

## CLI接口

```bash
python -m modeling.cli \
    --config ../inference/config.json \
    --batch-size 4 --seq-len 4096 \
    --tp 8 --dp 1 --pp 1 \
    --direction forward \
    --layer-type all \
    --output text
```

参数说明:
- `--config`: 模型config.json路径
- `--batch-size`, `--seq-len`: 输入维度
- `--tp/dp/pp`: 并行策略
- `--direction`: `forward` | `backward` | `both`
- `--layer-type`: `all` | `hash_hca` | `hash_csa` | `score_hca` | `score_csa` | `mtp_swa`
- `--output`: `text`(对齐表格) | `json`(完整序列化) | `summary`(汇总统计)

## 核心数据结构

### Operator (ops.py)
```python
@dataclass
class Operator:
    name: str           # 唯一名称 如 "L4_attn_wq_a"
    op_type: str        # compute/norm/quant/comm/attention/routing/embed/control
    sub_type: str       # fp8_gemm/fp4_gemm/rms_norm/all_reduce/sparse_attn/...
    inputs: list[dict]  # [{"name":"hidden", "shape":[B,S,dim], "dtype":"bf16"}]
    outputs: list[dict]
    flops: int
    memory_bytes: int
    params: dict        # {"in_features":7168, "out_features":1536, ...}
    deps: list[str]     # 依赖的前驱算子名
```

### ComputationGraph (graph.py)
```python
class ComputationGraph:
    ops: OrderedDict[str, Operator]
    def add_op(op) -> None
    def topological_order() -> list[Operator]
    def validate() -> list[str]   # 检查循环依赖、缺失前驱
    def total_flops() -> int
    def to_text_table() -> str
    def to_json() -> dict
```

## 实现步骤

### Step 1: 基础设施 (ops.py, graph.py, shapes.py, flops.py, config.py)

**config.py**: 从config.json加载`ModelConfig`，包含dim=7168, n_heads=128, compress_ratios等所有参数。提供`get_layer_type(layer_id)`方法返回5种类型之一。

**shapes.py**: `ShapeContext(B, S, config, tp=1, ep=1)`类，为每个算子计算input/output shape:
- `hidden()` → `(B, S, 7168)`
- `q_after_wq_a()` → `(B, S, 1536)`
- `q_after_wq_b()` → `(B, S, 128//tp, 512)` (TP影响)
- `kv()` → `(B, S, 512)`
- `wo_a_output()` → `(B, S, 16//tp, 1024)`
- `expert_input(n_tokens)` → `(T, 7168)`
- 等，覆盖模型中所有中间tensor

**flops.py**: 开销模型函数:
- `gemm_flops(M,N,K) = 2*M*N*K`
- `rmsnorm_flops(n) = 4*n`
- `sparse_attn_flops(B,S,h,d,topk) = 2*B*S*h*d*topk`
- `comm_bytes(shape) = shape.num_elements * dtype_size`
- 等等

**验收条件**:
- [ ] config.py能正确加载config.json并识别5种层类型
- [ ] shapes.py在TP=1和TP=8时输出正确的shape (对照docs/deepseek_v4_architecture.md §4.1表格)
- [ ] flops.py计算的wq_a FLOPs = 2×7168×1536 = 22.0M (per token)
- [ ] graph.py能构建简单3节点图，topological_sort正确，validate无报错

### Step 2: 典型层算子序列生成 (layers.py)

按5种层类型，分别生成forward的算子序列。核心的共享子序列:

**Attention子序列** (所有层类型共享的骨架):
```
1. hc_pre_flatten    [B,S,4,dim]→[B,S,4*dim]     control
2. hc_pre_rms_norm   inline RMSNorm               norm
3. hc_fn_linear      FP32线性 [4*dim]→[24*4*dim]  compute
4. sinkhorn          20轮行列归一化                compute
5. hc_pre_weighted   加权求和 [B,S,4,dim]→[B,S,dim] control
6. attn_norm         RMSNorm                       norm
7. wq_a              FP8 GEMM [dim→q_lora_rank]   compute
8. q_norm            RMSNorm                       norm
9. wq_b              FP8 GEMM ColParallel          compute
10. q_rms_norm       inline RMSNorm                norm
11. rope_q           旋转位置编码                   compute
12. wkv              FP8 GEMM [dim→head_dim]       compute
13. kv_norm          RMSNorm                       norm
14. rope_kv          旋转位置编码                   compute
15. fp8_simulate_kv  FP8量化反量化(block=64)        quant
16. window_topk      滑动窗口索引                   control
--- 条件分支 (ratio=4时插入Indexer, ratio>0时插入Compressor) ---
17. sparse_attn      稀疏注意力核                   attention
18. rope_inv_output  反旋转                         compute
19. wo_a_einsum      分组低秩投影                   compute
20. wo_b             BF16 GEMM RowParallel          compute
21. [AllReduce]      wo_b结果聚合                   comm  (TP>1时)
22. hc_post          加权组合 [B,S,dim]→[B,S,4,dim] control
```

**Indexer子序列** (仅ratio=4的层):
```
17a. indexer_wq_b        FP8 GEMM ColParallel
17b. indexer_rope_q      RoPE
17c. indexer_hadamard    Hadamard旋转
17d. indexer_fp4_quant   FP4量化反量化
17e. indexer_compressor  自带Compressor(ratio=4, rotate=True, FP4)
17f. indexer_weights_proj BF16线性 ColParallel
17g. indexer_einsum      Q×KV评分
17h. [AllReduce]         index_score聚合 (TP>1时)
17i. indexer_topk        Top-1024选择
```

**Compressor子序列** (ratio>0的层):
```
14a. compress_wkv    FP32线性
14b. compress_wgate  FP32线性
14c. softmax_pooling 加权池化 [ratio]→[1]
14d. compress_norm   RMSNorm
14e. compress_rope   RoPE
14f. compress_quant  FP8/FP4量化 (Indexer的compressor用FP4)
```

**MoE子序列** (所有层共享):
```
23. hc_pre (ffn half)
24. ffn_norm
25. gate_score         FP32线性 [dim→n_routed_experts]
26. score_func         sqrtsoftplus激活
27. [hash_lookup 或 topk]  路由选择
28. expert_w1 (×6)     FP4 GEMM [dim→inter_dim]
29. expert_w3 (×6)     FP4 GEMM [dim→inter_dim]
30. swiglu (×6)        silu(gate)*up + clamp(±10)
31. expert_w2 (×6)     FP4 GEMM [inter_dim→dim]
32. [AllReduce]        EP结果聚合 (EP>1时)
33. shared_w1+w3       FP8/BF16 GEMM
34. shared_swiglu
35. shared_w2
36. hc_post (ffn half)
```

**验收条件**:
- [ ] score_csa层(最复杂)生成约40+个算子，覆盖完整attention+indexer+moe序列
- [ ] score_swa层(MTP)无Indexer和Compressor，算子数最少
- [ ] 每个算子的input/output shape与docs/中表格一致
- [ ] graph.validate()无循环依赖和缺失前驱

### Step 3: Forward完整图 + Embedding/Head (forward.py)

```
build_forward_graph(config, B, S) → ComputationGraph
  ├── embed_lookup     ParallelEmbedding [B,S]→[B,S,dim]
  ├── embed_allreduce  (TP>1时)
  ├── hc_expand        [B,S,dim]→[B,S,4,dim]
  ├── 5种典型层 × 1个代表 (各自带layer_type和count元数据)
  ├── hc_head          Sigmoid加权 [B,S,4,dim]→[B,S,dim]
  ├── final_norm       RMSNorm
  ├── head_linear      ParallelHead [B,S,dim]→[B,S,vocab/tp]
  └── head_allgather   (TP>1时)
```

**验收条件**:
- [ ] 单层FLOPs ≈ 1.4G FLOPs/token (对照架构文档§9.1)
- [ ] 61层总forward FLOPs ≈ 86G FLOPs/token
- [ ] 包含Embedding和Head算子

### Step 4: Backward计算图 (backward.py)

对forward图中的每个算子，生成对应的backward算子:

| Forward算子 | Backward规则 | 数量 |
|---|---|---|
| GEMM (Y=X@W) | grad_X=grad_Y@W^T + grad_W=X^T@grad_Y | 2个backward GEMM |
| RMSNorm | element-wise梯度 | 1个 |
| AllReduce | AllReduce (identity in backward) | 1个 |
| AllGather | ReduceScatter | 1个 |
| FP8/FP4 Quant | straight-through (identity) | 1个 |
| sparse_attn | ~2× forward FLOPs | 1个 |
| SwiGLU | silu'(g)*up*grad + silu(g)*grad_up | 1个 |
| Sinkhorn | 线性化近似梯度 | 1个 |
| Topk/Hash路由 | straight-through (权重梯度) | 1个 |
| RowParallel | → ColParallel (互换维度切分方向) | - |
| ColParallel | → RowParallel (互换维度切分方向) | - |

Backward图按forward的反向拓扑序生成。

**验收条件**:
- [ ] 每个forward GEMM产生2个backward GEMM (grad_input + grad_weight)
- [ ] backward总FLOPs ≈ 2× forward总FLOPs ≈ 172G FLOPs/token
- [ ] AllGather在backward中变为ReduceScatter

### Step 5: 并行策略应用 (parallel.py)

输入: forward/backward图 + ParallelConfig(tp, dp, pp, ep)

**TP对shape的影响**:

| 算子 | 原始shape (TP=1) | TP=8后shape | 新增通信 |
|---|---|---|---|
| wq_b (ColParallel) | out=[128×512=65536] | out=[16×512=8192] | 无 |
| wo_a (ColParallel) | out=[16×1024=16384] | out=[2×1024=2048] | 无 |
| wo_b (RowParallel) | in=[16384] | in=[2048] | AllReduce |
| Embedding | vocab=[129280] | vocab=[16160] | AllReduce |
| Head | vocab=[129280] | vocab=[16160] | AllGather |
| Indexer.wq_b | out=[64×128=8192] | out=[8×128=1024] | 无 |
| Indexer.weights_proj | out=[64] | out=[8] | 无 |
| Indexer.score | — | — | AllReduce |
| MoE experts | 384个 | 48个/rank | AllReduce |

**EP对MoE的影响**: n_routed_experts/ep个expert/rank，AllReduce聚合expert输出

**PP对层的影响**: 61层分pp个stage，stage边界插入Send/Recv

**DP对backward的影响**: backward结束后插入gradient AllReduce

实现方式: 遍历图中所有算子，按规则修改shape和插入通信算子:
1. 识别parallel类型(通过算子名或params中的标记)
2. 除以tp修改shape
3. 在对应位置插入comm算子(AllReduce/AllGather/ReduceScatter/Send/Recv)
4. 更新依赖边

**验收条件**:
- [ ] TP=8时wo_b输出shape不变(因为RowParallel后AllReduce恢复完整维度)，但权重shape=[2048,7168]
- [ ] TP=8时wq_b输出shape=[B,S,8192]，无通信算子
- [ ] EP=8时MoE的AllReduce插入在expert输出之后、shared_expert之前
- [ ] PP=2时在Layer 30/31之间插入Send+Recv
- [ ] DP=4时backward末尾插入gradient AllReduce

### Step 6: 输出与CLI (serialize.py, cli.py)

**text输出格式**:
```
=== DeepSeek V4 Pro Computation Graph ===
Config: B=4, S=4096, TP=8, DP=1, PP=1, EP=8
Direction: forward

--- Layer Type: score_csa (×29 layers, representatives: [4, 6, 8, ...]) ---
| #  | Name               | Type     | Sub-Type      | Input Shape      | Output Shape     | Dtype | FLOPs   | Mem(KB) | Deps              |
|----|--------------------|----------|---------------|------------------|------------------|-------|---------|---------|--------------------|
| 0  | L4_hc_pre_flatten  | control  | reshape       | [4,4096,4,7168]  | [4,4096,28672]   | bf16  | 0       | 896     | -                  |
| 1  | L4_hc_pre_rms_norm | norm     | rms_norm      | [4,4096,28672]   | [4,4096,28672]   | fp32  | 1.4M    | 3584    | L4_hc_pre_flatten  |
| ...                                                                                    |
| 21 | L4_wo_b_allreduce  | comm     | all_reduce    | [4,4096,7168]    | [4,4096,7168]    | fp32  | 0       | 112     | L4_wo_b            |
| ...                                                                                    |

--- Summary ---
Total FLOPs: 86.2G per token (forward)
Total Memory: ...
Communication: 5 × AllReduce, 1 × AllGather per layer
Comm Volume: 28KB/token/layer (AllReduce) + 508KB/token (AllGather)
```

**json输出**: 完整的图结构序列化，包含所有算子的详细信息。

**summary输出**: 汇总统计 — 总FLOPs、总内存、通信总量、各类型算子计数。

**验收条件**:
- [ ] `python -m modeling.cli --config ../inference/config.json --tp 8 --output text` 正常输出
- [ ] text输出中shape数值与架构文档一致
- [ ] json输出可通过`json.loads()`解析
- [ ] summary中的总FLOPs与手工估算吻合

### Step 7: 端到端验证

- [ ] 运行完整pipeline: config→forward→parallel(tp=8)→text输出
- [ ] 对照docs/deepseek_v4_architecture.md §9.1-9.3验证FLOPs/内存/通信量
- [ ] 验证backward中每个forward GEMM都有对应的2个backward GEMM
- [ ] 验证PP=4时的stage划分和Send/Recv位置

## 关键参考文件

| 文件 | 用途 |
|------|------|
| `models/deepseek-v4-pro/inference/config.json` | 模型参数、compress_ratios数组 |
| `models/deepseek-v4-pro/inference/model.py` | 算子序列的权威参考、并行分片逻辑 |
| `models/deepseek-v4-pro/inference/kernel.py` | 核函数参数(block_size, pipeline stages) |
| `docs/deepseek_v4_architecture.md` | shape表格(§4)、FLOPs估算(§9)、通信量(§9.3) |
| `docs/deepseek_v4_kernel_analysis.md` | 核函数算法细节、FLOPs模型 |
