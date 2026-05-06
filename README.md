# DeepSeek V4 Pro Performance Modeling

基于 `torch.fx + FakeTensor` 的算子级性能建模工具。在纯 CPU 环境下自动追踪模型，生成 forward/backward 阶段的完整计算图，包含每个算子的 shape、dtype、FLOPs 和通信量。

## 架构概览

DeepSeek V4 Pro (1.6T 参数, 49B 激活参数) 的关键架构特征:

| 属性 | 值 |
|------|-----|
| 层数 | 61 + 1 MTP |
| 隐藏维度 (dim) | 7168 |
| 词表大小 | 129,280 |
| 注意力头数 / 头维度 | 128 / 512 |
| Q LoRA 秩 / O LoRA 秩 | 1536 / 1024 |
| 路由专家 / 激活专家 | 384 / 6 |
| MoE 中间维度 | 3,072 |
| Hyper-Connection 倍数 | 4 |
| KV 压缩模式 | HCA (ratio=128), CSA (ratio=4), SWA (ratio=0) |

### 核心创新

- **Multi-head Latent Attention (MLA)**: 低秩 Q 投影 (7168→1536→65536)，单头 KV (7168→512)，分组 O 投影 (16 组)
- **Lightning Attention**: Indexer 学习式稀疏索引 (ratio=4 层)，高压缩比 KV (ratio=128 层)
- **Hyper-Connection (mHC)**: 4 份隐藏状态副本，Sinkhorn 归一化加权，替代残差连接
- **Hash Routing**: 前 3 层用 token_id→expert 查找表，后 58 层用 SqrtSoftplus+Top-k
- **FP4 Expert Weights**: 路由专家权重 FP4 量化，FP8 激活量化

### 层类型去重

61 层 + 1 MTP 块去重为 5 种典型层:

| 类型 | 层数 | 路由方式 | KV压缩 | 特殊组件 | FLOPs/token |
|------|------|----------|--------|----------|-------------|
| hash_hca | 2 (0,1) | Hash | ratio=128 | Compressor | 1,415M |
| hash_csa | 1 (2) | Hash | ratio=4 | Compressor + Indexer | 1,463M |
| score_hca | 29 | Score | ratio=128 | Compressor | 1,415M |
| score_csa | 29 | Score | ratio=4 | Compressor + Indexer | 1,463M |
| mtp_swa | 1 (MTP) | Score | ratio=0 | e_proj + h_proj | 1,930M |

61 层 forward 总计: **~87.8G FLOPs/token** (含 MTP: ~89.7G)，backward: **~2x forward**。

## 快速开始

### 依赖

```
torch >= 2.1
openpyxl >= 3.1   # 仅 --output excel 需要
```

无需 GPU，无需 tilelang，无需 fast_hadamard_transform。

### 基本用法

```bash
cd models/deepseek-v4-pro

# Forward, TP=1
python -m modeling.cli \
    --config inference/config.json \
    --batch-size 4 --seq-len 4096 \
    --tp 1 --output summary

# Forward + Backward, TP=8
python -m modeling.cli \
    --config inference/config.json \
    --batch-size 4 --seq-len 4096 \
    --tp 8 --ep 8 --direction both --output summary

# Pipeline parallelism, TP=4, PP=2
python -m modeling.cli \
    --config inference/config.json \
    --batch-size 4 --seq-len 4096 \
    --tp 4 --pp 2 --direction forward --output text

# JSON 输出 (用于程序处理)
python -m modeling.cli \
    --config inference/config.json \
    --batch-size 2 --seq-len 128 \
    --output json > graph.json

# Excel 输出 (默认写到 outputs/<model>-excel.xlsx)
python -m modeling.cli \
    --config inference/config.json \
    --batch-size 4 --seq-len 4096 --tp 8 --ep 8 \
    --output excel
# → outputs/deepseek-v4-pro-excel.xlsx，含 Operators + Summary 两个 sheet

# Excel 输出 + 自定义目录 + 双方向 (forward/backward 各 2 sheet，共 4 sheet)
python -m modeling.cli \
    --config inference/config.json \
    --batch-size 4 --seq-len 4096 --tp 8 --ep 8 \
    --direction both --output excel --output-dir /tmp/dsv4-out
```

### 命令行参数

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `--config` | (必填) | 模型配置文件路径 |
| `--batch-size` | 4 | 批大小 |
| `--seq-len` | 4096 | 序列长度 |
| `--tp` | 1 | Tensor 并行度 |
| `--dp` | 1 | Data 并行度 |
| `--pp` | 1 | Pipeline 并行度 |
| `--ep` | 0 | Expert 并行度 (0=跟随 tp) |
| `--direction` | forward | 计算方向: forward / backward / both |
| `--output` | text | 输出格式: text / json / summary / excel |
| `--output-dir` | outputs | Excel 输出目录 (仅 `--output excel` 生效)。文件名固定为 `<model>-excel.xlsx`，模型名取自 config 路径上一级目录 |

## 输出示例

### Summary 模式

```
Config: B=4, S=4096, TP=8, DP=1, PP=1, EP=8
Operators: 755
FLOPs: 1,017.09T
Memory: 22.99 GB
Comm volume: 8.71 GB
```

### Text 模式 (部分)

```
  #  Name                         Type       SubType        Output Shape           Dtype       FLOPs  Mem(KB)
  0  embed_lookup                 embed      embedding      [4, 4096, 7168]        bf16            0  229376
  1  hc_expand                    control    expand         [4, 4096, 4, 7168]     bf16            0  917504
  2  Lhash_hca_hc_pre_norm        norm       rms_norm       [2, 128, 28672]        fp32         3.8G   28672
  3  Lhash_hca_hc_fn              compute    gemm           [256, 24]              fp32        45.1G      24
  8  Lhash_hca_attn_norm          norm       rms_norm       [2, 128, 7168]         fp32       939.5M   7168
 12  Lhash_hca_wq_a               compute    gemm           [256, 1536]            bf16       721.6G    768
 17  Lhash_hca_wq_b               compute    gemm           [256, 65536]           bf16      6597.1G  32768
 22  Lhash_hca_attn_wkv           compute    gemm           [256, 512]             bf16       240.5G    256
 45  Lhash_hca_wo_b               compute    gemm           [256, 7168]            bf16      7696.6G   3584
 58  Lscore_hca_gate              compute    gemm           [256, 384]             bf16       180.6G    384
 62  Lscore_hca_expert_w1         compute    gemm           [256, 3072]            bf16      2678.4G   1536
 64  Lscore_hca_expert_w2         compute    gemm           [256, 7168]            bf16      2678.4G   3584
```

## 工作原理

### 追踪流程

```
config.json + inference/model.py
         │
         ▼
  install_fake_kernels()   ← 替换6个tilelang核 + hadamard + dist
         │
         ▼
  create_model()           ← CPU上实例化完整模型 (world_size=1)
         │
         ▼
  make_fx + FakeTensor     ← 追踪5种典型层的forward (B=2, S=128)
         │
         ▼
  _group_aten_nodes()      ← ATen节点 → 高层算子 (模式匹配)
         │
         ▼
  build_forward_graph()    ← 组装完整计算图 + 按层类型缩放FLOPs
         │
         ▼
  apply_parallel()         ← TP/PP调整shape + 插入通信算子
         │
         ▼
  build_backward_graph()   ← 镜像forward生成backward (2x GEMM FLOPs)
```

### Fake Kernels

为 6 个 tilelang 编译核 + `hadamard_transform` 注册 CPU-compatible 的 stub 实现，返回正确 shape 的空 tensor。其中 `fp8_gemm` 和 `fp4_gemm` 内部通过 `torch.mm` 产生 `aten.mm.default` 节点，使 FX 能捕获专家 GEMM 的 FLOPs。

### ATen 节点分组

`make_fx` 产生约 250-300 个 ATen 节点/层，通过模式匹配归约为约 80-280 个高层算子:

| 模式 | 匹配规则 | 输出算子 |
|------|----------|----------|
| RMSNorm | pow→mean→add→rsqrt (4节点) | norm/rms_norm |
| GEMM | aten.mm / bmm / addmm | compute/gemm |
| FP8/FP4 Quant | new_empty × 2 | quant/fp8_quant |
| Sinkhorn | new_empty × 3 (方阵) | compute/sinkhorn |
| RoPE | view_as_complex → ... → view_as_real | compute/rope |
| 单算子 | silu / softmax / topk / etc. | 各自类型 |

### TP Shape 调整

| 算子 | 并行方式 | TP=8 调整 |
|------|----------|-----------|
| wq_b | ColumnParallel | N: 65536 → 8192 |
| wo_a | ColumnParallel | N 不变 (分组内) |
| wo_b | RowParallel | K: 16384 → 2048 |
| Embedding | vocab分片 | vocab: 129280 → 16160 |
| Head | vocab分片 | vocab: 129280 → 16160 + AllGather |

## 目录结构

```
models/deepseek-v4-pro/
├── inference/              # 推理源码 (只读参考)
│   ├── config.json         # 模型配置
│   ├── model.py            # 模型定义
│   └── kernel.py           # tilelang 核函数
└── modeling/               # 建模工具
    ├── cli.py              # CLI 入口
    ├── config.py           # 配置加载 + 层类型分类
    ├── ops.py              # Operator + TensorInfo 数据类
    ├── graph.py            # ComputationGraph (DAG)
    ├── flops.py            # FLOPs / 内存开销模型
    ├── fake_kernels.py     # tilelang 核的 CPU stub
    ├── tracer.py           # torch.fx 追踪 + ATen 分组
    ├── forward.py          # Forward 完整计算图
    ├── backward.py         # Backward 计算图 (镜像 forward)
    ├── parallel.py         # TP/DP/PP/EP 并行策略
    └── serialize.py        # 输出格式化
```

## FLOPs 验证

对照架构文档 (§9.1) 的逐算子验证 (per token):

| 算子 | 文档值 | 追踪值 | 匹配 |
|------|--------|--------|------|
| wq_a | 22.0M | 22.0M | Yes |
| wq_b | 201.3M | 201.3M | Yes |
| wkv | 7.3M | 7.3M | Yes |
| wo_a (einsum) | 16.8M | 16.8M | Yes |
| wo_b | 234.9M | 234.9M | Yes |
| Attention 小计 | ~482M | 481M | Yes |
| 6×Expert(w1+w3) | 530.8M | 530.8M | Yes |
| 6×Expert(w2) | 265.4M | 265.4M | Yes |
| Shared Expert | 132.7M | 132.7M | Yes |
| MoE 小计 | ~934M | 930M | Yes |
| **单层总计** | **~1.4G** | **1,415M** | **Yes** |
| **61 层 Forward** | **~86G** | **87.8G** | **Yes** |
| **Backward / Forward** | **~2x** | **2.00x** | **Yes** |
