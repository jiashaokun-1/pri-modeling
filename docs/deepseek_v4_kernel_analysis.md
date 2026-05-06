# DeepSeek V4 Pro 自定义算子与核函数分析

## 1. 核函数总览

所有自定义核函数通过 TileLang JIT 编译，基于 CUDA 实现。

| 核函数 | 源文件 | 功能 | 分块策略 | 流水线阶段 |
|--------|--------|------|----------|------------|
| act_quant_kernel | kernel.py:40 | FP8块量化 | 32×128 | 0-2 |
| fp4_quant_kernel | kernel.py:128 | FP4块量化 | 32×32 | 2 |
| fp8_gemm_kernel | kernel.py:203 | FP8×FP8矩阵乘 | 32×128×128 | 4 |
| fp4_gemm_kernel | kernel.py:441 | FP8×FP4矩阵乘 | 32×128×32 | 2 |
| sparse_attn_kernel | kernel.py:276 | 稀疏注意力 | 64 | 2 |
| hc_split_sinkhorn_kernel | kernel.py:371 | Sinkhorn归一化 | 64线程 | 1 |

## 2. FP8量化核 (act_quant)

### 参数
- `block_size=128`: 每128个元素计算一个缩放因子
- `in_dtype=BF16, out_dtype=FP8`: 输入BF16，输出FP8
- `scale_dtype=FP32或FE8M0`: 缩放因子格式
- `round_scale=False`: 是否强制2的幂次scale (MXFP)
- `inplace=False`: 是否做QDQ仿真(量化后立即反量化回BF16)

### 算法流程
```
1. 加载 [blk_m=32, group_size=128] 的输入块到shared memory
2. 计算每行的absmax → amax_local
3. 计算scale = amax / 448 (FP8最大值)
   - round_scale=True: scale = 2^ceil(log2(amax/448))  (MXFP模式)
4a. inplace模式: y = cast_to_bf16(cast_to_fp8(x/scale) * scale)  (QDQ仿真)
4b. 正常模式: y = clamp(x/scale, -448, 448)  (FP8输出)
5. 写回scale和量化结果
```

### 硬件映射
- 128线程/块
- shared memory: [32, 128] × sizeof(BF16) + [32, 128] × sizeof(FP8)
- register: [32, 128] × sizeof(BF16) + [32] × sizeof(FP32) + [32, 128] × sizeof(output_dtype)

## 3. FP4量化核 (fp4_quant)

### 参数
- `block_size=32`: 每32个元素计算一个缩放因子
- `scale_dtype=FE8M0`: 缩放因子固定为E8M0格式
- FP4范围: [-6.0, 6.0]

### 与FP8量化的区别
- block_size=32 (更细粒度)
- scale固定为2的幂次 (无round_scale选项，始终使用fast_round_scale)
- 最小amax阈值: `6 × 2^(-126)` (避免下溢)
- 输出为FP4 (float4_e2m1fn_x2)，每byte存2个FP4值

## 4. FP8 GEMM核 (fp8_gemm)

### 参数
- block_M=32, block_N=128, block_K=128
- group_size=128 (scale粒度)
- 4阶段软件流水线

### 算法流程
```
for k in 0..K//128:
    load A[32, 128] → A_shared      (FP8)
    load B[128, 128] → B_shared     (FP8)
    scale_A = scales_a[row, k]       (FP32)
    scale_B = scales_b[block_N_idx, k] (FP32)
    combined_scale = scale_A * scale_B
    C_local += FP8×FP8_gemm(A_shared, B_shared^T)
    C_local_accum += C_local * combined_scale
output = C_local_accum → BF16
```

### 关键设计
- **双累加器**: C_local用于FP8×FP8原始累加，C_local_accum用于scale校正后的累加
  - 避免在每次K迭代中乘scale导致的精度损失
  - C_local累加FP8乘积，C_local_accum累加scale校正后的结果
- **Swizzle**: panel_size=10，优化L2 Cache访问模式
- **Scale合并**: 在寄存器中将A和B的scale相乘，减少乘法次数

## 5. FP4 GEMM核 (fp4_gemm)

### 参数
- block_M=32, block_N=128, block_K=32
- act_group_size=128 (激活scale粒度)
- weight_group_size=32 (权重scale粒度)
- 2阶段软件流水线

### 算法流程
```
for k in 0..K//32:
    load A[32, 32] → A_shared           (FP8)
    load B[128, 32] → B_fp4_shared      (FP4)
    cast B_fp4 → B_fp8 (via FP32)        (逐元素)
    scale_A = scales_a[row, k//4]        (每4个block_K共享一个act scale)
    scale_B = scales_b[col, k]           (每个block_K一个weight scale)
    C_local += FP8×FP8_gemm(A_shared, B_fp8^T)
    C_local_accum += C_local * scale_A * scale_B
output = C_local_accum → BF16
```

### 关键设计
- **FP4→FP8转换**: 必须通过FP32中间转换，避免C++重载歧义
- **非对称scale**: 激活scale粒度128 vs 权重scale粒度32
- **n_sub=4**: 4个FP4 weight block(32×4=128)对应1个act scale block
- **更低流水线阶段数(2 vs 4)**: 因为FP4→FP8转换增加了计算开销

## 6. 稀疏注意力核 (sparse_attn)

### 参数
- block=64 (KV分块大小)
- threads=256
- 2阶段流水线
- 支持变长top-k

### 算法流程 (FlashAttention-style online softmax)
```
初始化: acc_o=0, sum_exp=0, scores_max=-inf

load Q[h, d] → q_shared

for t in 0..ceil(topk/64):
    gather topk_idxs[t*64 : (t+1)*64]
    load kv[idxs] → kv_shared[64, d]  (按索引gather)
    acc_s = Q × KV^T                   (GEMM, [h, 64])
    acc_s *= softmax_scale
    new_max = max(acc_s, dim=1)
    scores_scale = exp(old_max - new_max)
    acc_s = exp(acc_s - new_max)
    sum_exp = sum_exp * scores_scale + sum(acc_s)
    acc_o *= scores_scale              (rescale历史累加)
    acc_o += acc_s × KV                (GEMM, [h, d])

# 加入attn_sink偏置
sum_exp += exp(attn_sink - scores_max)
output = acc_o / sum_exp
```

### 关键设计
- **Online softmax**: 维护running max和running sum，避免两遍扫描
- **Attn Sink**: 可学习的每头偏置，模拟注意力汇聚点
- **变长处理**: 无效索引(-1)置零/负无穷
- **头数<16时padding**: 最小16头以提升核效率
- **并行维度**: (seq_pos, batch) × 256线程

## 7. Sinkhorn核 (hc_split_sinkhorn)

### 参数
- hc_mult=4 (Hyper-Connection副本数)
- sinkhorn_iters=20
- mix_hc = (2 + 4) × 4 = 24
- eps=1e-6

### 算法流程
```
输入: mixes [n, 24]

# 提取pre, post, comb
pre[j] = sigmoid(mixes[j] * scale[0] + base[j]) + eps     (4个值)
post[j] = 2 * sigmoid(mixes[j+4] * scale[1] + base[j+4])  (4个值)
comb[j,k] = mixes[j*4+k+8] * scale[2] + base[j*4+k+8]     (16个值)

# Sinkhorn归一化 (20轮)
# 初始: comb先做softmax(dim=-1)
comb = softmax(comb, dim=-1) + eps
comb = comb / (comb.sum(dim=-2) + eps)

for _ in range(19):
    comb = comb / (comb.sum(dim=-1) + eps)  # 行归一化
    comb = comb / (comb.sum(dim=-2) + eps)  # 列归一化

输出: pre[n,4], post[n,4], comb[n,4,4]
```

### 关键设计
- **双因子提取**: 同一mixes向量中提取pre(4)、post(4)、comb(16)
- **eps平滑**: 防止除零和数值不稳定
- **64线程/块**: 适合4×4小矩阵的并行处理

## 8. RoPE实现

### 参数
- rope_head_dim=64 (应用RoPE的维度)
- rope_theta=10000, rope_factor=16
- YaRN scaling: original_seq_len=65536
- beta_fast=32, beta_slow=1

### YaRN频率缩放
```
freq = 1 / (theta ^ (i/d))
low, high = correction_range(32, 1, d, theta, original_seq_len)
smooth = 1 - ramp(low, high)
freq = freq/factor * (1-smooth) + freq * smooth
```
- 低频分量(大i): 使用频率插值(freq/factor)，保持位置分辨率
- 高频分量(小i): 保持原始频率，维持局部关系
- 平滑过渡: linear_ramp在[low, high]之间线性插值

### KV压缩的RoPE
- compress_rope_theta=160000 (远大于主RoPE的10000)
- 使得压缩后的KV有更大的位置编码范围

## 9. 硬件适配要点

### NVIDIA GPU (H100/H200)
- FP8(E4M3) Tensor Core: 原生支持，FP8 GEMM效率最高
- FP4: 需通过FP4→FP8→Tensor Core路径，效率略低
- NVLink: AllReduce/All2All带宽 ~900GB/s (H100 NVLink 4.0)
- TMA (Tensor Memory Accelerator): TileLang中默认禁用(TL_DISABLE_TMA_LOWER)

### Ascend NPU (910B)
- FP8支持: CANN支持FP8矩阵乘
- FP4支持: 需软件模拟或转换到FP8
- 通信: HCCL对应NCCL，AllReduce/All2All语义相同
- 自定义算子: 需从TileLang/CUDA移植到Ascend C

### 关键性能瓶颈
1. **MoE AllReduce**: 每层1次，~28KB/token，TP=8时每层约3.5KB/卡
2. **wo_b AllReduce**: 每层1次，~28KB/token
3. **FP4 GEMM**: 占总计算量最大比重 (Expert w1+w3+w2)
4. **Sinkhorn**: 20轮迭代，虽然单次计算量小但不可并行化
5. **Indexer einsum**: [B,S,64,128]×[B,T,128]，T随序列长度线性增长
