from __future__ import annotations

from .ops import TensorInfo, dtype_bytes


def gemm_flops(M: int, N: int, K: int) -> int:
    return 2 * M * N * K


def rmsnorm_flops(n: int) -> int:
    # square + mean + rsqrt + mul + mul = ~4n ops (each element touched ~4 times)
    return 4 * n


def rope_flops(n: int) -> int:
    # view_as_complex + complex mul + view_as_real
    return 6 * n // 2


def quant_flops(n: int, block_size: int) -> int:
    # absmax per block + div + clamp
    return 3 * n + n // block_size


def sparse_attn_flops(B: int, S: int, h: int, d: int, topk: int) -> int:
    # Q*KV^T: 2*B*S*h*d*topk, softmax: ~3*B*S*h*topk, attn*V: 2*B*S*h*d*topk
    return 2 * B * S * h * d * topk + 3 * B * S * h * topk + 2 * B * S * h * d * topk


def swiglu_flops(n: int) -> int:
    # silu(gate) + mul(up) = ~3n
    return 3 * n


def sinkhorn_flops(n: int, hc_mult: int, iters: int) -> int:
    # each iter: row_sum + div + col_sum + div = ~4*n*hc_mult^2
    return iters * 4 * n * hc_mult * hc_mult


def embedding_flops(vocab: int, dim: int) -> int:
    # lookup, no FLOPs
    return 0


def comm_bytes(tensor: TensorInfo) -> int:
    return int(tensor.memory_bytes())


def tensor_memory(shape: list[int], dtype: str) -> int:
    n = 1
    for s in shape:
        n *= s
    return int(n * dtype_bytes(dtype))


def all_reduce_bytes(shape: list[int], dtype: str) -> int:
    return tensor_memory(shape, dtype)


def all_gather_bytes(shape: list[int], dtype: str, world_size: int) -> int:
    return tensor_memory(shape, dtype) * (world_size - 1) // world_size


def reduce_scatter_bytes(shape: list[int], dtype: str, world_size: int) -> int:
    return tensor_memory(shape, dtype) * (world_size - 1) // world_size
