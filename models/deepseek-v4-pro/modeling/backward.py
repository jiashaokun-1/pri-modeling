"""Generate backward computation graph from forward graph."""
from __future__ import annotations

from .graph import ComputationGraph
from .ops import Operator, TensorInfo, OP_COMPUTE, OP_COMM, OP_NORM, OP_QUANT, OP_ATTENTION, OP_ROUTING, OP_CONTROL
from .flops import gemm_flops, rmsnorm_flops


def build_backward_graph(forward_graph: ComputationGraph, tokens_scale: float = 1.0) -> ComputationGraph:
    """Generate backward graph by mirroring forward ops.

    Args:
        tokens_scale: Multiply FLOPs by this factor to scale from trace B,S to target B,S.
    """
    bw = ComputationGraph(name=forward_graph.name.replace("forward", "backward"))

    # Reverse topological order
    fwd_ops = forward_graph.topological_order()
    rev_ops = list(reversed(fwd_ops))

    for op in rev_ops:
        # Forward ops are already scaled by layer count. Backward should use
        # the same per-op M,N,K but also scale by count.
        count = op.params.get("count", 1)
        layer_ids = op.params.get("layer_ids", [])

        if op.op_type == OP_COMPUTE and op.sub_type == "gemm":
            # Y = X @ W → grad_X = grad_Y @ W^T, grad_W = X^T @ grad_Y
            params = op.params
            M = params.get("M", 0)
            N = params.get("N", 0)
            K = params.get("K", 0)
            if M and N and K:
                # Only scale by tokens_scale if this op came from the trace
                # (has 'count' from layer scaling). Manually-constructed ops
                # (embedding, head) already use target B,S in their M.
                scale = count * tokens_scale if count > 1 or "layer_type" in params else 1.0
                bw.add_op(Operator(
                    name=f"grad_input_{op.name}",
                    op_type=OP_COMPUTE, sub_type="gemm",
                    flops=int(gemm_flops(M, K, N) * scale),
                    params={"M": M, "N": K, "K": N, "backward_of": op.name, "layer_ids": layer_ids},
                ))
                bw.add_op(Operator(
                    name=f"grad_weight_{op.name}",
                    op_type=OP_COMPUTE, sub_type="gemm",
                    flops=int(gemm_flops(K, N, M) * scale),
                    params={"M": K, "N": N, "K": M, "backward_of": op.name, "layer_ids": layer_ids},
                ))
            else:
                # Generic backward
                bw.add_op(Operator(
                    name=f"grad_{op.name}",
                    op_type=OP_COMPUTE, sub_type="gemm_backward",
                    flops=op.flops * 2,
                    params={"backward_of": op.name, "layer_ids": layer_ids},
                ))

        elif op.op_type == OP_COMPUTE and op.sub_type == "hc_head":
            bw.add_op(Operator(
                name=f"grad_{op.name}",
                op_type=OP_COMPUTE, sub_type="hc_head_backward",
                flops=op.flops * 2,
                params={"backward_of": op.name, "layer_ids": layer_ids},
            ))

        elif op.op_type == OP_NORM:
            bw.add_op(Operator(
                name=f"grad_{op.name}",
                op_type=OP_NORM, sub_type="rms_norm_backward",
                flops=op.flops,
                params={"backward_of": op.name, "layer_ids": layer_ids},
            ))

        elif op.op_type == OP_COMM and op.sub_type == "all_reduce":
            bw.add_op(Operator(
                name=f"grad_{op.name}",
                op_type=OP_COMM, sub_type="all_reduce",
                flops=0,
                memory_bytes=op.memory_bytes,
                params={"backward_of": op.name, "layer_ids": layer_ids},
            ))

        elif op.op_type == OP_COMM and op.sub_type == "all_gather":
            bw.add_op(Operator(
                name=f"grad_{op.name}",
                op_type=OP_COMM, sub_type="reduce_scatter",
                flops=0,
                memory_bytes=op.memory_bytes,
                params={"backward_of": op.name, "layer_ids": layer_ids},
            ))

        elif op.op_type == OP_COMM and op.sub_type in ("send", "recv"):
            # Pipeline comm is symmetric
            bw.add_op(Operator(
                name=f"grad_{op.name}",
                op_type=OP_COMM, sub_type=op.sub_type,
                flops=0,
                memory_bytes=op.memory_bytes,
                params={"backward_of": op.name, "layer_ids": layer_ids},
            ))

        elif op.op_type == OP_CONTROL and op.sub_type in ("embedding",):
            # Embedding backward
            bw.add_op(Operator(
                name=f"grad_{op.name}",
                op_type=OP_CONTROL, sub_type="embedding_backward",
                flops=0,
                params={"backward_of": op.name, "layer_ids": layer_ids},
            ))

        elif op.sub_type in ("silu", "softmax", "sinkhorn", "rope",
                              "softplus", "sqrt", "clamp", "sigmoid",
                              "hc_head"):
            bw.add_op(Operator(
                name=f"grad_{op.name}",
                op_type=op.op_type, sub_type=f"{op.sub_type}_backward",
                flops=op.flops * 2,
                params={"backward_of": op.name, "layer_ids": layer_ids},
            ))

        elif op.op_type == OP_ROUTING:
            bw.add_op(Operator(
                name=f"grad_{op.name}",
                op_type=OP_ROUTING, sub_type=f"{op.sub_type}_backward",
                flops=op.flops,
                params={"backward_of": op.name, "weight_grad_only": True, "layer_ids": layer_ids},
            ))

    return bw
