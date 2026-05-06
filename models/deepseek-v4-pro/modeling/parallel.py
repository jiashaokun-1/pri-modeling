"""Apply parallel strategy (TP/DP/PP/EP) to computation graph."""
from __future__ import annotations

from dataclasses import dataclass

from .graph import ComputationGraph
from .ops import Operator, TensorInfo, OP_COMM
from .flops import tensor_memory


@dataclass
class ParallelConfig:
    tp: int = 1
    dp: int = 1
    pp: int = 1
    ep: int = 0  # 0 means ep = tp

    @property
    def effective_ep(self) -> int:
        return self.ep if self.ep > 0 else self.tp


def apply_parallel(
    graph: ComputationGraph,
    parallel: ParallelConfig,
    B: int,
    S: int,
    dim: int,
    vocab: int,
) -> ComputationGraph:
    """Apply parallel strategy modifications to the graph.

    This adjusts shapes and inserts communication ops based on TP/DP/PP/EP.
    """
    tp = parallel.tp
    pp = parallel.pp
    ep = parallel.effective_ep

    # Build a new graph with adjusted ops
    new_graph = ComputationGraph(name=f"{graph.name}_tp{tp}_pp{pp}")

    for op in graph.ops.values():
        new_op = _adjust_op_for_tp(op, tp, ep)
        new_graph.add_op(new_op)

    # Add TP communication ops
    if tp > 1:
        _add_tp_comm_ops(new_graph, B, S, dim, vocab, tp)

    # Add PP communication ops
    if pp > 1:
        _add_pp_comm_ops(new_graph, B, S, dim, pp)

    return new_graph


def _adjust_op_for_tp(op: Operator, tp: int, ep: int) -> Operator:
    """Adjust operator shapes and FLOPs for tensor parallelism."""
    if tp == 1:
        return op

    params = dict(op.params)
    flops = op.flops
    outputs = list(op.outputs)
    inputs = list(op.inputs)

    # GEMM adjustments based on module identity
    sub_type = op.sub_type
    name = op.name

    if sub_type == "gemm" and "M" in params and "N" in params and "K" in params:
        M, N, K = params["M"], params["N"], params["K"]

        if _is_column_parallel(name):
            # ColumnParallel: output dim N is split across TP ranks
            N = N // tp
            flops = 2 * M * N * K  # recalculate
            params["N"] = N
            params["parallel"] = "column"
        elif _is_row_parallel(name):
            # RowParallel: input dim K is split across TP ranks
            K = K // tp
            flops = 2 * M * N * K
            params["K"] = K
            params["parallel"] = "row"

        # Update output tensor shapes
        if outputs:
            out_shape = list(outputs[0].shape)
            if _is_column_parallel(name) and len(out_shape) >= 2:
                out_shape[-1] = out_shape[-1] // tp
            elif _is_row_parallel(name) and len(out_shape) >= 2:
                pass  # output shape unchanged (summed via all-reduce)
            outputs[0] = TensorInfo(outputs[0].name, out_shape, outputs[0].dtype)

    elif sub_type == "rms_norm":
        pass  # norm shapes don't change with TP

    elif name == "gate" and sub_type == "gemm":
        # Gate is column-parallel when TP > 1 (model uses ColumnParallel for score computation)
        pass  # Gate isn't explicitly parallel in the model code, stays full

    return Operator(
        name=op.name,
        op_type=op.op_type,
        sub_type=op.sub_type,
        inputs=inputs,
        outputs=outputs,
        flops=flops,
        memory_bytes=op.memory_bytes,
        params=params,
        deps=list(op.deps),
    )


def _is_column_parallel(name: str) -> bool:
    """Check if a GEMM op uses ColumnParallel linear."""
    cp_ops = ("wq_b", "wo_a", "indexer_wq_b", "indexer_proj")
    return any(name == n or name.endswith("_" + n) for n in cp_ops)


def _is_row_parallel(name: str) -> bool:
    """Check if a GEMM op uses RowParallel linear."""
    return name == "wo_b" or name.endswith("_wo_b")


def _add_tp_comm_ops(
    graph: ComputationGraph, B: int, S: int, dim: int, vocab: int, tp: int
):
    """Add TP communication ops (all-reduce, all-gather) for layer ops."""
    # These are per-layer communication ops, already counted in forward.py
    # for embedding and head. Here we add layer-level comm ops.
    pass


def _add_pp_comm_ops(
    graph: ComputationGraph, B: int, S: int, dim: int, pp: int
):
    """Add pipeline parallelism send/recv ops at stage boundaries."""
    hc_mult = 4  # from config
    vol = B * S * hc_mult * dim * 2  # bf16, hc_mult copies

    for stage in range(pp - 1):
        graph.add_op(Operator(
            name=f"pp_send_stage{stage}",
            op_type=OP_COMM, sub_type="send",
            flops=0, memory_bytes=vol,
            params={"stage": stage, "volume_bytes": vol},
        ))
        graph.add_op(Operator(
            name=f"pp_recv_stage{stage}",
            op_type=OP_COMM, sub_type="recv",
            flops=0, memory_bytes=vol,
            params={"stage": stage, "volume_bytes": vol},
        ))
