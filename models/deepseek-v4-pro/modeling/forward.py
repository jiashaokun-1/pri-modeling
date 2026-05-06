"""Build the full forward computation graph for DeepSeek V4."""
from __future__ import annotations

from .config import ModelConfig, get_unique_layer_ids, ALL_LAYER_TYPES
from .graph import ComputationGraph
from .ops import Operator, TensorInfo, OP_EMBED, OP_COMM, OP_CONTROL, OP_COMPUTE, OP_NORM
from .flops import gemm_flops, rmsnorm_flops, tensor_memory
from .tracer import create_model, trace_block

# Safe trace dimensions: must be <= window_size (128) to avoid
# complex kv_cache management paths during tracing.
_TRACE_B, _TRACE_S = 2, 128


def build_forward_graph(
    config: ModelConfig,
    inference_path: str,
    B: int = 4,
    S: int = 4096,
    tp: int = 1,
    ep: int = 1,
) -> tuple[ComputationGraph, dict]:
    """Build the full forward computation graph."""
    graph = ComputationGraph(name="deepseek_v4_forward")

    dim = config.dim
    vocab = config.vocab_size
    hc_mult = config.hc_mult

    # FLOPs scaling: trace uses small B,S, then scale to target B,S.
    tokens_scale = (B * S) / (_TRACE_B * _TRACE_S)

    # 1. Embedding lookup
    embed_op = Operator(
        name="embed_lookup",
        op_type=OP_EMBED, sub_type="embedding",
        inputs=[TensorInfo("input_ids", [B, S], "int64")],
        outputs=[TensorInfo("hidden", [B, S, dim], "bf16")],
        flops=0,
        memory_bytes=tensor_memory([B, S, dim], "bf16"),
        params={"vocab_size": vocab, "dim": dim, "parallel": "column" if tp > 1 else "none"},
    )
    graph.add_op(embed_op)

    if tp > 1:
        graph.add_op(Operator(
            name="embed_allreduce",
            op_type=OP_COMM, sub_type="all_reduce",
            inputs=[TensorInfo("hidden", [B, S, dim], "bf16")],
            outputs=[TensorInfo("hidden", [B, S, dim], "bf16")],
            flops=0,
            memory_bytes=tensor_memory([B, S, dim], "bf16"),
            params={"volume_bytes": B * S * dim * 2},
            deps=["embed_lookup"],
        ))

    # 2. HC expand
    graph.add_op(Operator(
        name="hc_expand",
        op_type=OP_CONTROL, sub_type="expand",
        inputs=[TensorInfo("hidden", [B, S, dim], "bf16")],
        outputs=[TensorInfo("hidden_hc", [B, S, hc_mult, dim], "bf16")],
        flops=0,
        memory_bytes=tensor_memory([B, S, hc_mult, dim], "bf16"),
        deps=["embed_lookup"] + (["embed_allreduce"] if tp > 1 else []),
    ))

    # 3. Trace each unique layer type with safe B, S
    model = create_model(config, inference_path)
    unique_ids = get_unique_layer_ids(config)
    reps = {}
    for lt in ALL_LAYER_TYPES:
        if lt in unique_ids:
            reps[lt] = unique_ids[lt]

    layer_graphs = {}
    for lt, layer_id in reps.items():
        layer_graph = trace_block(model, layer_id, B=_TRACE_B, S=_TRACE_S)
        layer_graphs[lt] = layer_graph

    # Add representative layer graphs with count metadata and FLOPs scaling
    from .config import get_layer_representatives
    all_reps = get_layer_representatives(config)
    for lt, lg in layer_graphs.items():
        count = len(all_reps.get(lt, []))
        for op in lg.ops.values():
            layer_op = Operator(
                name=f"L{lt}_{op.name}",
                op_type=op.op_type,
                sub_type=op.sub_type,
                inputs=op.inputs,
                outputs=op.outputs,
                flops=int(op.flops * count * tokens_scale),
                memory_bytes=op.memory_bytes,
                params={**op.params, "layer_type": lt, "count": count, "layer_ids": all_reps.get(lt, [])},
                deps=[],
            )
            graph.add_op(layer_op)

    # 4. HC head
    graph.add_op(Operator(
        name="hc_head",
        op_type=OP_COMPUTE, sub_type="hc_head",
        outputs=[TensorInfo("hidden", [B, S, dim], "bf16")],
        flops=dim * hc_mult * 4 * B * S,
        memory_bytes=tensor_memory([B, S, dim], "bf16"),
        params={"hc_mult": hc_mult},
    ))

    # 5. Final norm
    graph.add_op(Operator(
        name="final_norm",
        op_type=OP_NORM, sub_type="rms_norm",
        outputs=[TensorInfo("hidden_normed", [B, S, dim], "bf16")],
        flops=rmsnorm_flops(B * S * dim),
        memory_bytes=tensor_memory([B, S, dim], "bf16"),
        deps=["hc_head"],
    ))

    # 6. Head linear
    head_flops = gemm_flops(B * S, vocab // tp, dim)
    graph.add_op(Operator(
        name="head_linear",
        op_type=OP_COMPUTE, sub_type="gemm",
        outputs=[TensorInfo("logits", [B, S, vocab // tp], "fp32")],
        flops=head_flops,
        memory_bytes=tensor_memory([B, S, vocab // tp], "fp32"),
        params={"M": B * S, "N": vocab // tp, "K": dim, "parallel": "column"},
        deps=["final_norm"],
    ))

    if tp > 1:
        graph.add_op(Operator(
            name="head_allgather",
            op_type=OP_COMM, sub_type="all_gather",
            outputs=[TensorInfo("logits", [B, S, vocab], "fp32")],
            flops=0,
            memory_bytes=tensor_memory([B, S, vocab], "fp32"),
            params={"volume_bytes": B * S * vocab * 4 * (tp - 1) // tp},
            deps=["head_linear"],
        ))

    return graph, layer_graphs
