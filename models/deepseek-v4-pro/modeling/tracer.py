"""FX tracer for DeepSeek V4 model.

Uses make_fx + FakeTensors to trace the model on CPU, then converts
the ATen-level FX graph into a high-level ComputationGraph.
"""
from __future__ import annotations

import sys
from collections import OrderedDict
from typing import Optional

import torch
import torch.nn as nn
from torch._subclasses.fake_tensor import FakeTensorMode
from torch.fx.experimental.proxy_tensor import make_fx

from .config import ModelConfig, get_unique_layer_ids, ALL_LAYER_TYPES
from .ops import Operator, TensorInfo, OP_COMPUTE, OP_NORM, OP_QUANT, OP_COMM, OP_ATTENTION, OP_ROUTING, OP_EMBED, OP_CONTROL, dtype_bytes
from .graph import ComputationGraph
from .flops import gemm_flops, rmsnorm_flops, rope_flops, quant_flops, sparse_attn_flops, swiglu_flops, sinkhorn_flops, tensor_memory as _tensor_memory


def _install_and_import_model():
    """Install fake kernels and import the model module."""
    from .fake_kernels import install_fake_kernels
    install_fake_kernels()

    inference_dir = sys.path[0]
    inference_path = None
    for p in sys.path:
        import os
        candidate = os.path.join(p, "inference")
        if os.path.exists(os.path.join(candidate, "model.py")):
            inference_path = p
            break

    if inference_path and inference_path not in sys.path:
        sys.path.insert(0, inference_path)

    import inference.model as mm
    mm.world_size = 1
    mm.rank = 0
    return mm


def create_model(config: ModelConfig, inference_path: str):
    """Create a CPU model instance for tracing."""
    from .fake_kernels import install_fake_kernels
    install_fake_kernels()

    if inference_path not in sys.path:
        sys.path.insert(0, inference_path)

    import inference.model as mm
    mm.world_size = 1
    mm.rank = 0
    mm.default_dtype = torch.float8_e4m3fn if config.dtype == "fp8" else torch.bfloat16
    mm.scale_fmt = "ue8m0" if config.scale_dtype == "fp8" else config.scale_fmt
    mm.scale_dtype = torch.float8_e8m0fnu if config.scale_dtype == "fp8" else torch.float32

    from model import Transformer, ModelArgs, precompute_freqs_cis, get_window_topk_idxs, get_compress_topk_idxs
    for fn in [precompute_freqs_cis, get_window_topk_idxs, get_compress_topk_idxs]:
        fn.cache_clear()

    args = ModelArgs(
        vocab_size=config.vocab_size, dim=config.dim, moe_inter_dim=config.moe_inter_dim,
        n_layers=config.n_layers, n_hash_layers=config.n_hash_layers, n_heads=config.n_heads,
        n_routed_experts=config.n_routed_experts, n_shared_experts=config.n_shared_experts,
        n_activated_experts=config.n_activated_experts, score_func=config.score_func,
        route_scale=config.route_scale, swiglu_limit=config.swiglu_limit,
        q_lora_rank=config.q_lora_rank, head_dim=config.head_dim, rope_head_dim=config.rope_head_dim,
        o_groups=config.o_groups, o_lora_rank=config.o_lora_rank, window_size=config.window_size,
        original_seq_len=config.original_seq_len, rope_theta=config.rope_theta, rope_factor=config.rope_factor,
        beta_fast=config.beta_fast, beta_slow=config.beta_slow,
        index_n_heads=config.index_n_heads, index_head_dim=config.index_head_dim, index_topk=config.index_topk,
        hc_mult=config.hc_mult, hc_sinkhorn_iters=config.hc_sinkhorn_iters,
        compress_rope_theta=config.compress_rope_theta,
        compress_ratios=config.compress_ratios,
        dtype=config.dtype, scale_fmt=config.scale_fmt,
        expert_dtype=config.expert_dtype, scale_dtype=config.scale_dtype,
    )

    torch.set_default_dtype(torch.bfloat16)
    model = Transformer(args)
    model.eval()
    return model


def _node_shape(node) -> list[int]:
    val = node.meta.get("val")
    if val is not None:
        if isinstance(val, (list, tuple)):
            return list(val[0].shape) if val else []
        return list(val.shape)
    return []


def _node_dtype(node) -> str:
    val = node.meta.get("val")
    if val is not None:
        if isinstance(val, (list, tuple)):
            return _torch_dtype_str(val[0].dtype) if val else "unknown"
        return _torch_dtype_str(val.dtype)
    return "unknown"


def _torch_dtype_str(dt) -> str:
    mapping = {
        torch.bfloat16: "bf16", torch.float16: "fp16", torch.float32: "fp32",
        torch.float64: "fp64", torch.float8_e4m3fn: "fp8", torch.float8_e5m2: "fp8e5",
        torch.float4_e2m1fn_x2: "fp4", torch.float8_e8m0fnu: "e8m0",
        torch.int8: "int8", torch.int32: "int32", torch.int64: "int64",
        torch.complex64: "complex64", torch.bool: "bool",
    }
    return mapping.get(dt, str(dt))


# ATen op → (op_type, sub_type) mapping
# Keys use full "aten.xxx.yyy" format from str(target)
_ATEN_CLASSIFY = {
    "aten.mm.default": (OP_COMPUTE, "gemm"),
    "aten.bmm.default": (OP_COMPUTE, "batched_gemm"),
    "aten.addmm.default": (OP_COMPUTE, "gemm"),
    "aten.baddbmm.default": (OP_COMPUTE, "batched_gemm"),
    "aten.linear.default": (OP_COMPUTE, "gemm"),
    "aten.mv.default": (OP_COMPUTE, "matvec"),
    "aten.silu.default": (OP_COMPUTE, "silu"),
    "aten.softplus.default": (OP_COMPUTE, "softplus"),
    "aten.sqrt.default": (OP_COMPUTE, "sqrt"),
    "aten.sigmoid.default": (OP_COMPUTE, "sigmoid"),
    "aten.sigmoid.float": (OP_COMPUTE, "sigmoid"),
    "aten.exp.default": (OP_COMPUTE, "exp"),
    "aten._softmax.default": (OP_COMPUTE, "softmax"),
    "aten.clamp.default": (OP_COMPUTE, "clamp"),
    "aten.copy_.default": (OP_CONTROL, "copy"),
    "aten.alias.default": (OP_CONTROL, "alias"),
    "aten.detach.default": (OP_CONTROL, "detach"),
    "aten.clone.default": (OP_CONTROL, "clone"),
    "aten.view.default": (OP_CONTROL, "reshape"),
    "aten._unsafe_view.default": (OP_CONTROL, "reshape"),
    "aten.reshape.default": (OP_CONTROL, "reshape"),
    "aten.flatten.using_ints": (OP_CONTROL, "reshape"),
    "aten.unflatten.int": (OP_CONTROL, "reshape"),
    "aten.unsqueeze.default": (OP_CONTROL, "expand"),
    "aten.squeeze.default": (OP_CONTROL, "squeeze"),
    "aten.expand.default": (OP_CONTROL, "expand"),
    "aten.permute.default": (OP_CONTROL, "permute"),
    "aten.t.default": (OP_CONTROL, "transpose"),
    "aten.transpose.int": (OP_CONTROL, "transpose"),
    "aten.cat.default": (OP_CONTROL, "concat"),
    "aten.slice.Tensor": (OP_CONTROL, "slice"),
    "aten.split_with_sizes.default": (OP_CONTROL, "split"),
    "aten.repeat.default": (OP_CONTROL, "repeat"),
    "aten.scalar_tensor.default": (OP_CONTROL, "scalar"),
    "aten.arange.default": (OP_CONTROL, "arange"),
    "aten.arange.start": (OP_CONTROL, "arange"),
    "aten.empty_like.default": (OP_CONTROL, "alloc"),
    "aten.new_empty.default": (OP_CONTROL, "alloc"),
    "aten.zeros_like.default": (OP_CONTROL, "alloc"),
    "aten.ones.default": (OP_CONTROL, "alloc"),
    "aten._to_copy.default": (OP_CONTROL, "cast"),
    "aten.view_as_complex.default": (OP_CONTROL, "cast"),
    "aten.view_as_real.default": (OP_CONTROL, "cast"),
    "aten._conj.default": (OP_CONTROL, "conj"),
    "aten.mul.Tensor": (OP_COMPUTE, "elementwise"),
    "aten.mul_.Tensor": (OP_COMPUTE, "elementwise"),
    "aten.add.Tensor": (OP_COMPUTE, "elementwise"),
    "aten.add_.Tensor": (OP_COMPUTE, "elementwise"),
    "aten.sub.Tensor": (OP_COMPUTE, "elementwise"),
    "aten.div_.Tensor": (OP_COMPUTE, "elementwise"),
    "aten.floor_divide.default": (OP_COMPUTE, "elementwise"),
    "aten.pow.Tensor_Scalar": (OP_COMPUTE, "elementwise"),
    "aten.rsqrt.default": (OP_COMPUTE, "elementwise"),
    "aten.neg.default": (OP_COMPUTE, "elementwise"),
    "aten.mean.dim": (OP_COMPUTE, "reduce"),
    "aten.sum.dim_IntList": (OP_COMPUTE, "reduce"),
    "aten.amax.default": (OP_COMPUTE, "reduce"),
    "aten.amin.default": (OP_COMPUTE, "reduce"),
    "aten.argmax.default": (OP_ROUTING, "argmax"),
    "aten.topk.default": (OP_ROUTING, "topk"),
    "aten.gt.Tensor": (OP_COMPUTE, "compare"),
    "aten.ge.Tensor": (OP_COMPUTE, "compare"),
    "aten.eq.Scalar": (OP_COMPUTE, "compare"),
    "aten.where.self": (OP_CONTROL, "where"),
    "aten.index.Tensor": (OP_CONTROL, "index"),
    "aten.index_put_.default": (OP_CONTROL, "index_put"),
    "aten.gather.default": (OP_ROUTING, "gather"),
    "aten.getitem": (OP_CONTROL, "getitem"),
    "aten.unbind.int": (OP_CONTROL, "unbind"),
    "aten.nonzero.default": (OP_CONTROL, "nonzero"),
    "aten.bincount.default": (OP_ROUTING, "bincount"),
}


def _classify_aten_op(op_name: str) -> tuple[str, str]:
    return _ATEN_CLASSIFY.get(op_name, (OP_CONTROL, op_name.replace(".", "_")))


def _compute_flops_for_node(node, op_type: str, sub_type: str) -> int:
    """Compute FLOPs for an ATen-level node."""
    shape = _node_shape(node)

    if sub_type in ("gemm", "batched_gemm"):
        # mm: [M, K] × [K, N] → [M, N]
        if shape:
            args = node.args
            M = shape[0] if len(shape) >= 2 else 1
            N = shape[-1]
            # K from input args
            for a in args:
                if isinstance(a, torch.fx.Node):
                    a_shape = _node_shape(a)
                    if a_shape:
                        K = a_shape[-1]
                        return gemm_flops(M, N, K)
    elif sub_type == "elementwise":
        n = 1
        for s in shape:
            n *= s
        return n
    elif sub_type == "reduce":
        n = 1
        for s in shape:
            n *= s
        return n

    return 0


def _group_aten_nodes(nodes: list) -> list[dict]:
    """Group ATen-level FX nodes into high-level operators.

    Two-phase approach:
    1. Identify key ops (GEMMs, norms, quant, silu, softmax, routing)
    2. Aggregate surrounding overhead ops (reshape, cast, etc.) into context groups
    """
    groups = []
    i = 0

    while i < len(nodes):
        node = nodes[i]
        if node.op in ("placeholder", "output"):
            i += 1
            continue

        op_name = _get_aten_name(node)

        # GEMM (mm / bmm / addmm) - the most important ops
        if op_name in ("aten.mm.default", "aten.bmm.default", "aten.addmm.default", "aten.linear.default"):
            groups.append(_make_gemm_op(node, len(groups)))
            i += 1
            continue

        # RMSNorm: look for pow → mean → add → rsqrt sequence
        if op_name == "aten.pow.Tensor_Scalar" and i + 3 < len(nodes):
            next3 = [_get_aten_name(nodes[i+j]) for j in range(1, 4)]
            if next3 == ["aten.mean.dim", "aten.add.Tensor", "aten.rsqrt.default"]:
                shape = _node_shape(node)
                n = 1
                for s in shape:
                    n *= s
                dim = shape[-1] if shape else 0
                groups.append({
                    "name": _name_rmsnorm(dim),
                    "op_type": OP_NORM, "sub_type": "rms_norm",
                    "shape": shape, "dtype": _node_dtype(node),
                    "flops": rmsnorm_flops(n), "nodes": nodes[i:i+4],
                })
                i += 4
                continue

        # Custom kernel: new_empty × 2-3
        if op_name == "aten.new_empty.default":
            count = 0
            j = i
            while j < len(nodes) and _get_aten_name(nodes[j]) == "aten.new_empty.default":
                count += 1
                j += 1
            if count >= 2:
                shapes = [_node_shape(nodes[i+k]) for k in range(count)]
                # Sinkhorn: 3 empties with last being [B,S,hc,hc]
                if count == 3 and len(shapes[2]) == 4 and shapes[2][-1] == shapes[2][-2]:
                    hc = shapes[0][-1]
                    B, S = shapes[0][0], shapes[0][1]
                    groups.append({
                        "name": f"sinkhorn_hc{hc}",
                        "op_type": OP_COMPUTE, "sub_type": "sinkhorn",
                        "shape": shapes[0], "dtype": _node_dtype(nodes[i]),
                        "flops": sinkhorn_flops(B*S, hc, 20),
                        "nodes": nodes[i:j],
                    })
                else:
                    # act_quant / fp4_quant
                    y_shape = shapes[0]
                    n = 1
                    for s in y_shape:
                        n *= s
                    groups.append({
                        "name": f"quant_{y_shape[-1] if y_shape else '?'}",
                        "op_type": OP_QUANT, "sub_type": "fp8_quant",
                        "shape": y_shape, "dtype": _node_dtype(nodes[i]),
                        "flops": quant_flops(n, 128),
                        "nodes": nodes[i:j],
                    })
                i = j
                continue

        # RoPE: view_as_complex → ... → view_as_real
        if op_name == "aten.view_as_complex.default":
            end = i + 1
            while end < len(nodes):
                name = _get_aten_name(nodes[end])
                if name == "aten.view_as_real.default":
                    end += 1
                    break
                if name in ("aten.mul.Tensor", "aten.view.default", "aten._conj.default",
                            "aten.clone.default", "aten._to_copy.default"):
                    end += 1
                    continue
                break
            if end > i + 2:
                shape = _node_shape(node)
                n = 1
                for s in shape:
                    n *= s
                groups.append({
                    "name": "rope",
                    "op_type": OP_COMPUTE, "sub_type": "rope",
                    "shape": shape, "dtype": _node_dtype(node),
                    "flops": rope_flops(n), "nodes": nodes[i:end],
                })
                i = end
                continue

        # Key single-ops
        _SINGLE_OPS = {
            "aten.silu.default": (OP_COMPUTE, "silu", 3),
            "aten._softmax.default": (OP_COMPUTE, "softmax", 3),
            "aten.softplus.default": (OP_COMPUTE, "softplus", 2),
            "aten.sqrt.default": (OP_COMPUTE, "sqrt", 1),
            "aten.sigmoid.default": (OP_COMPUTE, "sigmoid", 2),
            "aten.sigmoid.float": (OP_COMPUTE, "sigmoid", 2),
            "aten.bincount.default": (OP_ROUTING, "expert_count", 0),
            "aten.topk.default": (OP_ROUTING, "topk", 0),
            "aten.clamp.default": (OP_COMPUTE, "clamp", 1),
        }
        if op_name in _SINGLE_OPS:
            ot, st, _ = _SINGLE_OPS[op_name]
            shape = _node_shape(node)
            n = 1
            for s in shape:
                n *= s
            groups.append({
                "name": st, "op_type": ot, "sub_type": st,
                "shape": shape, "dtype": _node_dtype(node),
                "flops": n * _SINGLE_OPS[op_name][2],
                "nodes": [node],
            })
            i += 1
            continue

        # Skip overhead ops (reshape, cast, alloc, etc.)
        if op_name in _OVERHEAD_OPS:
            i += 1
            continue

        # Default: keep but classify
        ot, st = _classify_aten_op(op_name)
        shape = _node_shape(node)
        dtype = _node_dtype(node)
        n = 1
        for s in shape:
            n *= s
        groups.append({
            "name": st, "op_type": ot, "sub_type": st,
            "shape": shape, "dtype": dtype,
            "flops": n if ot == OP_COMPUTE else 0,
            "nodes": [node],
        })
        i += 1

    return groups


# Overhead ops to skip in grouping (no significant compute)
_OVERHEAD_OPS = {
    "aten.view.default", "aten._unsafe_view.default", "aten.reshape.default",
    "aten.permute.default", "aten.t.default", "aten.transpose.int",
    "aten.unsqueeze.default", "aten.squeeze.default", "aten.expand.default",
    "aten.cat.default", "aten.slice.Tensor", "aten.split_with_sizes.default",
    "aten.repeat.default", "aten._to_copy.default", "aten.copy_.default",
    "aten.view_as_complex.default", "aten.view_as_real.default", "aten._conj.default",
    "aten.empty_like.default", "aten.new_empty.default", "aten.zeros_like.default",
    "aten.ones.default", "aten.scalar_tensor.default",
    "aten.arange.default", "aten.arange.start",
    "aten.alias.default", "aten.detach.default", "aten.clone.default",
    "aten.getitem", "aten.unbind.int", "aten.where.self",
    "aten.index.Tensor", "aten.index_put_.default",
    "aten.flatten.using_ints", "aten.unflatten.int",
    "aten.nonzero.default", "aten.floor_divide.default",
    "aten.gt.Tensor", "aten.ge.Tensor", "aten.eq.Scalar",
    "get_attr",
}


def _get_aten_name(node) -> str:
    if node.op == "call_function":
        target = node.target
        return str(target)  # e.g. "aten.pow.Tensor_Scalar"
    elif node.op == "call_method":
        return node.target
    elif node.op == "get_attr":
        return "get_attr"
    return node.op


def _make_op(node, idx, op_type, sub_type) -> dict:
    shape = _node_shape(node)
    dtype = _node_dtype(node)
    return {
        "name": f"op{idx}_{sub_type}",
        "op_type": op_type,
        "sub_type": sub_type,
        "shape": shape,
        "dtype": dtype,
        "flops": _compute_flops_for_node(node, op_type, sub_type),
        "nodes": [node],
    }


def _make_gemm_op(node, idx) -> dict:
    shape = _node_shape(node)
    op_name = _get_aten_name(node)
    # Try to determine GEMM dimensions
    M, N, K = 0, 0, 0
    if shape:
        M = shape[0] if len(shape) >= 2 else 1
        N = shape[-1]
        for a in node.args:
            if isinstance(a, torch.fx.Node):
                a_shape = _node_shape(a)
                if a_shape:
                    K = a_shape[-1]
                    break

    flops = gemm_flops(M, N, K) if M and N and K else 0
    dtype = _node_dtype(node)
    name = _name_gemm(N, K, idx)
    return {
        "name": name,
        "op_type": OP_COMPUTE,
        "sub_type": "gemm",
        "shape": shape,
        "dtype": dtype,
        "flops": flops,
        "params": {"M": M, "N": N, "K": K},
        "nodes": [node],
    }


# Shape-based GEMM naming: (N, K) → module name.
# Ambiguous shapes get a generic name resolved by call order.
_GEMM_NAME_MAP = {
    (1536, 7168): "wq_a",
    (65536, 1536): "wq_b",
    (512, 7168): "wkv",
    (1024, 4096): "wo_a",
    (7168, 16384): "wo_b",
    (24, 28672): "hc_fn",
    (384, 7168): "gate",
    (3072, 7168): "expert_w",   # w1 or w3
    (7168, 3072): "expert_w2",
    (8192, 1536): "indexer_wq_b",
    (64, 7168): "indexer_proj",
    (7168, 7168): "mtp_proj",   # e_proj / h_proj in MTP
}

# For shapes that appear multiple times in a block with different meanings,
# use sequential naming with call-order disambiguation.
_GEMM_SEQUENCES = {
    (512, 7168): ["attn_wkv", "compress_wkv"],
    (1024, 7168): ["compress_wkv_4", "compress_wgate"],
    (256, 7168): ["indexer_compress_wkv", "indexer_compress_wgate"],
    # MoE: routed experts first, then shared expert. Each has (w1, w3, w2).
    (3072, 7168): ["expert_w1", "expert_w3"] * 400 + ["shared_w1", "shared_w3"],
    (7168, 3072): ["expert_w2"] * 400 + ["shared_w2"],
}
# Counter per shape for disambiguation
_gemm_seq_counters: dict[tuple, int] = {}


def _name_gemm(N: int, K: int, idx: int) -> str:
    key = (N, K)
    if key in _GEMM_SEQUENCES:
        names = _GEMM_SEQUENCES[key]
        count = _gemm_seq_counters.get(key, 0)
        _gemm_seq_counters[key] = count + 1
        if count < len(names):
            return names[count]
        return f"{names[-1]}_{count}"
    if key in _GEMM_NAME_MAP:
        return _GEMM_NAME_MAP[key]
    return f"gemm_{N}x{K}"


def _reset_gemm_counters():
    global _gemm_seq_counters, _rmsnorm_counter
    _gemm_seq_counters = {}
    _rmsnorm_counter = 0


# RMSNorm names in order of appearance within a Block.
# For CSA layers there are more norms (compressor, indexer).
# We provide enough names and fall back to generic.
_RMMSNORM_NAMES = [
    "hc_pre_norm",       # dim=28672 (hc_mult*dim), before attention
    "attn_norm",         # dim=7168
    "q_norm",            # dim=1536
    "kv_norm",           # dim=512
    "compress_norm",     # dim=512 (for ratio=128) / dim=1024 (for ratio=4)
    "indexer_kv_norm",   # dim=128 (indexer compressor)
    "hc_post_norm",      # not actually rmsnorm but keeping sequence
    "hc_pre_norm_ffn",   # dim=28672, before FFN
    "ffn_norm",          # dim=7168
]
_rmsnorm_counter = 0


def _name_rmsnorm(dim: int) -> str:
    global _rmsnorm_counter
    idx = _rmsnorm_counter
    _rmsnorm_counter += 1
    if idx < len(_RMMSNORM_NAMES):
        return _RMMSNORM_NAMES[idx]
    return f"rmsnorm_{dim}"


def trace_block(model, layer_id: int, B: int = 2, S: int = 128, start_pos: int = 0) -> ComputationGraph:
    """Trace a single Block and return a ComputationGraph."""
    if layer_id >= len(model.layers):
        return trace_mtp_block(model, B=B, S=S, start_pos=start_pos)

    block = model.layers[layer_id]

    def block_forward(x, input_ids):
        return block.forward(x, start_pos=start_pos, input_ids=input_ids)

    fake_x = torch.empty(B, S, model.hc_mult, model.args.dim if hasattr(model, 'args') else 7168, dtype=torch.bfloat16)
    fake_ids = torch.randint(0, 129280, (B, S))

    traced = make_fx(block_forward)(fake_x, fake_ids)
    return _build_graph_from_traced(traced, f"layer_{layer_id}")


def trace_mtp_block(model, B: int = 2, S: int = 128, start_pos: int = 0) -> ComputationGraph:
    """Trace an MTP block and return a ComputationGraph."""
    mtp = model.mtp[0]

    def mtp_forward(x, input_ids):
        return mtp.forward(x, start_pos=start_pos, input_ids=input_ids)

    fake_x = torch.empty(B, S, model.hc_mult, model.args.dim if hasattr(model, 'args') else 7168, dtype=torch.bfloat16)
    fake_ids = torch.randint(0, 129280, (B, S))

    traced = make_fx(mtp_forward)(fake_x, fake_ids)
    return _build_graph_from_traced(traced, "mtp_block")


def _build_graph_from_traced(traced, graph_name: str) -> ComputationGraph:
    """Convert a traced FX GraphModule into a ComputationGraph."""
    _reset_gemm_counters()
    all_nodes = [n for n in traced.graph.nodes if n.op not in ("placeholder", "output")]
    groups = _group_aten_nodes(all_nodes)

    cfg = ComputationGraph(name=graph_name)
    seen_names: dict[str, int] = {}
    for g in groups:
        shape = g["shape"]
        dtype = g["dtype"]
        mem = _tensor_memory(shape, dtype) if shape else 0
        name = g["name"]
        if name in seen_names:
            seen_names[name] += 1
            name = f"{name}_{seen_names[name]}"
        else:
            seen_names[name] = 0
        op = Operator(
            name=name,
            op_type=g["op_type"],
            sub_type=g["sub_type"],
            outputs=[TensorInfo(name, shape, dtype)] if shape else [],
            flops=g["flops"],
            memory_bytes=mem,
            params=g.get("params", {}),
        )
        cfg.add_op(op)

    return cfg
