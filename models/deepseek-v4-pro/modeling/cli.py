"""CLI entry point for DeepSeek V4 performance modeling."""
from __future__ import annotations

import argparse
import os

from .config import ModelConfig
from .forward import build_forward_graph, _TRACE_B, _TRACE_S
from .backward import build_backward_graph
from .parallel import ParallelConfig, apply_parallel
from .serialize import format_text, format_json, format_summary, write_excel
from .graph import ComputationGraph


def main():
    parser = argparse.ArgumentParser(description="DeepSeek V4 Pro Performance Modeling")
    parser.add_argument("--config", type=str, required=True, help="Path to config.json")
    parser.add_argument("--batch-size", type=int, default=4, help="Batch size")
    parser.add_argument("--seq-len", type=int, default=4096, help="Sequence length")
    parser.add_argument("--tp", type=int, default=1, help="Tensor parallelism")
    parser.add_argument("--dp", type=int, default=1, help="Data parallelism")
    parser.add_argument("--pp", type=int, default=1, help="Pipeline parallelism")
    parser.add_argument("--ep", type=int, default=0, help="Expert parallelism (0=tp)")
    parser.add_argument("--direction", choices=["forward", "backward", "both"], default="forward")
    parser.add_argument("--output", choices=["text", "json", "summary", "excel"], default="text")
    parser.add_argument("--output-dir", default="outputs",
                        help="Directory for excel output (default: outputs)")
    args = parser.parse_args()

    config = ModelConfig.from_json(args.config)
    inference_path = os.path.dirname(os.path.abspath(args.config))

    config_str = (
        f"B={args.batch_size}, S={args.seq_len}, "
        f"TP={args.tp}, DP={args.dp}, PP={args.pp}, EP={args.ep or args.tp}"
    )
    print(f"Config: {config_str}")
    print(f"Model: dim={config.dim}, layers={config.n_layers}, heads={config.n_heads}")
    print(f"Experts: {config.n_routed_experts} routed, {config.n_activated_experts} activated")
    print()

    B, S = args.batch_size, args.seq_len
    tokens_scale = (B * S) / (_TRACE_B * _TRACE_S)

    # Build forward graph
    print("Tracing forward graph...")
    fwd_graph, layer_graphs = build_forward_graph(
        config, inference_path, B=B, S=S, tp=args.tp, ep=args.ep or args.tp
    )

    # Apply parallel strategy
    parallel = ParallelConfig(tp=args.tp, dp=args.dp, pp=args.pp, ep=args.ep)
    if args.tp > 1 or args.pp > 1:
        fwd_graph = apply_parallel(fwd_graph, parallel, B, S, config.dim, config.vocab_size)

    if args.output == "excel":
        config_abs = os.path.abspath(args.config)
        model_name = os.path.basename(os.path.dirname(os.path.dirname(config_abs)))
        os.makedirs(args.output_dir, exist_ok=True)
        excel_path = os.path.join(args.output_dir, f"{model_name}-{args.output}.xlsx")

        if args.direction == "forward":
            write_excel(fwd_graph, excel_path, config_str=config_str)
        elif args.direction == "backward":
            print("Building backward graph...")
            bwd_graph = build_backward_graph(fwd_graph, tokens_scale=tokens_scale)
            write_excel(bwd_graph, excel_path, config_str=config_str)
        else:
            write_excel(fwd_graph, excel_path,
                        config_str=config_str + " (forward)",
                        sheet_suffix="forward", append=False)
            print("Building backward graph...")
            bwd_graph = build_backward_graph(fwd_graph, tokens_scale=tokens_scale)
            write_excel(bwd_graph, excel_path,
                        config_str=config_str + " (backward)",
                        sheet_suffix="backward", append=True)
        print(f"Wrote {excel_path}")
    elif args.direction == "forward":
        _output(fwd_graph, args.output, config_str)
    elif args.direction == "backward":
        print("Building backward graph...")
        bwd_graph = build_backward_graph(fwd_graph, tokens_scale=tokens_scale)
        _output(bwd_graph, args.output, config_str)
    else:
        _output(fwd_graph, args.output, config_str + " (forward)")
        print()
        print("--- Backward ---")
        bwd_graph = build_backward_graph(fwd_graph, tokens_scale=tokens_scale)
        _output(bwd_graph, args.output, config_str + " (backward)")

    # Also print per-layer-type summary
    print()
    print("--- Layer Type Details ---")
    from .config import get_layer_representatives
    reps = get_layer_representatives(config)
    for lt, layer_ids in reps.items():
        if lt in layer_graphs:
            lg = layer_graphs[lt]
            print(f"  {lt} (x{len(layer_ids)}, layers {layer_ids[:5]}...): "
                  f"{len(lg.ops)} ops, {_fmt(lg.total_flops())} FLOPs")


def _output(graph: ComputationGraph, fmt: str, config_str: str = ""):
    if fmt == "text":
        print(format_text(graph, config_str))
    elif fmt == "json":
        print(format_json(graph))
    elif fmt == "summary":
        print(format_summary(graph))


def _fmt(flops: int) -> str:
    if flops >= 1e9:
        return f"{flops / 1e9:.2f}G"
    if flops >= 1e6:
        return f"{flops / 1e6:.2f}M"
    return str(flops)


if __name__ == "__main__":
    main()
