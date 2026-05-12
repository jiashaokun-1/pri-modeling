"""Output formatting for computation graphs."""
from __future__ import annotations

import json
import os

from .graph import ComputationGraph
from .ops import OP_COMM, dtype_bytes


def format_text(graph: ComputationGraph, config_str: str = "") -> str:
    lines = []
    lines.append("=" * 80)
    lines.append("DeepSeek V4 Pro Computation Graph")
    if config_str:
        lines.append(config_str)
    lines.append("=" * 80)
    lines.append("")
    lines.append(graph.to_text_table())
    lines.append("")
    lines.append("--- Summary ---")
    lines.append(f"Total operators: {len(graph.ops)}")
    lines.append(f"Total FLOPs: {_fmt_flops(graph.total_flops())}")

    mem = graph.total_memory()
    lines.append(f"Total memory: {_fmt_bytes(mem)}")

    comm_ops = [op for op in graph.ops.values() if op.op_type == OP_COMM]
    if comm_ops:
        lines.append(f"Communication ops: {len(comm_ops)}")
        by_type: dict[str, int] = {}
        for op in comm_ops:
            by_type[op.sub_type] = by_type.get(op.sub_type, 0) + 1
        for ct, cnt in sorted(by_type.items()):
            lines.append(f"  {ct}: {cnt}")

    counts = graph.op_counts_by_type()
    lines.append("")
    lines.append("Op breakdown:")
    for k, v in sorted(counts.items()):
        lines.append(f"  {k}: {v}")

    return "\n".join(lines)


def format_summary(graph: ComputationGraph) -> str:
    lines = []
    lines.append(f"Operators: {len(graph.ops)}")
    lines.append(f"FLOPs: {_fmt_flops(graph.total_flops())}")
    lines.append(f"Memory: {_fmt_bytes(graph.total_memory())}")

    counts = graph.op_counts_by_type()
    for k, v in sorted(counts.items()):
        lines.append(f"  {k}: {v}")

    comm_ops = [op for op in graph.ops.values() if op.op_type == OP_COMM]
    total_comm_bytes = sum(op.memory_bytes for op in comm_ops)
    lines.append(f"Comm volume: {_fmt_bytes(total_comm_bytes)}")

    return "\n".join(lines)


def format_json(graph: ComputationGraph) -> str:
    return json.dumps(graph.to_json(), indent=2)


def _fmt_flops(flops: int) -> str:
    if flops >= 1e12:
        return f"{flops / 1e12:.2f}T"
    if flops >= 1e9:
        return f"{flops / 1e9:.2f}G"
    if flops >= 1e6:
        return f"{flops / 1e6:.2f}M"
    if flops >= 1e3:
        return f"{flops / 1e3:.2f}K"
    return str(flops)


def _fmt_bytes(b: int) -> str:
    if b >= 1e12:
        return f"{b / 1e12:.2f} TB"
    if b >= 1e9:
        return f"{b / 1e9:.2f} GB"
    if b >= 1e6:
        return f"{b / 1e6:.2f} MB"
    if b >= 1e3:
        return f"{b / 1e3:.2f} KB"
    return f"{b} B"


def _shape_n(op) -> int:
    """Product of output shape elements."""
    if not op.outputs:
        return 0
    n = 1
    for s in op.outputs[0].shape:
        n *= s
    return n


def _shape_product_str(shape: list[int]) -> str:
    return "×".join(str(s) for s in shape)


def _flops_formula(op) -> str:
    """Return 'symbolic = numeric' FLOPs formula string."""
    st = op.sub_type
    params = op.params or {}
    n = _shape_n(op)
    count = params.get("count", 1)
    count_str = f" ×{count}(count)" if count > 1 else ""

    # GEMM
    if st in ("gemm", "batched_gemm"):
        M, N, K = params.get("M", 0), params.get("N", 0), params.get("K", 0)
        if M and N and K:
            base = f"2×M×N×K = 2×{M}×{N}×{K}"
            # Derive tokens_scale from actual FLOPs vs base×count
            base_val = 2 * M * N * K
            if base_val and op.flops and count:
                ts = op.flops / (base_val * count)
                ts_str = f" ×{ts:.1f}(tokens_scale)" if abs(ts - 1.0) > 0.01 else ""
            else:
                ts_str = ""
            return base + count_str + ts_str
        return "2×M×N×K"

    # Norm
    if st == "rms_norm":
        if n:
            base = f"4×n = 4×{n}"
            base_val = 4 * n
            ts_str = _tokens_scale_str(op, base_val, count)
            return base + count_str + ts_str
        return "4×n"

    # RoPE
    if st == "rope":
        if n:
            base = f"3×n = 3×{n}"
            base_val = 3 * n
            ts_str = _tokens_scale_str(op, base_val, count)
            return base + count_str + ts_str
        return "3×n"

    # Quantization
    if st == "fp8_quant":
        if n:
            base_val = 3 * n + n // 128
            base = f"3×n + n÷128 = 3×{n} + {n}÷128"
            ts_str = _tokens_scale_str(op, base_val, count)
            return base + count_str + ts_str
        return "3×n + n÷128"

    # Sinkhorn
    if st == "sinkhorn":
        if op.outputs and n:
            shape = op.outputs[0].shape
            # Stored shape is [B*S, hc_mult] or [B, S, hc_mult]; last dim = hc_mult
            hc = shape[-1]
            bs = n // hc if hc else 0
            base_val = 20 * 4 * bs * hc * hc
            base = f"20×4×(B×S)×hc² = 20×4×{bs}×{hc}²"
            ts_str = _tokens_scale_str(op, base_val, count)
            return base + count_str + ts_str
        return "iters×4×n×hc_mult²"

    # Elementwise ops
    _ELEM_MULTIPLIER = {"silu": 3, "softmax": 3, "softplus": 2, "sigmoid": 2, "sqrt": 1, "clamp": 1}
    if st in _ELEM_MULTIPLIER:
        mult = _ELEM_MULTIPLIER[st]
        base_val = mult * n
        base = f"{mult}×n = {mult}×{n}" if n else f"{mult}×n"
        ts_str = _tokens_scale_str(op, base_val, count)
        return base + count_str + ts_str

    # HC head
    if st == "hc_head":
        hc_mult = params.get("hc_mult", 0)
        if op.outputs:
            shape = op.outputs[0].shape
            if len(shape) == 3:
                dim = shape[-1]
                bs = shape[0] * shape[1]
                return f"dim×hc_mult×4×B×S = {dim}×{hc_mult}×4×{bs}"
        return "dim×hc_mult×4×B×S"

    # Backward variants
    if st == "gemm_backward":
        return "2×fwd_flops"
    if st.endswith("_backward"):
        return "2×fwd_flops"

    # Embedding
    if st == "embedding":
        return "0 (lookup)"

    # Sparse attention
    if st == "sparse_attn":
        return "2×B×S×h×d×topk + 3×B×S×h×topk + 2×B×S×h×d×topk"

    # Communication
    if op.op_type == "comm":
        return "0"

    # Fallback
    if n:
        return f"n = {n}"
    return ""


def _tokens_scale_str(op, base_val: int, count: int) -> str:
    """Derive tokens_scale from op.flops and base_val×count."""
    if not base_val or not count or not op.flops:
        return ""
    ts = op.flops / (base_val * count)
    if abs(ts - 1.0) > 0.01:
        return f" ×{ts:.1f}(tokens_scale)"
    return ""


def _mem_formula(op) -> str:
    """Return 'prod(shape)×sizeof(dtype) = numeric' memory formula string."""
    if not op.outputs:
        return "0"
    out = op.outputs[0]
    shape = out.shape
    dt = out.dtype
    if not shape:
        return "0"
    db = dtype_bytes(dt)
    n = 1
    for s in shape:
        n *= s
    shape_str = _shape_product_str(shape)
    return f"prod(shape)×sizeof({dt}) = {shape_str}×{db}B"


_OPERATORS_HEADER = [
    "#", "Name", "Layer", "OpType", "SubType", "OutputShape", "Dtype",
    "FLOPs Formula", "FLOPs", "FLOPs (human)",
    "Mem Formula", "Mem (bytes)", "Mem (KB)",
    "LayerType", "Count", "M", "N", "K", "Parallel", "Deps",
]


def _fmt_layer_ids(layer_ids: list) -> str:
    if not layer_ids:
        return ""
    if len(layer_ids) == 1:
        return f"Layer {layer_ids[0]}"
    ids = sorted(layer_ids)
    step = ids[1] - ids[0] if len(ids) > 1 else 1
    if step > 0 and all(ids[i] - ids[i - 1] == step for i in range(1, len(ids))):
        if step == 1:
            return f"Layer {ids[0]}-{ids[-1]}"
        return f"Layer {ids[0]}-{ids[-1]} (step {step})"
    return "Layer " + ",".join(str(i) for i in ids)


def _operator_row(idx: int, op) -> list:
    out = op.outputs[0] if op.outputs else None
    out_shape = str(out.shape) if out else ""
    out_dtype = out.dtype if out else ""
    params = op.params or {}
    return [
        idx,
        op.name,
        _fmt_layer_ids(params.get("layer_ids", [])),
        op.op_type,
        op.sub_type,
        out_shape,
        out_dtype,
        _flops_formula(op),
        int(op.flops),
        _fmt_flops(op.flops),
        _mem_formula(op),
        int(op.memory_bytes),
        round(op.memory_bytes / 1024, 3) if op.memory_bytes else 0,
        params.get("layer_type", ""),
        params.get("count", 1),
        params.get("M", ""),
        params.get("N", ""),
        params.get("K", ""),
        params.get("parallel", ""),
        ", ".join(op.deps),
    ]


def _summary_rows(graph: ComputationGraph, config_str: str = "") -> list[tuple]:
    """Return (key, value) rows summarizing the graph, for tabular emission."""
    rows: list[tuple] = []
    if config_str:
        rows.append(("Config", config_str))
    rows.append(("Total operators", len(graph.ops)))
    rows.append(("Total FLOPs", _fmt_flops(graph.total_flops())))
    rows.append(("Total FLOPs (raw)", graph.total_flops()))
    rows.append(("Total memory", _fmt_bytes(graph.total_memory())))
    rows.append(("Total memory (raw)", graph.total_memory()))

    comm_ops = [op for op in graph.ops.values() if op.op_type == OP_COMM]
    total_comm_bytes = sum(op.memory_bytes for op in comm_ops)
    rows.append(("Communication ops", len(comm_ops)))
    rows.append(("Comm volume", _fmt_bytes(total_comm_bytes)))
    rows.append(("Comm volume (raw)", total_comm_bytes))

    if comm_ops:
        rows.append(("", ""))
        rows.append(("Comm sub_type", "count / bytes"))
        by_type: dict[str, list[int]] = {}
        for op in comm_ops:
            ent = by_type.setdefault(op.sub_type, [0, 0])
            ent[0] += 1
            ent[1] += op.memory_bytes
        for st, (cnt, byts) in sorted(by_type.items()):
            rows.append((st, f"{cnt} / {_fmt_bytes(byts)}"))

    rows.append(("", ""))
    rows.append(("Op breakdown (op_type/sub_type)", "count"))
    for k, v in sorted(graph.op_counts_by_type().items()):
        rows.append((k, v))
    return rows


def write_excel(
    graph: ComputationGraph,
    path: str,
    config_str: str = "",
    sheet_suffix: str = "",
    append: bool = False,
) -> None:
    """Write the computation graph to a .xlsx file.

    Sheets:
        Operators[ (suffix)]: one row per operator
        Summary[ (suffix)]:  key/value statistics

    When append=True, opens an existing workbook and adds new sheets to it.
    """
    from openpyxl import Workbook, load_workbook
    from openpyxl.utils import get_column_letter

    if append and os.path.exists(path):
        wb = load_workbook(path)
    else:
        wb = Workbook()
        # Remove the default empty sheet that Workbook() creates.
        default = wb.active
        wb.remove(default)

    ops_title = "Operators" + (f" ({sheet_suffix})" if sheet_suffix else "")
    sum_title = "Summary" + (f" ({sheet_suffix})" if sheet_suffix else "")

    ops_ws = wb.create_sheet(title=ops_title)
    ops_ws.append(_OPERATORS_HEADER)
    for idx, op in enumerate(graph.ops.values()):
        ops_ws.append(_operator_row(idx, op))
    ops_ws.freeze_panes = "A2"

    # Force integer columns to display as plain numbers (no scientific notation).
    flops_col = _OPERATORS_HEADER.index("FLOPs") + 1
    mem_col = _OPERATORS_HEADER.index("Mem (bytes)") + 1
    for row in ops_ws.iter_rows(min_row=2, min_col=flops_col, max_col=flops_col):
        for cell in row:
            cell.number_format = "0"
    for row in ops_ws.iter_rows(min_row=2, min_col=mem_col, max_col=mem_col):
        for cell in row:
            cell.number_format = "0"

    _autosize_columns(ops_ws, _OPERATORS_HEADER, sample_rows=200)

    sum_ws = wb.create_sheet(title=sum_title)
    sum_ws.append(["Key", "Value"])
    direction_label = sheet_suffix if sheet_suffix else "—"
    sum_ws.append(["Direction", direction_label])
    for k, v in _summary_rows(graph, config_str=config_str):
        sum_ws.append([k, v])
    sum_ws.freeze_panes = "A2"
    _autosize_columns(sum_ws, ["Key", "Value"], sample_rows=200)

    wb.save(path)


def _autosize_columns(ws, header: list[str], sample_rows: int = 100) -> None:
    """Set column widths based on header + first N data rows."""
    from openpyxl.utils import get_column_letter

    widths = [len(h) for h in header]
    for row in ws.iter_rows(min_row=2, max_row=1 + sample_rows, values_only=True):
        for i, v in enumerate(row):
            if i >= len(widths):
                continue
            n = len(str(v)) if v is not None else 0
            if n > widths[i]:
                widths[i] = n
    for i, w in enumerate(widths):
        ws.column_dimensions[get_column_letter(i + 1)].width = min(max(w + 2, 8), 60)
