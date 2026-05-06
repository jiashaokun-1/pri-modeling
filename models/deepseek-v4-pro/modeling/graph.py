from __future__ import annotations

from collections import OrderedDict
from typing import Optional

from .ops import Operator


class ComputationGraph:
    def __init__(self, name: str = ""):
        self.name = name
        self.ops: OrderedDict[str, Operator] = OrderedDict()

    def add_op(self, op: Operator) -> None:
        if op.name in self.ops:
            raise ValueError(f"Duplicate operator name: {op.name}")
        self.ops[op.name] = op

    def get_op(self, name: str) -> Optional[Operator]:
        return self.ops.get(name)

    def topological_order(self) -> list[Operator]:
        visited = set()
        order = []

        def visit(name: str):
            if name in visited:
                return
            visited.add(name)
            op = self.ops[name]
            for dep in op.deps:
                if dep in self.ops:
                    visit(dep)
            order.append(op)

        for name in self.ops:
            visit(name)
        return order

    def validate(self) -> list[str]:
        errors = []
        all_names = set(self.ops.keys())
        for op in self.ops.values():
            for dep in op.deps:
                if dep not in all_names:
                    errors.append(f"{op.name}: missing dependency '{dep}'")

        visited = set()
        in_stack = set()

        def has_cycle(name: str) -> bool:
            visited.add(name)
            in_stack.add(name)
            op = self.ops[name]
            for dep in op.deps:
                if dep not in self.ops:
                    continue
                if dep in in_stack:
                    return True
                if dep not in visited and has_cycle(dep):
                    return True
            in_stack.discard(name)
            return False

        for name in self.ops:
            if name not in visited:
                if has_cycle(name):
                    errors.append(f"Cycle detected involving node: {name}")
                    break

        return errors

    def total_flops(self) -> int:
        return sum(op.flops for op in self.ops.values())

    def total_memory(self) -> int:
        return sum(op.memory_bytes for op in self.ops.values())

    def op_counts_by_type(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for op in self.ops.values():
            key = f"{op.op_type}/{op.sub_type}"
            counts[key] = counts.get(key, 0) + 1
        return counts

    def to_json(self) -> dict:
        return {
            "name": self.name,
            "total_flops": self.total_flops(),
            "total_memory_bytes": self.total_memory(),
            "op_counts": self.op_counts_by_type(),
            "operators": [
                {
                    "name": op.name,
                    "op_type": op.op_type,
                    "sub_type": op.sub_type,
                    "inputs": [{"name": t.name, "shape": t.shape, "dtype": t.dtype} for t in op.inputs],
                    "outputs": [{"name": t.name, "shape": t.shape, "dtype": t.dtype} for t in op.outputs],
                    "flops": op.flops,
                    "memory_bytes": op.memory_bytes,
                    "params": op.params,
                    "deps": op.deps,
                }
                for op in self.ops.values()
            ],
        }

    def to_text_table(self, max_width: int = 120) -> str:
        from .serialize import _fmt_layer_ids
        rows = []
        header = (
            f"{'#':>3}  "
            f"{'Name':<28} "
            f"{'Layer':<20} "
            f"{'Type':<10} "
            f"{'SubType':<14} "
            f"{'Output Shape':<22} "
            f"{'Dtype':<6} "
            f"{'FLOPs':>10} "
            f"{'Mem(KB)':>8}"
        )
        rows.append(header)
        rows.append("-" * len(header))

        for i, op in enumerate(self.ops.values()):
            out_shape = str(op.outputs[0].shape) if op.outputs else "-"
            out_dtype = op.outputs[0].dtype if op.outputs else "-"
            mem_kb = op.memory_bytes / 1024 if op.memory_bytes else 0
            flops_str = _format_flops(op.flops)
            layer_str = _fmt_layer_ids((op.params or {}).get("layer_ids", []))
            rows.append(
                f"{i:>3}  "
                f"{op.name[:28]:<28} "
                f"{layer_str[:20]:<20} "
                f"{op.op_type:<10} "
                f"{op.sub_type:<14} "
                f"{out_shape:<22} "
                f"{out_dtype:<6} "
                f"{flops_str:>10} "
                f"{mem_kb:>8.1f}"
            )

        return "\n".join(rows)


def _format_flops(flops: int) -> str:
    if flops == 0:
        return "0"
    if flops >= 1e9:
        return f"{flops / 1e9:.1f}G"
    if flops >= 1e6:
        return f"{flops / 1e6:.1f}M"
    if flops >= 1e3:
        return f"{flops / 1e3:.1f}K"
    return str(flops)
