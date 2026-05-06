from __future__ import annotations

from dataclasses import dataclass, field


DTYPE_SIZE = {
    "bf16": 2, "bfloat16": 2,
    "fp16": 2, "float16": 2,
    "fp32": 4, "float32": 4,
    "fp64": 8, "float64": 8,
    "fp8": 1, "float8_e4m3fn": 1,
    "fp4": 0.5, "float4_e2m1fn_x2": 0.5,
    "e8m0": 1, "float8_e8m0fnu": 1,
    "int8": 1,
    "int32": 4,
    "int64": 8,
    "bool": 1,
}


def dtype_bytes(dtype: str) -> float:
    return DTYPE_SIZE.get(dtype, 4)


@dataclass
class TensorInfo:
    name: str
    shape: list[int]
    dtype: str

    def num_elements(self) -> int:
        n = 1
        for s in self.shape:
            n *= s
        return n

    def memory_bytes(self) -> float:
        return self.num_elements() * dtype_bytes(self.dtype)


# Op types
OP_COMPUTE = "compute"
OP_NORM = "norm"
OP_QUANT = "quant"
OP_COMM = "comm"
OP_ATTENTION = "attention"
OP_ROUTING = "routing"
OP_EMBED = "embed"
OP_CONTROL = "control"

OP_TYPES = {OP_COMPUTE, OP_NORM, OP_QUANT, OP_COMM, OP_ATTENTION, OP_ROUTING, OP_EMBED, OP_CONTROL}


@dataclass
class Operator:
    name: str
    op_type: str
    sub_type: str
    inputs: list[TensorInfo] = field(default_factory=list)
    outputs: list[TensorInfo] = field(default_factory=list)
    flops: int = 0
    memory_bytes: int = 0
    params: dict = field(default_factory=dict)
    deps: list[str] = field(default_factory=list)
    fx_node: str = ""


def tensor_memory(tensors: list[TensorInfo]) -> int:
    return sum(int(t.memory_bytes()) for t in tensors)
