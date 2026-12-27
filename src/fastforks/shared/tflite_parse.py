"""The `.tflite` flatbuffer reader (`parse`) and TFLite's shape rules: NumPy only, no PyTorch.

`fastforks.shared.tflite` (the torch network) and `fastforks.shared.mlx_tflite` read graphs through this module.
"""

# ruff: noqa: PLR2004
from __future__ import annotations

import struct
from dataclasses import dataclass
from typing import TYPE_CHECKING, TypeAlias

import numpy as np

if TYPE_CHECKING:
    import mmap

__all__ = ["Graph", "Op", "parse"]

# builtin operator codes (tensorflow/lite/schema/schema.fbs `BuiltinOperator`)
ADD, AVERAGE_POOL_2D, CONCATENATION, CONV_2D, DEPTHWISE_CONV_2D, DEQUANTIZE = 0, 1, 2, 3, 4, 6
FULLY_CONNECTED, LOGISTIC, MAX_POOL_2D, MUL, RELU, RESHAPE, RESIZE_BILINEAR = 9, 14, 17, 18, 19, 22, 23
PAD, MEAN, PRELU = 34, 40, 54

_NP_TYPES = {0: np.float32, 1: np.float16, 2: np.int32, 3: np.uint8, 4: np.int64, 6: np.bool_}  # TensorType


_Bytes: TypeAlias = bytes  # `_Table.bytes` shadows the builtin in annotations


class _Table:
    """A flatbuffer table: field `i` is at vtable slot `i` (absent fields give the default)."""

    def __init__(self, buf: _Bytes | mmap.mmap, pos: int) -> None:
        self.buf, self.pos = buf, pos
        vt = pos - struct.unpack_from("<i", buf, pos)[0]
        self.vt = vt
        self.vt_size = struct.unpack_from("<H", buf, vt)[0]
        self._scalars: dict[tuple[int, str], int | None] = {}

    def _slot(self, i: int) -> int:
        o = 4 + 2 * i
        return struct.unpack_from("<H", self.buf, self.vt + o)[0] if o < self.vt_size else 0

    def scalar(self, i: int, fmt: str, default: int = 0) -> int:
        if (i, fmt) in self._scalars:  # read at build time by `prefetch`: no struct call while dynamo traces forward
            v = self._scalars[i, fmt]
            return default if v is None else v
        o = self._slot(i)
        return struct.unpack_from("<" + fmt, self.buf, self.pos + o)[0] if o else default

    def prefetch(self) -> None:
        """Read every scalar field (as int8, int32 and uint32) now; the later `scalar` calls are dict lookups."""
        for i in range(max(self.vt_size - 4, 0) // 2):
            for fmt in "biI":
                o = self._slot(i)
                size = struct.calcsize(fmt)
                ok = o and self.pos + o + size <= len(self.buf)
                self._scalars[i, fmt] = struct.unpack_from("<" + fmt, self.buf, self.pos + o)[0] if ok else None

    def _vec(self, i: int) -> tuple[int, int] | None:
        o = self._slot(i)
        if not o:
            return None
        p = self.pos + o
        p += struct.unpack_from("<I", self.buf, p)[0]
        return p + 4, struct.unpack_from("<I", self.buf, p)[0]

    def ints(self, i: int, fmt: str = "i") -> list[int]:
        v = self._vec(i)
        if v is None:
            return []
        return list(struct.unpack_from(f"<{v[1]}{fmt}", self.buf, v[0]))

    def bytes(self, i: int) -> _Bytes:
        v = self._vec(i)
        return b"" if v is None else self.buf[v[0] : v[0] + v[1]]

    def string(self, i: int) -> str:
        return self.bytes(i).decode()

    def table(self, i: int) -> _Table | None:
        o = self._slot(i)
        if not o:
            return None
        p = self.pos + o
        return _Table(self.buf, p + struct.unpack_from("<I", self.buf, p)[0])

    def tables(self, i: int) -> list[_Table]:
        v = self._vec(i)
        if v is None:
            return []
        out = []
        for k in range(v[1]):
            p = v[0] + 4 * k
            out.append(_Table(self.buf, p + struct.unpack_from("<I", self.buf, p)[0]))
        return out


@dataclass(frozen=True)
class Op:
    """One operator: builtin code, tensor ids and the options table."""

    code: int
    inputs: tuple[int, ...]
    outputs: tuple[int, ...]
    opts: _Table | None


@dataclass(frozen=True)
class Graph:
    """One subgraph: tensor names / shapes, constants (float32 arrays), operators and the input / output ids."""

    names: list[str]
    shapes: list[list[int]]
    consts: dict[int, np.ndarray]
    ops: list[Op]
    inputs: list[int]
    outputs: list[int]


def _constant(data: _Bytes | mmap.mmap, buffer: _Table, dtype: type[np.generic]) -> np.ndarray | None:
    """The values of a buffer: inline, or (files above 2 GB or written that way) at `offset`, `size` in the file."""
    offset, size = buffer.scalar(1, "Q"), buffer.scalar(2, "Q")
    if offset > 1:  # 0 and 1 mark an absent buffer
        return np.frombuffer(data, dtype, size // np.dtype(dtype).itemsize, offset)
    raw = buffer.bytes(0)
    return np.frombuffer(raw, dtype) if raw else None


def parse(data: _Bytes | mmap.mmap, subgraph: int = 0) -> Graph:
    """The graph of a `.tflite` file: its first subgraph, or another one (a file with several signatures)."""
    root = _Table(data, struct.unpack_from("<I", data, 0)[0])
    codes = [t.scalar(3, "i", t.scalar(0, "b")) for t in root.tables(1)]
    buffers = root.tables(4)
    sub = root.tables(2)[subgraph]
    names, shapes, consts = [], [], {}
    for i, t in enumerate(sub.tables(0)):
        names.append(t.string(3))
        shapes.append(t.ints(0))
        values = _constant(data, buffers[t.scalar(2, "I")], _NP_TYPES[t.scalar(1, "b")])
        if values is not None:
            consts[i] = values.reshape(shapes[-1])
    ops = [Op(codes[o.scalar(0, "I")], tuple(o.ints(1)), tuple(o.ints(2)), o.table(4)) for o in sub.tables(3)]
    return Graph(names, shapes, consts, ops, sub.ints(1), sub.ints(2))


def _same_pad(size: int, k: int, stride: int, dilation: int = 1) -> tuple[int, int]:
    """TensorFlow SAME padding (before, after): the extra pixel of an odd total goes after."""
    out = -(-size // stride)
    total = max((out - 1) * stride + (k - 1) * dilation + 1 - size, 0)
    return total // 2, total - total // 2


def _nhwc_axis(axis: int, rank: int) -> int:
    """Axis of an NHWC tensor in the NCHW tensor used here (rank 4); other ranks keep it."""
    axis %= rank
    return {0: 0, 1: 2, 2: 3, 3: 1}[axis] if rank == 4 else axis
