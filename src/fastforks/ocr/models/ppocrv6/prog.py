"""A Paddle inference program read without PyTorch: the same operator list as `net.Program`, parameters as NumPy.

`Program` here parses `inference.json` and folds what depends on constants only, as `net.Program._static` does, with
NumPy. Floating values are `Arr`s: the few tensor methods the MLX builders (`mlx_net`, `shared.mlx_conv`,
`swin_sr.mlx_net.arr`) call (`detach().double().numpy()`, `permute`, `reshape`, `shape`), on an ndarray.
"""

# ruff: noqa: ANN401 - the operators take the program's mixed arguments
from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping
    from pathlib import Path

__all__ = ["OPS", "Arr", "Program"]


class Arr:
    """A floating NumPy array with the tensor methods the MLX builders read weights through."""

    __slots__ = ("a",)

    def __init__(self, a: Any) -> None:
        """Wrap `a`."""
        self.a = np.asarray(a)

    @property
    def shape(self) -> tuple[int, ...]:
        """The array's shape."""
        return self.a.shape

    @property
    def ndim(self) -> int:
        """The number of axes."""
        return self.a.ndim

    def detach(self) -> Arr:
        """Itself."""
        return self

    def double(self) -> Arr:
        """In float64."""
        return Arr(self.a.astype(np.float64))

    def float(self) -> Arr:
        """In float32."""
        return Arr(self.a.astype(np.float32))

    def element_size(self) -> int:
        """Bytes of one element."""
        return self.a.itemsize

    def numpy(self) -> np.ndarray:
        """The array."""
        return self.a

    def permute(self, *axes: int) -> Arr:
        """Transposed."""
        return Arr(self.a.transpose(*axes))

    def reshape(self, *shape: Any) -> Arr:
        """Reshaped to `shape` (ints or one sequence)."""
        return Arr(self.a.reshape(shape[0] if len(shape) == 1 and not isinstance(shape[0], int) else shape))

    def is_floating_point(self) -> bool:
        """Whether the dtype is floating."""
        return self.a.dtype.kind == "f"

    def numel(self) -> int:
        """The element count."""
        return self.a.size

    def __array__(self, dtype: Any = None, copy: Any = None) -> np.ndarray:  # noqa: D105
        return self.a if dtype is None else self.a.astype(dtype)


OPS: dict[str, Callable[..., Any]] = {}


def _nd(x: Any) -> Any:
    return x.a if isinstance(x, Arr) else x


def _wrap(x: Any) -> Any:
    return Arr(x) if isinstance(x, np.ndarray) and x.dtype.kind == "f" else x


def _ints(v: Any) -> list[int]:
    return [int(i) for i in np.asarray(_nd(v)).reshape(-1)]


def _op(name: str) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
    def deco(fn: Callable[..., Any]) -> Callable[..., Any]:
        def run(*args: Any, **kw: Any) -> Any:
            return _wrap(fn(*[_nd(a) for a in args], **kw))

        OPS[name] = run
        return fn

    return deco


@_op("full")
def _full(*, shape: Any, value: Any, dtype: Any, **_: Any) -> np.ndarray:
    return np.full(shape, value, dtype=np.dtype(str(dtype).removeprefix("paddle.")))


@_op("full_int_array")
def _full_ints(*, value: Any, **_: Any) -> list[int]:
    return list(value)


@_op("reshape")
def _reshape(x: Any, shape: Any) -> np.ndarray:
    x = np.asarray(x)
    return x.reshape([x.shape[i] if d == 0 else d for i, d in enumerate(_ints(shape))])


@_op("combine")
def _combine(*xs: Any) -> list[Any]:
    return list(xs)


@_op("concat")
def _concat(xs: Any, axis: Any = 0) -> np.ndarray:
    return np.concatenate([np.atleast_1d(_nd(x)) for x in xs], _ints(axis)[0] if not isinstance(axis, int) else axis)


@_op("stack")
def _stack(xs: Any, *, axis: int) -> np.ndarray:
    return np.stack([np.asarray(_nd(x)) for x in xs], axis)


@_op("slice")
def _slice(x: Any, starts: Any, ends: Any, *, axes: Any, decrease_axis: Any, **_: Any) -> np.ndarray:
    x = np.asarray(x)
    idx = [slice(None)] * x.ndim
    for a, s, e in zip(axes, _ints(starts), _ints(ends), strict=True):
        idx[a] = slice(s, e)
    out = x[tuple(idx)]
    for a in sorted(decrease_axis, reverse=True):
        out = out.squeeze(a)
    return out


@_op("unsqueeze")
def _unsqueeze(x: Any, axes: Any) -> np.ndarray:
    x = np.asarray(x)
    for a in sorted(_ints(axes)):
        x = np.expand_dims(x, a)
    return x


@_op("squeeze")
def _squeeze(x: Any, axes: Any) -> np.ndarray:
    x = np.asarray(x)
    drop = {a % x.ndim for a in _ints(axes)}
    return x.reshape([d for i, d in enumerate(x.shape) if i not in drop])


@_op("shape64")
def _shape64(x: Any) -> np.ndarray:
    return np.array(np.asarray(x).shape, dtype=np.int64)


@_op("assign")
def _assign(x: Any) -> Any:
    return x


@_op("add")
def _add(x: Any, y: Any) -> Any:
    return np.add(x, y)


@_op("multiply")
def _mul(x: Any, y: Any) -> Any:
    return np.multiply(x, y)


@_op("transpose")
def _transpose(x: Any, *, perm: Any) -> np.ndarray:
    return np.asarray(x).transpose(perm)


def _attr(a: dict[str, Any]) -> Any:
    d = a["D"]
    if isinstance(d, list):
        return [x["D"] if isinstance(x, dict) else x for x in d]
    return d


_CONV = {"conv2d", "depthwise_conv2d"}
_STATIC = {"full", "full_int_array", "reshape", "combine", "concat"}


class Program:
    """The operators of a Paddle PIR `inference.json` with the parameters of `inference.pdiparams`, in NumPy."""

    OPS = OPS

    def __init__(self, program: Path, arrays: Mapping[str, np.ndarray]) -> None:
        """Read the operator list, fold the static operators and keep the parameters."""
        ops = json.loads(program.read_text(encoding="utf-8"))["program"]["regions"][0]["blocks"][0]["ops"]
        self.steps: list[tuple[str, list[int], dict[str, Any], list[int]]] = []
        self.param_ids: dict[int, str] = {}
        self.input_id = self.output_id = -1
        for o in ops:
            kind = o["#"]
            if kind == "p":
                pid = o["O"]["%"]
                self.param_ids[pid] = f"p{pid}"
                setattr(self, f"p{pid}", Arr(arrays[o["A"][3]]))
                continue
            name = kind.split(".", 1)[1]
            attrs = {a["N"]: _attr(a["AT"]) for a in o.get("A", []) if isinstance(a, dict) and "N" in a}
            attrs.pop("struct_name", None)
            ins, outs = [i["%"] for i in o.get("I", [])], [x["%"] for x in o.get("O", [])]
            if name == "data":
                self.input_id = outs[0]
            elif name == "fetch":
                self.output_id = ins[0]
            else:
                self.steps.append((name, ins, attrs, outs))
        self._static()

    def _static(self) -> None:
        known: dict[int, Any] = {pid: getattr(self, n) for pid, n in self.param_ids.items()}
        known[0] = None
        rest = []
        for step in self.steps:
            name, ins, attrs, outs = step
            if all(i in known for i in ins) and name in _STATIC:
                known[outs[0]] = OPS[name](*[known[i] for i in ins], **_kw(name, attrs))
            else:
                rest.append(step)
        self.steps = rest
        self._fuse_bias(known)
        used = {i for _, ins, _, _ in self.steps for i in ins}
        self.consts: dict[int, Any] = {}
        self.bufs: dict[int, str] = {}
        for pid, name in self.param_ids.items():
            if pid in used:
                self.bufs[pid] = name
            else:
                delattr(self, name)
        for i, v in known.items():
            if i in self.param_ids or i not in used:
                continue
            if isinstance(v, Arr):
                setattr(self, f"c{i}", v)
                self.bufs[i] = f"c{i}"
            else:
                self.consts[i] = v.tolist() if isinstance(v, np.ndarray) else v

    def _fuse_bias(self, known: dict[int, Any]) -> None:
        """`conv -> add(reshape(bias))` as one convolution with a bias."""
        uses: dict[int, int] = {}
        for _, ins, _, _ in self.steps:
            for i in ins:
                uses[i] = uses.get(i, 0) + 1
        out: list[tuple[str, list[int], dict[str, Any], list[int]]] = []
        for step in self.steps:
            name, ins, _, outs = step
            prev = out[-1] if out else None
            if name == "add" and prev is not None and prev[0] in _CONV and prev[3][0] in ins and uses[prev[3][0]] == 1:
                other = ins[1] if ins[0] == prev[3][0] else ins[0]
                b = known.get(other)
                if isinstance(b, Arr) and b.ndim == 4 and b.shape[0] == b.shape[2] == b.shape[3] == 1:  # noqa: PLR2004
                    out[-1] = (prev[0], [*prev[1], other], prev[2], outs)
                    continue
            out.append(step)
        self.steps = out


def _kw(name: str, attrs: dict[str, Any]) -> dict[str, Any]:
    if name == "full":
        return {k: attrs[k] for k in ("shape", "value", "dtype")}
    if name == "full_int_array":
        return {"value": attrs["value"]}
    return {k: v for k, v in attrs.items() if k == "axis"}
