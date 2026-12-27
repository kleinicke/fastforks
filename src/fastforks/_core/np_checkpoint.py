"""Checkpoint files as NumPy arrays, without importing torch.

Reads `.safetensors` files and torch's zip format (`torch.save` since 1.6). The zip reader is a restricted unpickler:
it resolves only torch's tensor rebuild, the storage classes and plain containers (plus the `extra` globals), and
turns every tensor into a NumPy array that views the memory-mapped storage. bfloat16 becomes float32 (NumPy has no
bfloat16; the widening is exact). Legacy (pre-1.6) and TorchScript files are not read here (`UnsupportedFormatError`):
`fastforks._core.checkpoint` reads those with torch.
"""

from __future__ import annotations

import builtins
import json
import pickle
import zipfile
from collections import OrderedDict
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

import numpy as np

from fastforks._core.errors import WeightsError

if TYPE_CHECKING:
    from pathlib import Path

__all__ = ["UnsupportedFormatError", "f64", "load_arrays", "np32"]

_DTYPES = {
    "Float": np.float32,
    "Double": np.float64,
    "Half": np.float16,
    "BFloat16": np.uint16,  # widened to float32 on rebuild
    "Long": np.int64,
    "Int": np.int32,
    "Short": np.int16,
    "Char": np.int8,
    "Byte": np.uint8,
    "Bool": np.bool_,
}
_SAFETENSORS = {
    "F32": np.float32,
    "F64": np.float64,
    "F16": np.float16,
    "BF16": np.uint16,
    "I64": np.int64,
    "I32": np.int32,
    "I16": np.int16,
    "I8": np.int8,
    "U8": np.uint8,
    "BOOL": np.bool_,
}


class UnsupportedFormatError(WeightsError):
    """The file is not one this reader handles (other format or a global it does not know): torch reads it."""


class _Storage:
    """A typed storage: the raw bytes of one `data/<key>` record, viewed as `dtype`."""

    def __init__(self, dtype: type, data: np.ndarray, *, bf16: bool) -> None:
        self.dtype, self.bf16, self.data = dtype, bf16, data


class _StorageType:
    """Stand-in for `torch.<Name>Storage` (only its dtype is used)."""

    def __init__(self, name: str) -> None:
        self.dtype, self.bf16 = _DTYPES[name], name == "BFloat16"


def f64(t: Any) -> np.ndarray:  # noqa: ANN401 - a torch tensor or a NumPy array
    """A checkpoint tensor (torch, or the NumPy array of `Context.state_arrays`) as float64 NumPy."""
    return t.astype(np.float64) if isinstance(t, np.ndarray) else t.detach().double().numpy()


def np32(t: Any) -> np.ndarray:  # noqa: ANN401 - a torch tensor or a NumPy array
    """`f64` for a weight that is only moved or passes one float32 operation before it is stored as float32.

    A floating tensor of at most 32 bits stays float32 (the widening to float64 and the rounding back are the
    identity, and the float64 copy costs 0.1-0.4 s per GB of checkpoint on a conversion-cache miss); float64 and
    non-floating tensors take the `f64` path. Transposing, reshaping, indexing, concatenating, and a single `+`, `-`,
    `*`, `/` between two float32 arrays give the same float32 values as in float64. Do not use it for chains of
    operations, matrix products, reductions, or arithmetic with a Python scalar (NumPy keeps float32 there): those
    stay on `f64`.
    """
    if isinstance(t, np.ndarray):
        return t.astype(np.float32 if t.dtype.kind == "f" and t.dtype.itemsize <= 4 else np.float64)  # noqa: PLR2004
    t = t.detach()
    narrow = t.is_floating_point() and t.element_size() <= 4  # noqa: PLR2004
    return (t.float() if narrow else t.double()).numpy()


def _widen(a: np.ndarray) -> np.ndarray:
    """bfloat16 bits (`uint16`) -> float32."""
    return (a.astype(np.uint32) << 16).view(np.float32)


def _rebuild_tensor(
    storage: _Storage, offset: int, size: tuple[int, ...], stride: tuple[int, ...], *_: object
) -> np.ndarray:
    """`torch._utils._rebuild_tensor_v2`: a strided view of the storage."""
    item = storage.data.itemsize
    last = offset + sum((n - 1) * s for n, s in zip(size, stride, strict=True))
    if min((offset, *size, *stride)) < 0 or (0 not in size and last >= len(storage.data)):
        msg = f"damaged checkpoint: a tensor of shape {size} reaches outside its storage"
        raise WeightsError(msg)
    out = np.lib.stride_tricks.as_strided(
        storage.data[offset:] if size else storage.data[offset : offset + 1],
        shape=size,
        strides=tuple(s * item for s in stride),
        writeable=False,
    )
    return _widen(out) if storage.bf16 else out


def _rebuild_from_type(func: Any, _type: object, args: tuple, *_: object) -> Any:  # noqa: ANN401
    """`torch._tensor._rebuild_from_type_v2`: a tensor subclass (`Parameter`) is its plain tensor here."""
    return func(*args)


def _rebuild_parameter(data: np.ndarray, *_: object) -> np.ndarray:
    """`torch._utils._rebuild_parameter`: a `Parameter` is its data here."""
    return data


def _check(allowed: Mapping[tuple[str, str], object], path: Path) -> type[pickle.Unpickler]:
    class Unpickler(pickle.Unpickler):
        archive: zipfile.ZipFile
        prefix: str

        def find_class(self, module: str, name: str) -> Any:  # noqa: ANN401 - pickle protocol
            if module == "torch" and name.endswith("Storage") and name.removesuffix("Storage") in _DTYPES:
                return _StorageType(name.removesuffix("Storage"))
            try:
                return allowed[module, name]
            except KeyError:
                msg = (
                    f"{path.name}: the checkpoint references {module}.{name}, which is not on the allow-list; "
                    f"re-save the weights with torch.save(model.state_dict(), path)"
                )
                raise UnsupportedFormatError(msg) from None  # torch's own `weights_only` loader decides

        def persistent_load(self, pid: tuple) -> _Storage:
            kind, stype, key, _location, numel = pid[:5]
            if kind != "storage" or not isinstance(stype, _StorageType):
                msg = f"{path.name}: unsupported persistent id {pid[0]!r}"
                raise WeightsError(msg)
            raw = self.archive.read(f"{self.prefix}data/{key}")
            data = np.frombuffer(raw, dtype=stype.dtype, count=numel)
            return _Storage(stype.dtype, data, bf16=stype.bf16)

    return Unpickler


def _zip(path: Path, extra: Mapping[tuple[str, str], object] | None) -> Any:  # noqa: ANN401 - whatever the file holds
    allowed: dict[tuple[str, str], object] = {
        ("collections", "OrderedDict"): OrderedDict,
        ("torch._utils", "_rebuild_tensor_v2"): _rebuild_tensor,
        ("torch._tensor", "_rebuild_from_type_v2"): _rebuild_from_type,
        ("torch._utils", "_rebuild_parameter"): _rebuild_parameter,
        ("torch.nn.parameter", "Parameter"): object,
        ("torch", "Tensor"): object,
        **{
            (m, n): getattr(builtins, n)
            for m in ("builtins", "__builtin__")
            for n in ("list", "dict", "set", "tuple", "int")
        },
        **(extra or {}),
    }
    with zipfile.ZipFile(path) as z:
        names = z.namelist()
        if any("/code/__torch__/" in n for n in names):
            msg = f"{path.name}: a TorchScript archive"
            raise UnsupportedFormatError(msg)
        pkl = next((n for n in names if n.endswith("data.pkl")), None)
        if pkl is None:
            msg = f"{path.name}: a zip file without data.pkl"
            raise UnsupportedFormatError(msg)
        unpickler = _check(allowed, path)(z.open(pkl))
        unpickler.archive, unpickler.prefix = z, pkl.removesuffix("data.pkl")  # ty: ignore[unresolved-attribute] - set for `persistent_load`
        return unpickler.load()


def _safetensors(path: Path) -> dict[str, np.ndarray]:
    """The tensors of a `.safetensors` file as memory-mapped arrays (the format: 8-byte header size, JSON, bytes)."""
    with path.open("rb") as f:
        n = int.from_bytes(f.read(8), "little")
        header = json.loads(f.read(n))
    base = 8 + n
    out: dict[str, np.ndarray] = {}
    for name, info in header.items():
        if name == "__metadata__":
            continue
        start, end = info["data_offsets"]
        shape = tuple(info["shape"])
        dt = _SAFETENSORS[info["dtype"]]
        a = (
            np.memmap(path, dtype=dt, mode="r", offset=base + start, shape=shape)
            if end > start
            else np.zeros(shape, dt)
        )
        out[name] = _widen(a) if info["dtype"] == "BF16" else a
    return out


def load_arrays(
    path: Path,
    *,
    key: str | tuple[str, ...] | None = None,
    strip: str = "module.",
    extra: Mapping[tuple[str, str], object] | None = None,
) -> dict[str, np.ndarray]:
    """The flat state dict of a checkpoint file as NumPy arrays (see the module docstring).

    Args:
        path: Checkpoint file.
        key: Entry of the checkpoint that holds the state dict, or `None` if the file is the state dict.
        strip: Prefix removed from every key; `""` keeps the keys.
        extra: Further allowed globals, `{(module, name): object}`.

    Raises:
        UnsupportedFormatError: Not a safetensors or torch zip file (the caller reads it with torch).
        WeightsError: Unsafe or unreadable file, or no state dict under `key`.
    """
    with path.open("rb") as f:
        head = f.read(4)
    if path.suffix == ".safetensors":
        ckpt: object = _safetensors(path)
        key = None  # a safetensors file is flat: the state dict itself (also a float16 copy of a nested checkpoint)
    elif head[:2] == b"PK":
        ckpt = _zip(path, extra)
    else:
        msg = f"{path.name}: neither safetensors nor a torch zip file"
        raise UnsupportedFormatError(msg)
    for k in (key,) if isinstance(key, str) else key or ():
        if not isinstance(ckpt, Mapping) or k not in ckpt:
            msg = f"{path.name}: the checkpoint has no entry {key!r}"
            raise WeightsError(msg)
        ckpt = ckpt[k]
    if not isinstance(ckpt, Mapping):
        msg = f"{path.name}: expected a state dict, got {type(ckpt).__name__}"
        raise WeightsError(msg)
    return {(k.removeprefix(strip) if strip else k): v for k, v in ckpt.items() if isinstance(v, np.ndarray)}
