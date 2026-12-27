"""Checkpoint reading: the only place that unpickles anything other than `weights_only` data.

Some released checkpoints pickle more than tensors (an OmegaConf training config, a yacs `CfgNode`, numpy scalars), so
`torch.load(weights_only=True)` rejects them. `restricted_load` reads them with an unpickler that resolves exactly the
`(module, name)` pairs of a fixed table and refuses everything else, so a checkpoint cannot run code while it loads.
Config objects load as inert stand-ins that keep nothing. Plain pickles that are not torch files (MegEngine `.mge`
checkpoints: a dict of numpy arrays) are read by the same unpickler, with `NUMPY_ARRAYS` as the extra globals. Every
family reads its weights through `fastforks._core.runner.Context.state_dict`, which calls `load_state_dict` here.
"""

from __future__ import annotations

import builtins
import contextlib
import ctypes
import functools
import io
import json
import mmap
import os
import pickle
import re
import sys
import threading
import types
import warnings
import zipfile
from collections import OrderedDict, defaultdict
from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from fastforks._core.errors import CheckpointMismatchError, WeightsError
from fastforks._core.lazy import lazy

try:  # numpy's array pickle (numpy 2 moved the module; pickles name either)
    from numpy._core.multiarray import _reconstruct
    from numpy._core.multiarray import scalar as _scalar
except ImportError:  # numpy 1
    from numpy.core.multiarray import _reconstruct
    from numpy.core.multiarray import scalar as _scalar

if TYPE_CHECKING:
    from collections.abc import Callable, Collection, Sequence
    from typing import BinaryIO

    import torch

    from fastforks._core.compat import Self
else:
    torch = lazy("torch")


__all__ = [
    "NUMPY_ARRAYS",
    "CheckpointMismatchError",
    "Inert",
    "SafetensorsReader",
    "empty_bytes",
    "latin1_encode",
    "load_mapped_safetensors",
    "load_state_dict",
    "load_strict",
    "mismatch_details",
    "numeric_scalar",
    "restricted_load",
    "torch_mismatch",
    "torchscript_state_dict",
]

_STORAGES = ("Float", "Double", "Half", "BFloat16", "Long", "Int", "Short", "Char", "Byte", "Bool")


@functools.cache
def _base() -> dict[tuple[str, str], object]:
    """The globals every torch checkpoint may reference (built at first use: importing this module skips torch)."""
    return {
        ("collections", "OrderedDict"): OrderedDict,
        # torch's own tensor pickles
        ("torch._utils", "_rebuild_tensor_v2"): torch._utils._rebuild_tensor_v2,  # noqa: SLF001
        ("torch._utils", "_rebuild_tensor"): torch._utils._rebuild_tensor,  # noqa: SLF001
        **{("torch", f"{s}Storage"): getattr(torch, f"{s}Storage") for s in _STORAGES},
        **{
            (m, n): getattr(builtins, n)
            for m in ("builtins", "__builtin__")
            for n in ("list", "dict", "set", "tuple", "int")
        },
        ("__builtin__", "long"): int,  # python 2 pickles
    }


@functools.cache
def _storage_dtypes() -> dict[object, torch.dtype]:
    """Storage class -> element dtype (without `Storage.dtype`, which warns that TypedStorage is deprecated)."""
    return {
        getattr(torch, f"{s}Storage"): getattr(torch, d)
        for s, d in zip(
            _STORAGES,
            ("float32", "float64", "float16", "bfloat16", "int64", "int32", "int16", "int8", "uint8", "bool"),
            strict=True,
        )
    }


# torch's legacy (pre-1.6) format starts with this pickled magic number; other non-zip files are plain pickles
_LEGACY_MAGIC = b"\x80\x02\x8a\x0a\x6c\xfc\x9c\x46\xf9\x20\x6a\xa8\x50\x19"
# numeric numpy arrays (an object array would need further globals, which stay refused)
NUMPY_ARRAYS: dict[tuple[str, str], object] = {
    **{(m, "_reconstruct"): _reconstruct for m in ("numpy.core.multiarray", "numpy._core.multiarray")},
    ("numpy", "ndarray"): np.ndarray,
    ("numpy", "dtype"): np.dtype,
}


_LATIN1 = frozenset({"latin1", "latin-1", "iso-8859-1", "l1"})
_MAX_CHECKPOINT_BYTES = 8 << 30  # larger than every released checkpoint (the biggest is ~1.2 GB)


def latin1_encode(obj: str, encoding: str = "latin1") -> bytes:
    """The `_codecs.encode` of a protocol-2 pickle of `bytes`: str -> bytes in latin-1, no other codec."""
    if not isinstance(obj, str) or encoding not in _LATIN1:
        msg = (
            "the checkpoint calls _codecs.encode with something other than a str and latin-1; it is not a plain "
            "weights file. Re-save the tensors with torch.save(model.state_dict(), path)"
        )
        raise WeightsError(msg)
    return obj.encode("latin-1")


def empty_bytes(*args: object) -> bytes:
    """The `__builtin__.bytes` of a protocol-2 pickle of `b""` (`_codecs.encode` covers every other `bytes`)."""
    if args:
        msg = (
            "the checkpoint calls bytes with arguments; it is not a plain weights file. Re-save the tensors with "
            "torch.save(model.state_dict(), path)"
        )
        raise WeightsError(msg)
    return b""


def numeric_scalar(dtype: np.dtype, obj: object) -> object:
    """`numpy.core.multiarray.scalar` for numeric dtypes only (an object dtype would take an arbitrary object)."""
    if not isinstance(dtype, np.dtype) or dtype.hasobject or not isinstance(obj, bytes):
        msg = (
            "the checkpoint builds a numpy scalar of an object dtype or from a non-bytes value; it is not a plain "
            "weights file. Re-save the tensors with torch.save(model.state_dict(), path)"
        )
        raise WeightsError(msg)
    return _scalar(dtype, obj)


class Inert:
    """Stand-in for a config object saved in a checkpoint: keeps nothing, runs nothing."""

    def __init__(self, *_: object, **__: object) -> None:
        """Accept and drop any constructor arguments."""

    def __setstate__(self, _: object) -> None:
        """Accept and drop the saved state."""


def config_globals() -> dict[tuple[str, str], object]:
    """Allowed globals of checkpoints that pickle an OmegaConf config and numpy scalars next to the tensors.

    The config objects load as `Inert` (nothing kept, nothing run); numpy scalars only of numeric dtypes;
    `_codecs.encode` only to latin-1 (how numpy pickles the scalar bytes).
    """
    configs = "base.ContainerMetadata base.Metadata dictconfig.DictConfig listconfig.ListConfig nodes.AnyNode"
    extra: dict[tuple[str, str], object] = {
        ("omegaconf." + c.rpartition(".")[0], c.rpartition(".")[2]): Inert for c in configs.split()
    }
    extra.update({("typing", "Any"): Any, ("collections", "defaultdict"): defaultdict})
    extra.update({("_codecs", "encode"): latin1_encode, ("numpy", "dtype"): np.dtype})
    for numpy in ("numpy._core", "numpy.core"):  # numpy 2 / numpy 1 spellings
        extra[(f"{numpy}.multiarray", "scalar")] = numeric_scalar
    return extra


def _module(table: Mapping[tuple[str, str], object], path: Path) -> types.SimpleNamespace:
    """A `pickle_module` for `torch.load` whose unpickler resolves only `table` (and has no unrestricted `load`)."""

    class Unpickler(pickle.Unpickler):
        def find_class(self, module: str, name: str) -> Any:  # noqa: ANN401 - pickle protocol
            try:
                return table[module, name]
            except KeyError:
                msg = (
                    f"{path.name}: the checkpoint references {module}.{name}, which is not on the allow-list; "
                    f"re-save the weights with torch.save(model.state_dict(), path)"
                )
                raise WeightsError(msg) from None

    def load(file: Any, **kwargs: Any) -> Any:  # noqa: ANN401 - torch's legacy reader passes its own arguments
        return Unpickler(file, **kwargs).load()

    return types.SimpleNamespace(Unpickler=Unpickler, load=load, __name__="fastforks_restricted_pickle")


def restricted_load(path: Path, extra: Mapping[tuple[str, str], object] | None = None) -> Any:  # noqa: ANN401 - whatever the file holds
    """Read a checkpoint on the CPU; only tensors, plain containers and the `extra` globals may be unpickled.

    Without `extra` a zip file goes through `torch.load(weights_only=True)`. With it, and for the legacy (pre-1.6)
    format, which PyTorch 2.16 refuses there, a pickle module that resolves exactly the base table plus `extra` reads
    the file. Zip files are memory-mapped. A file that is neither (a plain pickle, e.g. MegEngine's `.mge`) is read by
    the same restricted unpickler; it needs `extra` (`NUMPY_ARRAYS` for numpy arrays).

    Args:
        path: Checkpoint file.
        extra: Further allowed globals, `{(module, name): object}`: the object is what the pickle gets (use `Inert` for
            config classes).

    Returns:
        The unpickled object.

    Raises:
        WeightsError: The checkpoint references a global that is not allowed, or cannot be read (including a malformed
            state for an allowed global).
    """
    if path.stat().st_size > _MAX_CHECKPOINT_BYTES:
        msg = f"{path.name}: larger than {_MAX_CHECKPOINT_BYTES >> 30} GiB, refusing to read it"
        raise WeightsError(msg)
    legacy = not zipfile.is_zipfile(path)
    try:
        if legacy and _plain_pickle(path):
            if not extra:
                msg = f"{path.name}: not a torch checkpoint (a plain pickle); reading it needs its allowed globals"
                raise WeightsError(msg)
            with path.open("rb") as f:
                return _module({**_base(), **extra}, path).load(f)
        if not extra and not legacy:  # torch's own `weights_only` unpickler is the stricter one
            with warnings.catch_warnings():  # torch announces its scan of sparse tensors: nothing to act on
                warnings.filterwarnings("ignore", "Validating sparse tensor invariants", UserWarning)
                return torch.load(path, map_location="cpu", mmap=True, weights_only=True)
        table = {**_base(), **(extra or {})}
        return torch.load(
            path, map_location="cpu", mmap=not legacy, weights_only=False, pickle_module=_module(table, path)
        )
    except pickle.UnpicklingError as e:
        msg = f"{path.name}: cannot read the checkpoint safely: {e}"
        raise WeightsError(msg) from e
    except (TypeError, ValueError, AttributeError) as e:  # a malformed state for an allowed global
        msg = f"{path.name}: malformed checkpoint: {e}"
        raise WeightsError(msg) from e


def _is_safetensors(path: Path) -> bool:
    """Whether `path` is a safetensors file (by content: cached weight files are named by hash, without suffix)."""
    with path.open("rb") as f:  # an 8-byte little-endian header length, then the JSON header
        size, brace = f.read(8), f.read(1)
    return brace == b"{" and int.from_bytes(size, "little") < path.stat().st_size


# safetensors dtype -> torch dtype name
_SAFETENSORS_DTYPES = {
    "F64": "float64",
    "F32": "float32",
    "F16": "float16",
    "BF16": "bfloat16",
    "I64": "int64",
    "I32": "int32",
    "I16": "int16",
    "I8": "int8",
    "U8": "uint8",
    "BOOL": "bool",
}
_READ_CHUNK = 1 << 30  # fixed: below Windows' 2 GiB limit of one read() call
_PREFETCH_CHUNK = 16 << 20  # fixed: bytes of one read-ahead read
_COLD_READERS, _COLD_CHUNK = 4, 8 << 20  # `read_cold`: 37 MB/s where page faults read 6-16 MB/s (a slow SSD)
_SAFETENSORS_MMAP_MIN_BYTES = 1 << 20  # fixed: small tensors keep the shared mapping


def _safetensors_header(f: io.RawIOBase, path: Path) -> tuple[int, dict[str, tuple[torch.dtype, torch.Size, int, int]]]:
    """The data offset of an open safetensors file and per tensor its dtype, shape and byte range (from the data)."""
    size = path.stat().st_size
    n = int.from_bytes(f.read(8) or b"", "little")
    if not 0 < n <= size - 8:
        msg = f"{path.name}: not a safetensors file (header length {n}, file size {size})"
        raise WeightsError(msg)
    header = json.loads(f.read(n) or b"")
    header.pop("__metadata__", None)
    entries = {}
    for k, e in header.items():
        start, end = e["data_offsets"]
        if e["dtype"] not in _SAFETENSORS_DTYPES or not 0 <= start <= end <= size - 8 - n:
            msg = f"{path.name}: tensor {k!r} has dtype {e['dtype']} or offsets {start}..{end} out of range"
            raise WeightsError(msg)
        entries[k] = (getattr(torch, _SAFETENSORS_DTYPES[e["dtype"]]), torch.Size(e["shape"]), start, end)
    return 8 + n, entries


FOLDED_BN = "fastforks_folded_bn"  # metadata of a pre-folded file: JSON {BatchNorm prefix: channels}


def bn_stand_ins(path: Path, keys: Collection[str]) -> dict[str, torch.Tensor]:
    """The BatchNorm tensors a pre-folded safetensors file leaves out, as stand-ins (`fastforks.shared.bn_fold`).

    Its convolutions hold the folded weights and biases; gamma 1, running_var 1 and running_mean -0.0 make the
    runtime fold a no-op (`bn_fold.stand_in`), and beta is 0 where the file has none (the shift is in the conv bias).
    Nothing for any other file, so an old file loads as before and a folded one is never folded twice.
    """
    with path.open("rb") as f:
        n = int.from_bytes(f.read(8), "little")
        meta = json.loads(f.read(n)).get("__metadata__") or {}
    out = {}
    for bn, c in json.loads(meta.get(FOLDED_BN, "{}")).items():
        out[f"{bn}.weight"] = out[f"{bn}.running_var"] = torch.ones(c)
        out[f"{bn}.running_mean"] = torch.full((c,), -0.0)
        if f"{bn}.bias" not in keys:
            out[f"{bn}.bias"] = torch.zeros(c)
    return out


def _checkpoint_is_cached(source: io.RawIOBase) -> bool:
    """Whether samples across a Linux file are resident without faulting any pages in."""
    if sys.platform != "linux":
        return False
    try:
        stat = os.fstat(source.fileno())
        # mincore can report fake residency for another owner's file.
        if not stat.st_size or stat.st_uid != os.geteuid():
            return False
        page = mmap.PAGESIZE
        pages = (stat.st_size + page - 1) // page
        width = min(64, pages)
        windows = min(32, (pages + width - 1) // width)
        marks = (ctypes.c_ubyte * width)()
        mincore = ctypes.CDLL(None).mincore
        mincore.argtypes = (ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p)
        mincore.restype = ctypes.c_int
        with mmap.mmap(source.fileno(), stat.st_size, access=mmap.ACCESS_COPY) as sample:
            address = ctypes.addressof(ctypes.c_ubyte.from_buffer(sample))
            for window in range(windows):
                offset = (pages - width) * window // max(1, windows - 1)
                if mincore(address + offset * page, width * page, marks) or not all(bit & 1 for bit in marks):
                    return False
    except (AttributeError, OSError, OverflowError, ValueError):
        return False
    return True


def _prefetch_checkpoint(source: io.RawIOBase) -> bool:
    """Populate the Linux page cache sequentially without a userspace copy of the checkpoint."""
    if sys.platform != "linux":
        return False
    try:
        fd = source.fileno()
        size = os.fstat(fd).st_size
        os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_SEQUENTIAL)
        with Path(os.devnull).open("wb", buffering=0) as sink:
            offset = 0
            while offset < size:
                count = os.sendfile(sink.fileno(), fd, offset, min(16 << 20, size - offset))
                if count == 0:
                    return False
                offset += count
    except (AttributeError, OSError, OverflowError):
        return False
    return True


def load_mapped_safetensors(
    path: Path, *, rename: Callable[[str], str | None] | None = None, prefetch_if_cold: bool = False
) -> dict[str, torch.Tensor]:
    """Read large tensors through independent file mappings so each can release its source pages.

    Small tensors share the regular safetensors mapping. `rename` can return None for a known unused key.
    Use the regular reader if sampled file pages are cold. Callers with verified cold read-ahead can set
    `prefetch_if_cold` to populate the page cache first and use the regular reader if that read cannot complete.
    """
    from safetensors import safe_open  # noqa: PLC0415 - optional checkpoint reader

    state = {}
    with contextlib.ExitStack() as stack:
        source = stack.enter_context(path.open("rb", buffering=0))
        if not _checkpoint_is_cached(source) and not (prefetch_if_cold and _prefetch_checkpoint(source)):
            state = load_state_dict(path, strip="")
            return (
                state
                if rename is None
                else {name: value for key, value in state.items() if (name := rename(key)) is not None}
            )
        mapped = stack.enter_context(safe_open(path, framework="pt", device="cpu"))
        # safe_open validates the complete file layout before the large tensor views are constructed.
        base, entries = _safetensors_header(source, path)
        for key, (dtype, shape, start, end) in entries.items():
            name = key if rename is None else rename(key)
            if name is None:
                continue
            if end - start < _SAFETENSORS_MMAP_MIN_BYTES:
                state[name] = mapped.get_tensor(key)
            else:
                region = np.memmap(source, dtype=np.uint8, mode="c", offset=base + start, shape=(end - start,))
                state[name] = torch.from_numpy(region).view(dtype).reshape(shape)
        for key, value in bn_stand_ins(path, entries).items():
            if (name := key if rename is None else rename(key)) is not None:
                state[name] = value
    return state


_read_ahead_lock = threading.Lock()
_read_ahead_threads: dict[Path, threading.Thread] = {}  # the read-ahead of each file this process started


def _read_through(path: Path, key: Callable[[str], Any]) -> None:
    """Read `path` into the page cache: a safetensors file tensor by tensor in `key` order, else front to back."""
    try:
        with path.open("rb", buffering=0) as f:
            buf = bytearray(_PREFETCH_CHUNK)
            spans = [(0, path.stat().st_size)]  # a torch zip (memory-mapped, in file order) or a pickle
            if _is_safetensors(path):
                base, entries = _safetensors_header(f, path)
                spans = [(base + e[2], base + e[3]) for _, e in sorted(entries.items(), key=lambda kv: key(kv[0]))]
            for start, end in spans:
                pos = start
                f.seek(pos)  # the handle is this thread's own; seek + readinto also runs on Windows (no os.preadv)
                while pos < end:
                    got = f.readinto(memoryview(buf)[: min(_PREFETCH_CHUNK, end - pos)])
                    if not got:
                        return
                    pos += got
    except (OSError, ValueError, WeightsError):
        return


def _natural_key(name: str) -> list[int | str]:
    return [int(t) if t.isdigit() else t for t in re.split(r"(\d+)", name)]


def read_ahead(path: Path, order: Callable[[str], Any] | None = None) -> threading.Thread:
    """Start a daemon thread that reads the checkpoint `path` into the page cache (a safetensors file tensor by tensor).

    For a conversion that visits the memory-mapped tensors in a known order (`order`: tensor name -> sort key, default
    the names naturally sorted, `blocks.2` before `blocks.10`): the disk reads while the converting thread computes,
    instead of one after the other (PE G/14, 7.5 GB at about 0.84 GB/s off an external disk, is 9 s of the first
    load's 25). Another format is read front to back. Only a hint: an unreadable file or a failed read ends the thread.
    The pages are file cache the system evicts at will, so the process's own footprint does not grow.
    A second call for a file whose thread still runs returns that thread (the port and its network both ask).
    """
    thread = threading.Thread(
        target=_read_through, args=(path, order or _natural_key), name="fastforks-read-ahead", daemon=True
    )
    with _read_ahead_lock:
        if (started := _read_ahead_threads.get(path)) is not None and started.is_alive():
            return started
        _read_ahead_threads[path] = thread
        thread.start()
    return thread


def read_ahead_files(paths: Sequence[Path]) -> threading.Thread:
    """`read_ahead` for several checkpoints one after the other, in the order given (one daemon thread).

    For a conversion that reads its weight files in turn (a diffusion model's text encoder, UNet and VAE): the disk
    serves the file the converter needs first at full speed instead of sharing its bandwidth between files, and
    reads on while the converter computes. A file whose read-ahead still runs is not started twice.
    """

    def run() -> None:
        for path in paths:
            _read_through(path, _natural_key)

    thread = threading.Thread(target=run, name="fastforks-read-ahead", daemon=True)
    with _read_ahead_lock:
        running = [t for p in paths if (t := _read_ahead_threads.get(p)) is not None and t.is_alive()]
        if running and len(running) == len(paths):
            return running[0]
        for p in paths:
            _read_ahead_threads[p] = thread
        thread.start()
    return thread


def read_cold(paths: Sequence[Path]) -> None:
    """Start reading the files that are not in the page cache (Linux only), with several requests at a time.

    A load maps its file and reads it page by page as the tensors are copied, which gives the disk one small request
    after another. Skipped if the files would not fit in half of the free memory.
    """

    def run(path: Path, first: int, size: int) -> None:
        with contextlib.suppress(OSError), path.open("rb", buffering=0) as f:
            buf = bytearray(_COLD_CHUNK)
            for start in range(first * _COLD_CHUNK, size, _COLD_READERS * _COLD_CHUNK):
                f.seek(start)
                f.readinto(buf)

    if sys.platform != "linux":
        return
    with contextlib.suppress(OSError, ValueError, StopIteration):
        lines = Path("/proc/meminfo").read_text(encoding="ascii").splitlines()
        free = int(next(x for x in lines if x.startswith("MemAvailable")).split()[1]) << 10
        for path in paths:
            with path.open("rb", buffering=0) as f:
                size = path.stat().st_size
                free -= 2 * size
                if free < 0 or _checkpoint_is_cached(f):
                    continue
            for k in range(_COLD_READERS):
                threading.Thread(target=run, args=(path, k, size), name="fastforks-read-cold", daemon=True).start()


class SafetensorsReader:
    """A safetensors file read with plain file reads, one tensor at a time, into a new or the caller's buffer.

    `safetensors.safe_open` maps the whole file copy-on-write. On Windows that charges the file's full size against
    the commit limit (RAM + page file) as soon as it opens: seedvr2-7b's 16.5 GB transformer file next to its 16.5 GB
    host copy of the streamed blocks exceeded it, torch's mapping came back without memory and the first read crashed
    the process (access violation, 2026-11-23, RTX 5060 Ti, 32 GB RAM, 6.5 GB page file). Only the tensors being read
    are in memory here, and `read_into` writes straight into the destination (no intermediate copy).
    """

    def __init__(self, path: Path) -> None:
        """Open `path` and read its header.

        Raises:
            WeightsError: Not a safetensors file, an unknown dtype, or a tensor outside the file.
        """
        self._f = path.open("rb", buffering=0)
        try:
            self._base, self._entries = _safetensors_header(self._f, path)
        except BaseException:
            self._f.close()
            raise
        self.path = path
        self._owner = threading.get_ident()
        self._local = threading.local()  # `read_into` from other threads: a handle per thread (a seek is per handle)
        self._handles: list[io.RawIOBase] = []
        self._handles_lock = threading.Lock()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def close(self) -> None:
        """Close the file (and the handles of other threads)."""
        self._f.close()
        with self._handles_lock:
            for f in self._handles:
                f.close()
            self._handles.clear()

    def _handle(self) -> io.RawIOBase:
        """The calling thread's handle: the main one for the thread that opened the file, else its own."""
        if threading.get_ident() == self._owner:
            return self._f
        f = getattr(self._local, "f", None)
        if f is None:
            f = self._local.f = self.path.open("rb", buffering=0)
            with self._handles_lock:
                self._handles.append(f)
        return f

    def keys(self) -> list[str]:
        """The tensor names, in header order."""
        return list(self._entries)

    def dtype(self, key: str) -> torch.dtype:
        """The dtype of tensor `key`."""
        return self._entries[key][0]

    def shape(self, key: str) -> torch.Size:
        """The shape of tensor `key`."""
        return self._entries[key][1]

    def read_into(self, key: str, dst: torch.Tensor) -> torch.Tensor:
        """Read tensor `key` into `dst` (contiguous, on the CPU, of its dtype and shape) and return `dst`.

        Thread-safe: each thread reads through its own handle.

        Raises:
            ValueError: `dst` does not match the tensor.
            WeightsError: The file ended early.
        """
        dtype, shape, start, end = self._entries[key]
        if dst.device.type != "cpu" or not dst.is_contiguous() or dst.dtype != dtype or dst.shape != shape:
            msg = f"{key}: cannot read {dtype} {tuple(shape)} into a {dst.dtype} {tuple(dst.shape)} on {dst.device}"
            raise ValueError(msg)
        if end == start:
            return dst
        view = memoryview(dst.reshape(-1).view(torch.uint8).numpy())
        f = self._handle()
        f.seek(self._base + start)
        pos = 0
        while pos < end - start:
            got = f.readinto(view[pos : min(end - start, pos + _READ_CHUNK)])
            if not got:
                msg = f"{self.path.name}: file ended inside tensor {key!r}"
                raise WeightsError(msg)
            pos += got
        return dst

    def get_tensor(self, key: str) -> torch.Tensor:
        """Tensor `key`, read into new CPU memory."""
        dtype, shape, _, _ = self._entries[key]
        return self.read_into(key, torch.empty(shape, dtype=dtype))


def _is_npz(path: Path) -> bool:
    """Whether `path` is a numpy `.npz` archive (by content: a zip of `.npy` files only)."""
    if not zipfile.is_zipfile(path):
        return False
    with zipfile.ZipFile(path) as z:
        names = z.namelist()
    return bool(names) and all(n.endswith(".npy") for n in names)


def _plain_pickle(path: Path) -> bool:
    with path.open("rb") as f:
        return f.read(len(_LEGACY_MAGIC)) != _LEGACY_MAGIC


def load_state_dict(
    path: Path,
    *,
    key: str | tuple[str, ...] | None = None,
    strip: str = "module.",
    extra: Mapping[tuple[str, str], object] | None = None,
) -> dict[str, torch.Tensor]:
    """The flat state dict of a checkpoint file (see `restricted_load`; `.safetensors` files need no unpickling).

    numpy arrays become tensors.

    Args:
        path: Checkpoint file.
        key: Entry of the checkpoint that holds the state dict (`"model"`, `"state_dict"`; a tuple for nested entries,
            e.g. `("ema", "module")`), or `None` if the file is the state dict.
        strip: Prefix removed from every key (`DataParallel` saves with `"module."`); `""` keeps the keys.
        extra: Further allowed globals, see `restricted_load`.

    Raises:
        WeightsError: Unsafe or unreadable file, no state dict under `key`, or a non-numeric numpy array.
    """
    if _is_safetensors(path):
        from safetensors.torch import load_file  # noqa: PLC0415 - only for safetensors weights

        ckpt: object = load_file(path)
        ckpt.update(bn_stand_ins(path, ckpt))
        key = None  # a safetensors file is flat: the state dict itself (also a float16 copy of a nested checkpoint)
    elif _is_npz(path):  # numpy archive (e.g. a JAX checkpoint): arrays only, no pickles
        try:
            with np.load(path, allow_pickle=False) as z:
                ckpt = {k: z[k] for k in z.files}
        except ValueError as e:  # an object array
            msg = f"{path.name}: {e}"
            raise WeightsError(msg) from e
    elif _is_torchscript(path):
        ckpt = torchscript_state_dict(path)
    else:
        ckpt = restricted_load(path, extra)
    for k in (key,) if isinstance(key, str) else key or ():
        if not isinstance(ckpt, Mapping) or k not in ckpt:
            msg = (
                f"{path.name}: the checkpoint has no entry {key!r}; expected a state dict (or a dict holding it under "
                f"{key!r}). Re-save with torch.save(model.state_dict(), path), see usage 'Already have the weights?'"
            )
            raise WeightsError(msg)
        ckpt = ckpt[k]
    if not isinstance(ckpt, Mapping):
        msg = f"{path.name}: expected a state dict, got {type(ckpt).__name__}"
        raise WeightsError(msg)
    return {
        (k.removeprefix(strip) if strip else k): _tensor(v, f"{path.name}: {k}") if isinstance(v, np.ndarray) else v
        for k, v in ckpt.items()
    }


def _is_torchscript(path: Path) -> bool:
    """Whether `path` is a TorchScript archive (a torch zip with serialized code next to `data.pkl`)."""
    if not zipfile.is_zipfile(path):
        return False
    with zipfile.ZipFile(path) as z:
        return any("/code/__torch__/" in n for n in z.namelist())


_SCRIPT_LISTS = frozenset(
    ("build_intlist", "build_tensorlist", "build_doublelist", "build_boollist", "build_genlist", "restore_type_tag")
)
_SCRIPT_WINDOW_BYTES = 1 << 20  # keep small storages on the whole-file mapping


def _script_value(value: object, *_type: object) -> object:
    return value


class _ScriptObject:
    """Stand-in for a TorchScript module object: keeps its attribute dict (tensors, sub-objects), runs nothing."""

    def __setstate__(self, state: object) -> None:
        self.attrs = state if isinstance(state, Mapping) else {}


class _ScriptUnpickler(pickle.Unpickler):
    """`data.pkl` of a TorchScript archive: module classes -> `_ScriptObject`, tensors from the mapped file."""

    def __init__(
        self,
        raw: bytes,
        source: BinaryIO,
        root: str,
        infos: dict[str, zipfile.ZipInfo],
        *,
        split_large_storages: bool,
    ) -> None:
        super().__init__(io.BytesIO(raw))
        self.source, self.name = source, Path(source.name).name
        self.root, self.infos = root, infos
        self.mm = np.memmap(source, dtype=np.uint8, mode="c")
        self.split_large_storages = split_large_storages
        self.windows: dict[int, np.memmap] = {}

    def _storage_bytes(self, info: zipfile.ZipInfo, start: int, nbytes: int) -> np.ndarray:
        if not self.split_large_storages or info.file_size < _SCRIPT_WINDOW_BYTES or nbytes < 0:
            return self.mm[start : start + nbytes]
        key = info.header_offset
        # A repeated storage record must keep sharing its original mapped bytes.
        window = self.windows.get(key)
        if window is None:
            window = self.windows[key] = np.memmap(
                self.source, dtype=np.uint8, mode="c", offset=start, shape=(info.file_size,)
            )
        return window[:nbytes]

    def find_class(self, module: str, name: str) -> Any:  # noqa: ANN401 - pickle protocol
        if module == "__torch__" or module.startswith("__torch__."):  # a script class, top level or nested
            return _ScriptObject
        if module == "torch.jit._pickle" and name in _SCRIPT_LISTS:  # typed-list wrappers: keep the value as is
            return _script_value
        if (module, name) == ("torch", "UInt32Storage"):  # script archives name it; torch has no such class
            return torch.uint32
        try:
            return _base()[module, name]
        except KeyError:
            msg = f"{self.name}: the archive references {module}.{name}, which is not on the allow-list"
            raise WeightsError(msg) from None

    def persistent_load(self, pid: Any) -> Any:  # noqa: ANN401 - pickle protocol
        if not (isinstance(pid, tuple) and len(pid) == 5 and pid[0] == "storage"):  # noqa: PLR2004 - torch's id
            msg = f"{self.name}: unexpected persistent id {pid!r}"
            raise WeightsError(msg)
        _, kind, key, _, numel = pid
        dtype = torch.uint32 if kind is torch.uint32 else _storage_dtypes().get(kind)
        if dtype is None:
            msg = f"{self.name}: tensor data {key!r} has an unsupported storage type {kind!r}"
            raise WeightsError(msg)
        info = self.infos.get(f"{self.root}data/{key}")
        nbytes = int(numel) * dtype.itemsize
        if info is None or info.compress_type != zipfile.ZIP_STORED or nbytes > info.file_size:
            msg = f"{self.name}: tensor data {key!r} is missing, compressed or too short"
            raise WeightsError(msg)
        header = self.mm[info.header_offset : info.header_offset + 30]  # zip local header: name / extra lengths
        start = info.header_offset + 30 + int(header[26:28].view("<u2")[0]) + int(header[28:30].view("<u2")[0])
        data = torch.from_numpy(self._storage_bytes(info, start, nbytes))
        return torch.TypedStorage(wrap_storage=data.untyped_storage(), dtype=dtype, _internal=True)


def _script_tensors(o: object, prefix: str, out: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    for k, v in (o.attrs if isinstance(o, _ScriptObject) else {}).items():
        if isinstance(v, torch.Tensor):
            out[prefix + k] = v
        elif isinstance(v, _ScriptObject):
            _script_tensors(v, f"{prefix}{k}.", out)
    return out


def torchscript_state_dict(path: Path, *, split_large_storages: bool = False) -> dict[str, torch.Tensor]:
    """Every tensor attribute of a TorchScript archive, named as `torch.jit.load(path).state_dict()` names them.

    The archive's TorchScript code is never loaded or run: `data.pkl` is read with a restricted unpickler, every
    `__torch__.*` class becomes an inert attribute holder, and tensors are views of the memory-mapped file
    (copy-on-write: writes stay private). Only uncompressed, little-endian archives (as torch writes them) are read.

    With `split_large_storages`, each large storage has its own mapping. Its pages leave the process's RSS when
    the final tensor using that storage is released.

    Raises:
        WeightsError: Unsafe or unreadable archive.
    """
    with path.open("rb") as source, zipfile.ZipFile(source) as z:
        infos = {i.filename: i for i in z.infolist()}
        pkl = next((n for n in infos if n.count("/") == 1 and n.endswith("/data.pkl")), None)
        root = (pkl or "").removesuffix("data.pkl")
        if pkl is None or (f"{root}byteorder" in infos and z.read(f"{root}byteorder") != b"little"):
            msg = (
                f"{path.name}: not a little-endian TorchScript archive with a data.pkl; export it again with "
                f"torch.jit.save, or re-save the weights as a state dict with torch.save(model.state_dict(), path)"
            )
            raise WeightsError(msg)
        raw = z.read(pkl)
        try:
            obj = _ScriptUnpickler(raw, source, root, infos, split_large_storages=split_large_storages).load()
        except (pickle.UnpicklingError, TypeError, ValueError, AttributeError) as e:
            msg = f"{path.name}: cannot read the TorchScript archive safely: {e}"
            raise WeightsError(msg) from e
    return _script_tensors(obj, "", {})


def _tensor(a: np.ndarray, what: str) -> torch.Tensor:
    """A numeric numpy array as a tensor (byte-swapped to native order if needed)."""
    if a.dtype.kind not in "biuf":
        msg = f"{what} has dtype {a.dtype}, not a numeric one"
        raise WeightsError(msg)
    return torch.from_numpy(a if a.dtype.isnative else a.astype(a.dtype.newbyteorder("=")))


_SHOWN = 5  # keys listed per kind in a mismatch message
_TORCH_SHAPE = re.compile(
    r"size mismatch for (\S+): copying a param with shape torch\.Size\((\[.*?\])\) from checkpoint,"
    r" the shape in current model is torch\.Size\((\[.*?\])\)"
)


def mismatch_details(
    missing: Sequence[str],
    unexpected: Sequence[str],
    shapes: Sequence[tuple[str, str, str]],
    dtypes: Sequence[tuple[str, str, str]] = (),
) -> str:
    """The counts and the first few missing, unexpected and reshaped keys, e.g. `"1 unexpected keys (extra.weight)"`.

    Args:
        missing: Network tensors the checkpoint lacks.
        unexpected: Checkpoint tensors the network does not have.
        shapes: `(key, checkpoint shape, network shape)` of tensors whose shapes differ.
        dtypes: `(key, checkpoint dtype, network dtype)` of tensors whose dtypes cannot be cast (float vs integer).
    """

    def first(keys: Sequence[str]) -> str:
        return ", ".join(keys[:_SHOWN]) + (", ..." if len(keys) > _SHOWN else "")

    parts = [
        f"{len(missing)} missing keys ({first(missing)})" if missing else "",
        f"{len(unexpected)} unexpected keys ({first(unexpected)})" if unexpected else "",
        f"{len(shapes)} shape mismatches ({first([f'{k}: checkpoint {c} vs network {n}' for k, c, n in shapes])})"
        if shapes
        else "",
        f"{len(dtypes)} dtype mismatches ({first([f'{k}: checkpoint {c} vs network {n}' for k, c, n in dtypes])})"
        if dtypes
        else "",
    ]
    return "; ".join(p for p in parts if p)


def check_foldable_batchnorm(weight: torch.Tensor, state: Mapping[str, torch.Tensor], prefix: str) -> None:
    """Reject incompatible BatchNorm channels before folding them into a convolution or linear weight."""
    expected = (weight.shape[0],)
    bad = [
        (f"{prefix}.{part}", state[f"{prefix}.{part}"].shape)
        for part in ("weight", "bias", "running_mean", "running_var")
    ]
    bad = [(name, shape) for name, shape in bad if tuple(shape) != expected]
    if bad:
        name, shape = bad[0]
        detail = (
            f"{len(bad)} shape mismatches ({name}: checkpoint {list(shape)}, "
            f"expected {list(expected)} to match the folded weight)"
        )
        what = "checkpoint"
        raise CheckpointMismatchError(what, detail)


def torch_mismatch(error: BaseException) -> tuple[list[str], list[str], list[tuple[str, str, str]]] | None:
    """The missing, unexpected and reshaped keys of a strict `Module.load_state_dict` error, else `None`."""
    text = str(error)
    if "Error(s) in loading state_dict" not in text and "size mismatch for" not in text:
        return None
    missing: list[str] = []
    unexpected: list[str] = []
    for raw in text.split("\n"):
        line = raw.strip()
        if line.startswith("Missing key(s) in state_dict:"):
            missing = re.findall(r'"([^"]+)"', line)
        elif line.startswith("Unexpected key(s) in state_dict:"):
            unexpected = re.findall(r'"([^"]+)"', line)
    return missing, unexpected, _TORCH_SHAPE.findall(text)


def check_fits(
    own: Mapping[str, torch.Tensor],
    state: Mapping[str, torch.Tensor],
    what: str,
    *,
    not_in_checkpoint: tuple[str, ...] = (),
) -> None:
    """Check that `state` fits a network's state dict `own` (keys, shapes, float vs integer) without loading it.

    For converters that read a checkpoint into their own layout (e.g. a kernels engine): `own` may come from the
    network built on the meta device. Raises `CheckpointMismatchError` as `load_strict`.
    """
    missing = [k for k in own if k not in state and not (not_in_checkpoint and k.endswith(not_in_checkpoint))]
    unexpected = [k for k in state if k not in own]
    shapes = [
        (k, str(list(v.shape)), str(list(own[k].shape)))
        for k, v in state.items()
        if k in own and v.shape != own[k].shape
    ]
    dtypes = [
        (k, str(v.dtype).removeprefix("torch."), str(own[k].dtype).removeprefix("torch."))
        for k, v in state.items()
        if k in own and v.is_floating_point() != own[k].is_floating_point()
    ]
    if missing or unexpected or shapes or dtypes:
        raise CheckpointMismatchError(what, mismatch_details(missing, unexpected, shapes, dtypes))


def load_strict(  # noqa: PLR0913 - the exceptions a family may declare
    module: torch.nn.Module,
    state: Mapping[str, torch.Tensor],
    what: str,
    *,
    unused: tuple[str, ...] = (),
    not_in_checkpoint: tuple[str, ...] = (),
    assign: bool = False,
    dtype: torch.dtype | None = None,
) -> None:
    """Load `state` into `module`: every key and shape must match, except for the declared exceptions.

    Floating-point tensors are cast to the network's dtype (to `dtype` if given), so a float32 fine-tune of a
    float16 checkpoint (or the reverse) loads like the original; with `assign=True` the cast is explicit, as
    `Module.load_state_dict` would keep the checkpoint's dtype.

    Args:
        module: The network.
        state: The checkpoint's state dict (keys already renamed to the network's).
        what: The checkpoint in error messages, e.g. `"s2m2-s@1 checkpoint"`.
        unused: Key prefixes of checkpoint tensors the network does not use; those not in the network are dropped.
        not_in_checkpoint: Key suffixes of network tensors the checkpoint lacks (unused at inference); they keep
            their initial values.
        assign: See `Module.load_state_dict`. A network built under `torch.device("meta")` (no allocation, no
            initialisation: the fastest build) must get every tensor from `state`.
        dtype: The floating-point dtype of the loaded tensors, e.g. that of the recorded checkpoint when the network
            is built on the meta device in float32; default: each network tensor's dtype.

    Raises:
        CheckpointMismatchError: Missing, unexpected, reshaped tensors or a floating-point tensor where the network
            has an integer one (or the reverse); the message lists the first few of each.
    """
    own = module.state_dict()
    try:
        state = _fitting(own, state, unused, what, not_in_checkpoint)
    except CheckpointMismatchError:
        state = _module_state(own, state, unused, not_in_checkpoint) or _fitting(
            own, state, unused, what, not_in_checkpoint
        )
    if assign:
        state = {k: _cast(v, dtype or own[k].dtype) for k, v in state.items()}
    module.load_state_dict(state, strict=not not_in_checkpoint, assign=assign)
    if assign and (meta := [k for k, v in (*module.named_parameters(), *module.named_buffers()) if v.is_meta]):
        msg = f"{len(meta)} tensors of the meta-device build were not assigned, e.g. {meta[:3]}"
        raise CheckpointMismatchError(what, msg)


def _fitting(
    own: Mapping[str, torch.Tensor],
    state: Mapping[str, torch.Tensor],
    unused: tuple[str, ...],
    what: str,
    not_in_checkpoint: tuple[str, ...],
) -> Mapping[str, torch.Tensor]:
    """`state` without the declared unused tensors, checked against `own` (`CheckpointMismatchError` if it misfits)."""
    if unused:
        state = {k: v for k, v in state.items() if k in own or not k.startswith(unused)}
    check_fits(own, state, what, not_in_checkpoint=not_in_checkpoint)
    return state


def _module_state(
    own: Mapping[str, torch.Tensor],
    state: Mapping[str, torch.Tensor],
    unused: tuple[str, ...],
    not_in_checkpoint: tuple[str, ...],
) -> Mapping[str, torch.Tensor] | None:
    """A misfitting `state` saved from `model.module()`: its keys without the `Forward` wrappers' `net.` prefixes.

    Only tried after the keys did not fit (no cost on the normal path); `None` if no prefix depth fits.
    """
    while state and all(k.startswith("net.") for k in state):
        state = {k.removeprefix("net."): v for k, v in state.items()}
        with contextlib.suppress(CheckpointMismatchError):
            return _fitting(own, state, unused, "", not_in_checkpoint)
    return None


def _cast(tensor: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    """`tensor` in `dtype` if it is floating point (a no-op if it already is), else unchanged."""
    return tensor.to(dtype) if tensor.is_floating_point() and tensor.dtype != dtype else tensor
