"""float32 safetensors -> float16 safetensors with the precision-sensitive tensors kept in float32.

    python -I tools/convert_fp16.py IN.safetensors OUT.safetensors [--keep PREFIX ...] [--cast-token-embeddings]

Weight matrices / convolution kernels go to float16. Kept in float32 (they are small and either feed statistics,
positions or every output): BatchNorm running statistics, position / token embeddings and similar
(`pos_embed`, `rope`, `cls_token`, `logit_scale`, ...), and every 0-d / 1-d tensor (biases, norm affines, layer
scales), and every tensor whose key starts with a `--keep` prefix (sub-networks a fastforks kernel path runs on
float32 weights, e.g. MEMFOF's feature / context encoders `fnet.` / `cnet.`). A matrix also stays float32 if float16
would change it noticeably: any |value| > 65504, or a relative round-trip error ||x - fp16(x)|| / ||x|| above 1e-3
(underflow). Integer / bool tensors and tensors that are already 16-bit are copied unchanged. Keys, shapes and the
`__metadata__` of the input are kept; the output adds `fastforks_converted_from` (input SHA-256),
`fastforks_converter` and, with `--keep`, `fastforks_kept_float32`. No retraining: every value is a rounding of
the original. Use --cast-token-embeddings only for runners that cast their text embedding tables before use and
check both modes with tools/fp16_identity.py. The explicit --keep, range and precision checks still apply.
Deterministic: the same input gives the same bytes. Prints one JSON line with the counts.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import mmap
import re
import struct
from pathlib import Path

import numpy as np

KEEP_NAME = re.compile(
    r"running_(mean|var)|num_batches|pos_embed|position|rel_pos|relative_position|rope|freqs|pos_emb|cls_token|"
    r"reg_token|query_embed|embed_tokens|token_embedding|positional|pe\.|rpb|logit_scale|temperature|ln_post|time_embed"
)
ITEMSIZE = {"F64": 8, "I64": 8, "U64": 8, "F32": 4, "I32": 4, "U32": 4, "F16": 2, "BF16": 2, "I16": 2, "U16": 2}
FP16_MAX = 65504.0
MAX_REL = 1e-3
MATRIX_NDIM = 2
CAST_TABLES = "fastforks_cast_token_embeddings"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while b := f.read(1 << 24):
            h.update(b)
    return h.hexdigest()


def read(path: Path) -> tuple[dict, memoryview]:
    """(header, tensor data) of a safetensors file; the data is a memory-mapped view (no copy of the file in RAM)."""
    with path.open("rb") as f:
        (n,) = struct.unpack("<Q", f.read(8))
        # A torch pickle starts with a zip or pickle signature, not a safetensors header size.
        if n > path.stat().st_size - 8:
            msg = f"{path}: invalid safetensors header size. Use flatten_checkpoint.py for PyTorch files."
            raise ValueError(msg)
        header = json.loads(f.read(n))
        mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
    return header, memoryview(mm)[8 + n :]


def data_sha256(path: Path) -> str:
    """SHA-256 of the tensor data of a safetensors file (what `read` returns), without its header."""
    _, data = read(path)
    h = hashlib.sha256()
    for i in range(0, len(data), 1 << 24):
        h.update(data[i : i + (1 << 24)])
    return h.hexdigest()


def decide(
    key: str, x: np.ndarray, keep: tuple[str, ...] = (), *, cast_token_embeddings: bool = False
) -> tuple[bool, str]:
    """(to_fp16, reason)."""
    if keep and key.startswith(keep):
        return False, "keep"
    token_table = (
        cast_token_embeddings and x.ndim == MATRIX_NDIM and key.split(".")[-2:] == ["token_embedding", "weight"]
    )
    if KEEP_NAME.search((key.removesuffix("token_embedding.weight") if token_table else key).lower()):
        return False, "name"
    if x.ndim <= 1:
        return False, "vector"
    if not np.isfinite(x).all() or np.abs(x).max(initial=0.0) > FP16_MAX:
        return False, "range"
    y = x.astype(np.float16).astype(np.float32)
    norm = float(np.linalg.norm(x))
    np.subtract(x, y, out=y)
    if norm > 0 and float(np.linalg.norm(y)) / norm > MAX_REL:
        return False, "precision"
    return True, "fp16"


def _metadata(src: Path, metadata: dict, keep: tuple[str, ...], *, cast_token_embeddings: bool) -> dict:
    """Preserve source metadata and record precision choices alongside the source hash."""
    meta = dict(metadata or {})
    meta.setdefault("format", "pt")  # transformers / MLX loaders look for it; the layout is PyTorch's
    meta["fastforks_converted_from"] = sha256(src)
    meta["fastforks_converter"] = "tools/convert_fp16.py (fastforks): float16 matrices, float32 norm/pos/vector"
    if keep:
        meta["fastforks_kept_float32"] = ",".join(keep)
    if cast_token_embeddings:
        meta[CAST_TABLES] = "true"
    return meta


def _write(dst: Path, header: dict, out_h: dict, data: memoryview) -> None:
    """Stream tensors in output offset order, retaining the previous file until the new one is complete."""
    raw = json.dumps(out_h, separators=(",", ":")).encode()
    raw += b" " * (-len(raw) % 8)
    tmp = dst.with_name(dst.name + ".tmp")
    with tmp.open("wb") as f:
        f.write(struct.pack("<Q", len(raw)))
        f.write(raw)
        # Round one tensor at a time. Unchanged tensors go straight from the source mapping to the file.
        for k, entry in out_h.items():
            if k == "__metadata__":
                continue
            buf = data[slice(*header[k]["data_offsets"])]
            if entry["dtype"] != header[k]["dtype"]:
                f.write(memoryview(np.frombuffer(buf, dtype="<f4").astype("<f2")))
            else:
                f.write(buf)
    tmp.replace(dst)  # replace, not rename: Windows refuses to rename onto an existing file


def convert(src: Path, dst: Path | None, keep: tuple[str, ...] = (), *, cast_token_embeddings: bool = False) -> dict:
    header, data = read(src)
    # A dry run only plans the dtypes. Avoid hashing and converting the entire file a second time.
    meta = header.pop("__metadata__", {})
    if dst is not None:
        meta = _metadata(src, meta, keep, cast_token_embeddings=cast_token_embeddings)
    out_h: dict = {"__metadata__": meta}
    decisions: dict[str, tuple[bool, str]] = {}
    pos = 0
    counts: dict[str, int] = {}
    kept: list[str] = []

    # widest dtype first: every tensor then starts on a multiple of its item size (zero-copy mmap loaders need it)
    def out_size(k: str) -> int:  # item size of the tensor as written
        e = header[k]
        if e["dtype"] != "F32":
            return ITEMSIZE.get(e["dtype"], 1)
        x = np.frombuffer(data[slice(*e["data_offsets"])], dtype="<f4").reshape(e["shape"])
        decisions[k] = decide(k, x, keep, cast_token_embeddings=cast_token_embeddings)
        return 2 if decisions[k][0] else 4

    keys = sorted(header, key=lambda k: (-out_size(k), k))
    for k in keys:
        e = header[k]
        a, b = e["data_offsets"]
        size = b - a
        dt = e["dtype"]
        if dt == "F32":
            half, why = decisions[k]
            counts[why] = counts.get(why, 0) + 1
            if why in ("range", "precision"):
                kept.append(f"{k}:{why}")
            if half:
                size, dt = size // 2, "F16"
        else:
            counts[f"copy_{dt}"] = counts.get(f"copy_{dt}", 0) + 1
        out_h[k] = {"dtype": dt, "shape": e["shape"], "data_offsets": [pos, pos + size]}
        pos += size
    if dst is None:  # a dry run: only the decisions
        return {"counts": counts, "decisions": decisions}
    _write(dst, header, out_h, data)
    return {
        "in": str(src),
        "out": str(dst),
        "in_sha256": meta["fastforks_converted_from"],
        "out_sha256": sha256(dst),
        "in_bytes": src.stat().st_size,
        "out_bytes": dst.stat().st_size,
        "counts": counts,
        "kept_fp32_by_check": kept,
        "decisions": decisions,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("src", type=Path)
    ap.add_argument("dst", type=Path)
    ap.add_argument("--keep", nargs="*", default=[], help="key prefixes kept in float32")
    ap.add_argument(
        "--cast-token-embeddings", action="store_true", help="allow FP16 for token_embedding.weight matrices"
    )
    a = ap.parse_args()
    result = convert(a.src, a.dst, tuple(a.keep), cast_token_embeddings=a.cast_token_embeddings)
    print(json.dumps({k: v for k, v in result.items() if k != "decisions"}))


if __name__ == "__main__":
    main()
