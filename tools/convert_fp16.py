"""float32 safetensors -> float16 safetensors with the precision-sensitive tensors kept in float32.

    python -I tools/convert_fp16.py IN.safetensors OUT.safetensors [--keep PREFIX ...]

Weight matrices / convolution kernels go to float16. Kept in float32 (they are small and either feed statistics,
positions or every output): BatchNorm running statistics, position / token embeddings and similar
(`pos_embed`, `rope`, `cls_token`, `logit_scale`, ...), and every 0-d / 1-d tensor (biases, norm affines, layer
scales), and every tensor whose key starts with a `--keep` prefix (sub-networks a fastforks kernel path runs on
float32 weights, e.g. MEMFOF's feature / context encoders `fnet.` / `cnet.`). A matrix also stays float32 if float16
would change it noticeably: any |value| > 65504, or a relative round-trip error ||x - fp16(x)|| / ||x|| above 1e-3
(underflow). Integer / bool tensors and tensors that are already 16-bit are copied unchanged. Keys, shapes and the
`__metadata__` of the input are kept; the output adds `fastforks_converted_from` (input SHA-256),
`fastforks_converter` and, with `--keep`, `fastforks_kept_float32`. No retraining: every value is a rounding of
the original. Deterministic: the same input gives the same bytes. Prints one JSON line with the counts.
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
        header = json.loads(f.read(n))
        mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
    return header, memoryview(mm)[8 + n :]


def data_sha256(path: Path) -> str:
    """SHA-256 of the tensor data of a safetensors file (what `read` returns), without its header."""
    header, data = read(path)
    h = hashlib.sha256()
    for i in range(0, len(data), 1 << 24):
        h.update(data[i : i + (1 << 24)])
    return h.hexdigest()


def decide(key: str, x: np.ndarray, keep: tuple[str, ...] = ()) -> tuple[bool, str]:
    """(to_fp16, reason)."""
    if keep and key.startswith(keep):
        return False, "keep"
    if KEEP_NAME.search(key.lower()):
        return False, "name"
    if x.ndim <= 1:
        return False, "vector"
    if not np.isfinite(x).all() or np.abs(x).max(initial=0.0) > FP16_MAX:
        return False, "range"
    y = x.astype(np.float16).astype(np.float32)
    norm = float(np.linalg.norm(x))
    if norm > 0 and float(np.linalg.norm(x - y)) / norm > MAX_REL:
        return False, "precision"
    return True, "fp16"


def convert(src: Path, dst: Path | None, keep: tuple[str, ...] = ()) -> dict:
    header, data = read(src)
    meta = dict(header.pop("__metadata__", None) or {})
    meta.setdefault("format", "pt")  # transformers / MLX loaders look for it; the layout is PyTorch's
    meta["fastforks_converted_from"] = sha256(src)
    meta["fastforks_converter"] = "tools/convert_fp16.py (fastforks): float16 matrices, float32 norm/pos/vector"
    if keep:
        meta["fastforks_kept_float32"] = ",".join(keep)
    out_h: dict = {"__metadata__": meta}
    decisions: dict[str, tuple[bool, str]] = {}
    blobs, pos = [], 0
    counts: dict[str, int] = {}
    kept: list[str] = []

    # widest dtype first: every tensor then starts on a multiple of its item size (zero-copy mmap loaders need it)
    def out_size(k: str) -> int:  # item size of the tensor as written
        e = header[k]
        if e["dtype"] != "F32":
            return ITEMSIZE.get(e["dtype"], 1)
        x = np.frombuffer(data[slice(*e["data_offsets"])], dtype="<f4").reshape(e["shape"])
        decisions[k] = decide(k, x, keep)
        return 2 if decisions[k][0] else 4

    for k in sorted(header, key=lambda k: (-out_size(k), k)):
        e = header[k]
        a, b = e["data_offsets"]
        buf = data[a:b]
        dt = e["dtype"]
        if dt == "F32":
            x = np.frombuffer(buf, dtype="<f4").reshape(e["shape"])
            half, why = decisions[k]
            counts[why] = counts.get(why, 0) + 1
            decisions[k] = (half, why)
            if why in ("range", "precision"):
                kept.append(f"{k}:{why}")
            if half:
                buf, dt = x.astype("<f2").tobytes(), "F16"
        else:
            counts[f"copy_{dt}"] = counts.get(f"copy_{dt}", 0) + 1
        out_h[k] = {"dtype": dt, "shape": e["shape"], "data_offsets": [pos, pos + len(buf)]}
        blobs.append(buf)
        pos += len(buf)
    if dst is None:  # a dry run: only the decisions
        return {"counts": counts, "decisions": decisions}
    raw = json.dumps(out_h, separators=(",", ":")).encode()
    raw += b" " * (-len(raw) % 8)
    tmp = dst.with_name(dst.name + ".tmp")
    with tmp.open("wb") as f:
        f.write(struct.pack("<Q", len(raw)))
        f.write(raw)
        for buf in blobs:
            f.write(buf)
    tmp.replace(dst)  # replace, not rename: Windows refuses to rename onto an existing file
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
    a = ap.parse_args()
    print(json.dumps({k: v for k, v in convert(a.src, a.dst, tuple(a.keep)).items() if k != "decisions"}))


if __name__ == "__main__":
    main()
