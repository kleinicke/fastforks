"""`tools/convert_fp16.py` writes a plain safetensors file every loader (torch, transformers, MLX) accepts."""

from __future__ import annotations

import json
import struct

import numpy as np

from convert_fp16 import convert  # tools/, on the test path


def _write(path, tensors):
    h, blobs, pos = {}, [], 0
    for k, (dt, a) in tensors.items():
        b = a.tobytes()
        h[k] = {"dtype": dt, "shape": list(a.shape), "data_offsets": [pos, pos + len(b)]}
        blobs.append(b)
        pos += len(b)
    raw = json.dumps(h).encode()
    raw += b" " * (-len(raw) % 8)
    path.write_bytes(struct.pack("<Q", len(raw)) + raw + b"".join(blobs))


def _header(path):
    b = path.read_bytes()
    (n,) = struct.unpack("<Q", b[:8])
    return json.loads(b[8 : 8 + n]), 8 + n, len(b)


def test_output_is_standard_safetensors(tmp_path):
    rng = np.random.default_rng(0)
    src, dst = tmp_path / "a.safetensors", tmp_path / "b.safetensors"
    _write(
        src,
        {
            "a.weight": ("F32", rng.standard_normal((3, 5)).astype("<f4")),  # odd count: 30 bytes in fp16
            "b.weight": ("F32", rng.standard_normal((4, 4)).astype("<f4")),
            "b.bias": ("F32", rng.standard_normal(4).astype("<f4")),
            "n.running_mean": ("F32", rng.standard_normal((2, 2)).astype("<f4")),
            "idx": ("I64", np.arange(3, dtype="<i8")),
        },
    )  # no "format" metadata, as some upstream files
    convert(src, dst)
    h, start, size = _header(dst)
    meta = h.pop("__metadata__")
    assert meta["format"] == "pt"
    assert all(isinstance(v, str) for v in meta.values())
    assert {k: v["dtype"] for k, v in h.items()} == {
        "a.weight": "F16", "b.weight": "F16", "b.bias": "F32", "n.running_mean": "F32", "idx": "I64",
    }  # fmt: skip
    ends = 0
    for k, v in sorted(h.items(), key=lambda kv: kv[1]["data_offsets"][0]):
        a, b = v["data_offsets"]
        assert a == ends  # contiguous, no overlap (shared tensors are written as copies)
        item = {"F16": 2, "F32": 4, "I64": 8}[v["dtype"]]
        assert (start + a) % item == 0, k  # aligned for zero-copy mmap loaders
        ends = b
    assert start + ends == size
    convert(src, dst)  # again over an existing file (Windows rename failed here)
