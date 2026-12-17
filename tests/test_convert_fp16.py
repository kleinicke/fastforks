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


def test_flatten_stabilizes_metadata_without_moving_tensor_data(tmp_path):
    import torch  # noqa: PLC0415
    from safetensors.torch import load_file  # noqa: PLC0415

    from flatten_checkpoint import flatten, sort_metadata  # noqa: PLC0415

    src, dst = tmp_path / "model.pth", tmp_path / "flat.safetensors"
    x = torch.arange(24, dtype=torch.float32).reshape(4, 6)
    torch.save({"module.é.weight": x}, src)
    flatten(src, dst, strip="module.")
    canonical = dst.read_bytes()
    header, start, _ = _header(dst)
    assert list(header["__metadata__"]) == ["fastforks_flat_from", "format"]
    header["__metadata__"] = dict(reversed(header["__metadata__"].items()))
    reversed_header = json.dumps(header, ensure_ascii=False, separators=(",", ":")).encode()
    dst.write_bytes(canonical[:8] + reversed_header.ljust(start - 8) + canonical[start:])
    sort_metadata(dst)
    assert dst.read_bytes() == canonical
    assert torch.equal(load_file(dst)["é.weight"], x)


def test_folded_checkpoint_has_stable_conversion_hash(tmp_path):
    import torch  # noqa: PLC0415
    from safetensors.torch import load_file, save_file  # noqa: PLC0415

    from fp16_autokeep import write_folded  # noqa: PLC0415

    src = tmp_path / "source.safetensors"
    weight, bias = torch.arange(8).float().view(2, 4), torch.tensor([2.0, 3.0])
    sd = {f"bn.{key}": torch.ones(2) for key in ("weight", "bias", "running_mean", "running_var")}
    save_file(sd | {"conv.weight": weight}, src, metadata={"z": "last", "format": "pt", "a": "first"})
    folds = {"bn": {"w": "conv.weight", "b": None, "out": (weight, bias)}}
    hashes = []
    for i in range(2):
        folded = tmp_path / f"folded{i}.safetensors"
        write_folded(src, folded, folds)
        meta = _header(folded)[0]["__metadata__"]
        assert list(meta) == sorted(meta)
        assert meta["format"] == "pt"
        assert meta["z"] == "last"
        assert torch.equal(load_file(folded)["bn.bias"], bias)
        hashes.append(convert(folded, tmp_path / f"half{i}.safetensors")["out_sha256"])
    assert hashes[0] == hashes[1]
