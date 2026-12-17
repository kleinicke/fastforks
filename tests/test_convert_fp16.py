"""`tools/convert_fp16.py` writes a plain safetensors file every loader (torch, transformers, MLX) accepts."""

from __future__ import annotations

import json
import struct

import numpy as np
import pytest

from convert_fp16 import CAST_TABLES, convert  # tools/, on the test path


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


def test_streamed_conversion_matches_previous_file_and_dry_run(tmp_path, monkeypatch):
    import convert_fp16  # noqa: PLC0415

    src, dst = tmp_path / "input.safetensors", tmp_path / "converted.safetensors"
    matrix = np.arange(15, dtype="<f4").reshape(3, 5) / np.float32(8)
    _write(
        src,
        {
            "zero": ("F32", np.empty((0, 3), dtype="<f4")),
            "a.weight": ("F32", matrix),
            "kept.weight": ("F32", matrix),
            "already": ("F16", matrix.astype("<f2")),
            "b.weight": ("F32", -matrix),
            "tiny": ("F32", matrix * np.float32(1e-10)),
            "ids": ("I64", np.arange(7, dtype="<i8")),
        },
    )
    result = convert(src, dst, ("kept.",))
    # Recorded with the original whole-file writer, including metadata, offsets and payload.
    assert result["out_sha256"] == "7e78440dde92d7a27983e084ef5b792b00cfd7601c8af2e032e412eeeba6b2aa"
    monkeypatch.setattr(convert_fp16, "sha256", lambda _: pytest.fail("dry runs need no file hashes"))
    plan = convert(src, None, ("kept.",))
    assert plan == {k: result[k] for k in ("decisions", "counts")}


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


@pytest.mark.parametrize(
    ("ref", "index"),
    [("bioclip-text", 1), ("bioclip-2-text", 1), ("dinov2-s-linear-ade20k", 0), ("romav1", 1)],
)
def test_trial_preserves_companions_and_order(tmp_path, monkeypatch, ref, index):
    from pathlib import Path  # noqa: PLC0415

    from fastforks._core import registry  # noqa: PLC0415
    from fp16_autokeep import weight_file  # noqa: PLC0415
    from fp16_identity import trial_weights  # noqa: PLC0415

    _, variant = registry.resolve_any(ref)
    files = [tmp_path / w.name for w in variant.weights]
    for i, path in enumerate(files):
        path.write_bytes(bytes([i]))
    monkeypatch.setattr(registry, "weights", lambda *_: files.copy())
    candidate = tmp_path / "candidate.safetensors"
    candidate.write_bytes(b"trial")
    assert weight_file(ref) == files[index]
    with trial_weights(ref, candidate) as opts:
        root = Path(opts["weights"])
        assert [(root / f.name).read_bytes() for f in files] == [
            b"trial" if i == index else bytes([i]) for i in range(len(files))
        ]
    assert not root.exists()
    assert files[index].read_bytes() == bytes([index])


def test_conversion_rejects_unflattened_torch_zip(tmp_path):
    src = tmp_path / "weights.bin"
    src.write_bytes(b"PK\x03\x04" + bytes(8))
    with pytest.raises(ValueError, match="flatten_checkpoint"):
        convert(src, None)


def test_trial_rejects_multiple_checkpoints_and_unknown_companions():
    from fp16_identity import checkpoint_index  # noqa: PLC0415

    assert checkpoint_index(["model.pth"]) == 0
    for extra in ("more.safetensors", "head.pth", "metadata.bin"):
        with pytest.raises(ValueError, match="expected one"):
            checkpoint_index(["model.safetensors", extra])


def test_fp16_baseline_forces_the_original_and_restores_selection(monkeypatch):
    from fastforks._core import registry  # noqa: PLC0415
    from fp16_identity import trial_weights  # noqa: PLC0415

    card, variant = registry.resolve_any("bioclip-2-text")
    seen = []
    monkeypatch.setattr(registry, "weights", lambda *_args, **kwargs: seen.append(kwargs))
    with trial_weights("stub", None) as opts:
        assert opts == {}
        registry.weights(card, variant, half=True, allow_download=False)
    registry.weights(card, variant, half=True)
    assert seen == [{"half": False, "allow_download": False}, {"half": True}]


def test_token_embedding_cast_requires_opt_in_and_respects_precision_checks(tmp_path):
    src, dst = tmp_path / "source.safetensors", tmp_path / "converted.safetensors"
    matrix = np.arange(12, dtype="<f4").reshape(4, 3)
    key = "text_model.embeddings.token_embedding.weight"
    _write(
        src,
        {
            key: ("F32", matrix),
            "kept.token_embedding.weight": ("F32", matrix),
            "huge.token_embedding.weight": ("F32", matrix * 1e5),
            "tiny.token_embedding.weight": ("F32", matrix * 1e-10),
            "position.token_embedding.weight": ("F32", matrix),
            "other_token_embedding.weight": ("F32", matrix),
            "token_embedding.bias": ("F32", matrix[0]),
            "position_embedding.weight": ("F32", matrix),
        },
    )
    convert(src, dst)
    default = dst.read_bytes()
    header, _, _ = _header(dst)
    assert header[key]["dtype"] == "F32"
    assert "fastforks_cast_token_embeddings" not in header["__metadata__"]
    result = convert(src, dst, ("kept.",), cast_token_embeddings=True)
    header, _, _ = _header(dst)
    assert header.pop("__metadata__")[CAST_TABLES] == "true"
    assert [k for k, entry in header.items() if entry["dtype"] == "F16"] == [key]
    assert result["decisions"]["huge.token_embedding.weight"] == (False, "range")
    assert result["decisions"]["tiny.token_embedding.weight"] == (False, "precision")
    convert(src, dst, cast_token_embeddings=False)
    assert dst.read_bytes() == default


@pytest.mark.parametrize("keep", [[], ["a."]])
def test_fixed_keep_checks_every_retained_tensor(tmp_path, monkeypatch, keep):
    import torch  # noqa: PLC0415
    from safetensors.torch import load_file, save_file  # noqa: PLC0415

    import fp16_autokeep as auto  # noqa: PLC0415

    src, dst = tmp_path / "in.safetensors", tmp_path / "out.safetensors"
    save_file({"a.weight": torch.eye(4), "b.weight": torch.eye(4)}, src)
    calls = []

    def child(what, ref, mode, weights):
        assert what == "--digest"
        calls.append((mode, weights))
        state = load_file(weights or src)
        return {"runner.net.weight": 1, "runner.net._orig[0].weight": str(state["a.weight"].dtype)}

    monkeypatch.setattr(auto, "_child", child)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda: "test")
    row = auto.autokeep("bioclip-text", src, dst, fixed_keep=keep)
    assert row["identical"] == bool(keep)
    assert row["keep"] == keep
    assert len(row["rounds"]) == 1
    assert calls == [(mode, w) for w in (None, dst) for mode in ("portable", "kernels")]
    assert row["out_sha256"] == convert(src, tmp_path / "expected.safetensors", tuple(keep))["out_sha256"]
    with pytest.raises(ValueError, match="Unknown --keep"):
        auto.autokeep("bioclip-text", src, dst, fixed_keep=["missing."])


def test_shrink_repeated_layers_together_then_retry_mixed_groups(tmp_path):
    import fp16_autokeep as auto  # noqa: PLC0415

    src, dst = tmp_path / "in.safetensors", tmp_path / "out.safetensors"
    prefixes = {f"stages.{i}.blocks.{j}.conv{k}." for i in range(2) for j in range(2) for k in (1, 2)}
    _write(src, {p + "weight": ("F32", np.ones((8, 8), np.float32)) for p in sorted(prefixes)})
    sensitive = "stages.1.blocks.0.conv2."
    attempts = []

    def same():
        header, _ = auto.convert_fp16.read(dst)
        attempts.append({p for p in prefixes if header[p + "weight"]["dtype"] == "F16"})
        return sensitive not in attempts[-1]

    keep, log = auto._shrink(src, dst, prefixes, same, budget_s=30)
    assert attempts[0] == {p for p in prefixes if p.endswith("conv1.")}
    assert attempts[1] == prefixes
    assert len(attempts) == 6  # one successful group, one rejected, only the four rejected members retried
    assert keep == {sensitive}
    assert sorted(row["dropped"] for row in log) == sorted(prefixes - keep)


def test_autokeep_limits_unique_root_buffers_to_their_checkpoint_keys(tmp_path, monkeypatch):
    import torch  # noqa: PLC0415
    from safetensors.torch import load_file, save_file  # noqa: PLC0415

    import fp16_autokeep as auto  # noqa: PLC0415

    src, dst = tmp_path / "in.safetensors", tmp_path / "out.safetensors"
    stats = ["image_mean", "image_std"]
    state = {"backbone." + name: torch.full((1, 3, 1, 1), 0.1234) for name in stats}
    state["backbone.model.weight"] = torch.eye(16)
    save_file(state, src)

    def digests(_ref, _mode, weights):
        sd = load_file(weights or src)
        return {f"runner.net._buffers['{name}']": sd["backbone." + name].dtype for name in stats}

    monkeypatch.setattr(auto, "digests", digests)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda: "test")
    row = auto.autokeep("anycalib-pinhole", src, dst, shrink_s=0)
    assert row["identical"]
    assert row["keep"] == ["backbone.image_mean", "backbone.image_std"]
    assert load_file(dst)["backbone.model.weight"].dtype == torch.float16


def test_autokeep_keeps_ambiguous_root_buffer_candidates():
    from fp16_autokeep import map_path  # noqa: PLC0415

    keys = ["encoder.image_mean", "decoder.image_mean"]
    assert set(map_path("runner.net._buffers['image_mean']", keys)) == {"encoder.", "decoder."}
    assert map_path("runner.net._parameters['scale']", ["net.scale", "net.scale_bias"]) == ["net.scale"]
