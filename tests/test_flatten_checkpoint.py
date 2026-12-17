"""Restricted training-checkpoint conversion and the standalone tensor-only default."""

from __future__ import annotations

import argparse
import hashlib
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import load_file

from fastforks._core import registry
from flatten_checkpoint import flatten


@pytest.mark.parametrize("use_zip", [True, False], ids=["zip", "legacy"])
def test_flatten_without_registry(tmp_path, use_zip):
    src = tmp_path / "source.pt"
    dst = tmp_path / "flat.safetensors"
    w = torch.eye(4)
    torch.save({"model": {"module.w": w}, "epoch": 3}, src, _use_new_zipfile_serialization=use_zip)
    flatten(src, dst, key=("model",), strip="module.")
    torch.testing.assert_close(load_file(dst), {"w": w})


@pytest.mark.parametrize("family", ["rfdetr", "rfdetr_keypoint"])
def test_training_metadata_requires_matching_card(tmp_path, monkeypatch, family):
    src = tmp_path / "source.pt"
    dst = tmp_path / "flat.safetensors"
    w = torch.eye(4)
    torch.save({"model": {"w": w}, "args": argparse.Namespace(epoch=3), "optimizer": {"m": w}}, src)
    card = SimpleNamespace(family=family)
    checkpoint = SimpleNamespace(sha256=hashlib.sha256(src.read_bytes()).hexdigest())
    variant = SimpleNamespace(weights=[checkpoint])
    monkeypatch.setattr(registry, "resolve_any", lambda _ref: (card, variant))
    with pytest.raises(ValueError, match="cannot be combined"):
        flatten(src, dst, key=("model",), ref="fixture")
    flatten(src, dst, ref="fixture")
    torch.testing.assert_close(load_file(dst), {"w": w})
    original = dst.read_bytes()
    src.write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="SHA-256"):
        flatten(src, dst, ref="fixture")
    assert dst.read_bytes() == original
