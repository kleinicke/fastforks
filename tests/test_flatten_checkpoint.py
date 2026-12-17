"""Restricted training-checkpoint conversion and the standalone tensor-only default."""

from __future__ import annotations

import argparse
import hashlib
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from safetensors.torch import load_file

from fastforks._core import registry
from fastforks.tracking.models.tapnext.net import tapnext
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


def test_bootstapnext_flatten_omits_generated_table(tmp_path, monkeypatch):
    src = tmp_path / "source.npz"
    dst = tmp_path / "flat.safetensors"
    w = torch.arange(6).reshape(2, 3).float()
    np.savez(src, kernel=w.numpy())
    checkpoint = SimpleNamespace(sha256=hashlib.sha256(src.read_bytes()).hexdigest())
    variant = SimpleNamespace(ref="tapnext@1", weights=[checkpoint])
    monkeypatch.setattr(registry, "resolve_any", lambda _ref: (SimpleNamespace(family="tapnext"), variant))
    monkeypatch.setattr(tapnext, "from_jax", lambda state: {"lin_proj.weight": state["kernel"].T, "query_pos_embed": w})
    flatten(src, dst, ref="tapnext")
    torch.testing.assert_close(load_file(dst), {"lin_proj.weight": w.T})
