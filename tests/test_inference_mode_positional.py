"""torch.compile (dynamo) cannot trace `torch.inference_mode(mode=...)`: the mode must be positional."""

from __future__ import annotations

from pathlib import Path


def test_inference_mode_positional() -> None:
    src = Path(__file__).resolve().parents[1] / "src" / "fastforks"
    bad = [str(p) for p in src.rglob("*.py") if "inference_mode(mode=" in p.read_text(encoding="utf-8")]
    assert not bad, f"use torch.inference_mode(False), not mode=...: {bad}"
