"""The shared fast ViT's position table follows upstream DINOv2 for both interpolation offsets.

`interpolate_offset` 0.1 (original DINOv2): bicubic by scale factor; 0 (register models and the families built on
them: VGGT, Pi3, AnySplat, MegaFlow, UniDepth V2, UniK3D, DINOv2 / registers): bicubic by output size. The families
used to override `FastViT.interpolate_pos` for the offset-0 rule; the shared `pos_table` now covers both.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

import fastforks
from fastforks.depth.models.unidepth_v2.net.dinov2 import DinoVisionTransformer as RegistersViT
from fastforks.shared.depth_anything_v2.fast_vit import FastViT, pos_table
from fastforks.shared.depth_anything_v2.net.dinov2 import DinoVisionTransformer as OriginalViT

PATCH, M, C = 14, 6, 8


@pytest.mark.parametrize("antialias", [False, True])
@pytest.mark.parametrize("offset", [0.0, 0.1])
@pytest.mark.parametrize("grid", [(6, 6), (4, 9), (11, 7), (5, 5)])
def test_pos_table_matches_upstream(offset: float, antialias: bool, grid: tuple[int, int]) -> None:  # noqa: FBT001
    g = torch.Generator().manual_seed(0)
    vit = SimpleNamespace(
        pos_embed=torch.randn(1, 1 + M * M, C, generator=g),
        patch_size=PATCH,
        interpolate_offset=offset,
        interpolate_antialias=antialias,
    )
    rows, cols = grid
    x = torch.zeros(1, 1 + rows * cols, C)
    # offset 0.1: both upstream variants agree (scale factor); offset 0: the register-era upstream (output size)
    upstream = RegistersViT if offset == 0 else OriginalViT
    ref = upstream.interpolate_pos_encoding(vit, x, rows * PATCH, cols * PATCH)
    got = pos_table(vit, vit.pos_embed, rows, cols)
    assert got.shape == ref.shape
    torch.testing.assert_close(got, ref, rtol=0, atol=0)


def test_no_family_overrides_pos_rule() -> None:
    """`interpolate_pos` overrides only for a different rule (TIPSv2: bilinear), not to re-implement `pos_table`."""
    root = Path(fastforks.__file__).parent
    allowed = {"features/models/tipsv2/model.py"}  # upstream TIPSv2 interpolates bilinearly
    found = {
        p.relative_to(root).as_posix()
        for p in root.rglob("*.py")
        if "def interpolate_pos(" in p.read_text(encoding="utf-8") and "shared/depth_anything_v2" not in p.as_posix()
    }
    assert found <= allowed, f"use the shared `pos_table` rule instead: {sorted(found - allowed)}"
    assert hasattr(FastViT, "interpolate_pos")
