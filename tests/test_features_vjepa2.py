"""V-JEPA 2: the 3D rotary tables and the weight fusion match Hugging Face's maths; the clip API contract."""

from __future__ import annotations

import pytest
import torch

from fastforks._core.errors import InputError
from fastforks.features import _api
from fastforks.features.models.vjepa2 import model as vj


def _hf_rotate(x: torch.Tensor, gt: int, gh: int, gw: int) -> torch.Tensor:
    """HF `apply_rotary_embeddings` of `x` `[1, H, N, D]` on a `gt x gh x gw` grid (ids as its square grid yields)."""
    rotate_queries_or_keys = pytest.importorskip("transformers.models.vjepa2.modeling_vjepa2").rotate_queries_or_keys
    n = gt * gh * gw
    ids = torch.arange(n)
    f = ids // (gh * gw)
    h = (ids - gh * gw * f) // gw
    w = ids - gh * gw * f - gw * h
    d = 2 * ((x.shape[-1] // 3) // 2)
    parts = [rotate_queries_or_keys(x[..., i * d : (i + 1) * d], p) for i, p in enumerate((f, h, w))]
    return torch.cat([*parts, x[..., 3 * d :]], -1)


@pytest.mark.parametrize(("grid", "dim"), [((2, 3, 3), 64), ((1, 4, 2), 64), ((3, 2, 2), 48)])
def test_rope_matches_hf(grid: tuple[int, int, int], dim: int) -> None:
    x = torch.randn(1, 2, grid[0] * grid[1] * grid[2], dim)
    cos, sin = vj._rope(*grid, dim, torch.device("cpu"))
    torch.testing.assert_close(vj._rotate(x, cos, sin), _hf_rotate(x, *grid), atol=1e-6, rtol=1e-5)


def test_fuse_maps_every_encoder_key() -> None:
    p = vj.Params(hidden=8, depth=2, heads=2, mlp=16)
    net = vj._Encoder(p)
    sd = {
        "encoder.embeddings.patch_embeddings.proj.weight": torch.randn(8, 3, 2, 16, 16),
        "encoder.embeddings.patch_embeddings.proj.bias": torch.randn(8),
        "encoder.layernorm.weight": torch.randn(8),
        "encoder.layernorm.bias": torch.randn(8),
        "predictor.unrelated": torch.zeros(1),
    }
    for i in range(2):
        for n, shape in (("attention.query", 8), ("attention.key", 8), ("attention.value", 8), ("attention.proj", 8)):
            sd[f"encoder.layer.{i}.{n}.weight"], sd[f"encoder.layer.{i}.{n}.bias"] = (
                torch.randn(shape, 8),
                torch.randn(shape),
            )
        for n in ("norm1", "norm2"):
            sd[f"encoder.layer.{i}.{n}.weight"], sd[f"encoder.layer.{i}.{n}.bias"] = torch.randn(8), torch.randn(8)
        sd[f"encoder.layer.{i}.mlp.fc1.weight"], sd[f"encoder.layer.{i}.mlp.fc1.bias"] = (
            torch.randn(16, 8),
            torch.randn(16),
        )
        sd[f"encoder.layer.{i}.mlp.fc2.weight"], sd[f"encoder.layer.{i}.mlp.fc2.bias"] = (
            torch.randn(8, 16),
            torch.randn(8),
        )
    fused = vj._fuse(sd, 2)
    assert set(fused) == set(net.state_dict())
    q = sd["encoder.layer.1.attention.query.weight"]
    assert torch.equal(fused["blocks.1.qkv.weight"][:8], q)


def test_tiny_encoder_runs_clips_and_images() -> None:
    net = vj._Encoder(vj.Params(hidden=16, depth=2, heads=2, mlp=32)).eval()
    run = vj.Portable.__new__(vj.Portable)
    run.net, run.half, run.hidden_size = net, False, 16
    with torch.no_grad():
        clip = run._run(torch.randn(1, 4, 3, 32, 48), (0, 2))
        image = run._run(torch.randn(1, 3, 32, 48), ())
    assert clip["last_hidden_state"].shape == (1, 2 * 2 * 3, 16)
    assert clip["hidden_states"].shape == (1, 2, 12, 16)
    assert image["last_hidden_state"].shape == (1, 6, 16)
    assert clip["pooler_output"].shape == (1, 16)


def test_runner_declares_video() -> None:
    assert vj.Portable.video
    assert vj.Portable.tubelet == 2
    assert vj.Portable.num_prefix_tokens == 0


def test_network_size_is_multiple_of_stride() -> None:
    assert _api.network_size(100, 150, (128, 128), 16) == (128, 128)
    with pytest.raises(InputError):
        _api.network_size(100, 150, (100, 128), 16)
