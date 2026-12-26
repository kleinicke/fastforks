"""EdgeTAM: the RepViT trunk feeds the SAM 2 neck with the channels upstream's config uses, its video memory."""

from __future__ import annotations

import pytest
import torch

from fastforks.promptable_segmentation.models.edgetam import mlx as et_mlx
from fastforks.promptable_segmentation.models.edgetam import model as et
from fastforks.promptable_segmentation.models.edgetam import video
from fastforks.shared.sam2.net.position_encoding import compute_axial_cis

ARCH = "repvit_m1.dist_in1k"


def test_trunk_channels_and_strides() -> None:
    trunk = et._Trunk(ARCH)
    assert trunk.channel_list == [384, 192, 96, 48]  # deepest stage first, as the FPN neck expects
    with torch.no_grad():
        feats = trunk.body.eval()(torch.zeros(1, 3, 64, 64))
    assert [tuple(f.shape[1:]) for f in feats] == [(48, 16, 16), (96, 8, 8), (192, 4, 4), (384, 2, 2)]


def test_skipped_keys_are_video_only() -> None:
    assert all(not k.startswith(("image_encoder.", "sam_")) for k in et.VIDEO)
    assert et.LEVELS == (0, 1, 2, 3)


def test_video_runners() -> None:
    assert set(et.RUNNERS) == {"portable", "kernels"}
    assert set(et_mlx.RUNNERS) == {"portable_mlx"}  # the hand-written MLX runner, which loads without PyTorch
    assert all(r.video for r in et.RUNNERS.values())
    assert not any(r.video for r in et_mlx.RUNNERS.values())


@pytest.mark.parametrize("pointers", [0, 12])
def test_grid_attention_matches_complex_rotation(pointers: int) -> None:
    """Keys: every 16 x 16 grid gets the same rotation, the tokens after them none (upstream `RoPEAttentionv2`)."""
    torch.manual_seed(0)
    side, grids = 8, 3
    attn = video.GridAttention(side, 4, kv_in_dim=64).eval()
    q, kv = torch.randn(2, side * side, 256), torch.randn(2, grids * 16 + pointers, 64)

    def turn(x: torch.Tensor, n: int) -> torch.Tensor:
        phase = compute_axial_cis(256, n, n).repeat(x.shape[1] // n**2, 1)
        return torch.view_as_real(torch.view_as_complex(x.reshape(*x.shape[:-1], -1, 2)) * phase).flatten(-2)

    with torch.no_grad():
        k = attn.k_proj(kv)
        k = torch.cat([turn(k[:, : grids * 16], 4), k[:, grids * 16 :]], 1)
        score = turn(attn.q_proj(q), side) @ k.transpose(1, 2) / 16
        want = attn.out_proj(score.softmax(-1) @ attn.v_proj(kv))
        torch.testing.assert_close(attn(q, kv, kv, num_k_exclude_rope=pointers), want, rtol=0, atol=1e-5)


def test_memory_frames_have_512_tokens() -> None:
    """One tracking step of the untrained modules: the shapes of the memory and of the conditioned features."""
    torch.manual_seed(0)
    mods = video.VideoModules(16).eval()
    tracker = video.EdgeTracker(mods, torch.nn.Identity(), torch.nn.Identity(), torch.zeros(1), torch.float32, 256)
    raw = torch.randn(2, 256, 16, 16)
    with torch.no_grad():
        memory = tracker.encode(raw, torch.randn(2, 1, 256, 256), torch.ones(2, 1), binarize=False)
        bank = {t: (memory, torch.randn(2, 256)) for t in range(2)}
        out = tracker.condition(raw, 2, 5, bank)
        high = torch.randn(2, 1, 256, 256)
        both = tracker.encode(raw, high, torch.ones(2, 1), binarize=False)
        one = tracker.encode(raw[1:], high[1:], torch.ones(1, 1), binarize=False)
    torch.testing.assert_close(both[1:], one, rtol=0, atol=2e-2)  # objects do not mix (the original takes one)
    assert memory.shape == (2, 2 * video.LATENTS, 64)
    assert memory.dtype == torch.bfloat16
    assert out.shape == raw.shape
    assert out.isfinite().all()
