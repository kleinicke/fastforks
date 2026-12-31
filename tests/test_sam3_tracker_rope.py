"""SAM 2 and SAM 3 video: spatial memory keys rotate per frame; trailing pointer keys do not rotate."""

import copy

import pytest
import torch

from fastforks._core.patch import override
from fastforks.kernels import sam3_tracker
from fastforks.promptable_segmentation.models.sam2.fused import memory_attention_layers, rotated_attention, rotation
from fastforks.promptable_segmentation.models.sam2.video import VideoModules, memory_attention
from fastforks.promptable_segmentation.models.sam3.fast import tracker_attention
from fastforks.promptable_segmentation.models.sam3.net.tracker import MEM_DIM, RoPEAttention, rotate_pairwise
from fastforks.shared.sam2.net.transformer import RoPEAttention as Sam2Attention
from fastforks.shared.spatial_rope import fold_values

pytestmark = pytest.mark.gpu


@pytest.mark.parametrize(("frames", "tail"), [(1, 0), (1, 4), (7, 64)])
def test_tracker_rope_matches_eager(frames, tail) -> None:
    torch.manual_seed(29)
    period, width = 17, 256
    spatial = frames * period
    x = torch.randn((2, spatial + tail, width), device="cuda", dtype=torch.float16)
    phase = torch.randn((1, period, width), device=x.device)
    cos, sin = phase.cos(), phase.sin()
    spatial_keys = x[:, :spatial].float()
    expected = torch.cat(
        [
            (spatial_keys * cos.repeat(1, frames, 1) + rotate_pairwise(spatial_keys) * sin.repeat(1, frames, 1)).half(),
            x[:, spatial:],
        ],
        dim=1,
    )
    got = sam3_tracker.rotate_(x, (cos, sin), spatial)
    assert got.data_ptr() == x.data_ptr()
    torch.testing.assert_close(got, expected, rtol=0, atol=0)


@pytest.mark.parametrize("frames", [1, 3])
def test_tracker_attention_matches_upstream(frames) -> None:
    """Near PyTorch's fp16 attention in distance to the float64 result (measured: 1.02x folded, 1.18x not folded)."""
    torch.manual_seed(30)
    tokens, tail = 23, 4 * frames
    m = RoPEAttention(MEM_DIM, rope_k_repeat=True).cuda().half().eval()
    q = torch.randn(2, tokens, 256, device="cuda", dtype=torch.float16)
    k, v = torch.randn(2, 2, tokens * frames + tail, MEM_DIM, device=q.device, dtype=q.dtype).unbind()
    angle = torch.randn(1, tokens, q.shape[-1], device=q.device)
    rope = angle.cos(), angle.sin()
    with torch.inference_mode():
        exact = copy.deepcopy(m).double()(q.double(), k.double(), v.double(), rope, tail)
        upstream = m(q, k, v, rope, tail)
        got = tracker_attention(m, q, k, v, rope, tail)
        fold_values(m, "o_proj")
        folded = tracker_attention(m, q, k, v, rope, tail)
    limit, *errors = (float((y.double() - exact).pow(2).mean().sqrt()) for y in (upstream, got, folded))
    near = 1.5 if torch.cuda.get_device_properties(0).is_integrated else 1.25  # 1.34x on an Orin
    assert max(errors) <= near * limit, (limit, errors)


@pytest.mark.parametrize(("nq", "nk"), [(130, 65), (1, 8), (333, 333), (4096, 4160), (70, 9000)])
@pytest.mark.parametrize("width", [64, 256])
def test_attend(nq, nk, width) -> None:
    """Every kind of tile, strided values, and one query image for all objects; by our kernels and by PyTorch's."""
    torch.manual_seed(nk)
    q, k = (torch.randn(n, m, 256, device="cuda").half() for n, m in ((3, nq), (3, nk)))
    v = torch.randn(nk, 3, width, device="cuda").half().transpose(0, 1)
    with torch.inference_mode():
        for x in (q, q[:1]):
            want = torch.einsum(
                "bqk,bkc->bqc", (x.double() @ k.double().mT / 16).softmax(-1).expand(3, -1, -1), v.double()
            )
            torch.testing.assert_close(sam3_tracker.attend(x, k, v).double(), want, rtol=0, atol=2e-3)
    with pytest.raises(ValueError, match="Expected fp16"):
        sam3_tracker.attend(q, k, v[..., :56])


def test_attend_does_not_overflow() -> None:
    """Equal scores and values of 6e3: the sum over a tile is far beyond the fp16 range."""
    q = torch.ones(1, 300, 256, device="cuda").half()
    v = (5e3 + 2e3 * torch.rand(1, 300, 64, device="cuda")).half()
    torch.testing.assert_close(sam3_tracker.attend(q, q, v)[0, 0].float(), v[0].float().mean(0), rtol=2e-3, atol=0)


@pytest.mark.parametrize("frames", [1, 3])
def test_sam2_attention_matches_portable(frames) -> None:
    torch.manual_seed(31)
    side, tail = 5, 4 * frames
    kw = {"embedding_dim": 256, "num_heads": 1, "downsample_rate": 1, "feat_sizes": [side, side], "kv_in_dim": MEM_DIM}
    m = Sam2Attention(rope_k_repeat=True, **kw).cuda().half().eval()
    q = torch.randn(2, side * side, 256, device="cuda", dtype=torch.float16)
    k, v = torch.randn(2, 2, side * side * frames + tail, MEM_DIM, device=q.device, dtype=q.dtype).unbind()
    m.freqs_cis = m.freqs_cis.cuda()
    m.rope = rotation(m.freqs_cis)
    with torch.inference_mode():
        want = memory_attention(m, q, k, v, tail)
        got = rotated_attention(m, q, k, v, tail)
        fold_values(m, "out_proj")
        folded = rotated_attention(m, q, k, v, tail)
    for y in (got, folded):
        torch.testing.assert_close(y, want, rtol=0, atol=2e-3 * float(want.abs().max()))


@pytest.mark.parametrize("objects", [1, 3])
def test_memory_layers_match_the_modules(objects) -> None:
    """`memory_attention_layers` (sums and ReLU in the GEMMs) against upstream's `MemoryAttention.forward`."""
    torch.manual_seed(32)
    tokens, tail = 32 * 32, 8
    m = VideoModules(tokens=32).memory_attention.cuda().half().eval()
    for layer in m.modules():
        if isinstance(layer, Sam2Attention):
            vars(layer)["rope"] = rotation(layer.freqs_cis.cuda())
            override(layer, rotated_attention)
    curr, pos = torch.randn(2, tokens, 1, 256, device="cuda").half().unbind()
    memory, memory_pos = torch.randn(2, 2 * tokens + tail, objects, MEM_DIM, device="cuda").half().unbind()
    with torch.inference_mode():
        want = m(curr, memory, pos, memory_pos, tail)
        got = memory_attention_layers(m, curr, memory, pos, memory_pos, tail)
    assert got.shape == (tokens, objects, 256)
    torch.testing.assert_close(got, want, rtol=0, atol=2e-3 * float(want.abs().max()))
