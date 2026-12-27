"""CoTracker3 kernels backend: freeing the replaced fp16 weights must leave what the call still reads (LayerNorms)."""

from __future__ import annotations

import copy

import pytest
import torch

from fastforks import tracking


@pytest.mark.gpu
@pytest.mark.model
@pytest.mark.slow
@pytest.mark.parametrize("model", ["cotracker3-offline", "cotracker3-online"])
def test_kernels_track_like_portable(model: str) -> None:
    if not torch.cuda.is_available():
        pytest.skip("needs CUDA")
    g = torch.Generator().manual_seed(0)
    base = torch.nn.functional.avg_pool2d(torch.rand(1, 3, 112, 160, generator=g), 5, 1, 2)[0]
    frames = torch.stack([base[:, :96, 2 * i : 2 * i + 128] for i in range(8)]).mul(255 / base.max()).to(torch.uint8)
    queries = [[0, 40.0, 30.0], [2, 80.0, 50.0]]
    out = {}
    for mode in ("portable", "kernels"):
        try:
            m = tracking.load(model, mode=mode)
        except Exception as e:  # noqa: BLE001 - no kernels in this build
            pytest.skip(str(e))
        out[mode] = m(frames, queries).tracks.float().cpu()
        del m
    assert (out["kernels"] - out["portable"]).abs().max() < 3.0


@pytest.mark.gpu
def test_correlation_windows_and_padded_rows_match_torch() -> None:
    from fastforks.tracking.models.cotracker.model import Core, _KernelCore  # noqa: PLC0415

    portable = object.__new__(Core)
    fused = object.__new__(_KernelCore)
    portable.r, portable.dt = 3, torch.float16
    frames = torch.arange(3, device="cuda").expand(5, 3)
    coords = torch.randn(3, 5, 2, device="cuda").transpose(0, 1) * 5
    coords[0] = coords.new_tensor([1.5, -2.25])
    grid = torch.randn(3, 7, 11, 13, dtype=torch.float16, device="cuda")
    win, frac = portable._window(grid, frames, coords)
    g, f = fused._window(grid, frames, coords)
    torch.testing.assert_close(g, win, atol=0, rtol=0)
    torch.testing.assert_close(f, frac, atol=0, rtol=0)
    storage = g.new_full((15, 49 * 13 + 7), 17)
    dst = storage[:, : 49 * 13].view(5, 3, 7, 7, 13)
    ref = portable._lerp(win, frac)
    assert fused._lerp(g, f, dst) is dst
    torch.testing.assert_close(dst, ref, atol=0, rtol=0)
    assert torch.all(storage[:, -7:] == 17)
    frame, point = frames[:, 0], coords[:, 0]
    got = fused.support([grid], frame, point)[0]
    torch.testing.assert_close(got, portable.support([grid], frame, point)[0], atol=0, rtol=0)


@pytest.mark.model
@pytest.mark.slow
def test_online_export_preserves_late_queries() -> None:
    """Trace with all prompts on frame zero, then start some in the second window."""
    model = tracking.load("cotracker3-online", mode="portable", device="cpu")
    video, queries = model.example_inputs(96, 128, batch=3)
    module = model.module()
    with torch.inference_mode():
        graph = torch.export.export(module, (video, queries), strict=False).module()
        late = queries.clone()
        late[::2, 0] = 17
        late[1::4, 0] = 23
        torch.testing.assert_close(graph(video, late), module(video, late), rtol=1e-5, atol=1e-4)


@pytest.mark.gpu
@torch.inference_mode()
def test_transformer_matches_portable() -> None:
    """The attentions over the frames and the tracks share one token layout, the input columns have another order."""
    from fastforks.tracking.models.cotracker.model import _Transformer  # noqa: PLC0415
    from fastforks.tracking.models.cotracker.net.cotracker import EfficientUpdateFormer  # noqa: PLC0415

    torch.manual_seed(0)
    net = EfficientUpdateFormer(
        2, 2, 2 + 16 + 12, 96, 2, 4, num_virtual_tracks=8, linear_layer_for_vis_conf=True
    ).cuda()
    fused = _Transformer(copy.deepcopy(net).half(), 16)
    x, temb = torch.randn(5, 7, 30, device="cuda"), torch.randn(7, 30, device="cuda")
    assert fused.inputs == 32
    columns = torch.cat([x[..., 2:18], x[..., :2], x[..., 18:], x.new_zeros(5, 7, 2)], -1).half()
    got = fused(columns, fused.project(temb.half()).expand(5, -1, -1).contiguous())
    want = net((x + temb)[None])[0]
    torch.testing.assert_close(got.float(), want, rtol=0, atol=2e-2 * want.abs().max().item())
