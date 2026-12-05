"""UniDepth V2's hand-written MLX network: the host helpers and the pieces against the PyTorch ones they replace."""

from __future__ import annotations

import importlib.util
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import torch.nn.functional as F

pytest.importorskip("mlx.core")  # the MLX modules import mlx at module level: skip the file on machines without it
from fastforks.depth.models.unidepth_v2 import mlx_net, model
from fastforks.depth.models.unidepth_v2.net.decoder import CameraHead
from fastforks.depth.models.unidepth_v2.net.unidepthv2 import _postprocess
from fastforks.depth.models.unidepth_v2.net.utils import PinholeCamera, flat_interpolate, generate_fourier_features

pytestmark = pytest.mark.skipif(importlib.util.find_spec("mlx") is None, reason="no mlx")

_SIZES = [(251, 333), (480, 640), (97, 53), (1080, 1920), (700, 200), (14, 14), (300, 1000)]


def _mx():
    from fastforks._core.mlx import mx  # noqa: PLC0415 - needs the mlx extra

    return mx


@pytest.mark.parametrize("size", _SIZES)
def test_net_intrinsics_matches_pinhole(size: tuple[int, int]) -> None:
    g = model.geometry(*size)
    k = torch.tensor([[[500.0, 0, 120.5], [0, 480.0, 90.25], [0, 0, 1]]] * 2)
    k[1, 0, 0] = 777.0
    pl, _, pt, _ = g.paddings
    want = PinholeCamera(k).crop(left=-pl - 0.5, top=-pt - 0.5).resize(*g.scales).K
    got = mlx_net.net_intrinsics(k.numpy(), g.paddings, g.scales)
    np.testing.assert_array_equal(got, want.numpy())


@pytest.mark.parametrize("size", _SIZES)
def test_input_taps_match_pad_and_resize(size: tuple[int, int]) -> None:
    """Zero padding in the normalised space and the bilinear resize to the network size: two gather-and-lerps."""
    mx = _mx()
    h, w = size
    g = model.geometry(h, w)
    x = torch.rand(2, 3, h, w, generator=torch.Generator().manual_seed(0)) - 0.5
    want = F.interpolate(F.pad(x, g.paddings, value=0.0), size=g.net, mode="bilinear", align_corners=False)
    (pl, pr, pt, pb), (nh, nw) = g.paddings, g.net
    rows = mlx_net.resize_taps(h, nh, pad=pt, outer=h + pt + pb)
    cols = mlx_net.resize_taps(w, nw, pad=pl, outer=w + pl + pr)
    got = mlx_net.lerp2(mx.array(x.permute(0, 2, 3, 1).numpy()), rows, cols)
    np.testing.assert_allclose(np.asarray(got), want.permute(0, 2, 3, 1).numpy(), rtol=1e-5, atol=2e-6)


@pytest.mark.parametrize("size", _SIZES)
def test_one_kernel_resizes_equal_the_lerps(size: tuple[int, int]) -> None:
    """`net_input` (rows gathered, then normalised) and `lerp2` give the bits of the normalise-then-`lerp` chain."""
    from fastforks.shared import mlx_resample as r  # noqa: PLC0415 - needs the mlx extra

    mx = _mx()
    (h, w), g = size, model.geometry(*size)
    (pl, pr, pt, pb), (nh, nw), (hp, wp) = g.paddings, g.net, g.padded
    rows, cols = r.resize_taps(h, nh, pad=pt, outer=h + pt + pb), r.resize_taps(w, nw, pad=pl, outer=w + pl + pr)
    image = np.random.default_rng(0).random((2, 3, h, w), np.float32)
    mean, std = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
    x = (mx.array(image).transpose(0, 2, 3, 1) - mx.array(mean)) / mx.array(std)
    np.testing.assert_array_equal(r.net_input(image, mean, std, rows, cols), r.lerp(r.lerp(x, rows, 1), cols, 2))
    back_rows = r.resize_taps(nh, hp, lo=pt, size=hp - pt - pb)
    back_cols = r.resize_taps(nw, wp, lo=pl, size=wp - pl - pr)
    maps = mx.array(np.random.default_rng(1).random((2, nh, nw, 4), np.float32) * 100)
    want = r.lerp(r.lerp(maps, back_rows, 1), back_cols, 2)
    np.testing.assert_array_equal(r.lerp2(maps, back_rows, back_cols), want)


@pytest.mark.parametrize("size", _SIZES)
def test_output_taps_match_postprocess(size: tuple[int, int]) -> None:
    """The network-size maps resized to the padded size and cropped, as upstream `_postprocess`."""
    mx = _mx()
    h, w = size
    g = model.geometry(h, w)
    (pl, pr, pt, pb), (nh, nw), (hp, wp) = g.paddings, g.net, g.padded
    x = torch.rand(2, 4, nh, nw, generator=torch.Generator().manual_seed(1))
    want = _postprocess(x, g.padded, g.paddings)
    rows = mlx_net.resize_taps(nh, hp, lo=pt, size=hp - pt - pb)
    cols = mlx_net.resize_taps(nw, wp, lo=pl, size=wp - pl - pr)
    got = mlx_net.lerp2(mx.array(x.permute(0, 2, 3, 1).numpy()), rows, cols)
    assert tuple(got.shape[1:3]) == (h, w)
    np.testing.assert_allclose(np.asarray(got), want.permute(0, 2, 3, 1).numpy(), rtol=1e-5, atol=2e-6)


@pytest.mark.parametrize("dtype", ["float32", "float16"])
@pytest.mark.parametrize(
    ("hw", "out"), [((48, 70), (98, 140)), ((7, 9), (14, 28)), ((37, 53), (74, 106)), ((30, 30), (30, 30))]
)
def test_resize_padded_matches_torch(hw: tuple[int, int], out: tuple[int, int], dtype: str) -> None:
    """`align_corners=True` bilinear, reflect-padded by one for the next 3x3 conv, in one Metal pass."""
    mx = _mx()
    x = torch.rand(2, 8, *hw, generator=torch.Generator().manual_seed(2))
    want = F.pad(F.interpolate(x, size=out, mode="bilinear", align_corners=True), (1, 1, 1, 1), mode="reflect")
    got = mlx_net.resize_padded(mx.array(x.permute(0, 2, 3, 1).numpy()).astype(getattr(mx, dtype)), *out)
    tol = 2e-6 if dtype == "float32" else 2e-3
    np.testing.assert_allclose(np.asarray(got.astype(mx.float32)), want.permute(0, 2, 3, 1).numpy(), rtol=tol, atol=tol)


@pytest.mark.parametrize(
    ("hw", "out"), [((13, 17), (26, 34)), ((27, 40), (54, 80)), ((5, 5), (10, 10)), ((3, 9), (6, 18))]
)
def test_bilinear_matches_torch(hw: tuple[int, int], out: tuple[int, int]) -> None:
    mx = _mx()
    x = torch.randn(2, 6, *hw, generator=torch.Generator().manual_seed(3))
    want = F.interpolate(x, size=out, mode="bilinear", align_corners=False)
    got = mlx_net.bilinear(mx.array(x.permute(0, 2, 3, 1).numpy()), *out)
    np.testing.assert_allclose(np.asarray(got), want.permute(0, 2, 3, 1).numpy(), rtol=1e-5, atol=2e-6)


@pytest.mark.parametrize("k", [1, 2, 4])
def test_convt_matches_torch(k: int) -> None:
    """ConvTranspose2d with kernel = stride as one matmul and a depth-to-space."""
    mx = _mx()
    g = torch.Generator().manual_seed(4)
    conv = torch.nn.ConvTranspose2d(24, 10, kernel_size=k, stride=k)
    conv.weight.data = torch.randn(conv.weight.shape, generator=g)
    conv.bias.data = torch.randn(10, generator=g)
    x = torch.randn(2, 24, 5, 7, generator=g)
    t = conv.weight.detach().numpy()
    weight = mx.array(np.ascontiguousarray(t.transpose(0, 2, 3, 1).reshape(24, -1)))
    bias = mx.array(np.tile(conv.bias.detach().numpy(), k * k))
    got = mlx_net.convt(mx.array(x.permute(0, 2, 3, 1).numpy()), weight, bias, k)
    np.testing.assert_allclose(np.asarray(got), conv(x).permute(0, 2, 3, 1).detach().numpy(), rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("size", [(251, 333), (480, 640), (97, 53)])
def test_rays_match_pinhole(size: tuple[int, int]) -> None:
    """The unit rays of given intrinsics (float64 inverse on the host) and of the predicted camera (closed form)."""
    mx = _mx()
    g = model.geometry(*size)
    nh, nw = g.net
    k = torch.tensor([[[0.9 * nw, 0, nw / 2 + 3.5], [0, 1.1 * nw, nh / 2 - 2.25], [0, 0, 1]]] * 2)
    k[1, 0, 0] = 0.5 * nw
    want = PinholeCamera(k).get_rays(shapes=(2, nh, nw)).permute(0, 2, 3, 1).numpy()
    xs = mx.array(np.arange(nw, dtype=np.float32) + np.float32(0.5))
    ys = mx.array(np.arange(nh, dtype=np.float32) + np.float32(0.5))
    kinv = mx.array(np.linalg.inv(k.numpy().astype(np.float64)).astype(np.float32))
    np.testing.assert_allclose(np.asarray(mlx_net.rays(kinv, xs, ys)), want, rtol=1e-5, atol=2e-6)
    f = k[:, [0, 1], [0, 1]]
    c = k[:, [0, 1], 2]
    kinv = mlx_net.inverse(*(mx.array(v.numpy()) for v in (f[:, 0], f[:, 1], c[:, 0], c[:, 1])))
    np.testing.assert_allclose(np.asarray(mlx_net.rays(kinv, xs, ys)), want, rtol=1e-5, atol=2e-6)


@pytest.mark.parametrize("size", [(251, 333), (480, 640), (97, 53), (1080, 1920)])
def test_embed_rays_matches_decoder(size: tuple[int, int]) -> None:
    """Antialiased resize to the token grid, polar / azimuth angles and the Fourier features, in float32."""
    mx = _mx()
    from fastforks.shared.mlx_resize import antialias_weights  # noqa: PLC0415 - Metal kernels

    nh, nw = model.geometry(*size).net
    grid = (nh // 14, nw // 14)
    k = torch.tensor([[[0.9 * nw, 0, nw / 2 + 3.5], [0, 1.1 * nw, nh / 2 - 2.25], [0, 0, 1]]])
    rays = PinholeCamera(k).get_rays(shapes=(1, nh, nw)).flatten(2).permute(0, 2, 1)  # [B, nh * nw, 3]
    y = flat_interpolate(rays, old=(nh, nw), new=grid, antialias=True)
    y = y / torch.norm(y, dim=-1, keepdim=True).clip(min=1e-4)
    x_clipped = y[..., 0].abs().clip(min=1e-3) * (2 * (y[..., 0] >= 0).int() - 1)
    angles = torch.stack([torch.acos(y[..., 2]), torch.atan2(y[..., 1], x_clipped)], dim=-1)
    want = generate_fourier_features(angles, dim=512, max_freq=max(grid) // 2, use_log=True, cat_orig=False)
    got = mlx_net.embed_rays(
        mx.array(rays.reshape(1, nh, nw, 3).numpy()),
        mx.array(antialias_weights(nh, grid[0], "bilinear")),
        mx.array(antialias_weights(nw, grid[1], "bilinear")),
        mx.array(mlx_net.fourier_scales(grid)),
    )
    # phases reach hundreds of radians: float32 rounding of the angle (~1e-7 relative) shows at ~1e-4
    np.testing.assert_allclose(np.asarray(got), want.numpy(), rtol=0, atol=2e-3)
    assert float(np.mean(np.abs(np.asarray(got) - want.numpy()) > 1e-4)) < 5e-3


@pytest.mark.parametrize("size", [(251, 333), (1080, 1920)])
def test_fill_intrinsics_matches_head(size: tuple[int, int]) -> None:
    mx = _mx()
    nh, nw = model.geometry(*size).net
    x = torch.randn(3, 4, generator=torch.Generator().manual_seed(5))
    head = SimpleNamespace(shapes=(nh, nw))
    want = CameraHead.fill_intrinsics(head, x)  # [B, 4]
    cd, cw, ch = mlx_net.camera_scalars(nh, nw)
    got = mx.stack(list(mlx_net.fill_intrinsics(mx.array(x.numpy()), cd, cw, ch)), axis=-1)
    np.testing.assert_allclose(np.asarray(got), want.numpy(), rtol=2e-6, atol=0)


@pytest.mark.parametrize("grid", [(37, 37), (27, 40), (60, 33), (1, 5), (8, 8)])
def test_position_table_matches_vit(grid: tuple[int, int]) -> None:
    """The position table of a token grid: bicubic by output size (no antialias, no offset), as upstream."""
    rows, cols = grid
    g = torch.Generator().manual_seed(6)
    pos = torch.randn(37 * 37, 16, generator=g)
    cls = torch.randn(1, 16, generator=g)
    bias = torch.randn(16, generator=g)
    eng = SimpleNamespace(cls=cls.numpy(), pos=pos.numpy(), bias=bias.numpy(), tables={})
    eng.tables = __import__("collections").OrderedDict()
    got = np.asarray(mlx_net.Engine._table(eng, rows, cols))
    want = pos.reshape(1, 37, 37, -1).permute(0, 3, 1, 2)
    if (rows, cols) != (37, 37):
        want = F.interpolate(want, size=(rows, cols), mode="bicubic", antialias=False)
    want = want.permute(0, 2, 3, 1).reshape(rows * cols, -1) + bias
    np.testing.assert_allclose(got[:1], cls.numpy(), rtol=0, atol=0)
    np.testing.assert_allclose(got[1:], want.numpy(), rtol=1e-4, atol=1e-5)


def test_only_the_host_tables_are_float32() -> None:
    assert all(mlx_net.fp32(k) for k in ("pos.cls", "pos.grid", "patch.bias"))
    assert not any(
        mlx_net.fp32(k) for k in ("norm.weight", "cam.tok0.weight", "blocks.0.attn.qkv.weight", "up0.0.c1.weight")
    )


def _engine_output(state: dict, io: object, dtype: str, predicate=None) -> dict[str, np.ndarray]:
    """One forward of the hand network at 512x736 on the synthetic bench input (`predicate`: a `fp32` policy)."""
    from fastforks._core.bench import synthetic_image  # noqa: PLC0415
    from fastforks._core.preprocess import mean_std  # noqa: PLC0415

    mx = _mx()
    h, w = 512, 736
    g = model.geometry(h, w)
    img = synthetic_image(h, w, torch.device("cpu")).numpy()
    old = mlx_net.fp32
    if predicate is not None:
        mlx_net.fp32 = predicate
    try:
        engine = mlx_net.Engine(mlx_net.prepare(dict(state)), dtype)
        out = engine(img, g.paddings, g.padded, g.net, None, *mean_std(io), confidence=True)  # ty: ignore[not-iterable]
        mx.eval(out)
        return {k: np.asarray(v, np.float32) for k, v in out.items()}
    finally:
        mlx_net.fp32 = old


@pytest.mark.model
@pytest.mark.mlx
@pytest.mark.slow
def test_float16_needs_no_float32_weight_islands() -> None:
    """No weight is kept float32 in a float16 run (only the host tables of the position grid).

    The ablation behind it (512x736, synthetic bench input; relative mean error of float16 to the float32 network):
    with no island 2.55e-3 (depth), 7.0e-4 (confidence), 7.7e-4 (intrinsics); keeping the camera head's, the ray
    context norms' and the final norm's weights float32 gives 2.4e-3 / 3.9e-4 / 5.1e-4 (the camera head and the final
    norm each gain at most 1.5x, the ray context norms nothing): inside the float16 noise of the rest, so none is
    needed (994x1482: the same). The ray embedding, the rays and the camera's `exp` / `sigmoid` are computed in
    float32 (tiny arrays, trigonometry of angles up to hundreds of radians); float16 storage of the embedding or
    the rays, or a float16 Fourier argument, leaves the error unchanged too (depth 2.55e-3, intrinsics 7.7e-4).
    """
    from fastforks import depth  # noqa: PLC0415

    loaded = depth.load("unidepth-v2-vitl14", mode="portable", device="mlx", dtype="float32")
    runner = loaded._runner  # ty: ignore[unresolved-attribute]
    state, io = runner.ctx.state_dict(), runner.ctx.io

    want = _engine_output(state, io, "float32")

    def err(out: dict[str, np.ndarray]) -> dict[str, float]:
        return {
            k: float(np.abs(out[k] - want[k]).mean() / np.abs(want[k]).mean())
            for k in ("depth", "confidence", "intrinsics")
        }

    policy = err(_engine_output(state, io, "float16"))
    assert all(v < 5e-3 for v in policy.values()), policy
    groups = {
        "cam": lambda k: k.startswith("cam."),
        "nc": lambda k: k.endswith((".nc.weight", ".nc.bias")),
        "norm": lambda k: k.startswith("norm."),
    }
    for name, group in groups.items():
        kept = err(_engine_output(state, io, "float16", lambda k, group=group: k in mlx_net._HOST or group(k)))
        assert all(kept[k] > policy[k] / 3 for k in policy), (name, kept, policy)  # keeping it float32 gains < 3x
