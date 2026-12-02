"""MVSAnywhere's hand-written MLX network: several references, view counts, camera sets, depth ranges, fp32 islands.

`test_mlx_hand_shapes.py` runs the bench call (a sideways rig, one reference, no depth range) at odd sizes. Here the
scene has per-view intrinsics, rotated and translated cameras, 3 to 6 views and several references in one call (the
matching features of every view once, the rest per reference), with and without a user depth range and with 0 or more
refinement passes, in float32 against the graph arm (`FASTFORKS_MLX_GRAPH=1`: the exported networks with the same
Metal cost volume) and the torch network on the CPU. The instance norm's float32 statistics are checked on their own.
"""

from __future__ import annotations

import gc
import importlib.util

import numpy as np
import pytest

pytestmark = [pytest.mark.model, pytest.mark.mlx]

TOL = 1e-4  # of the reference's largest magnitude (float32 arms agree to ~1e-5; the sky map to ~1.5e-4 near zero)


def _scene(h: int, w: int, views: int):
    import torch  # noqa: PLC0415

    from fastforks.multiview._api import synthetic_image  # noqa: PLC0415

    g = torch.Generator().manual_seed(0)
    img = synthetic_image(h, w, torch.device("cpu"))
    imgs = torch.cat([torch.roll(img, 5 * i, dims=-1) * (0.7 + 0.3 * torch.rand(1, generator=g)) for i in range(views)])
    imgs = (imgs + 0.05 * torch.rand(imgs.shape, generator=g)).clamp(0, 1)
    k = torch.zeros(views, 3, 3)
    c2w = torch.eye(4).repeat(views, 1, 1)
    for i in range(views):
        f = (0.8 + 0.05 * i) * w
        k[i] = torch.tensor([[f, 0, w / 2 + i], [0, f, h / 2 - i], [0, 0, 1]])
        a = 0.03 * (i - 1)
        c, s = np.cos(a), np.sin(a)
        c2w[i, :3, :3] = torch.tensor([[c, 0, s], [0, 1, 0], [-s, 0, c]], dtype=torch.float32)
        c2w[i, :3, 3] = torch.tensor([0.07 * i, 0.01 * i * i, 0.02 * i])
    return imgs, k, c2w


@pytest.mark.slow
@pytest.mark.parametrize(
    "case",
    [
        ((237, 331), 4, 192, 1, None),  # the heuristic range, a refinement pass, 3 references of 4 views
        ((130, 203), 3, 160, 2, (0.5, 8.0)),  # a user range, two passes
        ((100, 177), 6, 128, 0, (0.5, 8.0)),  # no refinement: the user range is used as is; 5 sources
    ],
    ids=lambda c: f"{c[0][0]}x{c[0][1]}-{c[1]}views",
)
def test_scenes_match_graph_and_torch(case: tuple, monkeypatch: pytest.MonkeyPatch) -> None:
    """(size, views, long side, refinement passes, depth range)."""
    size, views, long_side, steps, depth_range = case
    if importlib.util.find_spec("mlx") is None:
        pytest.skip("no mlx")
    import torch  # noqa: PLC0415

    from fastforks.multiview import load  # noqa: PLC0415

    imgs, k, c2w = _scene(*size, views)
    kw = {"intrinsics": k, "cam_to_world": c2w, "reference": list(range(views))[::-1][:3], "depth_range": depth_range}

    def run(graph: str, device: str):
        monkeypatch.setenv("FASTFORKS_MLX_GRAPH", graph)
        model = load(
            "mvsanywhere", mode="portable", device=device, dtype="float32", long_side=long_side, refinement_steps=steps
        )
        with torch.inference_mode():
            out = model(imgs, **kw)
        del model
        gc.collect()
        return out

    hand = run("0", "mlx")
    assert hand.depth.shape == (3, *size)
    bad = []
    for name, ref in (("graph", run("1", "mlx")), ("torch cpu", run("0", "cpu"))):
        for what, a, b in (
            ("depth", hand.depth, ref.depth),
            ("sky", hand.extras["sky"], ref.extras["sky"]),
            ("depth_range", hand.extras["depth_range"], ref.extras["depth_range"]),
        ):
            rel = float((a - b).abs().max() / b.abs().max())
            if not rel <= TOL * (2 if what == "sky" else 1):
                bad.append(f"{name} {what}: {rel:.2e}")
        if not torch.equal(hand.mask, ref.mask):
            bad.append(f"{name} mask differs")
    assert not bad, "\n".join(bad)


def test_instance_norm_statistics_are_float32() -> None:
    """The matching encoder's instance norms (an fp32 island in float16): the statistics of a large-offset map.

    Channels with a mean of ~200 and a spread of ~1: the sum of squares of the float16 statistics overflows (or, short
    of that, is off by several percent from the rounding to 0.125 steps), the float32 statistics stay within float16
    rounding of the exact result.
    """
    if importlib.util.find_spec("mlx") is None:
        pytest.skip("no mlx")
    from fastforks._core.mlx import mx  # noqa: PLC0415
    from fastforks.multiview.models.mvsanywhere.mlx_net import _instance  # noqa: PLC0415

    x = (200 + np.random.default_rng(0).normal(size=(1, 24, 40, 8))).astype(np.float16)
    exact = x.astype(np.float64)
    exact = (exact - exact.mean(axis=(1, 2), keepdims=True)) / np.sqrt(exact.var(axis=(1, 2), keepdims=True) + 1e-5)
    got = np.asarray(_instance(mx.array(x)).astype(mx.float32))
    h = mx.array(x)
    naive = np.asarray(
        ((h - h.mean(axis=(1, 2), keepdims=True)) * mx.rsqrt(mx.var(h, axis=(1, 2), keepdims=True) + 1e-5)).astype(
            mx.float32
        )
    )
    err, naive_err = np.abs(got - exact).max(), np.abs(naive - exact).max()
    assert err < 2e-2, err  # float16 rounding of the output (values up to ~3: one half-precision step is ~2e-3)
    assert not naive_err <= 3 * err, (err, naive_err)  # not (a <= b): NaN counts as worse
