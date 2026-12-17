"""OMNI-DC's hand-written MLX network: the host helpers and the block-domain solve against the PyTorch ones.

Random small inputs, no weights. The full network is compared with the goldens (`tests/test_golden.py::test_mlx`) and
the odd-size / batch-2 check of `tests/test_mlx_hand_shapes.py`.
"""

from __future__ import annotations

import importlib.util
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from torch import nn

pytest.importorskip("mlx.core")  # the MLX modules import mlx at module level: skip the file on machines without it
from fastforks.depth.models.omni_dc import mlx_net, model, net
from fastforks.shared.torch_cpu_np import linear_matrix

HAS_MLX = importlib.util.find_spec("mlx") is not None
needs_mlx = pytest.mark.skipif(not HAS_MLX, reason="no mlx")


def _mx():
    from fastforks._core.mlx import mx  # noqa: PLC0415 - needs the mlx extra

    return mx


@pytest.mark.parametrize(("n", "m"), [(251, 336), (333, 336), (97, 98), (5, 3), (1, 14), (112, 112)])
def test_nearest_index_matches_torch(n: int, m: int) -> None:
    src = torch.arange(n, dtype=torch.float32).view(1, 1, n, 1)
    want = F.interpolate(src, (m, 1), mode="nearest").flatten().long().numpy()
    assert np.array_equal(mlx_net.nearest_index(n, m), want)


@pytest.mark.parametrize("size", [(98, 140), (251, 333), (1008, 1488), (32, 32), (700, 100), (518, 518)])
def test_mono_size_matches_torch(size: tuple[int, int]) -> None:
    assert mlx_net.mono_size(*size) == net.mono_size(*size)


@pytest.mark.parametrize(("n_in", "n_out"), [(98, 518), (140, 728), (1008, 518), (32, 518), (518, 518), (7, 2)])
def test_bicubic_matrix_matches_torch(n_in: int, n_out: int) -> None:
    x = torch.randn(1, 1, n_in, 3, generator=torch.Generator().manual_seed(0))
    want = F.interpolate(x, (n_out, 3), mode="bicubic", align_corners=True)[0, 0]
    got = mlx_net.bicubic_matrix(n_in, n_out) @ x[0, 0].numpy()
    np.testing.assert_allclose(got, want.numpy(), rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize(("n_in", "n_out"), [(518, 98), (728, 140), (518, 1008), (14, 28), (518, 518)])
def test_bilinear_matrix_matches_torch(n_in: int, n_out: int) -> None:
    x = torch.randn(1, 1, n_in, 3, generator=torch.Generator().manual_seed(0))
    want = F.interpolate(x, (n_out, 3), mode="bilinear", align_corners=True)[0, 0]
    got = linear_matrix(n_in, n_out, align_corners=True) @ x[0, 0].numpy()
    np.testing.assert_allclose(got, want.numpy(), rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize(
    ("grid", "size"), [(112, (252, 372)), (28, (126, 186)), (14, (13, 21)), (7, (31, 47)), (7, (4, 4))]
)
def test_pos_table_matches_torch(grid: int, size: tuple[int, int]) -> None:
    table = torch.randn(grid * grid, 6, generator=torch.Generator().manual_seed(0))
    h, w = size
    t = table.reshape(1, grid, grid, 6).permute(0, 3, 1, 2)
    want = F.interpolate(t, (h, w), mode="bilinear").flatten(2).transpose(1, 2)[0]
    got = mlx_net.pos_table(table.numpy(), h, w)
    np.testing.assert_allclose(got, want.numpy(), rtol=1e-5, atol=1e-5)


def test_pos_table_first_stage_count_quirk() -> None:
    table = np.random.default_rng(0).standard_normal((112 * 112, 4)).astype(np.float32)
    assert mlx_net.pos_table(table, 112, 112) is table  # upstream: the table is used as is when the count is 112 ** 2


@pytest.mark.parametrize("size", [(98, 140), (251, 333), (31, 17), (32, 32)])
def test_host_inputs_match_torch(size: tuple[int, int]) -> None:
    from fastforks._core.preprocess import IMAGENET_MEAN, IMAGENET_STD  # noqa: PLC0415

    h, w = size
    g = torch.Generator().manual_seed(0)
    image = torch.rand(2, 3, h, w, generator=g)
    prompt = torch.rand(2, 1, h // 2 + 1, w // 3 + 1, generator=g) * 5
    prompt.view(2, -1)[:, ::3] = 0
    prompt.view(2, -1)[0, 1::7] = float("nan")
    prompt.view(2, -1)[1, 2::5] = float("inf")
    prompt.view(2, -1)[1, 4::9] = -1
    x, dep = model.prepare(image, prompt)
    mean = torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD).view(1, 3, 1, 1)
    want_x = ((x - mean) / std).permute(0, 2, 3, 1)
    got_x, got_d = mlx_net.host_inputs(image.numpy(), prompt.numpy())
    np.testing.assert_allclose(got_x, want_x.numpy(), rtol=1e-6, atol=1e-6)
    assert np.array_equal(got_d, dep[:, 0].numpy())


@pytest.mark.parametrize("fraction", [1.0, 0.3, 0.01, 0.0])
def test_sparse_inputs_match_torch(fraction: float) -> None:
    g = torch.Generator().manual_seed(1)
    dep = torch.rand(3, 1, 36, 52, generator=g) * 9 + 0.1
    dep = torch.where(torch.rand(3, 1, 36, 52, generator=g) < fraction, dep, torch.zeros(()))
    dep[2] = 0  # an image with no depth at all (median 1)
    want = net.sparse_inputs(dep)
    got = mlx_net.sparse_inputs(dep[:, 0].numpy())
    for g_, w_ in zip(got, want, strict=True):
        np.testing.assert_allclose(g_, w_[:, 0].numpy(), rtol=1e-6, atol=1e-6)


@pytest.mark.parametrize("size", [(8, 8), (9, 11), (24, 40)])
def test_encoder_constant_matches_torch(size: tuple[int, int]) -> None:
    torch.manual_seed(0)
    enc = net.DepthEncoder()
    for p in enc.parameters():
        nn.init.normal_(p, std=0.2)
    s = {f"update_block.encoder.{k}": v.double().numpy() for k, v in enc.state_dict().items()}
    const = mlx_net._encoder_constant(s)
    h, w = size
    with torch.no_grad():
        want = enc(torch.zeros(1, 1, h, w), torch.zeros(1, 2, h, w))[0, :61].permute(1, 2, 0).numpy()
    got = const[mlx_net.enc_index(h)][:, mlx_net.enc_index(w)][..., :61]
    np.testing.assert_allclose(got, want, rtol=1e-5, atol=1e-5)
    assert not np.any(const[..., 61:])  # the depth and gradient channels of an all-zero input


@needs_mlx
@pytest.mark.parametrize("size", [(5, 7), (8, 8), (13, 6)])
def test_transposed_conv_phases_match_torch(size: tuple[int, int]) -> None:
    mx = _mx()
    g = torch.Generator().manual_seed(0)
    convt = nn.ConvTranspose2d(6, 5, 3, 2, 1, 1, bias=False)
    nn.init.normal_(convt.weight, generator=g)
    bias = torch.randn(5, generator=g)
    x = torch.randn(2, 6, *size, generator=g)
    want = (convt(x) + bias.view(1, -1, 1, 1)).permute(0, 2, 3, 1)
    w, b = mlx_net._convt_phases(convt.weight.detach().double().numpy(), bias.double().numpy())
    p = {"u.weight": mx.array(w.transpose(0, 1, 2, 3).astype(np.float32)), "u.bias": mx.array(b.astype(np.float32))}
    xin = mx.array(x.permute(0, 2, 3, 1).numpy())
    bs, h, wd, _ = xin.shape
    y = mlx_net._conv(p, "u", mx.pad(xin, [(0, 0), (0, 1), (0, 1), (0, 0)]), pad=0)
    y = y.reshape(bs, h, wd, 2, 2, -1).transpose(0, 1, 3, 2, 4, 5).reshape(bs, 2 * h, 2 * wd, -1)
    np.testing.assert_allclose(np.asarray(y), want.detach().numpy(), rtol=1e-4, atol=1e-4)


def _random_system(h: int, w: int, b: int = 2) -> tuple[torch.Tensor, ...]:
    g = torch.Generator().manual_seed(2)
    grad = torch.rand(b, 6, h, w, generator=g) * 2 - 1
    small = torch.randn(b, 1, h, w, generator=g)
    mask = (torch.rand(b, 1, h, w, generator=g) < 0.4).float()
    conf = torch.rand(b, 1, h, w, generator=g) * 0.9 + 0.1
    return grad, small, mask, conf


@needs_mlx
@pytest.mark.parametrize("size", [(8, 8), (24, 40), (36, 20)])
def test_system_and_normal_match_torch(size: tuple[int, int]) -> None:
    mx = _mx()
    h, w = size
    grad, small, mask, conf = _random_system(h, w)
    d, rhs = net.system(grad, small, mask, conf)
    grads = [mx.array(grad[:, 2 * i : 2 * i + 2, : h >> i, : w >> i].permute(0, 2, 3, 1).numpy()) for i in range(3)]
    got_d, got_b = mlx_net.system(
        grads, mx.array(small[:, 0].numpy()), mx.array(mask[:, 0].numpy()), mx.array(conf[:, 0].numpy())
    )
    np.testing.assert_allclose(np.asarray(got_d), d[:, 0].numpy(), rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(np.asarray(got_b), rhs[:, 0].numpy(), rtol=1e-5, atol=1e-5)
    p = torch.randn(2, 1, h, w, generator=torch.Generator().manual_seed(3))
    want = net.normal_op(p, d)
    got = mlx_net.normal(mx.array(p[:, 0].numpy()), got_d)
    np.testing.assert_allclose(np.asarray(got), want[:, 0].numpy(), rtol=1e-5, atol=1e-4)


@needs_mlx
@pytest.mark.parametrize("fraction", [1.0, 0.02])
@pytest.mark.parametrize("size", [(24, 40), (64, 96)])
def test_solve_matches_torch(size: tuple[int, int], fraction: float) -> None:
    mx = _mx()
    h, w = size
    grad, small, mask, conf = _random_system(h, w)
    mask = (torch.rand(2, 1, h, w, generator=torch.Generator().manual_seed(4)) < fraction).float()
    d, rhs = net.system(grad, small, mask, conf)
    want = net.solve(d, rhs)
    for chunk in (7, 32):
        got = mlx_net.solve(mx.array(d[:, 0].numpy()), mx.array(rhs[:, 0].numpy()), chunk=chunk)
        scale = float(want.abs().max())
        np.testing.assert_allclose(np.asarray(got), want[:, 0].numpy(), rtol=0, atol=2e-4 * scale)


@needs_mlx
def test_upsample_matches_torch() -> None:
    mx = _mx()
    g = torch.Generator().manual_seed(5)
    x = torch.randn(2, 1, 9, 11, generator=g)
    mask = torch.randn(2, 144, 9, 11, generator=g) * 3
    want = torch.exp(net.OmniDCNet.upsample(SimpleNamespace(), x, mask))  # ty: ignore[invalid-argument-type]
    got = mlx_net.upsample(mx.array(x[:, 0].numpy()), mx.array(mask.permute(0, 2, 3, 1).numpy()))
    np.testing.assert_allclose(np.asarray(got), want[:, 0].numpy(), rtol=1e-5, atol=1e-5)


@needs_mlx
@pytest.mark.parametrize("size", [(16, 24), (35, 51)])
def test_spn_matches_torch(size: tuple[int, int]) -> None:
    mx = _mx()
    h, w = size
    g = torch.Generator().manual_seed(6)
    conv = nn.Conv2d(30, 90, 3, padding=1)
    nn.init.normal_(conv.weight, std=0.15, generator=g)
    nn.init.normal_(conv.bias, std=2.0, generator=g)
    guide = torch.randn(2, 30, h, w, generator=g)
    depth = torch.rand(2, 1, h, w, generator=g) * 4 + 1
    sparse = torch.where(torch.rand(2, 1, h, w, generator=g) < 0.1, depth * 1.1, torch.zeros(()))
    conf = torch.randn(2, 1, h, w, generator=g) * 3
    stub = SimpleNamespace(prop_layer=SimpleNamespace(conv_offset_aff=conv))
    with torch.no_grad():
        want = net.OmniDCNet.spn(stub, depth, guide, sparse, conf)  # ty: ignore[invalid-argument-type]
    w16, b16 = mlx_net._spn_weights(conv.weight.detach().double().numpy(), conv.bias.detach().double().numpy())
    p = {
        "pr.oa.weight": mx.array(w16.transpose(0, 2, 3, 1).astype(np.float32)),
        "pr.oa.bias": mx.array(b16.astype(np.float32)),
    }
    got = mlx_net.spn(
        p,
        mx.array(depth[:, 0].numpy()),
        mx.array(guide.permute(0, 2, 3, 1).numpy()),
        mx.array(sparse[:, 0].numpy()),
        mx.array(conf.permute(0, 2, 3, 1).numpy()),
    )
    np.testing.assert_allclose(np.asarray(got), want[:, 0].numpy(), rtol=1e-4, atol=1e-4)


def test_groups_and_fp32_names() -> None:
    assert mlx_net.group("bb.pvt3.b2.q.weight") == "pvt3"
    assert mlx_net.group("ub.zr1.weight") == "ub"
    assert mlx_net.group("head.out3.weight") == ""
    assert mlx_net.fp32("ub.enc")
    assert mlx_net.fp32("head.out3.weight")  # Depth Anything V2's last convolution
    assert mlx_net.fp32("bb.pvt2.b0.q.weight") == ("pvt2" in mlx_net.GROUP_FP32)


@needs_mlx
def test_cbam_float16_spatial_mean_does_not_overflow() -> None:
    """A float16 mean over a full-size map sums past 65504 (inf, then NaN); the block takes it in float32."""
    mx = _mx()
    c, h, w = 8, 96, 160
    eye = np.zeros((c, 3, 3, c), np.float32)
    eye[:, 1, 1, :] = np.eye(c)
    p = {
        "k.c1.weight": mx.array(eye).astype(mx.float16),
        "k.c2.weight": mx.array(eye).astype(mx.float16),
        "k.fc1": mx.zeros((c, 2), mx.float16),
        "k.fc2": mx.zeros((2, c), mx.float16),
        "k.sa.weight": mx.zeros((1, 7, 7, 2), mx.float16),
    }
    x = mx.full((1, h, w, c), 12.0).astype(mx.float16)  # 15360 pixels * 12 > 65504
    y = np.asarray(mlx_net._cbam(p, "k", x).astype(mx.float32))
    assert np.isfinite(y).all()
    np.testing.assert_allclose(y, 12.0 * 0.5 * 0.5 + 12.0, rtol=1e-3)  # two sigmoid(0) gates, then + x


@pytest.mark.model
@pytest.mark.mlx
@pytest.mark.slow
@needs_mlx
def test_float16_islands_are_needed() -> None:
    """The ablation behind `GROUP_FP32`: the policy is finite and close to float32; dropping any of its groups is not.

    Measured at 512x736 on the synthetic bench input (relative mean error to float32: policy 8.4e-4, adding any other
    group changes it by at most 4e-4; with no float32 group, or without one of the five, every output is NaN, which
    sends the CG solve to its iteration limit). The CG solve itself cannot run in float16 either (NaN).
    """
    from fastforks import depth  # noqa: PLC0415
    from fastforks._core.bench import synthetic_image  # noqa: PLC0415
    from fastforks.depth._api import synthetic_prompt  # noqa: PLC0415

    mx = _mx()
    h, w = 512, 736
    ref_model = depth.load("omni-dc", mode="portable", device="mlx", dtype="float32")
    state = ref_model._runner.ctx.state_dict()  # ty: ignore[unresolved-attribute]
    img = synthetic_image(h, w, torch.device("cpu")).numpy()
    prompt = F.interpolate(synthetic_prompt(h, w, "cpu")[None, None], (h, w), mode="nearest").numpy()
    x, dep = mlx_net.host_inputs(img, prompt)

    def run(dtype: str, groups: frozenset[str]) -> np.ndarray:
        old = mlx_net.GROUP_FP32
        mlx_net.GROUP_FP32 = groups
        try:
            engine = mlx_net.Engine(mlx_net.prepare(dict(state)), dtype)
            out = engine(x, dep)
            mx.eval(out)
            return np.asarray(out, np.float32)
        finally:
            mlx_net.GROUP_FP32 = old

    want = run("float32", frozenset())
    policy = run("float16", mlx_net.GROUP_FP32)
    assert np.isfinite(policy).all()
    assert np.abs(policy - want).mean() / np.abs(want).mean() < 3e-3
    for g in sorted(mlx_net.GROUP_FP32):
        assert not np.isfinite(run("float16", mlx_net.GROUP_FP32 - {g})).all(), g
