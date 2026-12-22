"""Depth family helpers (no weights) and per-family behaviour (weights, skipped without them; GPU tests marked)."""

from __future__ import annotations

import os
import types

import numpy as np
import pytest
import torch

from fastforks import BackendUnavailableError, InputError, WeightsError, depth
from fastforks._core import registry
from fastforks.depth.models.depth_anything_v2 import model as dav2_model
from fastforks.depth.models.depth_anything_v2.model import network_size
from fastforks.depth.models.metric3d import model as metric3d_model
from fastforks.depth.models.metric3d.net.raft_depth_normal_dpt5 import BasicMultiUpdateBlock, ConvGRU
from fastforks.depth.models.moge import model as moge_model
from fastforks.depth.models.unidepth_v2.model import _prepare, _restore
from fastforks.depth.models.unidepth_v2.net.utils import PinholeCamera
from fastforks.depth.models.unidepth_v2.params import RATIO_BOUNDS
from fastforks.depth.models.unidepth_v2.params import geometry as _geometry
from fastforks.depth.models.unik3d import model as unik3d_model
from fastforks.shared.midas_beit import _torch as midas_beit  # the module that holds the index cache
from fastforks.shared.midas_beit.net.beit import Attention, Block
from synth import image
from test_golden import HEAVY_CPU

ZOO2 = ["metric3d-vit-large", "midas-dpt-beit-large-512", "zoedepth-nk", "marigold-depth-v1-1", "unidepth-v2-vitl14"]
ZOO3 = [
    *("da3mono-large", "da3metric-large", "da3-large-1.1", "da3-giant-1.1", "da3nested-giant-large-1.1"),
    *("moge-2-vits-normal", "moge-2-vitb-normal", "moge-2-vitl-normal", "moge-3-vitl", "depth-pro", "unik3d-vitl"),
]


def _load(ref: str, **options: object) -> depth.DepthModel:
    card, variant = registry.resolve("depth", ref)
    try:
        registry.weights(card, variant, allow_download=False)
    except WeightsError as e:
        pytest.skip(f"weights of {ref} not available locally: {e}")
    return depth.load(ref, device="cpu", **(options or {}))


def _map(result: depth.DepthResult) -> torch.Tensor:
    out = result.depth if result.depth is not None else result.inverse_depth
    assert out is not None
    return out


@pytest.mark.parametrize(
    ("h", "w", "short_side", "want"),
    [
        (375, 1242, 518, (518, 1722)),  # KITTI: shorter side to 518, longer side rounded to a multiple of 14
        (994, 1482, 518, (518, 770)),  # Middlebury-H
        (1, 1, 518, (518, 518)),
        (480, 640, 500, (504, 672)),  # short_side not a multiple of 14: rounded up
        (505, 505, 505, (518, 518)),  # rounding down would go below short_side: ceil instead
        (500, 511, 500, (504, 504)),  # 511 / 14 = 36.5 rounds half to even (numpy / upstream cv2 sizes)
        (1, 1, 14, (14, 14)),
    ],
)
def test_dav2_network_size(h, w, short_side, want):
    assert network_size(h, w, short_side) == want


@pytest.mark.parametrize(
    ("shape", "short_side", "graphed"),
    [
        ((1, 3, 512, 512), 518, True),  # network 518 x 518
        ((1, 3, 1080, 1920), 518, True),  # 518 x 924: the network size counts, not the image's
        ((2, 3, 518, 770), 518, False),  # a batch of two: 2 x 518 x 770
        ((1, 3, 518, 770), 1036, False),  # 1036 x 1540
        ((1, 3, 2160, 3840), 518, False),  # 4K: the graph's copy of the image would cost 133 MB
    ],
)
def test_dav2_kernels_graph_size(shape, short_side, graphed):
    """Kernels replays CUDA graphs by network size (the fused patch kernel resizes), within an image-size bound."""
    ctx = types.SimpleNamespace(params=types.SimpleNamespace(short_side=short_side))
    size = dav2_model.Kernels._size(types.SimpleNamespace(ctx=ctx), torch.empty(shape, device="meta"))  # ty: ignore[invalid-argument-type]
    assert (size <= dav2_model._GRAPH_PIXELS) is graphed


@pytest.mark.model
@pytest.mark.gpu
@pytest.mark.usefixtures("graph_lifecycle")
def test_dav2_kernels_graph_replay_matches_eager():
    """A repeated shape replays a CUDA graph: the eager map bit for bit, fresh outputs, `release_graphs`, opt-out."""
    if not torch.cuda.is_available():
        pytest.skip("no CUDA")
    try:
        m = depth.load("depth-anything-v2-s", mode="kernels", device="cuda")
    except (WeightsError, BackendUnavailableError) as e:
        pytest.skip(f"depth-anything-v2-s kernels: {e}")
    r = m._runner
    g = r._graphs
    assert g.cache is not None
    gen = torch.Generator("cuda").manual_seed(0)
    a, b = (torch.rand(1, 3, 300, 400, device="cuda", generator=gen) for _ in range(2))

    def eager(x: torch.Tensor) -> torch.Tensor:
        pixels, g.pixels = g.pixels, 0
        try:
            return m(x).inverse_depth
        finally:
            g.pixels = pixels

    want_a, want_b = eager(a), eager(b)
    m(a)  # first call: eager
    assert not g.cache.graphs
    first = m(a).inverse_depth  # captures
    assert len(g.cache.graphs) == 1
    second = m(b).inverse_depth  # replays with new data; `first` must not change
    torch.testing.assert_close(first, want_a, rtol=0, atol=0)
    torch.testing.assert_close(second, want_b, rtol=0, atol=0)
    assert first.data_ptr() != second.data_ptr()
    m.release_graphs()
    assert not g.cache.graphs
    off = depth.load("depth-anything-v2-s", mode="kernels", device="cuda", cuda_graphs=False)
    assert off._runner._graphs.cache is None


@pytest.mark.gpu
@pytest.mark.model
@pytest.mark.usefixtures("graph_lifecycle")
def test_any2full_kernels_graph_replay_matches_eager():
    """Any2Full replays its whole pass (embedding, prompt branches, fit) from a graph: eager bit for bit, opt-out."""
    if not torch.cuda.is_available():
        pytest.skip("no CUDA")
    try:
        m = depth.load("any2full-s", mode="kernels", device="cuda")
    except (WeightsError, BackendUnavailableError) as e:
        pytest.skip(f"any2full-s kernels: {e}")
    g = m._runner._graphs
    assert g.cache is not None
    gen = torch.Generator("cuda").manual_seed(0)
    a, b = (torch.rand(1, 3, 300, 400, device="cuda", generator=gen) for _ in range(2))
    da, db = (
        torch.where(torch.rand(300, 400, device="cuda", generator=gen) < 0.05, 1 + 9 * x[0, 0], 0) for x in (a, b)
    )

    def eager(x: torch.Tensor, d: torch.Tensor) -> torch.Tensor:
        pixels, g.pixels = g.pixels, 0
        try:
            return m(x, prompt_depth=d).depth
        finally:
            g.pixels = pixels

    want_a, want_b = eager(a, da), eager(b, db)
    m(a, prompt_depth=da)  # first call: eager
    assert not g.cache.graphs
    first = m(a, prompt_depth=da).depth  # captures
    assert len(g.cache.graphs) == 1
    second = m(b, prompt_depth=db).depth  # replays with new data; `first` must not change
    torch.testing.assert_close(first, want_a, rtol=0, atol=0)
    torch.testing.assert_close(second, want_b, rtol=0, atol=0)
    assert first.data_ptr() != second.data_ptr()
    m.release_graphs()
    assert not g.cache.graphs
    off = depth.load("any2full-s", mode="kernels", device="cuda", cuda_graphs=False)
    assert off._runner._graphs.cache is None


@pytest.mark.parametrize(("h", "w"), [(352, 480), (480, 640), (375, 1242), (994, 1482), (1000, 400), (97, 131)])
def test_unidepth_padding(h, w):
    """Pad to the aspect range only outside it (352 x 480 padded by -1 px before: W * H / W rounded down)."""
    g = _geometry(h, w)
    assert min(g.paddings) >= 0
    assert g.padded == (h + g.paddings[2] + g.paddings[3], w + g.paddings[0] + g.paddings[1])
    lo, hi = RATIO_BOUNDS
    if lo <= w / h <= hi:
        assert g.paddings == (0, 0, 0, 0)


@pytest.mark.parametrize(("h", "w"), [(480, 640), (1000, 400)])
def test_unidepth_given_camera_round_trip(h, w):
    """Given K -> padded, resized network camera -> rays -> points at the input size: projecting the points with K
    gives the pixel centres `i` (OpenCV), through padding and resize: no half-pixel shift."""
    g = _geometry(h, w)
    k = torch.tensor([[[0.8 * w, 0.0, 0.47 * w], [0.0, 0.8 * w, 0.52 * h], [0.0, 0.0, 1.0]]])
    _, _, cam = _prepare(types.SimpleNamespace(io=types.SimpleNamespace(input="0-255")), torch.zeros(1, 3, h, w), k)
    rays = cam.get_rays((1, *g.net))
    pts = _restore(g, rays / rays[:, 2:] * 2.0, None, None, k)["points"][0]  # a plane at z = 2
    u = k[0, 0, 0] * pts[..., 0] / pts[..., 2] + k[0, 0, 2]
    v = k[0, 1, 1] * pts[..., 1] / pts[..., 2] + k[0, 1, 2]
    inner = (slice(2, -2), slice(2, -2))  # bilinear resizing clamps at the border
    torch.testing.assert_close(u[inner], torch.arange(w).float().expand(h, w)[inner], rtol=0, atol=1e-3)
    torch.testing.assert_close(v[inner], torch.arange(h)[:, None].float().expand(h, w)[inner], rtol=0, atol=1e-3)


def _reprojection_error(pts: torch.Tensor, k: torch.Tensor) -> float:
    """Max distance (px) of the points `[H, W, 3]` projected with `k` `[1, 3, 3]` from the pixel centres (OpenCV)."""
    h, w = pts.shape[:2]
    u = k[0, 0, 0] * pts[..., 0] / pts[..., 2] + k[0, 0, 2] - torch.arange(w)
    v = k[0, 1, 1] * pts[..., 1] / pts[..., 2] + k[0, 1, 2] - torch.arange(h)[:, None]
    inner = (slice(2, -2), slice(2, -2))  # bilinear resizing clamps at the border
    return max(u[inner].abs().max().item(), v[inner].abs().max().item())


@pytest.mark.parametrize(("h", "w"), [(480, 640), (1000, 400), (375, 1242)])
def test_unidepth_predicted_intrinsics_round_trip(h, w):
    """Predicted network camera -> returned intrinsics: they project the returned points onto their pixels.

    480 x 640 runs at 490 x 644; the scalar resize factor (upstream) gave 4 / 10 px errors."""
    g = _geometry(h, w)
    k_net = torch.tensor([[[0.8 * g.net[1], 0, 0.5 * g.net[1]], [0, 0.8 * g.net[1], 0.5 * g.net[0]], [0, 0, 1.0]]])
    rays = PinholeCamera(k_net).get_rays((1, *g.net))
    out = _restore(g, rays / rays[:, 2:] * 2.0, None, k_net, None)
    assert _reprojection_error(out["points"][0], out["intrinsics"]) < 1e-2


@pytest.mark.parametrize("level", [0, 9])
@pytest.mark.parametrize(("h", "w"), [(480, 640), (1000, 400), (375, 1242)])
def test_unik3d_given_camera_round_trip(h, w, level):
    """Given K -> rays at the network size -> points at the input size: projecting them with K gives the pixel centres.

    The scalar resize factor (upstream) put the rays up to 17 px off (the sides are rounded to multiples of 14)."""
    ctx = types.SimpleNamespace(
        io=types.SimpleNamespace(input="0-255"), params=types.SimpleNamespace(resolution_level=level)
    )
    k = torch.tensor([[[0.8 * w, 0.0, 0.47 * w], [0.0, 0.8 * w, 0.52 * h], [0.0, 0.0, 1.0]]])
    g, _, rays = unik3d_model._prepare(ctx, torch.zeros(1, 3, h, w), k)
    assert rays is not None
    pts = unik3d_model._restore(g, torch.zeros(1, 1, *g.net), None, rays)["points"][0]
    assert _reprojection_error(pts, k) < 1e-2


@pytest.mark.parametrize("ref", ZOO2 + ZOO3)
def test_kernels_needs_cuda(ref):
    with pytest.raises(BackendUnavailableError, match="needs a CUDA device"):
        depth.load(ref, mode="kernels", device="cpu")


@pytest.mark.slow
@pytest.mark.model
def test_metric3d_depth_scales_with_fx():
    model = _load("metric3d-vit-large")
    k = torch.tensor([[500.0, 0, 75], [0, 500, 50], [0, 0, 1]])
    x = image()
    one = _map(model(x, intrinsics=k))
    k[0, 0] *= 2
    torch.testing.assert_close(_map(model(x, intrinsics=k)), 2 * one, rtol=1e-5, atol=0)


@pytest.mark.parametrize("channels_last", [False, True])
def test_metric3d_merged_gate_convs_share_weights(channels_last):
    """convz / convr become views of one conv's weights (no second copy) that computes both gates."""
    torch.manual_seed(0)
    gru = ConvGRU(8, 4)
    for p in gru.parameters():  # the vendored convs are not initialised (the checkpoint fills them)
        torch.nn.init.normal_(p, std=0.1)
    hx = torch.randn(1, 12, 5, 7)
    want = torch.cat([gru.convz(hx), gru.convr(hx)], 1)
    holder = torch.nn.Sequential(gru)
    metric3d_model._merge_gate_convs(holder, channels_last=channels_last)
    merged = gru.convzr.weight
    assert merged.is_contiguous(memory_format=torch.channels_last if channels_last else torch.contiguous_format)
    for conv in (gru.convz, gru.convr):
        assert conv.weight.untyped_storage().data_ptr() == merged.untyped_storage().data_ptr()
        assert conv.bias.untyped_storage().data_ptr() == gru.convzr.bias.untyped_storage().data_ptr()
    torch.testing.assert_close(gru.convzr(hx), want)
    torch.testing.assert_close(torch.cat([gru.convz(hx), gru.convr(hx)], 1), want)


@pytest.mark.parametrize("path", ["joint", "fallback"])
def test_metric3d_joint_gate_context_matches_convgru(path):
    """`_gate_context` + the GRU with `cr=None` (one contiguous gate context) equals the vendored ConvGRU."""
    torch.manual_seed(0)
    gru = ConvGRU(8, 6)
    for p in gru.parameters():
        torch.nn.init.normal_(p, std=0.1)
    metric3d_model._merge_gate_convs(torch.nn.Sequential(gru), channels_last=True)
    h, x = torch.randn(1, 8, 5, 7), torch.randn(1, 6, 5, 7)
    c = torch.randn(1, 24, 5, 7).contiguous(memory_format=torch.channels_last)
    want = ConvGRU.forward(gru, h, *c.split(8, dim=1), x)
    czr, cr, cq = metric3d_model._gate_context(c)
    assert cr is None
    assert czr.is_contiguous(memory_format=torch.channels_last)
    with torch.no_grad():  # the joint path writes into its buffer with out= (inference only)
        if path == "joint":
            got = metric3d_model._gru_joint_context(gru, h, czr, cq, (x,))
        else:  # not eager CUDA: the context is split again for the vendored forward
            got = metric3d_model._inference_gru(gru, h, czr, None, cq, x)
    torch.testing.assert_close(got, want, rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("return_mask", [False, True])
def test_metric3d_iteration_matches_update_block_calls(return_mask):
    """`_iteration` (pools / resamples reused, resampled in the input dtype) equals the three update-block calls."""
    torch.manual_seed(0)
    ub = BasicMultiUpdateBlock(metric3d_model._config(), hidden_dims=[4, 6, 8], out_dims=6)
    for p in ub.parameters():
        torch.nn.init.normal_(p, std=0.1)
    net = [torch.randn(1, c, h, w) for c, (h, w) in zip((8, 6, 4), ((12, 20), (7, 11), (4, 6)), strict=True)]
    inp = [list(torch.randn(1, 3 * n.shape[1], *n.shape[2:]).chunk(3, dim=1)) for n in net]
    flow = torch.randn(1, 6, 12, 20)
    want = list(net)
    want = ub(want, inp, iter32=True, iter16=False, iter08=False, update=False)
    want = ub(want, inp, iter32=True, iter16=True, iter08=False, update=False)
    want, want_mask, want_delta = ub(want, inp, None, flow, iter32=True, iter16=True, return_mask=return_mask)
    got = list(net)
    mask, delta = metric3d_model._iteration(ub, got, inp, flow, return_mask=return_mask)
    for a, b in zip([*got, delta], [*want, want_delta], strict=True):
        torch.testing.assert_close(a, b, rtol=0, atol=0)
    if return_mask:
        torch.testing.assert_close(mask, want_mask, rtol=0, atol=0)
    else:
        assert mask is None


@pytest.mark.slow
@pytest.mark.model
@pytest.mark.filterwarnings("ignore:.*without intrinsics")
@pytest.mark.parametrize("ref", ["metric3d-vit-large", "midas-dpt-beit-large-512"])
def test_odd_size(ref):
    out = _map(_load(ref)(image(97, 131)))
    assert out.shape == (97, 131)
    assert torch.isfinite(out).all()


@pytest.mark.gpu
def test_fused_beit_block_matches_pytorch():
    """Fused GEMMs and the bias-table attention are as close to float32 as the fp16 modules; the input is kept."""
    from fastforks.kernels import dpt_fused  # noqa: PLC0415
    from fastforks.shared.midas_beit import fast  # noqa: PLC0415

    torch.manual_seed(2)
    blk = Block(128, 2, 4.0, 0.5, (4, 4)).cuda().eval()
    torch.nn.init.normal_(blk.attn.relative_position_bias_table)
    x = torch.randn(2, 5 * 7 + 1, 128, device="cuda")
    with torch.inference_mode():
        want = blk(x, (80, 112))
        fused = fast._FusedBlock(blk, dpt_fused.load(x.device))
        blk.half()
        half = x.half()
        plain, got = blk(half, (80, 112)), fused(blk, half, (80, 112))
    assert torch.equal(half, x.half())
    assert (got - want).abs().mean() <= 1.1 * (plain - want).abs().mean()


def test_beit_index_cache_bounded(monkeypatch):
    monkeypatch.setattr(midas_beit, "_INDEX", {})
    attn = Attention(8, 2, (4, 4))
    torch.nn.init.normal_(attn.relative_position_bias_table)
    for side in range(2, 2 + midas_beit._INDEX_SIZES + 3):  # every input size adds an index
        midas_beit._rel_pos_bias(attn, (side, side + 1))
    assert len(midas_beit._INDEX) == midas_beit._INDEX_SIZES
    assert ((2, 3), torch.device("cpu")) not in midas_beit._INDEX  # the oldest sizes went first
    bias = midas_beit._rel_pos_bias(attn, (2, 3))  # regenerated: the vendored upstream bias
    assert ((2, 3), torch.device("cpu")) in midas_beit._INDEX
    torch.testing.assert_close(bias, attn._get_rel_pos_bias((2, 3)), rtol=0, atol=0)


SEEDED = sorted(
    {
        (task, card.family)
        for task in registry.TASKS
        for card, _ in registry.cards(task).values()
        if "seed" in card.options
    }
)


@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "cuda", marks=[pytest.mark.gpu, pytest.mark.skipif(not torch.cuda.is_available(), reason="no CUDA")]
        ),
    ],
)
@pytest.mark.parametrize(("task", "family"), SEEDED)
def test_seeded_noise_is_the_cpu_generator_draw(task, family, device):
    """A `seed` option means the documented draw: `torch.randn` of a seeded CPU generator, float32, then cast and moved.

    The original-code accuracy rows pass the same CPU-generator noise to the authors' pipeline; a device generator
    (upstream's CUDA default) is a different sample, which alone moved Marigold's ETH3D AbsRel by 0.007 (2026-11-11).
    """
    module = __import__(f"fastforks.{task}.models.{family}.model", fromlist=["Noise"])
    # the SD2 families import the shared `Noise` inside their runners (torch stays out of an MLX run's import)
    noise_class = getattr(module, "Noise", None) or __import__("fastforks.shared.sd2", fromlist=["Noise"]).Noise
    noise = noise_class(7)
    dev = torch.device(device)
    # Each family's Noise has its own call (the shapes and dtypes its sampler needs); the first draw is checked:
    # SD2 (Marigold v1, Lotus, ...) casts to the run dtype, Marigold V2 keeps float32, SeedVR2 draws its posterior
    # noise first and casts it to bf16.
    if family == "seedvr2":
        size = (1, 6, 10)
        draws = [(noise(size, dev)[0], torch.Size((1, 16, *size)), torch.bfloat16)]
    elif family == "marigold_v2":
        shape = torch.Size((1, 4, 6, 10))
        draws = [(noise(shape, dev), shape, torch.float32)]
    else:
        shape = torch.Size((1, 4, 6, 10))
        dts = (torch.float32, torch.float16, torch.bfloat16)
        draws = [(noise(shape, dev, dt)[0], shape, dt) for dt in dts]  # the first draw: the initial latent
    for got, shape, dtype in draws:
        want = torch.randn(shape, generator=torch.Generator().manual_seed(7))
        assert got.device.type == device
        torch.testing.assert_close(got.cpu(), want.to(dtype), rtol=0, atol=0)  # also checks the dtype


@pytest.mark.slow
@pytest.mark.model
def test_marigold_seed():
    x = image(64, 128)  # sides multiples of 64: the UNet needs latents divisible by 8
    a = _load("marigold-depth-v1-1", steps=1, long_side=0)
    first = _map(a(x))
    torch.testing.assert_close(_map(a(x)), first, rtol=0, atol=0)  # same seed: same noise, same depth
    assert _map(a(image(128, 64))).shape == (128, 64)  # a new size draws new noise of its shape
    torch.testing.assert_close(_map(a(x)), first, rtol=0, atol=0)  # back to the first size: the same noise again
    del a
    other = _map(_load("marigold-depth-v1-1", steps=1, long_side=0, seed=1)(x))
    assert (other - first).abs().max() > 1e-3


@pytest.mark.slow
@pytest.mark.model
def test_zoedepth_too_small_for_reflect_padding():
    model = _load("zoedepth-nk")
    with pytest.raises(InputError, match=r"at least \d+ px"):
        model(np.zeros((4, 64, 3), np.uint8))


def _fit(ratio: torch.Tensor) -> tuple[float, float]:
    """Slope and zero crossing (in pixels) of a least-squares line through `ratio[i]` over the pixel index `i`."""
    i = torch.arange(len(ratio), dtype=torch.float64)
    slope, icept = np.polyfit(i.numpy(), ratio.double().numpy(), 1)
    return float(slope), float(-icept / slope)


@pytest.mark.slow
@pytest.mark.model
@pytest.mark.filterwarnings("ignore:.*without intrinsics")
def test_da3_metric_focal_at_network_size():
    model = _load("da3metric-large")
    x = image()
    free = model(x)
    k = free.intrinsics
    assert k is not None  # 300 px at the network size, returned in pixels of the input
    one = _map(free)
    torch.testing.assert_close(_map(model(x, intrinsics=k)), one, rtol=1e-5, atol=0)  # the same focal length
    k = k.clone()
    k[0, 0] *= 2
    k[1, 1] *= 2
    torch.testing.assert_close(_map(model(x, intrinsics=k)), 2 * one, rtol=1e-5, atol=0)


@pytest.mark.slow
@pytest.mark.model
@pytest.mark.parametrize("ref", ["da3-large-1.1", "da3nested-giant-large-1.1"])
def test_da3_camera_head_and_nested(ref):
    out = _load(ref)(image(97, 131))
    assert out.depth is not None
    assert out.confidence is not None
    assert out.intrinsics is not None
    assert out.depth.shape == out.confidence.shape == (97, 131)
    assert torch.isfinite(out.depth).all()
    assert (out.depth > 0).all()
    k = out.intrinsics  # from the predicted field of view, in pixels of the input
    assert (k[0, 2], k[1, 2], k[2, 2]) == (130 / 2, 96 / 2, 1.0)  # OpenCV centre ((W - 1) / 2, (H - 1) / 2)
    assert k[0, 0] > 0
    assert k[1, 1] > 0
    if ref.startswith("da3nested"):  # metric branch aligned to the relative one; sky from the metric branch
        assert out.mask is not None
        assert out.mask.shape == (97, 131)
        assert out.mask.dtype == torch.bool


@pytest.mark.slow
@pytest.mark.model
def test_moge_given_fx_unprojects_the_points():
    model = _load("moge-2-vits-normal", normals=True)
    x = image(64, 120)
    free = model(x)
    assert free.intrinsics is not None
    assert free.normals is not None
    torch.testing.assert_close(free.normals.norm(dim=-1), torch.ones(64, 120), rtol=0, atol=1e-5)
    k = torch.tensor([[150.0, 0, 60.0], [0, 150.5, 31.0], [0, 0, 1]])  # within the tolerance of MoGe's camera
    given = model(x, intrinsics=k)
    pts = given.points
    assert pts is not None  # only fx is used: square pixels, principal point at the image centre (upstream fov_x)
    torch.testing.assert_close(given.intrinsics, torch.tensor([[150.0, 0, 59.5], [0, 150, 31.5], [0, 0, 1]]))
    for bad in ([[150.0, 0, 50], [0, 150, 28], [0, 0, 1]], [[150.0, 0, 60], [0, 160, 32], [0, 0, 1]]):
        with pytest.raises(InputError, match="MoGe uses only fx"):
            model(x, intrinsics=bad)
    u = (torch.arange(120) - 59.5) / 150  # OpenCV pixel centres around (W - 1) / 2
    v = (torch.arange(64) - 31.5) / 150
    torch.testing.assert_close(pts[..., 0] / pts[..., 2], u.expand(64, 120), rtol=1e-4, atol=1e-6)
    torch.testing.assert_close(pts[..., 1] / pts[..., 2], v[:, None].expand(64, 120), rtol=1e-4, atol=1e-6)


@pytest.mark.model
def test_depth_pro_depth_scales_with_fx():
    if not os.environ.get(HEAVY_CPU):
        pytest.skip(f"three depth-pro forwards at a fixed 1536 px (CPU ~150 s); {HEAVY_CPU}=1 runs it")
    model = _load("depth-pro")
    x = image()
    free = model(x)
    k = free.intrinsics
    assert k is not None
    assert (k[0, 2], k[1, 2]) == (74.5, 49.5)
    one = _map(free)
    torch.testing.assert_close(_map(model(x, intrinsics=k)), one, rtol=1e-4, atol=0)  # FOV head skipped, same fx
    k = k.clone()
    k[0, 0] *= 2
    torch.testing.assert_close(_map(model(x, intrinsics=k)), 2 * one, rtol=1e-4, atol=0)


@pytest.mark.slow
@pytest.mark.model
def test_unik3d_rays_from_given_intrinsics():
    model = _load("unik3d-vitl")
    h, w = 64, 200  # aspect 3.1 > 2.5: zero-padded to 80 x 200 (8 px on top), the given cy shifts with it
    fx, fy, cx, cy = 120.0, 100.0, 80.0, 20.0
    pts = model(image(h, w), intrinsics=[[fx, 0, cx], [0, fy, cy], [0, 0, 1]]).points
    assert pts is not None
    assert pts.shape == (h, w, 3)
    sx, x0 = _fit((pts[..., 0] / pts[..., 2]).mean(0))  # rays of the given camera, bilinearly resized points
    sy, y0 = _fit((pts[..., 1] / pts[..., 2]).mean(1))
    assert sx == pytest.approx(1 / fx, rel=0.03)
    assert sy == pytest.approx(1 / fy, rel=0.03)
    assert x0 == pytest.approx(cx, abs=1.5)
    assert y0 == pytest.approx(cy, abs=1.5)


@pytest.mark.model
@pytest.mark.gpu
@pytest.mark.parametrize("mode", ["portable", "kernels"])
@pytest.mark.parametrize(("ref", "boost"), [("midas-dpt-beit-large-512", 8), ("zoedepth-nk", 2)])
def test_dpt_head_fp16_finite_at_photo_levels(ref, boost, mode):
    """The fp16 DPT-BEiT head stays finite at a real size and at the activation levels of real photos.

    On photos its 3x3 convs reach ~1.1e5 in float32 (fp16 overflowed to inf / NaN depth before `scale_head`); the
    synthetic texture gives 2-8x less, so the first head conv is scaled up by `boost` (a power of two) to get there.
    """
    if not torch.cuda.is_available():
        pytest.skip("no CUDA")
    card, variant = registry.resolve("depth", ref)
    try:
        registry.weights(card, variant, allow_download=False)
        m = depth.load(ref, mode=mode, device="cuda")
    except (WeightsError, BackendUnavailableError) as e:
        pytest.skip(f"{ref} {mode}: {e}")
    net = m._runner.net
    head = (net.core.core if ref == "zoedepth-nk" else net).scratch.output_conv[0]
    img = image(720, 1280)
    for k in (1, boost):
        with torch.no_grad():
            head.weight.mul_(k)
            head.bias.mul_(k)
        out = _map(m(img))
        assert out.shape[-2:] == (720, 1280)
        assert torch.isfinite(out).all(), f"x{k}: {int((~torch.isfinite(out)).sum())} non-finite pixels"


def test_beit_rel_pos_bias_compiles_in_inference_mode(monkeypatch):
    """`torch.compile` callers run under `inference_mode`: the index is built outside it, positionally (dynamo
    rejects `inference_mode(mode=False)`)."""
    monkeypatch.setattr(midas_beit, "_INDEX", {})
    attn = Attention(8, 2, (4, 4))
    torch.nn.init.normal_(attn.relative_position_bias_table)
    with torch.inference_mode():
        got = torch.compile(midas_beit._rel_pos_bias, backend="eager", fullgraph=True)(attn, (3, 5))
    torch.testing.assert_close(got, attn._get_rel_pos_bias((3, 5)), rtol=0, atol=0)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_marigold_ddim_step_cached_coefficients(dtype):
    """The coefficients cached per timestep give diffusers' per-step results, bit for bit."""
    from fastforks.depth.models.marigold.net.ddim import DDIM, TRAIN_STEPS  # noqa: PLC0415

    gen = torch.Generator().manual_seed(0)
    v, x = (torch.randn(2, 4, 8, 8, generator=gen).to(dtype) for _ in range(2))
    for steps in (1, 4, 10):
        ddim = DDIM(steps)
        for t in ddim.timesteps:
            prev = t - TRAIN_STEPS // steps
            a_t = ddim.alphas_cumprod[t]
            a_prev = ddim.alphas_cumprod[prev] if prev >= 0 else ddim.final_alpha_cumprod
            x0 = (a_t**0.5) * x - ((1 - a_t) ** 0.5) * v
            eps = (a_t**0.5) * v + ((1 - a_t) ** 0.5) * x
            want = a_prev**0.5 * x0 + (1 - a_prev) ** 0.5 * eps
            torch.testing.assert_close(ddim.step(v, t, x), want, rtol=0, atol=0)


@pytest.mark.parametrize(("h", "w"), [(384, 512), (97, 131), (1000, 30)])
def test_zoedepth_sizes_are_python_ints(h, w):
    """Resize sizes and pad widths are Python ints (dynamo traces NumPy scalars into tensors)."""
    from fastforks.depth.models.zoedepth.net.midas_core import Resize  # noqa: PLC0415
    from fastforks.depth.models.zoedepth.params import pads as _pads  # noqa: PLC0415

    for method in ("lower_bound", "upper_bound", "minimal"):  # (1000, 30): upper_bound rounds W to 0, as upstream
        size = Resize(512, 384, keep_aspect_ratio=True, ensure_multiple_of=32, resize_method=method).get_size(w, h)
        assert all(type(s) is int and s % 32 == 0 for s in size), size
    assert all(type(p) is int for p in _pads(h, w))
    assert _pads(h, w) == (int(np.sqrt(h / 2) * 3), int(np.sqrt(w / 2) * 3))  # the upstream NumPy values


@pytest.mark.parametrize(("h", "w"), [(31, 57), (133, 197)])
@pytest.mark.parametrize("given_focal", [False, True])
def test_moge_fit_samples_match_full_point_map(h: int, w: int, monkeypatch: pytest.MonkeyPatch, *, given_focal: bool):
    """Sample the exact same masked points as resizing the full affine map, including repeated indices."""
    gen = torch.Generator().manual_seed(7)
    maps = torch.rand(2, 4, h, w, generator=gen).permute(0, 2, 3, 1)
    xy, z, mask = maps[..., :2], maps[..., 2:3].exp(), maps[..., 3] > 0.3
    focal = torch.tensor([1.7, 2.0]) if given_focal else None
    u, v = moge_model._plane_axes(w, h, w / h, "cpu")
    uv = torch.stack(torch.meshgrid(u, v, indexing="xy"), -1).expand(2, -1, -1, -1)
    full = torch.cat((uv, xy * z, z, mask[..., None].float()), -1)
    sampled = torch.nn.functional.interpolate(full.permute(0, 3, 1, 2), (64, 64), mode="nearest")
    samples = iter(sampled.permute(0, 2, 3, 1).double().numpy())

    def check_points(uv: np.ndarray, xyz: np.ndarray, f: float | None) -> float:
        row = next(samples)
        valid = row[row[..., -1] > 0]
        np.testing.assert_array_equal(uv, valid[:, :2])
        np.testing.assert_array_equal(xyz, valid[:, 2:5])
        return 0.0 if f is None else f

    monkeypatch.setattr(moge_model, "solve_shift_item", check_points)
    _, shift = moge_model.focal_shift(xy, z, mask, focal)
    assert next(samples, None) is None
    assert torch.equal(shift, torch.zeros(2) if focal is None else focal)


@pytest.mark.parametrize("given_focal", [False, True])
def test_moge_shift_solver_eager_matches_traced(*, given_focal: bool) -> None:
    """The eager per-item Levenberg-Marquardt of `focal_shift` (valid points) finds the traced batched one's shift.

    The sums run in another order and the two stop on `|step| <= 1e-13 |s|` at different iterates of a flat minimum:
    they agree to about 1e-10, far below the float32 the shift is returned in.
    """
    gen = torch.Generator().manual_seed(0)
    uv = torch.rand(2, 4096, 2, generator=gen, dtype=torch.float64) * 2 - 1
    z = torch.rand(2, 4096, 1, generator=gen, dtype=torch.float64) + 0.5
    xyz = torch.cat([uv * (z + 0.3) / 1.7 + 1e-3 * torch.randn(2, 4096, 2, generator=gen, dtype=torch.float64), z], -1)
    w = (torch.rand(2, 4096, generator=gen) > 0.2).double()
    w[1, :4000] = 0  # a sparse item: the masked points divide 0 / 0
    focal = torch.tensor([1.7, 2.0], dtype=torch.float64) if given_focal else None
    want = moge_model._solve_shift(uv, xyz, w, focal)
    keep = w.numpy() > 0
    got = [
        moge_model.solve_shift_item(
            uv[i].numpy()[keep[i]], xyz[i].numpy()[keep[i]], None if focal is None else float(focal[i])
        )
        for i in range(2)
    ]
    torch.testing.assert_close(torch.tensor(got, dtype=torch.float64), want, rtol=1e-9, atol=1e-12)


@pytest.mark.parametrize("name", ["points", "mask", "normal"])
def test_moge_folded_top_level_matches_the_conv_stack(name: str) -> None:
    """The MLX port's half-resolution fold of a head's last level (`_FoldedTop`) equals the plain neck + head."""
    from fastforks.depth.models.moge.net import MoGeNet  # noqa: PLC0415 - only this test builds the bare network

    torch.manual_seed(0)
    net = MoGeNet("vits", 2).eval().double()
    for p in net.parameters():
        if p.ndim == 1:
            torch.nn.init.normal_(p, std=0.3)  # zero-initialised biases would hide the folded bias
    rows, cols, aspect = 5, 7, 7 / 5
    with torch.no_grad():
        enc = torch.randn(2, 386, rows, cols, dtype=torch.float64)
        uv = [
            moge_model.view_plane_uv(cols << i, rows << i, aspect, "cpu").permute(2, 0, 1)[None].expand(2, -1, -1, -1)
            for i in range(5)
        ]
        uv = [u.double() for u in uv]
        head = getattr(net, f"{name}_head")
        want = head(net.neck([enc, *uv[1:]]))[-1]

        def below_top(cs, feats):  # `ConvStack.forward` without its last level: the outputs, the last resampler's input
            outs, x = [], feats[0]
            for i in range(4):
                f = cs.input_blocks[i](feats[i])
                x = cs.res_blocks[i](f if i == 0 else x + f)
                outs.append(cs.output_blocks[i](x))
                x = cs.resamplers[i](x) if i < 3 else x
            return outs, x

        pad = lambda x: torch.nn.functional.pad(x.float(), (1, 1, 1, 1), mode="replicate")  # noqa: E731
        levels, _ = below_top(net.neck, [enc, *uv[1:4]])
        got = moge_model._FoldedTop(net.neck, head)(
            pad(below_top(head, levels)[1]),
            pad(levels[-1]),
            *moge_model._plane_axes(cols << 4, rows << 4, aspect, "cpu"),
        )
    assert got.shape == want.shape
    torch.testing.assert_close(got.double(), want, rtol=0, atol=2e-5 * float(want.abs().max()))


@pytest.mark.parametrize(("n_attractors", "dtype"), [(16, torch.float32), (1, torch.float32), (4, torch.float16)])
def test_zoedepth_attract_matches_upstream_attractor(n_attractors, dtype):
    """The kernels runner's three-pass `_attract` equals upstream `AttractorLayerUnnormed.forward` (inverse, mean)."""
    from fastforks.depth.models.zoedepth.model import _attract  # noqa: PLC0415
    from fastforks.depth.models.zoedepth.net.attractor import AttractorLayerUnnormed  # noqa: PLC0415

    torch.manual_seed(n_attractors)
    layer = AttractorLayerUnnormed(
        8, 64, n_attractors, mlp_dim=16, alpha=1000, gamma=2, kind="mean", attractor_type="inv", memory_efficient=True
    ).eval()
    x, emb = torch.randn(2, 8, 7, 9), torch.randn(2, 8, 4, 5)
    b_prev = (torch.rand(2, 64, 4, 5) * 3).to(dtype)
    with torch.inference_mode():
        want = layer(x, b_prev, emb, interpolate=True)[0]
        got = _attract(layer, x, b_prev, emb, interpolate=True)[0]
    assert got.dtype == want.dtype
    torch.testing.assert_close(got, want, rtol=1e-5, atol=1e-6)


def test_da3_kernel_dependencies_follow_backbone():
    base = {"fastbb", "dpt_fused", "dpt_resize"}
    for ref, extra in (
        ("da3mono-large", set()),
        ("da3metric-large", set()),
        ("da3-large-1.1", {"rope_affine"}),
        ("da3-giant-1.1", {"rope_affine", "vit_gemm"}),
        ("da3nested-giant-large-1.1", {"rope_affine", "vit_gemm"}),
    ):
        card = depth.model_card(ref)
        assert set(card.cuda_kernel_libs((12, 0), platform="linux")) == base | {"torch_ln"} | extra
        assert set(card.cuda_kernel_libs((8, 7), platform="linux")) == base
        assert set(card.cuda_kernel_libs((12, 0), platform="win32")) == base
