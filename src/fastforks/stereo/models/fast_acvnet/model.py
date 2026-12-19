"""Fast-ACVNet runners: weights -> network and the portable / kernels forward passes."""

from __future__ import annotations

import itertools
from typing import TYPE_CHECKING, cast

import torch
import torch.nn.functional as F

from fastforks._core.mlx_cast import to_float32
from fastforks._core.sampling import grid_sample
from fastforks.kernels import acv_volume, cudnn_hacc
from fastforks.shared import mlx_wrap
from fastforks.shared.cuda_graphs import SmallShapeGraphs
from fastforks.stereo._runner import Forward, Runner

from .net.fast_acv import Fast_ACVNet
from .net.fast_acv_plus import Fast_ACVNet_plus
from .net.submodule import BasicConv, context_upsample, disparity_regression, disparity_variance, regression_topk
from .params import Params

if TYPE_CHECKING:
    from collections.abc import Callable

    from fastforks.stereo._runner import Context

Net = Fast_ACVNet | Fast_ACVNet_plus
TOP_K = 24  # fixed: attention candidates kept per pixel; upstream hard-codes it in both nets, not a checkpoint setting
EPS = 1e-05  # fixed: upstream's L2-norm epsilon in the attention weights
_TILE = 32  # fixed: left pixels per correlation matmul


def _skeleton(p: Params) -> Net:
    """The upstream network of `p` without weights."""
    cls = Fast_ACVNet_plus if p.plus else Fast_ACVNet
    return cls(p.max_disp, att_weights_only=False).eval()


def _net(ctx: Context) -> Net:
    net = _skeleton(ctx.params)
    net.load_state_dict(ctx.state_dict(key="model"))
    net = net.eval().to(ctx.device)
    if not ctx.params.plus:  # float32 copies: the fp16 casts below must not round the variance scale
        p = dict(net.named_parameters())
        net._gb32 = (p["gamma"].detach().float().clone(), p["beta"].detach().float().clone())  # noqa: SLF001  # ty: ignore[invalid-assignment]
    return net


def _normalized(x: torch.Tensor, groups: int) -> torch.Tensor:
    b, c, h, w = x.shape
    x = to_float32(x).view(b, groups, c // groups, h, w)
    return x / (torch.norm(x, 2, 2, keepdim=True) + EPS)


def norm_correlation_volume(fl: torch.Tensor, fr: torch.Tensor, d: int, groups: int) -> torch.Tensor:
    """Upstream `build_gwc_volume_norm` (`groups`) / `build_norm_correlation_volume` (1 group), float32.

    Returns `[B, G, d, H, W]` (`H, W` of the features); the same values up to float32 rounding (one batched matmul
    instead of a product and a mean per disparity: fast-acvnet-plus 994x1482 kernels 45.5 -> 38.5 ms).
    """
    xl, xr = _normalized(fl, groups), _normalized(fr, groups)
    b, g, n, h, w = xl.shape
    t = _TILE
    nt = -(-w // t)
    # one batched matmul per tile of `t` left pixels against the `t + d - 1` right pixels they can see (reversed, so
    # disparity runs forward in the band); zero padding gives the zeros of disparities past the left border
    left = F.pad(xl, (0, nt * t - w)).view(b, g, n, h, nt, t).permute(0, 1, 3, 4, 5, 2).reshape(-1, t, n)
    k = t + d - 1
    right = F.pad(xr, (d - 1, nt * t - w)).unfold(-1, k, t).flip(-1).permute(0, 1, 3, 4, 2, 5).reshape(-1, n, k)
    dots = torch.bmm(left, right)  # [b g h nt, t, k]: pixel i of a tile, disparity j - (t - 1 - i) at column j
    band = dots.as_strided((dots.shape[0], t, d), (t * k, k - 1, 1), t - 1).view(b, g, h, nt, t, d)
    volume = xl.new_empty((b, g, d, h, nt, t))
    torch.mul(band.permute(0, 1, 5, 2, 3, 4), 1.0 / n, out=volume)
    return volume.view(b, g, d, h, nt * t)[..., :w]


def _grid(samples: torch.Tensor) -> torch.Tensor:
    """Upstream `SpatialTransformer_grid`'s sampling grid `[B, N * H, W, 2]` for disparity samples `[B, N, H, W]`."""
    b, n, h, w = samples.shape
    mh, mw = torch.meshgrid(
        torch.arange(h, dtype=torch.float32, device=samples.device),
        torch.arange(w, dtype=torch.float32, device=samples.device),
        indexing="ij",
    )
    x = (mw - samples) / ((w - 1.0) / 2.0) - 1.0
    y = (mh / ((h - 1.0) / 2.0) - 1.0).expand(b, n, h, w)
    return torch.stack([x, y], dim=4).view(b, n * h, w, 2)


def warp(y: torch.Tensor, samples: torch.Tensor) -> torch.Tensor:
    """Right features `y` `[B, C, H, W]` at the left pixels' disparity samples: float32 `[B, C, N, H, W]`."""
    b, c, h, w = y.shape
    out = grid_sample(to_float32(y), _grid(samples), mode="bilinear", padding_mode="zeros", align_corners=True)
    return out.view(b, c, samples.shape[1], h, w)


def _features(net: Net, left: torch.Tensor, right: torch.Tensor) -> tuple[list[torch.Tensor], torch.Tensor]:
    """Both images in one batch through the backbone, the top-down merge and the image stems.

    Returns the batched feature list (1/4 with the 1/4 stem, 1/8 (+ the 1/8 stem for Fast-ACVNet), 1/16, 1/32) and the
    left 1/2 stem.
    """
    b = left.shape[0]
    both = torch.cat((left, right), 0)
    x4, x8, x16, x32 = net.feature(both)
    up = net.feature_up
    x16 = up.deconv32_16(x32, x16)
    x8 = up.deconv16_8(x16, x8)
    x4 = up.conv4(up.deconv8_4(x8, x4))
    stem_2 = net.stem_2(both)
    stem_4 = net.stem_4(stem_2)
    feats = [torch.cat((x4, stem_4), 1), x8, x16, x32]
    if isinstance(net, Fast_ACVNet):
        feats[1] = torch.cat((x8, net.stem_8(stem_4)), 1)
    return feats, stem_2[:b]


def _attention(
    net: Fast_ACVNet, fl: list[torch.Tensor], fr8: torch.Tensor, s4: torch.Tensor, fmt3: torch.memory_format
) -> torch.Tensor:
    """Fast-ACVNet's attention weights, float32 `[B, 1, D, H, W]` at 1/4.

    The 1/8 group-wise attention volume, upsampled to 1/4 and re-weighted by the matching strength of five propagated
    disparity samples.
    """
    b = fr8.shape[0]
    d4 = net.maxdisp // 4
    p = next(net.parameters())
    corr = norm_correlation_volume(fl[1], fr8, net.maxdisp // 8, 12).to(p.dtype).contiguous(memory_format=fmt3)
    cost = net.hourglass_att(net.corr_feature_att_8(net.patch(corr), fl[1]), fl)
    del corr
    h4, w4 = fl[0].shape[2:]
    att = F.interpolate(to_float32(cost), [d4, h4, w4], mode="trilinear")
    prob = F.softmax(att.squeeze(1), dim=1)
    pred = disparity_regression(prob, d4).unsqueeze(1)
    gamma, beta = net._gb32  # noqa: SLF001  # ty: ignore[not-iterable]  # set by _net
    variance = torch.sigmoid(beta + gamma * disparity_variance(prob, d4, pred))
    del prob
    variance = net.propagation(variance)
    samples = net.propagation(pred)
    left4 = to_float32(s4[:b])
    strength = torch.stack([(left4 * warp(s4[b:], samples[:, i : i + 1])[:, :, 0]).mean(dim=1) for i in range(5)], 1)
    strength = torch.softmax(strength * variance, dim=1)
    return torch.sum(net.propagation_prob(att) * strength.unsqueeze(2), dim=1, keepdim=True)


def forward(net: Net, left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
    """Upstream's test forward; disparity `[B, H, W]` float32.

    Inputs are cast to the network's dtype (channels-last on CUDA); correlation volumes, attention probabilities, warps,
    regression and upsampling run in float32.
    """
    p = next(net.parameters())
    cuda = p.is_cuda
    fmt = torch.channels_last if cuda else torch.contiguous_format
    fmt3 = torch.channels_last_3d if getattr(net, "_cl3d", False) else torch.contiguous_format
    left, right = (x.to(p.dtype).contiguous(memory_format=fmt) for x in (left, right))
    b = left.shape[0]
    feats, stem_2x = _features(net, left, right)
    fl = [t[:b] for t in feats]
    s4 = feats[0][:, -48:]  # the 1/4 stem (last 48 channels)
    if isinstance(net, Fast_ACVNet):
        att = _attention(net, fl, feats[1][b:], s4, fmt3)
    else:
        match = net.desc(net.conv(feats[0]))
        corr = norm_correlation_volume(match[:b], match[b:], net.maxdisp // 4, 1)
        del match
        cost = net.corr_feature_att_4(net.corr_stem(corr.to(p.dtype).contiguous(memory_format=fmt3)), fl[0])
        del corr
        att = to_float32(net.hourglass_att(cost, fl))
        del cost
    att_prob = F.softmax(att, dim=2)
    del att
    # kernels: candidate selection, top-2 regression and the superpixel upsample as one pass each (Orin 994x1482:
    # topk + sorts + softmax + upsample glue 45 ms). Ties among underflowed zeros may pick other indices than a
    # sort, see docs/plans/jetson-deep-profiles.md.
    heads = fmt3 == torch.channels_last_3d and acv_volume.has_heads(p.device)
    if heads:
        ind, att_topk = acv_volume.topk_sorted(att_prob, TOP_K)
    else:  # top-k over a last dim, not a full sort (Orin 384x1248: 9.0 -> 5.6 ms)
        ind = att_prob.movedim(2, -1).topk(TOP_K, dim=-1)[1].sort(-1)[0].movedim(-1, 2).contiguous()
        att_topk = torch.gather(att_prob, 2, ind)
    del att_prob
    samples = ind.squeeze(1).float()
    concat = net.concat_feature(feats[0])
    del feats
    if fmt3 == torch.channels_last_3d:
        volume = acv_volume.weighted(concat, ind, att_topk)
    else:
        c = concat.shape[1]
        volume = torch.empty((b, 2 * c, TOP_K, *concat.shape[2:]), dtype=p.dtype, device=p.device)
        volume[:, :c] = att_topk * to_float32(concat[:b]).unsqueeze(2)
        volume[:, c:] = att_topk * warp(concat[b:], samples)
    del concat, att_topk
    volume = net.concat_feature_att_4(net.concat_stem(volume), fl[0])
    cost = net.hourglass(volume, fl)
    del volume
    logits = net.spx(net.spx_2(net.spx_4(fl[0]), stem_2x))
    if heads:
        return acv_volume.context_up(logits, acv_volume.regress_top2(cost, ind))
    spx = F.softmax(to_float32(logits), 1)
    pred = regression_topk(to_float32(cost.squeeze(1)), samples, 2)
    return context_upsample(pred, spx) * 4


class _FastACVRunner(Runner):
    Params = Params


class Portable(_FastACVRunner):
    """Plain PyTorch: float32 (CPU) or pure fp16 weights (CUDA, NHWC 2D convs); float32 volumes and regression."""

    batch = None
    # pixels (pairs x H x W) per network call: the eager call is launch bound at small sizes (RTX 5060 Ti,
    # Windows, 8 pairs 480 x 640: 20.8 -> 11.0 ms per pair)
    batch_pixels = 1_300_000

    dtypes = ("float32", "float16")

    def __init__(self, ctx: Context) -> None:
        """Build the network."""
        super().__init__(ctx)
        self.net = _net(ctx).to(ctx.torch_dtype)
        if ctx.device.type == "cuda":
            for m in self.net.modules():  # 4-D weights only: the 3-D convolutions have 5-D ones
                if isinstance(m, (torch.nn.Conv2d, torch.nn.ConvTranspose2d)):
                    m.to(memory_format=torch.channels_last)

    def __call__(self, left: torch.Tensor, right: torch.Tensor) -> dict[str, torch.Tensor]:
        """Disparity of a padded batch."""
        return {"disparity": forward(self.net, left, right)}

    def module(self) -> torch.nn.Module:
        """The network; returns the disparity."""
        return Forward(self.net, forward)


def _phase_deconv(deconv: torch.nn.ConvTranspose3d) -> Callable[[torch.Tensor], torch.Tensor]:
    """A one-channel ConvTranspose3d (kernel 4, stride 2, padding 1) as one 3x3x3 conv to 8 phases + a shuffle.

    cuDNN runs the one-channel 3D deconvolution on its legacy engine (Orin 384x1248: 5.4 ms a call, the phase conv
    0.5-0.7 ms). Output phase r of a dimension reads input taps m-1, m, m+1 with kernel taps (3, 1, -) for r = 0
    and (-, 2, 0) for r = 1.
    """
    w = deconv.weight.detach().float()  # (Cin, 1, 4, 4, 4)
    taps = {0: ((0, 3), (1, 1)), 1: ((1, 2), (2, 0))}  # phase -> (window position, kernel tap)
    phases = w.new_zeros(2, 2, 2, w.shape[0], 3, 3, 3)
    for rd, rh, rw in itertools.product((0, 1), repeat=3):
        for (jd, kd), (jh, kh), (jw, kw) in itertools.product(taps[rd], taps[rh], taps[rw]):
            phases[rd, rh, rw, :, jd, jh, jw] = w[:, 0, kd, kh, kw]
    weight = phases.reshape(8, w.shape[0], 3, 3, 3)
    cache: dict[torch.dtype, torch.Tensor] = {}

    def forward(x: torch.Tensor) -> torch.Tensor:
        wx = cache.get(x.dtype)
        if wx is None:
            wx = cache[x.dtype] = weight.to(x.dtype).contiguous(memory_format=torch.channels_last_3d)
        y = F.conv3d(x, wx, padding=1)
        n, _, d, h, w_ = y.shape
        return y.view(n, 2, 2, 2, d, h, w_).permute(0, 4, 1, 5, 2, 6, 3).reshape(n, 1, 2 * d, 2 * h, 2 * w_)

    return forward


def _one_channel_deconv(conv: torch.nn.Module) -> bool:
    """The hourglasses' last upsample: ConvTranspose3d to one channel, kernel 4, stride 2, padding 1."""
    return (
        isinstance(conv, torch.nn.ConvTranspose3d)
        and conv.out_channels == 1
        and conv.groups == 1
        and conv.bias is None
        and conv.kernel_size == (4, 4, 4)
        and conv.stride == (2, 2, 2)
        and conv.padding == (1, 1, 1)
        and conv.output_padding == (0, 0, 0)
        and conv.dilation == (1, 1, 1)
    )


_GRAPH_PIXELS = 1_000_000  # fixed: batch x padded H x W; launch-bound up to KITTI 375x1242, measured
# Windows (RTX 5060 Ti, eager -> graph): 544x960 18.7 -> 11.4 ms, 720x1280 24.0 -> 21.6 ms (reserved 626 -> 448 MiB)
_GRAPHS = 2  # fixed: graph cache policy


class Kernels(_FastACVRunner):
    """Our kernels: fp16-accumulate convolutions, conv + BatchNorm + LeakyReLU fused into one epilogue, fp16 NHWC.

    A repeated input shape up to `_GRAPH_PIXELS` replays a CUDA graph (`fastforks.shared.cuda_graphs`): the eager
    pass is launch-bound there.
    """

    def __init__(self, ctx: Context) -> None:
        """Build the network and the kernel state."""
        super().__init__(ctx)
        from fastforks.shared import cnn_kernels  # noqa: PLC0415 - needs the kernel libraries

        self.net = _net(ctx)
        acv_volume.load(ctx.device)
        cnn_kernels.load(ctx.device)
        for m in self.net.modules():  # BasicConv is conv -> BN -> LeakyReLU(0.01): one fused kernel
            if isinstance(m, BasicConv) and m.use_bn:
                fused = cnn_kernels.FusedConvBN(m.conv, m.bn, cnn_kernels.ACT["leaky"] if m.relu else 0)
                m.fused = fused
                m.forward = fused.forward  # ty: ignore[invalid-assignment]  # per-instance override
        if not cnn_kernels.prepare_generic(self.net, ctx.device):
            msg = "kernels: no conv + BatchNorm run was fused (the module tree changed)"
            raise RuntimeError(msg)
        for m in self.net.modules():  # after prepare_generic, which routes the deconvolutions through cuDNN
            if isinstance(m, BasicConv) and _one_channel_deconv(m.conv):
                m.conv.forward = _phase_deconv(cast("torch.nn.ConvTranspose3d", m.conv))  # ty: ignore[invalid-assignment]  # per-instance override
        self.net._cl3d = True  # noqa: SLF001  # ty: ignore[invalid-assignment]  # channels-last 3D volumes
        self._graphs = SmallShapeGraphs(
            lambda left, right: forward(self.net, left, right),
            pixels=_GRAPH_PIXELS,
            graphs=_GRAPHS,
            enabled=ctx.params.cuda_graphs,
            capture_after=cudnn_hacc.capture_after(),
        )

    def release_graphs(self) -> None:
        """Free the CUDA graphs and their memory pool on the device."""
        self._graphs.release()

    def __call__(self, left: torch.Tensor, right: torch.Tensor) -> dict[str, torch.Tensor]:
        """Disparity of a padded pair."""
        return {"disparity": self._graphs(left, right)}


class _OnePair(Portable):
    """Portable for the graph switch: one pair per call."""

    batch = 1


RUNNERS = {
    "portable": Portable,
    "kernels": Kernels,
}
# FASTFORKS_MLX_GRAPH=1 (diagnostics, tools/mlx_core_ab.py): the exported-graph port the hand-written network replaced
GRAPH_RUNNERS = {"portable_mlx": mlx_wrap.port(_OnePair, whole="disparity")}
