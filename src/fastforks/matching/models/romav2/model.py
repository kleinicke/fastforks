"""RoMa v2 runners: weights -> network and the portable forward pass.

Upstream `RoMaV2.match` without the settings object: both images are resized (bicubic, antialiased) to a
`coarse_size` square for the DINOv3 descriptor, the matcher and the first refinement, then to a `fine_size` square for
the second refinement (`fine_size = 0`: none). The warp of the first image into the second and its overlap logit are
then resized (bilinear) to the first image's input size; the warp goes from upstream's normalised coordinates to pixels
of the second image (pixel centres at integers), the overlap to its probability (sigmoid, as upstream `overlap_AB`
without the evaluation threshold). Upstream's precision matrices are not returned.

On CUDA the validated dtype is bfloat16 as upstream (`enable_amp=True`): the DINOv3 descriptor in bf16 weights under
bf16 autocast, and the multi-view ViT, the DPT head, the VGG features and the refiner blocks under bf16 autocast;
matching, the local correlation and the warps stay float32. float32 is upstream with `enable_amp=False` (and the DPT
head and VGG autocasts, which upstream cannot switch off, off). On CUDA the eval BatchNorms are folded
into their convs, the VGG and refiner activations are channels-last (the refiners' 1x1 convs as GEMMs) and the
linear / conv weights of the bf16 regions are stored in bf16 (`cast_autocast_weights`).
"""

from __future__ import annotations

import contextvars
import functools
import itertools
from dataclasses import replace
from typing import TYPE_CHECKING, cast

import torch
import torch.nn.functional as F
from torch import nn

from fastforks._core.checkpoint import check_fits
from fastforks._core.patch import override
from fastforks._core.upload import device_tensor
from fastforks._optimize import conv_ops
from fastforks.kernels import cudnn_hacc
from fastforks.matching._runner import Forward, Runner
from fastforks.shared.bn_fold import fuse_conv_bn
from fastforks.shared.rope2d import eager_rotation, rotate_halves_

from .net.features import VGG19BN
from .net.refiner import Block, ConvRefiner
from .net.romav2 import RoMaV2, resize
from .net.vit.attention import SelfAttention
from .params import DESCRIPTOR_BLOCKS, Params, validate_sizes

if TYPE_CHECKING:
    from collections.abc import Callable

    from fastforks._core.kernels import CubinModule
    from fastforks.matching._pairs import PairCache
    from fastforks.matching._runner import Context


class Descriptors:
    """`net.describe` that keeps the descriptors of the last `count` coarse images (`keep_descriptors`).

    An image that returns within the next pairs (a sequence A-B, B-C; a frame against recent keyframes) skips the
    DINOv3 pass; the least recently used one is dropped. The key is the resized image itself (compared on the GPU), so
    files, arrays and tensors all match.
    """

    def __init__(self, net: RoMaV2, count: int) -> None:
        """Nothing kept yet."""
        self.net, self.count = net, count
        self.kept: list[tuple[torch.Tensor, list[torch.Tensor]]] = []  # least recently used first

    def __call__(self, img: torch.Tensor) -> list[torch.Tensor]:
        """`net.describe(img)`, from the kept ones if `img` is one of the last `count` images."""
        for i, (key, f) in enumerate(self.kept):
            if key.shape == img.shape and torch.equal(key, img):
                self.kept.append(self.kept.pop(i))
                return f
        f = self.net.describe(img)
        self.kept = [*self.kept[max(0, len(self.kept) + 1 - self.count) :], (img, f)]
        return f


Described = tuple[list[torch.Tensor], list[torch.Tensor]]  # `net.describe` of the two coarse images


# The network calls the same feature extractor for both images and scales.
# Bind only the resized tensors of this pair. No cache or image survives the iterator.
_STAGES: contextvars.ContextVar[tuple[PairCache, dict[int, int]] | None] = contextvars.ContextVar(
    "roma_refinement", default=None
)


def _cached_features(
    module: VGG19BN, x: torch.Tensor, project: Callable[[int, torch.Tensor], torch.Tensor] | None = None
) -> dict[int, torch.Tensor]:
    """Reuse the VGG maps and their stride 1/2 projections. The refiner pops from the returned dictionary."""
    state = None if torch.compiler.is_compiling() else _STAGES.get()
    if state is None or id(x) not in state[1]:
        return VGG19BN.forward(module, x, project)
    cache, indices = state
    features = cache.stage(indices[id(x)], x.shape[-1], lambda: VGG19BN.forward(module, x, project))
    return features.copy()


def forward(  # noqa: PLR0913 - optional pair stages
    net: RoMaV2,
    image1: torch.Tensor,
    image2: torch.Tensor,
    params: Params,
    described: Descriptors | Described | None = None,
    *,
    stages: tuple[PairCache, tuple[int, int]] | None = None,
) -> dict[str, torch.Tensor]:
    """`{"warp": [B, 2, H1, W1], "certainty": [B, H1, W1]}` of `[0, 1]` RGB `[B, 3, H1, W1]`, `[B, 3, H2, W2]`.

    `described` (the descriptors of the two coarse images, or the `Descriptors` that give them) replaces the
    network's own DINOv3 passes.
    """
    lr, hr = (params.coarse_size, params.coarse_size), (params.fine_size, params.fine_size)
    fine = params.fine_size > 0
    lr1, lr2 = resize(image1, lr), resize(image2, lr)
    if isinstance(described, Descriptors):
        described = described(lr1), described(lr2)
    # Copies of the lists: the matcher replaces the last entry of its list.
    kept = {"f_A": list(described[0]), "f_B": list(described[1])} if described else {}
    hr1, hr2 = (resize(image1, hr), resize(image2, hr)) if fine else (None, None)
    if stages is None:
        out = net(lr1, lr2, hr1, hr2, **kept)
    else:
        cache, (i, j) = stages
        indices = {id(lr1): i, id(lr2): j}
        if fine:
            indices.update({id(hr1): i, id(hr2): j})
        token = _STAGES.set((cache, indices))
        try:
            out = net(lr1, lr2, hr1, hr2, **kept)
        finally:
            _STAGES.reset(token)
    del hr1, hr2
    warp = out["warp_AB"].float().permute(0, 3, 1, 2)  # [B, 2, h, w], normalised (-1 and 1: the image borders)
    overlap = out["confidence_AB"][..., 0].float().sigmoid()  # [B, h, w]
    (h1, w1), (h2, w2) = image1.shape[-2:], image2.shape[-2:]
    if warp.shape[-2:] != (h1, w1):
        warp = F.interpolate(warp, (h1, w1), mode="bilinear", align_corners=False)
        overlap = F.interpolate(overlap[:, None], (h1, w1), mode="bilinear", align_corners=False)[:, 0]
    size = device_tensor((w2, h2), dtype=warp.dtype, device=warp.device).view(1, 2, 1, 1)
    return {"warp": (warp + 1) * (size / 2) - 0.5, "certainty": overlap}


def fold_batch_norms(net: RoMaV2) -> None:
    """Eval BatchNorms into the preceding conv: the VGG layers and the refiner blocks' depthwise convs (-8 % time)."""
    layers = net.refiner_features.layers
    for i, (conv, bn) in enumerate(itertools.pairwise(layers)):
        if isinstance(conv, nn.Conv2d) and isinstance(bn, nn.BatchNorm2d):
            layers[i], layers[i + 1] = fuse_conv_bn(conv, bn), nn.Identity()
    for m in net.modules():
        if isinstance(m, Block) and isinstance(m.norm, nn.BatchNorm2d):
            m.conv_depthwise, m.norm = fuse_conv_bn(m.conv_depthwise, m.norm), nn.Identity()


def cast_autocast_weights(net: RoMaV2, dtype: torch.dtype, cnn: torch.dtype, *, fold_pending: bool = False) -> None:
    """Linear / conv weights inside the autocast regions in `dtype` (the DPT head and the VGG: `cnn`); norms float32.

    The multi-view ViT, the DPT head up to its float32 output conv, the VGG and the refiner blocks: autocast casts
    these weights to `dtype` on every call anyway, so the outputs are the same, without the float32 copies (-220 MB of
    weights, no cast per call).
    """
    regions: list[tuple[nn.Module, torch.dtype]] = [(net.matcher.mv_vit, dtype), (net.matcher.head, cnn)]
    if not fold_pending:
        regions.append((net.refiner_features, cnn))
        regions.extend((m, dtype) for m in net.modules() if isinstance(m, Block))
    out_conv = cast("nn.Module", net.matcher.head.scratch.output_conv2)
    skip = set(out_conv.modules())  # after upstream's `out.float()`
    for region, to in regions:
        for m in region.modules():
            if isinstance(m, (nn.Linear, nn.Conv2d, nn.ConvTranspose2d)) and m not in skip:
                m.to(to)


def _checkpoint(net: RoMaV2, ctx: Context) -> dict[str, torch.Tensor]:
    sd = {
        k: v
        for k, v in ctx.state_dict().items()
        if not (k.startswith("f.blocks.") and int(k.split(".")[2]) >= DESCRIPTOR_BLOCKS)
    }
    check_fits(net.state_dict(), sd, f"{ctx.variant.ref} checkpoint")
    return sd


def _load_cuda_bf16(ctx: Context, cnn: torch.dtype, *, vits: bool = False) -> RoMaV2:
    """Place the descriptor and matcher weights directly in their inference dtype; `vits`: both ViTs on our kernels."""
    with torch.device("meta"):
        net = RoMaV2()
    state = _checkpoint(net, ctx)
    if vits:
        from .vits import Descriptor, MatcherViT  # noqa: PLC0415 - loads the kernel libraries

        net.f, net.matcher.mv_vit = Descriptor(ctx, state), MatcherViT(ctx, state)  # ty: ignore[invalid-assignment]
    original_dtypes = {key: tensor.dtype for key, tensor in net.state_dict().items()}
    net.f.bfloat16()
    cast_autocast_weights(net, torch.bfloat16, cnn, fold_pending=True)
    state = {key: state[key] for key in net.state_dict()}
    for key, target in net.state_dict().items():
        source = state[key]
        if source.dtype not in (target.dtype, original_dtypes[key]):
            source = source.to(original_dtypes[key])
        state[key] = source.to(device=ctx.device, dtype=target.dtype)
    net.load_state_dict(state, assign=True)
    return net


def _prepare_rotations(net: RoMaV2) -> None:
    for attention in net.modules():
        if isinstance(attention, SelfAttention):
            override(attention, _apply_rope, "apply_rope")


def _apply_rope(
    layer: SelfAttention, q: torch.Tensor, k: torch.Tensor, rope: tuple[torch.Tensor, torch.Tensor]
) -> tuple[torch.Tensor, torch.Tensor]:
    """Rotate one projection at a time in the table precision. Prefix tokens pass through unchanged."""
    if not eager_rotation(q):
        return SelfAttention.apply_rope(layer, q, k, rope)
    sin, cos = rope

    def turn(x: torch.Tensor) -> torch.Tensor:
        out = x.to(dtype=sin.dtype, copy=True)
        rotate_halves_(out[:, :, out.shape[-2] - sin.shape[-2] :], sin, cos)
        return out.to(x.dtype)

    return turn(q), turn(k)


class Portable(Runner):
    """Plain PyTorch; see the module docstring for the bf16 regions on CUDA."""

    dtypes = ("float32", "bfloat16")
    Params = Params
    cnn = torch.bfloat16  # the VGG's and the DPT head's dtype in a bfloat16 run
    _own_vits = False

    def __init__(self, ctx: Context) -> None:
        """Build the network."""
        super().__init__(ctx)
        validate_sizes(ctx)
        if ctx.device.type == "cuda" and ctx.dtype == "bfloat16":
            net = _load_cuda_bf16(ctx, self.cnn, vits=self._own_vits)
        else:
            net = RoMaV2()
            net.load_state_dict(_checkpoint(net, ctx))
        net.eval().requires_grad_(requires_grad=False).to(ctx.device)
        if ctx.dtype == "bfloat16":
            amp = torch.bfloat16
            net.f.to(amp)  # upstream wrap_model: the frozen descriptor in bf16
            net.f.amp = net.matcher.amp = amp
            net.matcher.head.amp = net.refiner_features.amp = self.cnn
            for m in net.modules():  # the refiner blocks
                if isinstance(m, Block):
                    m.amp = amp
        if ctx.device.type == "cuda":  # channels-last refiner weights: cuDNN's depthwise 5x5, not ATen's (-17 % time)
            fold_batch_norms(net)  # not on CPU: the float32 reference parity (the refiners amplify rounding at borders)
            for m in net.modules():
                if isinstance(m, ConvRefiner):
                    m.to(memory_format=torch.channels_last)
            net.refiner_features.channels_last = True  # NHWC VGG: no layout conversions around cuDNN (-5 % time)
            net.refiner_features.to(memory_format=torch.channels_last)
            if ctx.dtype == "bfloat16":
                cast_autocast_weights(net, torch.bfloat16, self.cnn)
                _prepare_rotations(net)
        self.net = net
        self.kept = Descriptors(net, ctx.params.keep_descriptors) if ctx.params.keep_descriptors else None

    def __call__(self, image1: torch.Tensor, image2: torch.Tensor) -> dict[str, torch.Tensor]:
        """Warp and certainty of a batch."""
        return forward(self.net, image1, image2, self.ctx.params, self.kept)

    def describe(self, image: torch.Tensor) -> list[torch.Tensor]:
        """The DINOv3 descriptor of the coarse image: the per-image stage."""
        size = self.ctx.params.coarse_size
        return self.net.describe(resize(image, (size, size)))

    def match(self, image1: torch.Tensor, image2: torch.Tensor, described: Described) -> dict[str, torch.Tensor]:
        """`__call__` with the two images' `describe` results."""
        return forward(self.net, image1, image2, self.ctx.params, described)

    def module(self) -> torch.nn.Module:
        """The network with the resizing; returns `{"warp", "certainty"}`."""
        params = self.ctx.params
        return Forward(self.net, lambda net, image1, image2: forward(net, image1, image2, params))


def _project_features(refiner: ConvRefiner, f: torch.Tensor) -> torch.Tensor:
    """`ConvRefiner._project` in fp16."""
    return conv_ops.lin(f, refiner.proj.weight, refiner.proj.bias)[..., : refiner.cfg.proj_dim]


def _prepare_projection(refiner: ConvRefiner) -> None:
    pad = -refiner.cfg.proj_dim % 8  # the kernel's outputs are multiples of 8
    refiner.proj.weight.data = F.pad(refiner.proj.weight, (0, 0, 0, pad)).half()
    refiner.proj.bias.data = F.pad(refiner.proj.bias, (0, pad)).half()
    override(refiner, _project_features, "_project")


def _fuse_heads(refiner: ConvRefiner) -> None:
    """The warp and the overlap head as one float16 conv; the three covariance outputs feed no public result."""
    refiner.cfg = replace(refiner.cfg, confidence_dim=1)
    warp, confidence = refiner.warp_head.state_dict(), refiner.confidence_head.state_dict()
    refiner.warp_head = nn.Conv2d(refiner.hidden_dim, 3, 1)
    both = {k: torch.cat([w, confidence[k][:1]]).half() for k, w in warp.items()}
    refiner.warp_head.load_state_dict(both, assign=True)
    del refiner.confidence_head
    override(refiner, _heads, "_heads")


def _input(
    refiner: ConvRefiner, f_a: torch.Tensor, f_b: torch.Tensor, warp: torch.Tensor, emb: torch.Tensor, _: torch.Tensor
) -> torch.Tensor:
    from fastforks.kernels import romav2  # noqa: PLC0415 - needs the kernel library

    return romav2.refiner_input(f_a, f_b, warp, emb, refiner.cfg.local_corr_radius, refiner.hidden_dim)


def _heads(refiner: ConvRefiner, z: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    y = cudnn_hacc.module_conv(refiner.warp_head, z).float()
    return y[:, :2], y[:, 2:]


def _route_cnn(net: RoMaV2) -> None:
    """The VGG and the DPT head on the fused conv, each ReLU behind a conv in its pass."""
    layers = net.refiner_features.layers
    for i, m in enumerate(layers):
        if isinstance(m, nn.Conv2d):  # conv, folded BatchNorm, ReLU
            layers[i], layers[i + 2] = nn.Sequential(m, layers[i + 2]), nn.Identity()
    embedding = [m.disp_emb.half() for m in net.modules() if isinstance(m, ConvRefiner)]
    cudnn_hacc.route_convs([*layers.modules(), *net.matcher.head.modules(), *embedding])


def _kernel_correlate(
    k: CubinModule, f_a: torch.Tensor, f_b: torch.Tensor, warp: torch.Tensor, radius: int
) -> torch.Tensor:
    """Upstream `local_correlation` by `romav2_local_corr_*`: `[B, K, H, W]` (a view of BHWC) of BHWC fp32 features.

    The same fp32 operands as the portable loop, without its `(2 * radius + 1) ** 2` grid_sample passes.
    """
    from fastforks.kernels import romav2 as lib  # noqa: PLC0415 - needs the kernel library

    b, h, w, c = f_a.shape
    name = lib.LOCAL_CORR.get((c, radius))
    if name is None:
        msg = f"RoMa v2 CUDA correlation does not support {c} channels with radius {radius}"
        raise ValueError(msg)
    if f_b.shape != f_a.shape or warp.shape != (b, h, w, 2) or f_b.device != f_a.device or warp.device != f_a.device:
        msg = "RoMa v2 CUDA correlation needs matching feature and warp dimensions on one device"
        raise ValueError(msg)
    f_a, f_b, warp = (x.float().contiguous() for x in (f_a, f_b, warp))
    out = torch.empty(b, h, w, (2 * radius + 1) ** 2, dtype=torch.float32, device=f_a.device)
    if out.numel():
        grid = (-(-b * h * w // lib.PIXELS_PER_BLOCK), 1, 1)
        k.launch(name, grid, (256, 1, 1), f_a, f_b, warp, out, b, h, w, 1 / c**0.5)
    return out.permute(0, 3, 1, 2)


def _prepare_block(m: Block) -> None:
    """A refiner block (BatchNorm folded) in fp16 on our kernels; the refiner fills its input in `amp`."""
    m.half().amp = torch.float16
    cudnn_hacc.fuse_depthwise(m.conv_depthwise)
    override(m, _block)


def _block(m: Block, x: torch.Tensor) -> torch.Tensor:
    """`Block.forward`: the depthwise conv with bias and ReLU in one pass, the 1 x 1 conv as the fused GEMM."""
    y = cudnn_hacc.module_depthwise(m.conv_depthwise, x, act=conv_ops.RELU)
    proj = m.conv_pointwise
    return conv_ops.linear(y.permute(0, 2, 3, 1), proj.weight.flatten(1), proj.bias).permute(0, 3, 1, 2)


class Kernels(Portable):
    """The portable pass with the ViTs on the DINOv3 kernels, in fp16 (`vits`), and the `romav2` kernels.

    Those are the refiners' local correlation without the window tensor and, in a bf16 run, their blocks in fp16. The
    convs of a bf16 run are fused float16 ones: their features stay below 1e4.
    """

    replays = False  # no CUDA graphs
    cnn = torch.float16
    _own_vits = True

    def __init__(self, ctx: Context) -> None:
        """Build the network and bind the correlation kernel to the refiners that correlate."""
        super().__init__(ctx)
        from fastforks.kernels import romav2  # noqa: PLC0415 - needs the kernel library

        k = romav2.load(ctx.device)
        for m in self.net.modules():
            if isinstance(m, ConvRefiner) and m.cfg.local_corr_radius is not None:  # (C, r): (192, 3), (48, 1)
                m.correlate = functools.partial(_kernel_correlate, k)
        if ctx.device.type == "cuda" and ctx.dtype == "bfloat16":
            cudnn_hacc.load(ctx.device)
            _route_cnn(self.net)
            self.net.project_vgg_features = True
            override(self.net.refiner_features, _cached_features)
            for m in self.net.modules():
                if isinstance(m, ConvRefiner):
                    m.cfg = replace(m.cfg, channels_last=True)
                    _fuse_heads(m)
                    _prepare_projection(m)
                    if "refiner_sample" in k.symbols:  # else a build before it
                        override(m, _input, "_input")
                elif isinstance(m, Block):
                    _prepare_block(m)

    def match_cached(
        self,
        image1: torch.Tensor,
        image2: torch.Tensor,
        described: Described,
        cache: PairCache,
        pair: tuple[int, int],
    ) -> dict[str, torch.Tensor]:
        """Reuse projected features only for eager CUDA kernels, under the pair iterator's byte limit."""
        if not self.net.project_vgg_features or cache.limit <= 0 or hasattr(self, "_ff_eager"):
            return self.match(image1, image2, described)
        return forward(self.net, image1, image2, self.ctx.params, described, stages=(cache, pair))

    def module(self) -> torch.nn.Module:
        """No exportable module: the correlation is a kernel launch."""
        return Runner.module(self)


class MetalKernels(Portable):
    """PyTorch MPS with fused float32 local correlation in both refinement passes."""

    def __init__(self, ctx: Context) -> None:
        """Bind the Metal library to the refiners that use a correlation window."""
        super().__init__(ctx)
        from fastforks._core import mps  # noqa: PLC0415 - device-specific adaptation
        from fastforks.kernels import roma_metal  # noqa: PLC0415 - device-specific library

        mps.adapt(self.net)
        corr = functools.partial(roma_metal.correlate, roma_metal.load(ctx.device))
        for layer in self.net.modules():
            if isinstance(layer, ConvRefiner) and layer.cfg.local_corr_radius is not None:
                layer.correlate = corr

    def module(self) -> torch.nn.Module:
        """The Metal correlation launch cannot be exported as a PyTorch module."""
        return Runner.module(self)


RUNNERS = {
    "portable": Portable,
    "kernels": Kernels,
    "kernels_mps": MetalKernels,
}
