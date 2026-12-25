"""OMNI-DC runners: weights -> network and the portable / kernels forward passes.

Both follow upstream `OGNIDC.forward` with the released demo configuration: the ImageNet-normalised image and the
sparse depth are zero-padded below and on the right to at least 32 and a multiple of 16 (the image in normalised space,
i.e. with the ImageNet mean) and the output is cropped back. Missing depth (0, negative, NaN, inf) enters as 0.
The conjugate-gradient solve runs in float32 in chunks of steps with one host sync each (upstream syncs every step); it
returns the same iterate as upstream's loop.
"""

from __future__ import annotations

import threading
from typing import TYPE_CHECKING, cast

import torch
import torch.nn.functional as F

from fastforks._core.half import pure_half
from fastforks._core.mlx_cast import keep_float32, to_float32
from fastforks._core.patch import override
from fastforks._core.preprocess import IMAGENET_MEAN
from fastforks._core.tracing import in_onnx_export
from fastforks._core.upload import device_tensor
from fastforks._optimize.conv_ops import RELU
from fastforks.depth._runner import Forward, Runner, scale
from fastforks.kernels import cudnn_hacc, omni_cg
from fastforks.kernels.cudnn_hacc import module_conv
from fastforks.kernels.dpt_fused import load as load_dpt_fused
from fastforks.shared import mlx_wrap
from fastforks.shared.cuda_graphs import (
    CAPTURE_LOCK,
    capture_stream,
    empty_graph_cache,
    free_captured,
    graph_replay_allowed,
)
from fastforks.shared.depth_anything_v2 import fold_layer_scale, sdpa_attention
from fastforks.shared.depth_anything_v2.fused import FusedHead, FusedViT

from .net import (
    MULTIPLE,
    NUM,
    PROP,
    Backbone,
    Block,
    CBAMBlock,
    CGState,
    OmniDCNet,
    PatchEmbed,
    ResBlock,
    _cat,
    mono_size,
    quantile_normalise,
    solve,
    sparse_inputs,
    system,
)
from .params import Params

if TYPE_CHECKING:
    from collections.abc import Callable

    from fastforks.depth._runner import Context

_LAYERS = (4, 11, 17, 23)  # fixed: Depth Anything V2 Large's intermediate layers
_CBAM_BAND_ROWS = 192  # fixed: CBAM convolution band height for large CUDA inputs (memory bound, not numerics)
_CBAM_MIN_ROWS, _CBAM_MIN_PIXELS = 800, 900_000
_GUIDE_MIN_PIXELS = 750_000  # fixed: below this, the full-image head's working set is smaller
_GUIDE_TILE_BYTES = 96 << 20  # fixed: target bytes of one two-branch head input stripe


def _banded_guidance(net: Backbone, rgb: torch.Tensor, depth: torch.Tensor) -> tuple[torch.Tensor, ...]:
    """Assemble the full-resolution guidance heads' inputs a stripe at a time."""
    b, _, h, w = rgb.shape
    if b * h * w < _GUIDE_MIN_PIXELS:
        return Backbone.forward(net, rgb, depth)
    fe1, fe2, fd2, fd4, fe4 = net.decoder_features(rgb, depth)
    if fd2.shape[-2:] != fe2.shape[-2:]:
        fd2 = F.interpolate(fd2, fe2.shape[-2:], mode="bilinear", align_corners=True)
    guide = fe1.new_empty((b, NUM * PROP, h, w))
    confidence = fe1.new_empty((b, 1, h, w))
    rows = max(1, _GUIDE_TILE_BYTES // (b * (fd2.shape[1] + fe2.shape[1]) * fe2.element_size() * w))
    for start in range(0, h, rows):
        end = min(start + rows, h)
        # Each head has two padded 3 x 3 convolutions, giving a two-row input radius.
        lo, hi = max(start - 2, 0), min(end + 2, h)
        f2 = torch.cat((fd2[..., lo:hi, :], fe2[..., lo:hi, :]), 1)
        f1 = fe1[..., lo:hi, :]
        gd = net.gd_dec0(torch.cat((net.gd_dec1(f2), f1), 1))
        cf = net.cf_dec0(torch.cat((net.cf_dec1(f2), f1), 1))
        guide[..., start:end, :].copy_(gd[..., start - lo : end - lo, :])
        confidence[..., start:end, :].copy_(cf[..., start - lo : end - lo, :])
        del f2, f1, gd, cf
    del fe1, fe2, fd2
    f4 = _cat(fd4, fe4)
    return guide, confidence, net.ctx_dec0(net.ctx_dec1(f4)), net.cfi_dec0(net.cfi_dec1(f4))


def _graph_solve(cg: GraphCG, d: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    cg.d.copy_(d)
    cg.b.copy_(b)
    return cg.run().clone()


def _banded(convs: Callable[[torch.Tensor], torch.Tensor], x: torch.Tensor) -> torch.Tensor:
    """`convs(x)`, two padded 3 x 3 convs; in bands on large maps, to bound their full-size buffers."""
    h, w = x.shape[-2:]
    if h < _CBAM_MIN_ROWS or h * w < _CBAM_MIN_PIXELS:
        return convs(x)
    out = torch.empty_like(x)
    for top in range(0, h, _CBAM_BAND_ROWS):
        bottom = min(top + _CBAM_BAND_ROWS, h)
        lo, hi = max(0, top - 2), min(h, bottom + 2)
        out[..., top:bottom, :].copy_(convs(x[..., lo:hi, :])[..., top - lo : bottom - lo, :])
    return out


def _decoder_cbam(block: CBAMBlock, x: torch.Tensor) -> torch.Tensor:
    """`CBAMBlock.forward`, its convs in bands."""
    if (
        not x.is_cuda
        or torch.is_grad_enabled()
        or torch.compiler.is_compiling()
        or torch.jit.is_tracing()
        or in_onnx_export()
    ):
        return CBAMBlock.forward(block, x)
    out = _banded(lambda x: block.conv2(F.relu(block.conv1(x))), x)
    out = block.ca(out) * out
    out = block.sa(out) * out
    return F.relu(out + x)


def _patch_embed_float(embed: PatchEmbed, x: torch.Tensor) -> tuple[torch.Tensor, int, int]:
    return PatchEmbed.forward(embed, x.float())


def _half_cnn(net: Backbone) -> None:
    """Channels-last backbone; its full- and half-resolution CNN parts in float16, the PVT stages float32.

    The stem, the ResNet stages, the last decoder stage and the guidance / DySPN confidence heads stay below 1e3 (max
    |activation| on Middlebury and NYUv2 images: range_probe.log); the PVT stages and the decoders they feed reach 3e7.
    """
    net.to(memory_format=torch.channels_last)
    for m in (net.conv1_rgb, net.conv1_dep, net.conv1, net.former.embed_layer1, net.former.embed_layer2, net.dec2):
        pure_half(m)
    for m in (net.gd_dec1, net.gd_dec0, net.cf_dec1, net.cf_dec0):
        pure_half(m)
    override(net.former.get_submodule("patch_embed1"), _patch_embed_float)


_SCALES = {128: 2.0**-6, 320: 2.0**-12}  # fixed: by the PVT stage's width; features up to 9e4 and 2e7 (64, 512: 820)


def _cbam(block: CBAMBlock, x: torch.Tensor, scale: float = 1.0) -> torch.Tensor:
    """`CBAMBlock.forward` in float16, on `scale` times the features (`_prepare_pvt` divided conv1's weights by it)."""
    x = x.half()
    y = _banded(lambda x: module_conv(block.conv2, module_conv(block.conv1, x, act=RELU)), x)
    y = block.ca(y) * y
    return torch.addcmul(x, y, block.sa(y), value=scale).relu_()


def _block(block: Block, x: torch.Tensor, h: int, w: int) -> torch.Tensor:
    """`Block.forward`: float32 tokens, the branches behind the norms and the convs in float16."""
    b, _, c = x.shape
    scale = _SCALES.get(c, 1.0)

    def image(x: torch.Tensor) -> torch.Tensor:
        return (x * scale).half().view(b, h, w, c).permute(0, 3, 1, 2)

    branch = _cbam(block.resblock, image(x), scale)
    x = x + block.attn(block.norm1(x), h, w)
    x = x + block.mlp(block.norm2(x))
    return module_conv(block.concat_conv, torch.cat([image(x), branch], 1)).float().div_(scale)


def _patch_embed(embed: PatchEmbed, x: torch.Tensor) -> tuple[torch.Tensor, int, int]:
    x = module_conv(embed.proj, x).float()
    h, w = x.shape[-2:]
    return embed.norm(x.flatten(2).transpose(1, 2)), h, w


def _prepare_pvt(former: torch.nn.Module) -> None:
    """Keep the PVT's residual stream in float32 (up to 2e7), its normalized branches and its convs in float16."""
    for module in former.modules():
        if isinstance(module, Block):
            # Both branches follow FP32 LayerNorm. Adding their output to the FP32 stream promotes the sum.
            pure_half(module.attn)
            pure_half(module.mlp)
            module.resblock.conv1.weight.data /= _SCALES.get(module.concat_conv.out_channels, 1.0)
            module.resblock.half()
            module.concat_conv.half()
            override(module, _block)
        elif isinstance(module, ResBlock):
            override(module, cudnn_hacc.resnet_block)


def _half_kernels(net: Backbone) -> None:
    """`_half_cnn` and the other convs in float16; the PVT's tokens and the transposed convs stay float32."""
    _half_cnn(net)
    _prepare_pvt(net.former)
    embed = cast("PatchEmbed", net.former.get_submodule("patch_embed1"))
    embed.proj.half()
    override(embed, _patch_embed)
    for m in (net.ctx_dec1, net.ctx_dec0, net.cfi_dec1, net.cfi_dec0):  # behind the first PVT stage: below 1e3
        pure_half(m)
    for stage in (net.dec6, net.dec5, net.dec4, net.dec3, net.dec2):
        stage[1].half()
        override(stage[1], _cbam)
    cudnn_hacc.route_convs(net.modules(), exact=True)


def _net(ctx: Context) -> OmniDCNet:
    with ctx.checkpoint_build() as apply_state:
        net = OmniDCNet()
        apply_state(net, net.checkpoint_keys(ctx.state_dict()))
    net.eval()
    net.fold_bn()
    override(net.backbone.dec2[1], _decoder_cbam)
    return net


def _placed(d: torch.Tensor, h: int, w: int) -> torch.Tensor:
    """Depth `[B, 1, hp, wp]` (0: missing) of another size -> `[B, 1, h, w]`: each sample at the pixel under its centre.

    The network takes sparse points as measured. A nearest resize would drop points of a larger map and repeat those of
    a smaller one over whole blocks (iBims-1 with a 192 x 256 prompt: AbsRel 0.025, placed 0.005). Where several
    samples meet, the nearest surface stays.
    """
    b, _, hp, wp = d.shape
    rows, cols = ((2 * torch.arange(n, device=d.device) + 1) * m // (2 * n) for n, m in ((hp, h), (wp, w)))
    index = (rows[:, None] * w + cols).flatten().expand(b, -1)
    out = d.new_full((b, h * w), torch.inf)
    out.scatter_reduce_(1, index, torch.where(d > 0, d, torch.inf).flatten(1), "amin")
    return torch.where(out.isfinite(), out, 0).view(b, 1, h, w)


def prepare(image: torch.Tensor, prompt: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Image `[B, 3, H, W]` and depth `[B, 1, h, w]` -> both padded to at least 32 and a multiple of 16."""
    h, w = image.shape[-2:]
    d = prompt.float()
    d = torch.where(torch.isfinite(d) & (d > 0), d, 0)
    if tuple(d.shape[-2:]) != (h, w):
        d = _placed(d, h, w)
    # The first PVT attention stage applies an 8x8 reduction after a 4x downsample.
    # Pad small inputs to 32 as well as to the network's normal alignment.
    pads = (
        0,
        max(32, (w + MULTIPLE - 1) // MULTIPLE * MULTIPLE) - w,
        0,
        max(32, (h + MULTIPLE - 1) // MULTIPLE * MULTIPLE) - h,
    )
    if any(pads):
        mean = device_tensor(IMAGENET_MEAN, device=image.device, dtype=image.dtype).view(1, 3, 1, 1)
        image = F.pad(image - mean, pads) + mean
        d = F.pad(d, pads)
    return image, d


def _forward(
    net: OmniDCNet,
    x: torch.Tensor,
    dep: torch.Tensor,
    dav2: torch.Tensor,
) -> torch.Tensor:
    """Normalised padded image, padded sparse depth, Depth Anything V2 map -> depth `[B, 1, H, W]` (float32)."""
    net_in, small, mask = sparse_inputs(dep)
    guide, conf_spn, context, conf_in = net.backbone(x, torch.cat([net_in, dav2], 1))
    grad, up = net.update_block(context)
    d, b = system(grad.float(), small, mask, conf_in.float())
    log_depth = solve(d, b)
    depth = torch.exp(net.upsample(log_depth, up))
    return net.spn(depth, guide, dep, conf_spn)


class Portable(Runner):
    """Plain PyTorch with fused SDPA attention; BatchNorms folded. float32, or on CUDA fp16 networks without autocast.

    In fp16 the RGB-D backbone's PVT stages and the decoders they feed (their features exceed the fp16 range;
    upstream's fp16 autocast overflows there; on CUDA the rest of the backbone runs fp16, elsewhere all of it fp32),
    the convex upsampling, the DySPN propagation and the conjugate-gradient solve stay float32, as does the Depth
    Anything V2 head's last conv.
    """

    dtypes = ("float32", "float16")
    Params = Params
    batch = None
    prompt_depth = "required"
    prompt_sparse = True
    prompt_scale = True

    def __init__(self, ctx: Context) -> None:
        """Build the network."""
        super().__init__(ctx)
        net = _net(ctx).to(ctx.device)
        sdpa_attention(net.depth_module.pretrained)
        fold_layer_scale(net.depth_module.pretrained)
        if ctx.dtype == "float16":
            head = net.depth_module.depth_head
            pure_half(net.depth_module, fp32=[head.scratch.output_conv2[2]])
            pure_half(net.update_block)
            if torch.device(ctx.device).type == "cuda":
                _half_cnn(net.backbone)
            net.prop_layer.float()
        elif mlx_wrap.twin_dtype() == "float16":  # the twin of a float16 MLX replay: the same conv stays float32
            keep_float32(net.depth_module.depth_head.scratch.output_conv2[2])
        self.net = net

    def _run(self, image: torch.Tensor, prompt: torch.Tensor) -> torch.Tensor:
        h, w = image.shape[-2:]
        x, dep = prepare(image, prompt)
        x = scale(x, self.ctx.io)
        return self._graph(x, dep)[:, 0, :h, :w]

    def _graph(self, x: torch.Tensor, dep: torch.Tensor) -> torch.Tensor:
        """The network on the prepared image and sparse depth."""
        return _forward(self.net, x, dep, self.net.mono(x))

    def _pre(self, x: torch.Tensor, dep: torch.Tensor) -> tuple[torch.Tensor, ...]:
        """The network before the linear solve: the normal equations `(d, b)` and what the final steps need."""
        guide, conf_spn, context, conf_in = self._backbone(x, dep, self._mono(x))
        d, b, up = self._update(context, dep, conf_in)
        return d, b, up, guide, conf_spn

    def _mono(self, x: torch.Tensor) -> torch.Tensor:
        """The Depth Anything V2 map."""
        return self.net.mono(x)

    def _backbone(self, x: torch.Tensor, dep: torch.Tensor, dav2: torch.Tensor) -> tuple[torch.Tensor, ...]:
        """The RGB-D backbone (its PVT stages float32 in a float16 run: their features reach ~1e7)."""
        net_in, _, _ = sparse_inputs(dep)
        return self.net.backbone(x, torch.cat([net_in, dav2], 1))

    def _update(self, context: torch.Tensor, dep: torch.Tensor, conf_in: torch.Tensor) -> tuple[torch.Tensor, ...]:
        """The update block and the normal equations `(d, b)` of the linear solve."""
        _, small, mask = sparse_inputs(dep)
        grad, up = self.net.update_block(context)
        d, b = system(to_float32(grad), small, mask, to_float32(conf_in))
        return d.float(), b.float(), up

    def _post(
        self, log_depth: torch.Tensor, up: torch.Tensor, guide: torch.Tensor, dep: torch.Tensor, conf_spn: torch.Tensor
    ) -> torch.Tensor:
        """Convex upsampling and the propagation after the linear solve."""
        depth = torch.exp(self.net.upsample(log_depth, up))
        return self.net.spn(depth, guide, dep, conf_spn)

    def __call__(  # ty: ignore[invalid-method-override]
        self,
        image: torch.Tensor,
        _intrinsics: torch.Tensor | None,
        prompt_depth: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        """Metric depth `[B, H, W]` of a batch and its sparse depth maps `[B, 1, H, W]` (0 / NaN: missing)."""
        return {"depth": self._run(image, prompt_depth)}

    def module(self) -> torch.nn.Module:
        """The network with its input handling: `([B, 3, H, W] in [0, 1], depth [B, 1, H, W])` -> depth `[B, H, W]`."""
        return Forward(self.net, lambda _net, image, prompt: self._run(image, prompt))


class _KernelCG(CGState):
    """The kernel-based CG solver, with one host check per chunk."""

    @staticmethod
    def normal(p: torch.Tensor, d: torch.Tensor) -> torch.Tensor:
        """Apply the same three-scale FP32 operator in eager execution and graph replay."""
        return omni_cg.apply(p, d)

    CHUNK = 32  # eager steps between convergence checks

    def _advance(self) -> None:
        for _ in range(self.CHUNK):
            self.step()

    def run(self) -> torch.Tensor:
        """Solve for the current `d` and `b`, returning the state buffer."""
        self.reset()
        while True:
            self._advance()
            if bool(self.done):
                return self.x


class GraphCG(_KernelCG):
    """Replay CG chunks from a CUDA graph of the repeated solve shape."""

    CHUNK = 16  # shorter capture with the same convergence conditions

    def __init__(self, d: torch.Tensor, b: torch.Tensor) -> None:
        """Allocate the state for `b`'s shape and capture the graph."""
        super().__init__(d.clone(), b.clone())
        with torch.cuda.device(d.device), CAPTURE_LOCK:
            main = torch.cuda.current_stream()
            side = capture_stream(d.device)
            side.wait_stream(main)
            with torch.cuda.stream(side):
                for _ in range(3):
                    self.step()
                self.graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(self.graph, stream=side):
                    try:
                        super()._advance()
                    except BaseException as e:
                        free_captured(e)  # before the capture ends (cudaMallocAsync would abort later)
                        raise
            main.wait_stream(side)

    def _advance(self) -> None:
        self.graph.replay()


class Kernels(Runner):
    """dpt_fused kernels for Depth Anything V2 Large (fused-epilogue GEMMs, flash attention, NHWC fp16 DPT head).

    The RGB-D backbone runs on fused float16 convs, but for the PVT's token stream and the transposed convs. The
    conjugate-gradient solve is float32 replayed as CUDA graphs of 16 steps. The input resize for Depth Anything V2 is
    PyTorch's (bicubic, align_corners, as upstream), so the kernels' patch resize is the identity.
    """

    batch = None
    Params = Params
    prompt_depth = "required"
    prompt_sparse = True
    prompt_scale = True

    def __init__(self, ctx: Context) -> None:
        """Build the network on the CPU, convert it, move it to the device."""
        super().__init__(ctx)
        dev = ctx.device
        omni_cg.load(dev)
        cudnn_hacc.load(dev)
        k = load_dpt_fused(dev)  # before the weights: a kernel build / load failure costs no weight load
        net = _net(ctx)
        self.vit = FusedViT(net.depth_module.pretrained, dev, k)
        self.head = FusedHead(net.depth_module.depth_head, dev, k)
        del net.depth_module
        net.to(dev)
        override(net.backbone, _banded_guidance)
        for m in net.backbone.modules():
            if isinstance(m, torch.nn.ReLU):
                m.inplace = True
        pure_half(net.update_block)
        _half_kernels(net.backbone)
        net.prop_layer.half()
        cudnn_hacc.route_convs([*net.update_block.modules(), *net.prop_layer.modules()])
        self.net = net
        self.cg: GraphCG | None = None
        self._cg_seen: torch.Size | None = None
        self._cg_lock = threading.Lock()
        self._cg_done = torch.cuda.Event()

    def _solve(self, d: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        """Keep one shape's graph and order its static buffers across CUDA streams."""
        if not self.ctx.params.cuda_graphs or not graph_replay_allowed():
            return _KernelCG(d, b).run()
        with self._cg_lock:
            if self.cg is not None:
                if self.cg.b.shape == b.shape:
                    torch.cuda.current_stream(b.device).wait_event(self._cg_done)
                else:
                    self._cg_done.synchronize()
                    self.cg = None
                    empty_graph_cache(b.device, released=True)
            if self.cg is None:
                if self._cg_seen != b.shape:
                    self._cg_seen = b.shape
                    return _KernelCG(d, b).run()
                self.cg = GraphCG(d, b)
            try:
                return _graph_solve(self.cg, d, b)
            finally:
                self._cg_done.record(torch.cuda.current_stream(b.device))

    def release_graphs(self) -> None:
        """Release the captured solver and its static tensors."""
        with self._cg_lock:
            self._cg_seen = None
            if self.cg is not None:
                self._cg_done.synchronize()
                self.cg = None
                empty_graph_cache(self.ctx.device, released=True)

    def _mono(self, image01: torch.Tensor) -> torch.Tensor:
        h, w = image01.shape[-2:]
        size = mono_size(h, w)
        x = F.interpolate(image01, size, mode="bicubic", align_corners=True)
        feats = self.vit.features(x, size, _LAYERS)
        d = self.head(feats, size[0] // 14, size[1] // 14)[:, None]
        return quantile_normalise(F.interpolate(d, (h, w), mode="bilinear", align_corners=True))

    @torch.inference_mode()
    def __call__(  # ty: ignore[invalid-method-override]
        self,
        image: torch.Tensor,
        _intrinsics: torch.Tensor | None,
        prompt_depth: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        """Metric depth `[B, H, W]` of a batch and its sparse depth maps `[B, 1, H, W]` (0 / NaN: missing)."""
        h, w = image.shape[-2:]
        with torch.autocast("cuda", enabled=False):
            x01, dep = prepare(image.float(), prompt_depth)
            dav2 = self._mono(x01)
            x = scale(x01, self.ctx.io)
            net = self.net
            net_in, small, mask = sparse_inputs(dep)
            cl = torch.channels_last
            rgbd = torch.cat([net_in, dav2], 1).contiguous(memory_format=cl)
            guide, conf_spn, context, conf_in = net.backbone(x.contiguous(memory_format=cl), rgbd)
            grad, up = net.update_block(context)
            d, b = system(grad.float(), small, mask, conf_in.float())
            log_depth = self._solve(d, b)
            depth = torch.exp(net.upsample(log_depth, up))
            offsets = net.prop_layer.conv_offset_aff(guide).float()
            del guide
            carry = torch.sigmoid(conf_spn.float()) * dep.sign()
            out = omni_cg.propagate(depth, offsets, 1 - carry, carry * dep)
        return {"depth": out[:, 0, :h, :w]}


class _Mlx(
    mlx_wrap.port(  # ty: ignore[unsupported-base]
        Portable,
        attrs=(),
        methods=("_mono", "_backbone", "_update", "_post"),
        fp32_methods=("_backbone", "_post"),
        fp32_inputs=("dep", "conf_in"),
        prune=True,
    )
):
    """Apple MLX: the network before and after the linear solve; the conjugate-gradient solve stays PyTorch (CPU).

    As in the portable float16 run, the RGB-D backbone stays float32 (its PVT features overflow float16), and so do
    the normal equations, the convex upsampling and the propagation.
    """

    def _graph(self, x: torch.Tensor, dep: torch.Tensor) -> torch.Tensor:
        d, b, up, guide, conf_spn = self._pre(x, dep)
        return self._post(solve(d, b), up, guide, dep, conf_spn)


RUNNERS = {
    "portable": Portable,
    "kernels": Kernels,
}
GRAPH_RUNNERS = {  # `FASTFORKS_MLX_GRAPH=1`: the exported-graph translation the hand port replaced
    "portable_mlx": _Mlx,
    "kernels_mlx": _Mlx,
}
