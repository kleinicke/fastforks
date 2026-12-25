"""SegNeXt runner: the vendored network (`net.py`) with the mmsegmentation ADE20K checkpoints.

Test-time protocol of the configs (mmseg `test_pipeline`, `SegDataPreProcessor` with `size_divisor=32`,
`EncoderDecoder.whole_inference`, `postprocess_result`): resize keeping the aspect ratio to fit `2048 x 512`
(bilinear), ImageNet normalisation, zero padding on the right and bottom to multiples of 32, one forward pass, logits
(1/8 resolution) resized bilinearly to the padded size, the padding cut off, then resized to the image size.

`portable` runs the folded network (`net.fold`) as plain PyTorch, fp16 channels-last on CUDA with the depthwise strip
convs in NCHW (PyTorch's native kernel). `kernels` runs every depthwise conv as one direct NHWC kernel (`fvm_conv`, the
MLP's 3x3 with its GELU), the other convs on `cudnn_hacc` with their GELUs and residuals fused, each GroupNorm of the
head with its ReLU in one pass (`group_norm_act`), the logits resize as one `seg_up` pass, and replays a CUDA graph per
repeated network input shape. On Apple MLX both modes are `mlx_net`: the folded network written in `mlx.core`
operations, its depthwise convs as Metal kernels.

One deviation from upstream: the head's matrix factorisation starts from fixed bases (`net.Hamburger`), so the same
image always gives the same logits; upstream draws random ones on every call.
"""

from __future__ import annotations

import sys
from typing import TYPE_CHECKING, Any

import torch
import torch.nn.functional as F

from fastforks._core.checkpoint import load_strict
from fastforks._core.half import tf32_matmul
from fastforks._core.patch import override
from fastforks._optimize import ops as fvm
from fastforks.kernels import cudnn_hacc, fvm_conv, group_silu
from fastforks.segmentation._runner import Forward, Runner, scale
from fastforks.segmentation.models.segnext import net as sn
from fastforks.shared import mlx_wrap
from fastforks.shared.cuda_graphs import SmallShapeGraphs
from fastforks.shared.group_norm import group_norm_act
from fastforks.shared.seginfer import resize, target_size, upsample, upsample_argmax

from .params import Params

if TYPE_CHECKING:
    from fastforks.segmentation._runner import Context

_DIVISOR = 32  # fixed: the configs' `test_cfg=dict(size_divisor=32)`
_CL = torch.channels_last
# CUDA graphs (kernels): the eager forward (~15 launches per block) is host-bound on Windows up to the largest network
# input the 2048 x 512 resize gives (MSCAN-T 1024x2048 image -> 512x1024: 13.8 -> 5.9 ms, MSCAN-L 30.2 -> 19.2 ms)
_GRAPH_PIXELS = 512 * 2048  # fixed: batch x network H x W
_GRAPHS = 2  # fixed: graph cache policy


def network(ctx: Context) -> sn.EncoderDecoder:
    """The variant's network with its checkpoint (CPU, float32, eval), BatchNorms and layer scales folded.

    Raises:
        CheckpointMismatchError: Any missing, unexpected or reshaped tensor.
    """
    model = sn.build(ctx.params.arch)
    load_strict(model, ctx.state_dict(0, key="state_dict", strip=""), f"{ctx.variant.ref} checkpoint")
    sn.fold(model)
    return model.eval().requires_grad_(requires_grad=False)


class Portable(Runner):
    """Plain PyTorch: float32, or fp16 channels-last on CUDA."""

    dtypes = ("float32", "float16")
    batch = None
    Params = Params
    fused = False  # kernels: logits resize and argmax by `seg_up`

    def __init__(self, ctx: Context) -> None:
        """Build the network."""
        super().__init__(ctx)
        self.net = network(ctx).to(ctx.device, ctx.torch_dtype)
        if ctx.device.type == "cuda":
            self.net = self.net.to(memory_format=torch.channels_last)
            for m in self.net.modules():  # strip-conv weights `[C, 1, 1, k]` / `[C, 1, k, 1]` back to NCHW strides:
                if isinstance(m, torch.nn.Conv2d) and m.groups > 1 and m.kernel_size[0] != m.kernel_size[1]:
                    m.weight.data = m.weight.data.clone(memory_format=torch.contiguous_format)  # (ambiguous for 1-sized
                    # dims; a channels-last tag would route the NCHW strip convs back to cuDNN's grouped conv)

    def _scores(self, image: torch.Tensor) -> tuple[torch.Tensor, tuple[tuple[int, int], ...], tuple[int, int]]:
        """Logits at 1/8 of the padded size, their resize steps (padded, image size) and the part without padding."""
        size = target_size(*image.shape[-2:], self.ctx.params.resize)
        x = scale(resize(image, size), self.ctx.io)
        x = F.pad(x, (0, -size[1] % _DIVISOR, 0, -size[0] % _DIVISOR))
        if x.is_cuda:
            x = x.contiguous(memory_format=_CL)
        s = self._forward(x.to(self._input_dtype()))
        if not self.fused:  # PyTorch's bilinear resize of 150 classes is 2-3x faster in NCHW
            s = s.contiguous()
        return s, ((x.shape[-2], x.shape[-1]), (image.shape[-2], image.shape[-1])), size

    def _input_dtype(self) -> torch.dtype:
        return next(self.net.parameters()).dtype

    def _forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)

    def _run(self, image: torch.Tensor) -> torch.Tensor:
        s, sizes, part = self._scores(image)
        return upsample(s, sizes, part=part, fused=self.fused)

    def __call__(self, image: torch.Tensor) -> dict[str, torch.Tensor]:
        """Logits `[B, 150, H, W]` of a batch."""
        return {"logits": self._run(image)}

    def labels(self, image: torch.Tensor) -> torch.Tensor:
        """Labels `[B, H, W]` of a batch: the argmax of the logits, class chunk by chunk (no full-size logits)."""
        s, sizes, part = self._scores(image)
        return upsample_argmax(s, sizes, part=part, fused=self.fused)

    def module(self) -> torch.nn.Module:
        """The network with its input handling: `[B, 3, H, W]` in `[0, 1]` -> logits `[B, 150, H, W]`."""
        return Forward(self.net.eval(), lambda _net, image: self._run(image))


# ------------------------------------------------------------------------------------------------ kernels forwards
_Mod = Any  # modules with the derived buffers `_dw` / `_bias32` (set by `_prepare_kernels`)


def _dw(conv: _Mod, x: torch.Tensor, *, act: int = 0) -> torch.Tensor:
    """`act(dwconv(x))`, bias included, as one kernel (fp16 NHWC, fp32 accumulation)."""
    return fvm.dwconv(x, conv._dw, None, (1, 1), conv.padding, act, shift=conv._bias32)  # noqa: SLF001


def _attention(self: sn.MSCAAttention, x: torch.Tensor) -> torch.Tensor:
    a = _dw(self.conv0, x)
    a0 = _dw(self.conv0_2, _dw(self.conv0_1, a))
    a1 = _dw(self.conv1_2, _dw(self.conv1_1, a))
    a2 = _dw(self.conv2_2, _dw(self.conv2_1, a))
    return self.conv3(a.add_(a0).add_(a1).add_(a2)) * x


def _spatial(self: sn.MSCASpatialAttention, x: torch.Tensor) -> torch.Tensor:
    y = self.spatial_gating_unit(cudnn_hacc.module_conv(self.proj_1, x, act=fvm.GELU))
    if self.res_scale is None:
        return cudnn_hacc.module_conv(self.proj_2, y, res=x)
    return torch.addcmul(self.proj_2(y), x, self.res_scale)


def _mlp(self: sn.Mlp, x: torch.Tensor) -> torch.Tensor:
    return self.fc2(_dw(self.dwconv, self.fc1(x), act=fvm.GELU))


def _conv_module(self: sn.ConvModule, x: torch.Tensor, res: torch.Tensor | None = None) -> torch.Tensor:
    if not self.norm:
        return cudnn_hacc.module_conv(self.conv, x, act=fvm.RELU)
    return group_norm_act(self.gn, self.conv(x), fvm.RELU, res)


def _prepare_kernels(net: sn.EncoderDecoder, device: torch.device) -> None:
    """Route the blocks' depthwise convs through `fvm_conv`, all others through `cudnn_hacc`, the head's GroupNorms.

    Raises:
        KernelUnavailableError: A library has no binary for this GPU / driver.
    """
    fvm_conv.load(device)
    cudnn_hacc.load(device)
    group_silu.load(device)
    cudnn_hacc.route_convs(net.modules())
    for m in net.decode_head.modules():
        if isinstance(m, sn.ConvModule):
            override(m, _conv_module)
        elif isinstance(m, torch.nn.GroupNorm):
            m.float()
    for m in net.backbone.modules():
        if isinstance(m, torch.nn.Conv2d) and m.groups == m.in_channels and m.in_channels % 8 == 0:
            conv: _Mod = m
            conv._dw = fvm.rsc(m.weight)  # noqa: SLF001
            conv._bias32 = None if m.bias is None else m.bias.detach().float().contiguous()  # noqa: SLF001
        if isinstance(m, sn.MSCAAttention):
            override(m, _attention)
        elif isinstance(m, sn.MSCASpatialAttention):
            override(m, _spatial)
        elif isinstance(m, sn.Mlp):
            override(m, _mlp)


class Kernels(Portable):
    """Depthwise convs as direct NHWC kernels, the others fused (`cudnn_hacc`), fused upsampling, CUDA graphs."""

    fused = True

    def __init__(self, ctx: Context) -> None:  # noqa: D107 - see Portable
        Runner.__init__(self, ctx)
        self.net = network(ctx).to(ctx.device, torch.float16).to(memory_format=_CL)
        _prepare_kernels(self.net, ctx.device)
        self._graphs = SmallShapeGraphs(
            self._eager, pixels=_GRAPH_PIXELS, graphs=_GRAPHS, capture_warmup=sys.platform != "linux"
        )

    @tf32_matmul()  # the NMF's products on the tensor cores, still float32 sums
    def _eager(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)

    def _forward(self, x: torch.Tensor) -> torch.Tensor:
        return self._graphs(x)

    def release_graphs(self) -> None:
        """Free the CUDA graphs and their memory pool."""
        self._graphs.release()

    module = Runner.module


RUNNERS = {"portable": Portable, "kernels": Kernels}
# FASTFORKS_MLX_GRAPH=1 (diagnostics, tools/mlx_core_ab.py): the exported-graph port the hand-written network replaced
GRAPH_RUNNERS = {"portable_mlx": mlx_wrap.port(Portable), "kernels_mlx": mlx_wrap.port(Portable)}
