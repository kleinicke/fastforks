"""Packed-QKV flash attention and fused GEMMs for RF-DETR's windowed DINOv2 backbone, fused convs behind it."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, cast

import torch
from torch import nn

from fastforks._core.errors import KernelUnavailableError
from fastforks._core.patch import override
from fastforks._optimize.conv_ops import GELU, dwconv, linear, rsc
from fastforks.kernels import cudnn_hacc
from fastforks.kernels.flash_hacc import Flash64
from fastforks.shared.deform_attn import sampled, use_fast_sampling
from fastforks.shared.rfdetr.attention import PackedAttention
from fastforks.shared.rfdetr.build import export_path

if TYPE_CHECKING:
    from collections.abc import Sequence

LIBRARY = "flash_hacc"
HEAD_DIM = 64  # fixed: the flash kernel's head dimension


class _Attention(PackedAttention):
    """One packed projection and fp32-accumulating flash attention, preserving the upstream tuple API."""

    def __init__(self, source: Any) -> None:  # noqa: ANN401 - vendored attention module
        super().__init__(source)
        if source.attention_head_size != HEAD_DIM:
            msg = f"RF-DETR flash attention needs head dimension {HEAD_DIM}, got {source.attention_head_size}"
            raise KernelUnavailableError(LIBRARY, msg)
        self.flash = Flash64(fp16_scores=False)

    def forward(self, hidden_states: torch.Tensor, output_attentions: bool = False) -> tuple[torch.Tensor, None]:  # noqa: FBT001, FBT002 - upstream attention signature
        """Return context tokens; attention-weight output is unsupported by the pinned windowed backbone."""
        if output_attentions:
            msg = "RF-DETR flash attention does not return attention weights"
            raise KernelUnavailableError(LIBRARY, msg)
        batch, tokens, _ = hidden_states.shape
        qkv = linear(hidden_states, self.qkv.weight, self.qkv.bias).view(batch, tokens, 3, self.heads, HEAD_DIM)
        context = self.flash(*qkv.unbind(2), HEAD_DIM**-0.5)
        return context.reshape(batch, tokens, self.dim), None


def use_fast_attention(net: nn.Module) -> None:
    """Replace only the DINOv2 self-attention projections/attention, after loading the original checkpoint."""
    from .net.models.backbone.dinov2_with_windowed_attn import (  # noqa: PLC0415 - optional transformers
        Dinov2WithRegistersAttention,
    )

    count = 0
    for module in net.modules():
        if isinstance(module, Dinov2WithRegistersAttention):
            module.set_submodule("attention", _Attention(module.attention))
            count += 1
    if not count:
        msg = "RF-DETR backbone contains no supported DINOv2 attention modules"
        raise KernelUnavailableError(LIBRARY, msg)


def _block(self: Any, x: torch.Tensor) -> torch.Tensor:  # noqa: ANN401 - vendored DepthwiseConvBlock
    """`DepthwiseConvBlock.forward` in channels-last memory: fvm_conv depthwise, no layout copies around the norm."""
    y = dwconv(x, self.w_rsc, self.dwconv.bias, [1, 1], [1, 1], 0).permute(0, 2, 3, 1)
    y = linear(self.norm(y), self.pwconv1.weight, self.pwconv1.bias, act=GELU)
    if self.gamma is not None:
        y = self.gamma * y
    return y.permute(0, 3, 1, 2) + x


def use_fast_blocks(net: nn.Module) -> None:
    """Run the segmentation head's depthwise blocks (upstream: PyTorch's non-cuDNN depthwise kernel) by `_block`.

    The head returns the factors of the mask logits: the runner multiplies those of the queries it keeps.
    """
    from .net.models.heads.segmentation import (  # noqa: PLC0415 - optional transformers
        DepthwiseConvBlock,
        SegmentationHead,
    )

    for module in net.modules():
        if isinstance(module, SegmentationHead):
            module.factors = True
        elif isinstance(module, DepthwiseConvBlock) and module.dwconv.groups % 8 == 0:
            module.register_buffer("w_rsc", rsc(module.dwconv.weight), persistent=False)
            override(module, _block)


def _wide_fc2(self: nn.Linear, x: torch.Tensor) -> torch.Tensor:
    """Keep the DINOv2 feed-forward output in float32 until after its bias."""
    rows = x.reshape(-1, x.shape[-1])
    weights = self.weight.t()
    if self.bias is None:
        y = torch.mm(rows, weights, out_dtype=torch.float32)
    else:
        y = torch.addmm(self.bias, rows, weights, out_dtype=torch.float32)
    return y.reshape(*x.shape[:-1], self.out_features).to(x.dtype)


def _layer(
    self: Any,  # noqa: ANN401 - vendored WindowedDinov2WithRegistersLayer
    x: torch.Tensor,
    output_attentions: bool = False,  # noqa: FBT001, FBT002 - upstream signature
    run_full_attention: bool = False,  # noqa: FBT001, FBT002
) -> tuple[torch.Tensor]:
    """The layer's forward with the residuals and GELU in the GEMMs, whose weights hold the LayerScale."""
    y, windows = self.norm1(x), self.num_windows**2 if run_full_attention else 1
    y = self.attention.attention(y.view(x.shape[0] // windows, -1, x.shape[2]), output_attentions)[0].view(x.shape)
    out, fc1, fc2 = self.attention.output.dense, self.mlp.fc1, self.mlp.fc2
    x = linear(y, out.weight, out.bias, res=x)
    y = linear(self.norm2(x), fc1.weight, fc1.bias, act=GELU)
    return (linear(y, fc2.weight, fc2.bias, res=x),)


def use_fast_layers(net: nn.Module) -> None:
    """Fused GEMMs for the DINOv2 layers (after `use_fast_attention`), the projector's convs, the decoder's sampling."""
    from .net.models.backbone.dinov2_with_windowed_attn import (  # noqa: PLC0415 - optional transformers
        Dinov2WithRegistersMLP,
        WindowedDinov2WithRegistersLayer,
    )
    from .net.models.backbone.projector import ConvX, MultiScaleProjector  # noqa: PLC0415 - optional transformers

    for module in net.modules():
        if isinstance(module, WindowedDinov2WithRegistersLayer) and isinstance(module.mlp, Dinov2WithRegistersMLP):
            mlp, attention = cast("Any", module.mlp), cast("Any", module.attention)
            for layer, scale in ((attention.output.dense, module.layer_scale1), (mlp.fc2, module.layer_scale2)):
                gamma = scale.lambda1.data.float()
                layer.weight.data = (layer.weight.data.float() * gamma[:, None]).to(layer.weight.dtype)
                layer.bias.data = (layer.bias.data.float() * gamma).to(layer.bias.dtype)
            override(module, _layer)
        elif isinstance(module, MultiScaleProjector):
            for conv in module.modules():
                if isinstance(conv, ConvX):
                    conv.channels_last = True
            cudnn_hacc.route_convs(module.modules())
    use_fast_sampling(net, _ms_deform_attn)


def _ms_deform_attn(  # noqa: PLR0913, PLR0917 - upstream signature
    self: Any,  # noqa: ANN401 - vendored MSDeformAttn
    query: torch.Tensor,
    reference_points: torch.Tensor,
    input_flatten: torch.Tensor,
    input_spatial_shapes: torch.Tensor,  # noqa: ARG001
    input_level_start_index: torch.Tensor | None,  # noqa: ARG001
    input_padding_mask: torch.Tensor | None = None,  # noqa: ARG001 - none on the export path
    input_spatial_shapes_hw: Sequence[tuple[int, int]] = (),
) -> torch.Tensor:
    return sampled(self, query, reference_points, input_flatten, input_spatial_shapes_hw)


def prepare_graph(net: Any) -> None:  # noqa: ANN401 - lazy vendored LWDETR API
    """Select the authors' graph-safe inference path without bound-method reference cycles."""
    net.transformer.enable_cuda_graph_capture()
    export_path(net)
