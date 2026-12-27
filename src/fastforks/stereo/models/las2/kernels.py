"""LAS2 pieces on the `stereo_ops` kernels: the correlation cost volume and the attention modules' depthwise convs.

Both replace PyTorch ops that dominated the pass at KITTI size: the correlation volume was a pad + unfold + flip +
multiply + mean (four full-volume passes), the depthwise 1xK / Kx1 convolutions ran as cuDNN grouped convs with
NCHW <-> NHWC transforms around them. The replicate-padded feature output conv gets its padding as a separate op, so
the conv itself runs on the fused kernel.
"""

from __future__ import annotations

import copy
from typing import TYPE_CHECKING, cast

import torch
from torch import nn

from fastforks._core.patch import override
from fastforks.kernels import stereo_ops
from fastforks.shared.fasternet import MLPBlock

from .net.aggregation_fasternet import AttentionModule, FasterNetBlock
from .net.submodule import FPNLayer

if TYPE_CHECKING:
    from fastforks._core.kernels import CubinModule
    from fastforks.shared.cnn_kernels import Patched


def corr_volume(k: CubinModule, left: torch.Tensor, right: torch.Tensor, depth: int) -> torch.Tensor:
    """`build_correlation_volume(left, right, depth)` (mean over channels) as one kernel, fp16 channels-last."""
    n, c, h, w = left.shape
    out = torch.empty((n, depth, h, w), device=left.device, dtype=torch.float16, memory_format=stereo_ops.CL)
    return stereo_ops.corr_volume(k, left, right, out, 1.0 / c)


def _line_weights(conv: torch.nn.Conv2d) -> tuple[torch.Tensor, torch.Tensor | None, int]:
    kh, kw = conv.kernel_size
    if (
        conv.groups != conv.in_channels
        or conv.in_channels != conv.out_channels
        or 1 not in {kh, kw}
        or (kh * kw) % 2 == 0
        or conv.padding != (kh // 2, kw // 2)
    ):
        msg = f"not a depthwise line conv with 'same' padding: {conv}"
        raise RuntimeError(msg)
    w = conv.weight.detach().float().reshape(conv.out_channels, kh * kw).t().contiguous()  # [K, C]
    b = None if conv.bias is None else conv.bias.detach().float().contiguous()
    return w, b, 0 if kh == 1 else 1


def _attention_forward(self: Patched, cost: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    """Upstream's `conv3(attn + sum_i convi_2(convi_1(attn))) * cost`, the three branches on the line kernels."""
    k: CubinModule = self._ops
    attn = self.conv0(x).contiguous(memory_format=stereo_ops.CL)
    s = None
    for (wa, ba, aa), (wb, bb, ab) in self._lines:
        t = stereo_ops.dw_line(k, attn, wa, ba, aa)
        s = stereo_ops.dw_line(k, t, wb, bb, ab, res=attn if s is None else s, out=s)
    return self.conv3(s) * cost


def _block_forward(self: Patched, x: torch.Tensor) -> torch.Tensor:
    """FasterNet block: the partial conv writes into the mixed map, the last 1x1 conv adds the shortcut."""
    from fastforks.shared.cnn_kernels import conv_ep  # noqa: PLC0415 - optional kernel dependency, as in model.py

    x = x.half().contiguous(memory_format=stereo_ops.CL)
    conv, y = self.spatial_mixing.partial_conv3, torch.empty_like(x)
    c = conv.out_channels  # a multiple of 8 (`_whole_lanes`)
    conv_ep(conv, x[:, :c], out=y[:, :c])
    y[:, c:] = x[:, c:]
    *layers, last = self.mlp
    for layer in layers:
        y = layer(y)
    return conv_ep(last, y, r=x)


def _whole_lanes(conv: nn.Conv2d) -> nn.Conv2d:
    """A `padding="same"` conv of the first `c` channels as one of the next multiple of 8, the added ones unchanged.

    The kernels read and write 8 channels at a time: 10 of a wider map took a copy before the conv and one after it.
    """
    c, k = conv.in_channels, conv.in_channels + -conv.in_channels % 8
    if k == c:
        return conv
    size, border = cast("tuple[int, int]", conv.kernel_size), cast("tuple[int, int]", conv.padding)
    wide = nn.Conv2d(k, k, size, 1, border, bias=False).to(conv.weight)
    with torch.no_grad():
        nn.init.dirac_(wide.weight)
        wide.weight[:c] = 0
        wide.weight[:c, :c] = conv.weight
    return wide


def _merge_forward(self: Patched, low: torch.Tensor, high: torch.Tensor) -> torch.Tensor:
    """Upstream's `conv(cat([high, deconv(low)]))`; the transposed conv writes into the joined map."""
    from fastforks.shared.cnn_kernels import conv_ep  # noqa: PLC0415 - optional kernel dependency, as in model.py

    n, c, h, w = high.shape
    both = torch.empty((n, 2 * c, h, w), device=high.device, dtype=torch.float16, memory_format=stereo_ops.CL)
    both[:, :c] = high
    up = self.deconv.block[0]  # a `FusedConvBN`
    conv_ep(up.conv, low, up.s, up.t, up.act, out=both[:, c:])
    return self.conv(both)


class _ReplicatePad(nn.Module):
    """Edge-replicating padding written into a channels-last tensor: the interior as one copy, then the edges.

    `nn.ReplicationPad2d` indexes NCHW and read the channels-last features uncoalesced (Orin: 2.2 ms per image at
    KITTI size for an 8 MB map); these copies run along the channel rows. Same values (pure copies).
    """

    def __init__(self, ph: int, pw: int) -> None:
        super().__init__()
        self.ph, self.pw = ph, pw

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """`[B, C, H, W]` -> `[B, C, H + 2 ph, W + 2 pw]` (channels-last)."""
        ph, pw = self.ph, self.pw
        n, c, h, w = x.shape
        out = torch.empty((n, c, h + 2 * ph, w + 2 * pw), device=x.device, dtype=x.dtype, memory_format=stereo_ops.CL)
        out[:, :, ph : ph + h, pw : pw + w] = x
        if pw:
            out[:, :, ph : ph + h, :pw] = x[:, :, :, :1]
            out[:, :, ph : ph + h, pw + w :] = x[:, :, :, w - 1 :]
        if ph:  # the full padded rows, corners included
            out[:, :, :ph] = out[:, :, ph : ph + 1]
            out[:, :, ph + h :] = out[:, :, ph + h - 1 : ph + h]
        return out


def _pre_padded(conv: nn.Conv2d) -> nn.Module:
    """A replicate-padded conv as `_ReplicatePad` + the same conv without padding."""
    ph, pw = cast("tuple[int, int]", conv.padding)  # replicate padding: always an int pair
    d = copy.deepcopy(conv)
    d.padding, d.padding_mode = (0, 0), "zeros"
    return nn.Sequential(_ReplicatePad(ph, pw), d)


class _GlobalMax(nn.Module):
    """`AdaptiveMaxPool2d(1)` as one reduction (the pooling kernel was ~1.6 ms per call at 994x1482)."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x.amax(dim=(2, 3), keepdim=True)


def prepare_update(block: Patched) -> None:
    """LAS2-H update block for `update_step` (call while fp32, before `prepare`).

    The z and r gate convs of each ConvGRU read the same input: one conv with both weight sets. The conv before them
    takes its input as `[h, x]` instead of upstream's `[x, h]`, the order of the q convs' `[r * h, x]`: one buffer.
    The mask head's 0.25 scale moves into its last conv (0.25 * relu(y) = relu(0.25 * y)).
    """
    from fastforks.shared.cnn_kernels.igev import merge_gru_zr, prepare_lookup_conv  # noqa: PLC0415 - as below

    prepare_lookup_conv(block.encoder.convc1)
    g, last = block.gru04, block.mask[2]
    merge_gru_zr(g.small_gru, g.large_gru)
    w, n = g.conv1[0].weight, g.small_gru.convq.out_channels
    with torch.no_grad():
        w.copy_(torch.cat([w[:, -n:], w[:, :-n]], dim=1))
        last.weight.mul_(0.25)
        last.bias.mul_(0.25)


def update_step(  # noqa: PLR0913, PLR0917 - the update block's inputs
    block: Patched, h: torch.Tensor, inp: torch.Tensor, corr: torch.Tensor, disp: torch.Tensor, att: torch.Tensor
) -> torch.Tensor:
    """`BasicSelectiveUpdateBlock` (one level) on the prepared block, `h` updated in place: the disparity delta."""
    from fastforks.shared.cnn_kernels import igev  # noqa: PLC0415 - optional kernel dependency, as in model.py

    g, small = block.gru04, torch.empty_like(h)
    x = g.conv0(igev.gru_inputs(inp, [igev.motion_fill(block.encoder, disp, corr)], copies=1)[0])
    rhx = torch.cat([h, x], dim=1)  # the GRUs write r * h over h
    hx = g.conv1(rhx)
    igev.gru_step(g.small_gru, h, None, hx, rhx, out=small)
    igev.gru_step(g.large_gru, h, None, hx, rhx, blend=(small, att))  # small * att + large * (1 - att)
    return block.disp_head(h)


def prepare(net: torch.nn.Module, device: torch.device) -> CubinModule:
    """Load `stereo_ops`, route the `AttentionModule`s through it, split replicate padding off, fuse the activations.

    Also keeps the image mean / std as float32 `[2, 3]` for `stereo_ops.norm_pad_pair`.

    Call while `net` is fp32.

    Raises:
        KernelUnavailableError: The library has no usable binary for `device`.
    """
    from fastforks.shared.cnn_kernels import fuse_acts  # noqa: PLC0415 - optional kernel dependency, as in model.py

    k = stereo_ops.load(device)
    m: Patched = net
    if hasattr(m, "image_mean"):  # the whole network (tests prepare single modules)
        stats = (m.image_mean, m.image_std)  # a plain attribute: the fp16 cast must not reach it
        m._norm_stats = torch.stack([t.detach().reshape(3) for t in stats]).float().to(device)  # noqa: SLF001
    fuse_acts(net)
    for parent in list(net.modules()):
        for name, child in list(parent.named_children()):
            if isinstance(child, nn.Conv2d) and child.padding_mode == "replicate":
                setattr(parent, name, _pre_padded(child))
            elif (
                isinstance(child, nn.AdaptiveMaxPool2d)
                and child.output_size in {1, (1, 1)}
                and not child.return_indices
            ):
                setattr(parent, name, _GlobalMax())
    for mod in net.modules():
        if isinstance(mod, FasterNetBlock | MLPBlock):
            mix: Patched = mod.spatial_mixing
            mix.partial_conv3 = _whole_lanes(mix.partial_conv3)
            override(mod, _block_forward)
        elif isinstance(mod, FPNLayer):
            override(mod, _merge_forward)
        if not isinstance(mod, AttentionModule):
            continue
        m: Patched = mod  # carries our attributes and a replaced forward
        pairs = ((m.conv0_1, m.conv0_2), (m.conv1_1, m.conv1_2), (m.conv2_1, m.conv2_2))
        m._ops = k  # noqa: SLF001 - plain attributes: the fp16 cast must not reach the fp32 weights
        m._lines = [(_line_weights(a), _line_weights(b)) for a, b in pairs]  # noqa: SLF001
        override(m, _attention_forward)
    return k
