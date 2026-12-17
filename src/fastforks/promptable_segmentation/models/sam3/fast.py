"""Kernels image encoder of SAM 3: ViT trunk and neck in fp16 with fp16 accumulation (port of the FastViT).

- trunk: q / k / v packed into one GEMM whose `vit_gemm` epilogue writes q / k rotated (RoPE) and q scaled, the
  residual stream kept in window order (9 windows of 24 x 24 tokens) between the global layers, fastbb flash
  attention (`hh`: fp16 scores and accumulation), dpt_fused GEMMs with fp16 accumulation, fused residuals and a
  bias + GELU epilogue (the GELU implementation follows the existing dpt_fused device policy). The pairwise RoPE
  layout becomes the epilogue's half-split one by reordering each q / k head's weight rows (evens, then odds): q . k
  is unchanged by the same permutation of both, v keeps its order.
- neck: channels-last fp16 convolutions. On measured devices the non-overlapping upsamplers and pointwise
  projections use `dpt_fused` GEMMs, leaving the 3 x 3 convolutions on `cudnn_hacc`.

Input: the normalised `[1, 3, 1008, 1008]` image; output: the three neck levels in float16 (channels-last).
"""

from __future__ import annotations

import sys
from collections import deque
from typing import TYPE_CHECKING, cast

import torch
import torch.nn.functional as F

from fastforks._core.errors import BackendUnavailableError
from fastforks._core.half import fp16_accumulate, fp32_accumulate
from fastforks.kernels import cudnn_hacc, fastbb, sam3_fpn, sam3_tracker, torch_ln, vit_gemm
from fastforks.kernels.dpt_fused import DptFused, shuffle_weights
from fastforks.shared.host_blocks import HostBlocks
from fastforks.shared.patches import patch_rows

from .net.sam3 import GRID, HEAD, rope_tables

if TYPE_CHECKING:
    from collections.abc import Iterator

    from fastforks.kernels.flash32 import Flash32

    from .net.sam3 import Attention, FpnLayer, PixelDecoder, VisionEncoder, ViTLayer
    from .net.tracker import RoPEAttention


def _rope_table(side: int, scale: float, device: torch.device) -> torch.Tensor:
    """fp32 `[side * side, 2, 32]` cos | sin per rotated pair of a `side x side` grid, positions times `scale`."""
    cos, sin = rope_tables(side, scale, device)
    return torch.stack((cos[:, 0::2], sin[:, 0::2]), 1).contiguous()  # the tables repeat each angle twice


def _rope_rows(t: torch.Tensor, dim: int) -> torch.Tensor:
    """Packed `[q; k; v]` rows (`[3 dim, ...]`, pairwise RoPE layout) in the order of the `vit_gemm` RoPE epilogue."""
    qk = t[: 2 * dim].unflatten(0, (-1, HEAD // 2, 2)).transpose(1, 2).flatten(0, 2)  # per head: evens, then odds
    return vit_gemm.rope_rows(torch.cat((qk, t[2 * dim :])), dim)


def _bias(conv: torch.nn.Conv2d | torch.nn.ConvTranspose2d) -> torch.Tensor:
    if conv.bias is None:
        msg = "SAM 3 kernels encoder expects biased neck convolutions"
        raise BackendUnavailableError(msg)
    return conv.bias.detach()


class FastEncoder:
    """`VisionEncoder` (trunk + neck) in fp16 with fp16 accumulation, for the 1008 x 1008 input only."""

    def __init__(
        self,
        enc: VisionEncoder,
        device: torch.device,
        *,
        stream: bool = False,
        consume: bool = False,
        fast_ln: bool = False,
    ) -> None:
        """Convert the CPU float32 encoder to fp16 (packed q / k / v, channels-last convs) on `device`.

        `fast_ln`: the LayerNorms in `torch_ln` (one read of the row, same bits): [5184, 1024] 37 -> 12 us.

        Raises:
            BackendUnavailableError: An unexpected structure (head size, window grid), or a kernel library is unusable.
        """
        vit = enc.backbone
        layers = deque(cast("list[ViTLayer]", list(vit.layers)))
        dim, heads = int(layers[0].layer_norm1.normalized_shape[0]), int(layers[0].attention.heads)
        window = int(next(layer.window for layer in layers if layer.window))
        if dim // heads != HEAD or GRID % window:
            msg = f"SAM 3 kernels encoder needs head size {HEAD} and a {GRID}-token grid of whole windows"
            raise BackendUnavailableError(msg)
        fastbb.load(device)
        cudnn_hacc.load(device)
        self.device, self.dim, self.heads, self.window = device, dim, heads, window
        self.ln = torch_ln.norm if fast_ln else torch_ln.reference
        self.fused = DptFused(device)
        self.vit = vit_gemm.load(device)
        self.flash = fastbb.Flash64("hh")
        self.layout = [(layer.window, layer.layer_norm1.eps, layer.layer_norm2.eps) for layer in layers]
        storage = torch.device("cpu") if stream else device
        if consume:
            del vit.layers  # each independently mapped layer can die as soon as it has been converted
            self.layers = [self._layer(layers.popleft(), storage) for _ in range(len(layers))]
        else:
            self.layers = [self._layer(layer, storage) for layer in layers]
        self.host: HostBlocks | None = None
        if stream:
            # The packed projections feed the native GEMMs directly in both modes.
            tensors = {f"{i}.{k}": v for i, layer in enumerate(self.layers) for k, v in layer.items()}
            specs = [{f"{i}.{k}": (v.dtype, v.shape) for k, v in layer.items()} for i, layer in enumerate(self.layers)]

            def fill(name: str, dst: torch.Tensor) -> None:
                dst.copy_(tensors[name])

            self.host = HostBlocks(specs, fill)
            self.layers.clear()
        patch = vit.embeddings.patch_embeddings.projection.weight.detach()
        self.patch = patch.flatten(1).half().to(device)  # [C, 3 * 14 * 14]: the patch conv as a GEMM
        self.stride = int(vit.patch)
        self.pos = vit.embeddings.tiled(GRID, GRID).detach().half().to(device)  # [1, 72, 72, C]
        ln = vit.layer_norm
        self.ln_pre = (ln.weight.detach().half().to(device), ln.bias.detach().half().to(device), ln.eps)
        self.ropes = {window: _rope_table(window, 1.0, device), 0: _rope_table(GRID, window / GRID, device)}
        self.shuffle_neck = sys.platform == "linux" and torch.cuda.get_device_capability(device) == (12, 0)
        self.neck = [self._fpn(f, device) for f in cast("list[FpnLayer]", list(enc.neck.fpn_layers))]

    @staticmethod
    def _layer(layer: ViTLayer, device: torch.device) -> dict[str, torch.Tensor]:
        a, m = layer.attention, layer.mlp
        dim = a.q_proj.weight.shape[0]

        def h(t: torch.Tensor) -> torch.Tensor:
            return t.detach().half().to(device)

        return {
            "ln1_w": h(layer.layer_norm1.weight),
            "ln1_b": h(layer.layer_norm1.bias),
            "ln2_w": h(layer.layer_norm2.weight),
            "ln2_b": h(layer.layer_norm2.bias),
            "qkv_w": h(_rope_rows(torch.cat([a.q_proj.weight, a.k_proj.weight, a.v_proj.weight]), dim)),
            "qkv_b": h(_rope_rows(torch.cat([a.q_proj.bias, a.k_proj.bias, a.v_proj.bias]), dim)),
            "o_w": h(a.o_proj.weight),
            "o_b": h(a.o_proj.bias),
            "fc1_w": h(m.fc1.weight),
            "fc1_b": h(m.fc1.bias),
            "fc2_w": h(m.fc2.weight),
            "fc2_b": h(m.fc2.bias),
        }

    def _fpn(self, f: FpnLayer, device: torch.device) -> list[tuple[str, torch.Tensor, torch.Tensor]]:
        cl = torch.channels_last
        ops = []
        for layer in f.scale_layers:
            if isinstance(layer, torch.nn.ConvTranspose2d):
                if self.shuffle_neck:
                    rows, bias, scale = shuffle_weights(layer, device)
                    if bias is None or scale != 2:  # noqa: PLR2004 - fixed SAM pyramid step
                        msg = "SAM 3 expects a biased 2x upsampler"
                        raise BackendUnavailableError(msg)
                    ops.append(("shuffle", rows, bias))
                    continue
                w = layer.weight.detach().half().to(device, memory_format=cl)
                ops.append(("deconv", w, _bias(layer).half().to(device).view(1, -1, 1, 1)))
            else:
                ops.append(("gelu", torch.empty(0), torch.empty(0)))
        for conv in (f.proj1, f.proj2):
            w = conv.weight.detach().half().to(device, memory_format=cl)
            bias = _bias(conv).half().to(device)
            if self.shuffle_neck and conv.kernel_size == (1, 1):
                ops.append(("linear", w.flatten(1), bias))
            else:
                ops.append(("conv", w, bias))
        return ops

    def _weights(self) -> Iterator[dict[str, torch.Tensor]]:
        if self.host is None:
            yield from self.layers
        else:
            for block in self.host.run(self.device):
                yield {key.split(".", 1)[1]: value for key, value in block.items()}

    def _block(self, p: dict[str, torch.Tensor], x: torch.Tensor, layout: tuple[int, float, float]) -> torch.Tensor:
        """One layer on `[B, N, C]` fp16 (windows: `B` = 9, `N` = 576; global: `B` = 1, `N` = 5184)."""
        b, n, c = x.shape
        window, eps1, eps2 = layout
        y = self.ln(x, p["ln1_w"], p["ln1_b"], eps1)
        rope = (self.ropes[window], n, 0, HEAD**-0.5)
        qkv = self.vit.gemm(y, p["qkv_w"], p["qkv_b"], rope=rope).view(b, n, 3, self.heads, HEAD)
        del y
        o = self.flash(*qkv.unbind(2), 1.0).view(b, n, c)
        del qkv
        x = self.fused.gemm(o, p["o_w"], p["o_b"], res=x, out=x)
        del o
        y = self.ln(x, p["ln2_w"], p["ln2_b"], eps2).view(b * n, c)
        hid = self.fused.gemm(y, p["fc1_w"], p["fc1_b"], act=self.fused.gelu)
        return self.fused.gemm(hid.view(b, n, -1), p["fc2_w"], p["fc2_b"], res=x, out=x)

    def trunk(self, image: torch.Tensor) -> torch.Tensor:
        """Normalised `[B, 3, 1008, 1008]` -> `[B, 72, 72, C]` fp16."""
        s = self.stride
        if image.shape[1:] != (3, GRID * s, GRID * s):
            msg = f"SAM 3 kernels encoder takes a {GRID * s}-pixel square input, got {tuple(image.shape)}"
            raise BackendUnavailableError(msg)
        # The stride-14 patch conv as patchify + GEMM (cuDNN runs it as a slow fp32-accumulate conv: 0.60 -> 0.21 ms).
        return self.trunk_patches(patch_rows(image, s))

    def trunk_patches(self, patches: torch.Tensor) -> torch.Tensor:
        """Encode contiguous token-major patches for each input frame."""
        batch = patches.shape[0]
        with fp32_accumulate():
            x = F.linear(patches.flatten(0, 1), self.patch).view(batch, GRID, GRID, -1)
        h = w = GRID
        c = x.shape[-1]
        x = self.ln(x + self.pos, *self.ln_pre)
        s, k = self.window, GRID // self.window

        def part(z: torch.Tensor) -> torch.Tensor:  # [B, 72, 72, C] -> [B * 9, 576, C]
            return z.view(batch, k, s, k, s, c).permute(0, 1, 3, 2, 4, 5).reshape(batch * k * k, s * s, c)

        def unpart(z: torch.Tensor) -> torch.Tensor:  # [B * 9, 576, C] -> [B, 5184, C]
            return z.view(batch, k, k, s, s, c).permute(0, 1, 3, 2, 4, 5).reshape(batch, h * w, c)

        windowed = False
        x = x.reshape(batch, h * w, c)
        for p, layout in zip(self._weights(), self.layout, strict=True):
            if bool(layout[0]) != windowed:
                x = part(x.view(batch, h, w, c)) if layout[0] else unpart(x)
                windowed = not windowed
            x = self._block(p, x, layout)
        if windowed:
            x = unpart(x)
        return x.view(batch, h, w, c)

    def _level(self, ops: list[tuple[str, torch.Tensor, torch.Tensor]], x: torch.Tensor) -> torch.Tensor:
        for kind, w, b in ops:
            if kind in ("shuffle", "linear"):
                shuffle = (x.shape[2], x.shape[3], 2, 2) if kind == "shuffle" else None
                rows = x.permute(0, 2, 3, 1).contiguous()
                x = self.fused.gemm(rows, w, b, shuffle=shuffle).permute(0, 3, 1, 2)
                del rows
            elif kind == "deconv":
                x = cudnn_hacc.deconv_half_acc(x, w, (0, 0), (2, 2)).add_(b)
            elif kind == "gelu":
                x = F.gelu(x)
            else:
                pad = w.shape[-1] // 2
                x = cudnn_hacc.conv_half_acc(x, w, b, (pad, pad), (1, 1))
        return x

    def __call__(self, image: torch.Tensor) -> list[torch.Tensor]:
        """Normalised `[1, 3, 1008, 1008]` -> the neck levels `[1, 256, 288 | 144 | 72, ...]` float16."""
        with fp16_accumulate():
            t = self.trunk(image).permute(0, 3, 1, 2)  # NHWC storage = channels-last NCHW
            return [self._level(ops, t) for ops in self.neck]


def pixel_decode(decoder: PixelDecoder, feats: list[torch.Tensor]) -> torch.Tensor:
    """Run the two fine mask stages while keeping each convolution result in its original storage.

    The 3x3 convolutions accumulate in float16 with the bias fused (`cudnn_hacc`, channels-last weights from
    `Kernels`), as the neck's: -1.3 ms at 1024 against cuDNN's float32-accumulating kernels and a separate bias add.
    """
    x = feats[-1]
    for conv, norm, skip in zip(decoder.conv_layers, decoder.norms, reversed(feats[:-1]), strict=True):
        conv = cast("torch.nn.Conv2d", conv)
        x = cudnn_hacc.conv_half_acc(
            sam3_fpn.nearest_add(x, skip), conv.weight, conv.bias, (1, 1), (1, 1), fuse_bias=True
        )
        # Retain the reduction layout and fp16 rounding points of group_norm_relu.
        b, c, h, w = x.shape
        norm = cast("torch.nn.GroupNorm", norm)
        g = norm.num_groups
        if x.is_contiguous():
            v, m = torch.var_mean(x.view(b, g, -1), dim=2, correction=0)
        else:
            v, m = torch.var_mean(x.permute(0, 2, 3, 1).reshape(b, h * w, g, c // g), dim=(1, 3), correction=0)
        r = torch.rsqrt(v.float() + norm.eps)
        scale = (norm.weight.float().view(1, g, -1) * r[..., None]).view(b, c)
        shift = norm.bias.float() - (m.float()[..., None] * scale.view(b, g, -1)).view(b, c)
        sam3_fpn.affine_relu_(x, scale.half(), shift.half())
    return x


def detr_self_attention(self: Attention, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """`Attention.forward` without a bias on `flash32` (`self.flash`: head dim 32, fp16 scores and accumulation).

    The DETR encoder's self-attention over the 72 x 72 tokens; the kernel reads the `[B, N, heads, 32]` views.
    """
    out_dtype, dt = q.dtype, self.q_proj.weight.dtype
    q, k, v = q.to(dt), k.to(dt), v.to(dt)
    b, n, c = q.shape
    d = c // self.heads
    qh, kh, vh = (p(t).view(b, n, self.heads, d) for p, t in ((self.q_proj, q), (self.k_proj, k), (self.v_proj, v)))
    o = cast("Flash32", self.flash)(qh, kh, vh, d**-0.5)
    return self.o_proj(o.view(b, n, c)).to(out_dtype)


def tracker_attention(  # noqa: PLR0913, PLR0917 - the upstream attention signature
    self: RoPEAttention,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    rope: tuple[torch.Tensor, torch.Tensor],
    num_k_exclude_rope: int = 0,
) -> torch.Tensor:
    """Rotate the fresh fp16 projections in place, omitting each object's trailing pointer keys."""
    q = sam3_tracker.rotate_(self.q_proj(q), rope, q.shape[1])
    k = sam3_tracker.rotate_(self.k_proj(k), rope, k.shape[1] - num_k_exclude_rope)
    v = self.v_proj(v)
    return self.o_proj(F.scaled_dot_product_attention(q[:, None], k[:, None], v[:, None])[:, 0])
