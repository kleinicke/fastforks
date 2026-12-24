"""EoMT runners: the transformers network with the authors' weights, and its portable / kernels forward passes.

Test-time protocol of the ADE20K semantic checkpoints (the authors' `window_imgs_semantic` / `revert_window_logits_
semantic`, also the transformers image processor's): resize the shorter side to 512 (bilinear), ImageNet
normalisation, square 512 windows along the longer side with the overlap spread evenly, all windows of an image in
one batch; per window the mask logits (1/4 resolution) are resized bilinearly to 512 and the semantic logits are
`sum_q softmax(class_q)[:-1] * sigmoid(mask_q)`; overlapping logits are averaged and resized to the image size.

EoMT is a plain ViT-L/16 (DINOv2 or DINOv3 pre-training) whose last 4 blocks also carry 100 query tokens, then a small
mask head; the released checkpoints switch masked attention off at test time (`attn_mask_probs <= 0`), so every
block is plain self-attention. Both passes run the transformers modules' weights with the same math in another
association or precision:

- q / k / v as one GEMM; LayerScale folded into the output projection and the second MLP layer.
- The residual stream is kept divided by `res_scale` (DINOv3: 16; its stream reaches ~1.5e5, beyond fp16's 65504).
  Every LayerNorm is scale-invariant, so LayerScale / s goes into those weights, the embeddings and queries are scaled
  once and each LayerNorm's eps becomes eps / s^2: exact in real arithmetic.
- DINOv3 RoPE: cos / sin computed once per window size in float32 (as transformers), q / k patch tokens rotated in
  place in the packed GEMM output (`kernels`: in its epilogue, by `vit_gemm`).
- Upscale blocks channels-last, their LayerNorm2d on the NHWC view; the mask logits are one batched GEMM.

`portable`: SDPA attention, fp16 on CUDA. `kernels`: the `fastbb` flash-attention kernel (head_dim 64, fp32 `q k^T`,
reading q / k / v as strided views of the packed GEMM output), and the `dpt_fused` GEMMs with the biases, the
residual adds and the first MLP layer's GELU in the epilogue.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import torch
import torch.nn.functional as F

from fastforks._core.errors import BackendUnavailableError
from fastforks._optimize.conv_ops import GELU
from fastforks.kernels import cudnn_hacc, dpt_fused, fastbb, vit_gemm
from fastforks.segmentation._runner import Forward, Runner, scale
from fastforks.segmentation.models.eomt.params import Params
from fastforks.shared import mlx_wrap
from fastforks.shared.cuda_graphs import SmallShapeGraphs
from fastforks.shared.seginfer import (
    class_probs,
    eomt_windows,
    fused_semantic,
    mask_semantic,
    pretrained,
    resize,
    target_size,
    upsample,
    upsample_argmax,
)

if TYPE_CHECKING:
    from fastforks.segmentation._runner import Context

_Hf = Any  # transformers modules: attribute access the type checker cannot follow
_FLASH = "fh"  # fixed: fastbb flash variant, fp32 q k^T and fp16 p v (fp16 q k^T loses accuracy at 1029 tokens)
_ROPE_SIZES = 8  # fixed: cache policy, RoPE tables kept (one per patch grid; video at one size always hits)
_HEAD_DIM = 64  # fixed: the fastbb flash kernel's head size (EoMT ViT-L: 1024 / 16 heads)


def _fold_layer(layer: _Hf, s: float) -> None:
    """Packed q / k / v and LayerScale / `s` folded into the output projections, as float32 buffers on `layer`."""
    a, mlp = layer.attention, layer.mlp
    if hasattr(mlp, "gate_proj"):
        msg = "EoMT with a gated MLP is not supported"
        raise ValueError(msg)
    out = a.out_proj if hasattr(a, "out_proj") else a.o_proj
    fc1, fc2 = (mlp.fc1, mlp.fc2) if hasattr(mlp, "fc1") else (mlp.up_proj, mlp.down_proj)
    projs = (a.q_proj, a.k_proj, a.v_proj)
    bufs = {
        "ff_qkv_w": torch.cat([p.weight for p in projs]),
        "ff_qkv_b": torch.cat([p.bias if p.bias is not None else torch.zeros_like(p.weight[:, 0]) for p in projs]),
    }
    for name, lin, ls in (("ff_out", out, layer.layer_scale1), ("ff_fc2", fc2, layer.layer_scale2)):
        g = ls.lambda1.detach().float() / s
        b = lin.bias.detach().float() if lin.bias is not None else torch.zeros_like(g)
        bufs |= {f"{name}_w": lin.weight.detach().float() * g[:, None], f"{name}_b": b * g}
    for k, v in bufs.items():
        layer.register_buffer(k, v.detach().clone(), persistent=False)
    layer.ff_fc1 = fc1
    layer.ff_act = mlp.activation_fn if hasattr(mlp, "activation_fn") else mlp.act_fn
    layer.ff_heads, layer.ff_scale = a.num_heads, a.scaling if hasattr(a, "scaling") else a.scale


class _Net(torch.nn.Module):
    """A transformers EoMT network as a window batch `[B, 3, S, S]` -> mask logits, class logits."""

    def __init__(self, model: _Hf, dtype: torch.dtype, *, res_scale: float, kernels: bool) -> None:
        super().__init__()
        if bool((model.attn_mask_probs > 0).any()):
            msg = "EoMT with masked attention at test time (attn_mask_probs > 0) is not supported"
            raise ValueError(msg)
        self.model, self.cfg, self.kernels, self.s = model, model.config, kernels, float(res_scale)
        if kernels and self.cfg.hidden_size // self.cfg.num_attention_heads != _HEAD_DIM:
            msg = f"the fused attention kernel runs head dim {_HEAD_DIM} only; use mode='portable'"
            raise BackendUnavailableError(msg)
        rope = getattr(model, "rope_embeddings", None)
        inv_freq = None if rope is None else rope.inv_freq.detach().clone().float()
        for layer in model.layers:
            _fold_layer(layer, self.s)
            if kernels:
                # The packed buffers own these projections. The MLP's first linear is kept as ff_fc1.
                del layer.attention, layer.mlp
        if self.s != 1:
            for ln in [m for layer in model.layers for m in (layer.norm1, layer.norm2)] + [model.layernorm]:
                ln.eps = ln.eps / self.s**2
        for m in model.modules():
            if isinstance(m, torch.nn.Conv2d | torch.nn.ConvTranspose2d):
                m.to(memory_format=torch.channels_last)
        model.to(dtype)
        if rope is not None:
            rope.inv_freq = inv_freq  # RoPE angles in float32, as transformers
        self.rope = rope
        self.flash = fastbb.Flash64(_FLASH)
        self.rope_rows = False  # q / k / v weights in the order of `vit_gemm`'s RoPE epilogue (`fuse_rope`)
        self._rope: dict[tuple[int, int], tuple[torch.Tensor, torch.Tensor]] = {}

    def fuse_rope(self) -> None:
        """Order the q / k / v weights for the GEMM that rotates q and k in its epilogue."""
        width, self.rope_rows = self.cfg.hidden_size, True
        for layer in self.model.layers:
            layer.ff_qkv_w = vit_gemm.rope_rows(layer.ff_qkv_w, width)
            layer.ff_qkv_b = vit_gemm.rope_rows(layer.ff_qkv_b, width)

    def _cos_sin(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        key = (x.shape[-2], x.shape[-1])
        found = self._rope.get(key)
        if found is None:
            assert self.rope is not None  # noqa: S101 - DINOv3 only
            cos, sin = self.rope(x[:1].float())
            dt = self.model.layernorm.weight.dtype
            if self.rope_rows:  # both halves of a head turn by the same angles
                half = _HEAD_DIM // 2
                found = torch.stack((cos[:, :half], sin[:, :half]), 1), cos
            else:
                found = (cos.to(dt)[None, :, None], sin.to(dt)[None, :, None])
            if type(found[0]) is torch.Tensor:  # not a traced one (an MLX export's fake tensor)
                if len(self._rope) >= _ROPE_SIZES:
                    del self._rope[next(iter(self._rope))]
                self._rope[key] = found
        return found

    def _block(self, layer: _Hf, x: torch.Tensor, cs: tuple[torch.Tensor, torch.Tensor] | None) -> torch.Tensor:
        b, n, c = x.shape
        h = layer.ff_heads
        fused = self.kernels and x.is_cuda and x.dtype == torch.float16 and self.cfg.hidden_act == "gelu"
        fg = dpt_fused.load(x.device) if fused else None
        # Orin: q / k / v in cuBLAS, the fused tile is slower there (2 windows: 1.46 vs 1.26 ms)
        linear = F.linear if fg is None or fg.integrated else fg.gemm
        if cs is not None and self.rope_rows:
            rope = cs[0], n, n - len(cs[0]), 1.0
            qkv = vit_gemm.load(x.device).gemm(layer.norm1(x), layer.ff_qkv_w, layer.ff_qkv_b, rope=rope)
        else:
            qkv = linear(layer.norm1(x), layer.ff_qkv_w, layer.ff_qkv_b)
        qkv = qkv.view(b, n, 3, h, c // h)
        if cs is not None and not self.rope_rows:  # rotate the patch tokens of q and k (the last `cos.shape[1]` tokens)
            cos, sin = cs
            t = qkv[:, n - cos.shape[1] :, :2]
            t1, t2 = t.chunk(2, -1)
            t.copy_(t * cos[:, :, None] + torch.cat((-t2, t1), -1) * sin[:, :, None])
        if self.kernels and x.is_cuda and x.dtype == torch.float16:  # kernels: head dim checked at build
            o = self.flash(*qkv.unbind(2), layer.ff_scale).view(b, n, c)
        else:
            q, k, v = (t.transpose(1, 2) for t in qkv.unbind(2))
            o = F.scaled_dot_product_attention(q, k, v, scale=layer.ff_scale).transpose(1, 2).reshape(b, n, c)
        if fg is not None:  # bias, residual and GELU in the GEMM epilogues
            x = fg.gemm(o, layer.ff_out_w, layer.ff_out_b, res=x)
            y = fg.gemm(layer.norm2(x), layer.ff_fc1.weight, layer.ff_fc1.bias, act="gelu")
            return fg.gemm(y, layer.ff_fc2_w, layer.ff_fc2_b, res=x, out=x)
        x = x + F.linear(o, layer.ff_out_w, layer.ff_out_b)
        y = layer.ff_act(layer.ff_fc1(layer.norm2(x)))
        return x.add_(F.linear(y, layer.ff_fc2_w, layer.ff_fc2_b))

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Normalised windows `[B, 3, S, S]` -> mask logits `[B, Q, S/4, S/4]`, class logits `[B, Q, classes + 1]`."""
        m, cfg = self.model, self.cfg
        e = m.embeddings
        dt = m.layernorm.weight.dtype
        x = x.to(dt).contiguous(memory_format=torch.channels_last)
        pe = e.patch_embeddings if self.rope is not None else e.patch_embeddings.projection
        t = pe(x)
        b, c, gh, gw = t.shape
        t = t.permute(0, 2, 3, 1).reshape(b, gh * gw, c)
        cs = None
        if self.rope is None:
            pos = e.position_embeddings.weight
            if pos.shape[0] != gh * gw:
                msg = f"EoMT-DINOv2 runs at its training grid ({pos.shape[0]} patches), got {gh}x{gw}"
                raise ValueError(msg)
            t = t + pos
        else:
            cs = self._cos_sin(x)
        t = torch.cat([e.cls_token.expand(b, -1, -1), e.register_tokens.expand(b, -1, -1), t], 1)
        if self.s != 1:
            t = t * (1 / self.s)
        first = cfg.num_hidden_layers - cfg.num_blocks
        for i, layer in enumerate(m.layers):
            if i == first:
                t = torch.cat([(m.query.weight * (1 / self.s))[None].expand(b, -1, -1), t], 1)
            t = self._block(layer, t, cs)
        t = m.layernorm(t)
        nq = cfg.num_queries
        q = t[:, :nq]
        p = t[:, nq + 1 + cfg.num_register_tokens :].reshape(b, gh, gw, c).permute(0, 3, 1, 2)  # channels-last view
        for blk in m.upscale_block.block:
            fused = self.kernels and cfg.hidden_act == "gelu" and type(blk.conv1).forward is cudnn_hacc.module_deconv
            p = cudnn_hacc.module_deconv(blk.conv1, p, act=GELU) if fused else blk.activation(blk.conv1(p))
            p = blk.conv2(p)
            ln = blk.layernorm2d
            p = F.layer_norm(p.permute(0, 2, 3, 1), (c,), ln.weight, ln.bias, ln.eps).permute(0, 3, 1, 2)
        h4, w4 = p.shape[-2:]
        masks = torch.bmm(m.mask_head(q), p.permute(0, 2, 3, 1).reshape(b, h4 * w4, c).transpose(1, 2))
        return masks.view(b, nq, h4, w4), m.class_predictor(q)


def _joined(windows: list[torch.Tensor], starts: list[int], axis: int) -> torch.Tensor:
    """Windows that start at `starts` along `axis` as one map, the mean where two neighbours overlap."""
    if len(windows) == 1:
        return windows[0]
    before, s = windows[0], windows[0].shape[axis]
    size = list(before.shape)
    size[axis] = starts[-1] + s
    out, lap = before.new_empty(size), 0
    for i, (w, at) in enumerate(zip(windows, starts, strict=True)):
        if i:
            lap = starts[i - 1] + s - at
            torch.lerp(before.narrow(axis, s - lap, lap), w.narrow(axis, 0, lap), 0.5, out=out.narrow(axis, at, lap))
        alone = (starts[i + 1] - at if i + 1 < len(starts) else s) - lap
        out.narrow(axis, at + lap, alone).copy_(w.narrow(axis, lap, alone))
        before = w
    return out


class Portable(Runner):
    """Plain PyTorch (SDPA attention, folded LayerScale, scaled residual stream): float32, or fp16 on CUDA."""

    dtypes = ("float32", "float16")
    probabilities = True  # class softmax x mask sigmoid, summed over the queries
    batch = None
    Params = Params
    kernels = False

    def __init__(self, ctx: Context) -> None:
        """Build the network."""
        super().__init__(ctx)
        p = ctx.params
        self.net = _Net(pretrained(ctx), ctx.torch_dtype, res_scale=p.res_scale, kernels=self.kernels).to(ctx.device)

    def _windows(self, crops: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self.net(crops)

    def _merged(self, image: torch.Tensor) -> torch.Tensor:
        """Semantic scores of one image `[1, 150, rh, rw]` at the network input size (windows averaged), net dtype."""
        h, w = image.shape[-2:]
        x = scale(resize(image, target_size(h, w, self.ctx.params.resize), pil=True), self.ctx.io)
        s = self.ctx.params.window
        rh, rw = x.shape[-2:]
        ys, xs = eomt_windows(rh, s), eomt_windows(rw, s)
        crops = torch.cat([x[..., y : y + s, z : z + s] for y in ys for z in xs])
        masks, classes = self._windows(crops)
        size = (crops.shape[2], crops.shape[3])
        logits = self._scores(masks, classes, size)
        del masks, classes, x, crops
        n = len(xs)
        return _joined([_joined(logits[i : i + n], xs, 3) for i in range(0, len(logits), n)], ys, 2)

    def _scores(self, masks: torch.Tensor, classes: torch.Tensor, size: tuple[int, int]) -> list[torch.Tensor]:
        """The semantic scores `[1, 150, *size]` of each window."""
        if self.kernels:
            probs = class_probs(classes, masks.dtype)
            fused = [fused_semantic(m[None], p[None], size, size, size) for m, p in zip(masks, probs, strict=True)]
            if (out := [t for t in fused if t is not None]) and len(out) == len(masks):
                return out
        # The resized query logits are disposable during CUDA inference.
        inplace = masks.is_cuda and torch.is_inference_mode_enabled() and not torch.compiler.is_compiling()
        return list(mask_semantic(resize(masks, size), classes, None, inplace=inplace).split(1))

    def _run(self, image: torch.Tensor) -> torch.Tensor:
        h, w = image.shape[-2:]  # `resize` to the image size (no-op at equal size), fused by `seg_up` in kernels
        return torch.cat([upsample(self._merged(im[None]), ((h, w),), fused=self.kernels) for im in image])

    def labels(self, image: torch.Tensor) -> torch.Tensor:
        """Labels `[B, H, W]` of a batch: the argmax of the scores, class chunk by chunk (no image-size scores)."""
        size = (tuple(image.shape[-2:]),)
        return torch.cat([upsample_argmax(self._merged(im[None]), size, fused=self.kernels) for im in image])

    def __call__(self, image: torch.Tensor) -> dict[str, torch.Tensor]:
        """Semantic logits `[B, 150, H, W]` of a batch (the windows of one image per forward pass)."""
        return {"logits": self._run(image)}

    def module(self) -> torch.nn.Module:
        """The network with its input handling: `[B, 3, H, W]` in `[0, 1]` -> logits `[B, 150, H, W]`."""
        return Forward(self.net.eval(), lambda _net, image: self._run(image))


class Kernels(Portable):
    """`fastbb` flash attention (fp32 `q k^T`) on the packed qkv GEMM output, fused GEMMs."""

    kernels = True
    module = Runner.module

    def __init__(self, ctx: Context) -> None:
        """Build the network, its transposed convs on `cudnn_hacc`."""
        super().__init__(ctx)
        cudnn_hacc.load(ctx.device)
        cudnn_hacc.route_convs(self.net.model.upscale_block.modules())
        if self.net.rope is not None and not dpt_fused.load(ctx.device).integrated and ctx.dtype == "float16":
            self.net.fuse_rope()
        self._graphs = SmallShapeGraphs(super()._windows, pixels=0)  # where timing says that it pays off: fast GPUs

    def _windows(self, crops: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self._graphs(crops)

    def release_graphs(self) -> None:
        """Free the CUDA graphs and their memory pool."""
        self._graphs.release()


RUNNERS = {
    "portable": Portable,
    "kernels": Kernels,
}
# FASTFORKS_MLX_GRAPH=1 (diagnostics, tools/mlx_core_ab.py): the exported-graph port the hand-written network replaced
GRAPH_RUNNERS = {"portable_mlx": mlx_wrap.port(Portable), "kernels_mlx": mlx_wrap.port(Portable)}
