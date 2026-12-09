"""SegFormer runners: the transformers network with the authors' weights, and its portable / kernels forward passes.

Test-time protocol of the ADE20K checkpoints (mmseg `test_pipeline`, the HF image processor's post-processing):
resize keeping the aspect ratio to fit `2048 x short` (bilinear), ImageNet normalisation, one forward pass of the
whole image, logits (1/4 resolution) resized bilinearly to the network input size, then to the image size (mmseg).
The fine-tuned Hugging Face checkpoints (clothes, face parsing; `resize = ["fixed", 512, 512]`) follow their model
cards: `SegformerImageProcessor` (PIL bilinear resize to 512 x 512, ImageNet normalisation), logits resized bilinearly
straight to the image size.

Both passes run the transformers modules' weights with the same math, only precision, layout and association change:
fp16 weights and activations on CUDA, tokens kept as `[B, H, W, C]` (so token <-> conv-map switches are views), key
and value projections merged into one GEMM, SDPA attention, and the all-MLP head re-associated: `linear_fuse(cat(up(
proj_i(f_i))))` equals `sum_i up((W_i proj_i) f_i)` (bilinear upsampling commutes with per-pixel affine maps), so
each stage's projection and its slice of the fuse layer (and the batch norm) fold into one GEMM at the stage's own
resolution. `kernels` runs the whole network with fp16 accumulation in the cuBLAS GEMMs and the Mix-FFN depthwise 3x3 +
GELU as one kernel. The encoder linears stay cuBLAS: measured per layer, the fused CUTLASS GEMM (`lin`) was slower
than cuBLAS with fp16 accumulation at every SegFormer-B0 and B5 linear shape (small K / N; the bias / residual
epilogue does not make up for it), so those layers are a documented per-layer dispatch to the torch op, not a missing
kernel.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import torch
import torch.nn.functional as F

from fastforks._optimize import fp16_accumulate
from fastforks._optimize import ops as fvm
from fastforks.segmentation._runner import Forward, Runner, scale
from fastforks.shared import mlx_wrap
from fastforks.shared.cuda_graphs import SmallShapeGraphs
from fastforks.shared.seginfer import pretrained, resize, target_size, upsample, upsample_argmax

from .params import Params

if TYPE_CHECKING:
    from fastforks.segmentation._runner import Context

# CUDA graphs (kernels): the eager forward is host-bound (~10 small launches per block); a repeated input shape
# replays a graph
_GRAPH_PIXELS = 1 << 62  # fixed: every size
_GRAPHS = 2  # fixed: graph cache policy
_GELU = 5  # fixed: fvm activation code of exact (erf) GELU, the Mix-FFN activation of every SegFormer
_MIN_SIDE = 29  # fixed: smallest network input side (stage 1: 1/4 grid >= 8, the spatial-reduction kernel)
_Hf = Any  # transformers modules: attribute access the type checker cannot follow


def _add_ln(x: torch.Tensor, r: torch.Tensor, norm: torch.nn.LayerNorm) -> tuple[torch.Tensor, torch.Tensor]:
    """Kernels: `s = x + r` (fp16) and `norm(s)` in one `window_norm` pass on fp16 CUDA tokens `[B, N, C]`."""
    from fastforks.kernels import window_norm  # noqa: PLC0415 - kernels backend only

    c = x.shape[-1]
    if not (x.is_cuda and x.dtype == r.dtype == torch.float16 and window_norm.supported(c) and x.is_contiguous()):
        s = x + r
        return s, norm(s)
    shape = x.shape
    affine = (norm.get_buffer("_affine_w"), norm.get_buffer("_affine_b"), norm.eps)
    s, y = window_norm.add_layer_norm(x.view(1, 1, -1, c), r.contiguous().view(1, 1, -1, c), affine)
    return s.view(shape), y.view(shape)


class _Net(torch.nn.Module):
    """The transformers `SegformerForSemanticSegmentation` modules run as `[B, H, W, C]` tokens with a folded head."""

    head_b: torch.Tensor
    cls_w: torch.Tensor
    cls_b: torch.Tensor

    def __init__(self, model: _Hf, dtype: torch.dtype, *, kernels: bool) -> None:
        super().__init__()
        self.model = model  # folds below are taken from the float32 weights; `.to(dtype)` at the end
        self.kernels = kernels
        self.stages: list[Any] = list(model.segformer.stages)
        for m in model.modules():
            if isinstance(m, torch.nn.Conv2d):
                m.to(memory_format=torch.channels_last)
        for st in self.stages:
            for b in st.blocks:
                a, mlp = b.attention, b.mlp
                kv_w = torch.cat([a.k_proj.weight, a.v_proj.weight])
                kv_b = torch.cat([a.k_proj.bias, a.v_proj.bias])
                bufs = {"_kv_w": kv_w, "_kv_b": kv_b}
                if kernels:
                    dw = mlp.dwconv.dwconv.weight  # [C, 1, 3, 3] -> [3, 3, C]
                    bufs["_dw"] = dw.detach()[:, 0].permute(1, 2, 0).contiguous()
                    if a.sequence_reduction_ratio > 1:
                        sr = a.sequence_reduction.sequence_reduction
                        a.register_buffer(
                            "_sr_w", sr.weight.detach().permute(0, 2, 3, 1).flatten(1).contiguous(), persistent=False
                        )
                        a.register_buffer("_sr_b", sr.bias.detach(), persistent=False)
                for k, v in bufs.items():
                    b.register_buffer(k, v.detach(), persistent=False)
                if kernels:
                    del a.k_proj, a.v_proj
        self._fold_head(model.decode_head)
        if kernels:
            # Kernels has no exportable module. Only the packed projections and folded head move to the device.
            del model.decode_head
        self.to(dtype)
        self._affine_fp32()

    def _affine_fp32(self) -> None:
        """Kernels: fp32 copies of the block and stage LayerNorm affines for `window_norm` (as torch's LN upcasts)."""
        if not self.kernels:
            return
        for st in self.stages:
            for m in (*(n for b in st.blocks for n in (b.layernorm_before, b.layernorm_after)), st.layer_norm):
                m.register_buffer("_affine_w", m.weight.detach().float(), persistent=False)
                m.register_buffer("_affine_b", m.bias.detach().float(), persistent=False)

    def _fold_head(self, h: _Hf) -> None:
        c = h.config.decoder_hidden_size
        n = len(h.linear_projections)
        wf = h.linear_fuse.weight.double().view(c, n * c)  # input: cat of the stages in reverse order
        bn = h.batch_norm
        sc = bn.weight.double() / torch.sqrt(bn.running_var.double() + bn.eps)
        bias = bn.bias.double() - bn.running_mean.double() * sc
        for i, lp in enumerate(h.linear_projections):
            j = n - 1 - i
            wi = wf[:, j * c : (j + 1) * c]
            self.register_buffer(f"head_w{i}", (sc[:, None] * (wi @ lp.proj.weight.double())).float(), persistent=False)
            bias = bias + sc * (wi @ lp.proj.bias.double())
        self.register_buffer("head_b", bias.float(), persistent=False)
        self.register_buffer("cls_w", h.classifier.weight.detach().flatten(1).clone(), persistent=False)
        self.register_buffer("cls_b", h.classifier.bias.detach().clone(), persistent=False)

    def _reduce(self, a: _Hf, y: torch.Tensor, h: int, w: int) -> torch.Tensor:
        if a.sequence_reduction_ratio <= 1:
            return y
        r = a.sequence_reduction
        if self.kernels:  # kernel == stride: patchify + GEMM (cuDNN picks a tf32 conv with dtype converts)
            k = a.sequence_reduction_ratio
            ho, wo = h // k, w // k
            p = y.unflatten(1, (h, w))[:, : ho * k, : wo * k].unflatten(2, (wo, k)).unflatten(1, (ho, k))
            p = p.permute(0, 1, 3, 2, 4, 5).reshape(y.shape[0], ho * wo, -1)  # [B, ho*wo, (kh, kw, C)]
            return r.layer_norm(F.linear(p, a._sr_w, a._sr_b))  # noqa: SLF001
        yr = r.sequence_reduction(y.unflatten(1, (h, w)).permute(0, 3, 1, 2))  # channels-last view
        return r.layer_norm(yr.permute(0, 2, 3, 1).flatten(1, 2))

    def _block(self, b: _Hf, x: torch.Tensor, h: int, w: int) -> torch.Tensor:
        a, mlp = b.attention, b.mlp
        nh, hd = a.num_attention_heads, a.head_dim
        y = b.layernorm_before(x)
        q = F.linear(y, a.q_proj.weight, a.q_proj.bias).unflatten(-1, (nh, hd)).transpose(1, 2)
        kv = F.linear(self._reduce(a, y, h, w), b._kv_w, b._kv_b).unflatten(-1, (2, nh, hd))  # noqa: SLF001
        o = F.scaled_dot_product_attention(q, kv[:, :, 0].transpose(1, 2), kv[:, :, 1].transpose(1, 2), scale=a.scaling)
        x = x + F.linear(o.transpose(1, 2).flatten(2), a.o_proj.weight, a.o_proj.bias)
        y = F.linear(b.layernorm_after(x), mlp.fc1.weight, mlp.fc1.bias)
        y = mlp.dwconv.dwconv(y.unflatten(1, (h, w)).permute(0, 3, 1, 2))
        y = F.gelu(y.permute(0, 2, 3, 1).flatten(1, 2))
        return x + F.linear(y, mlp.fc2.weight, mlp.fc2.bias)

    def _block_kernels(
        self, b: _Hf, x: torch.Tensor, y: torch.Tensor, *, hw: tuple[int, int], norm: torch.nn.LayerNorm
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """`(x', norm(x'))` of the block output `x'` from `x` and `y = layernorm_before(x)`: adds fused with norms."""
        h, w = hw
        a, mlp = b.attention, b.mlp
        nh, hd = a.num_attention_heads, a.head_dim
        q = F.linear(y, a.q_proj.weight, a.q_proj.bias).unflatten(-1, (nh, hd)).transpose(1, 2)
        kv = F.linear(self._reduce(a, y, h, w), b._kv_w, b._kv_b).unflatten(-1, (2, nh, hd))  # noqa: SLF001
        o = F.scaled_dot_product_attention(q, kv[:, :, 0].transpose(1, 2), kv[:, :, 1].transpose(1, 2), scale=a.scaling)
        x, y = _add_ln(x, F.linear(o.transpose(1, 2).flatten(2), a.o_proj.weight, a.o_proj.bias), b.layernorm_after)
        y = F.linear(y, mlp.fc1.weight, mlp.fc1.bias).unflatten(1, (h, w)).permute(0, 3, 1, 2)  # channels-last view
        y = fvm.dwconv(y, b._dw, mlp.dwconv.dwconv.bias, [1, 1], [1, 1], _GELU)  # noqa: SLF001
        return _add_ln(x, F.linear(y.permute(0, 2, 3, 1).flatten(1, 2), mlp.fc2.weight, mlp.fc2.bias), norm)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Normalised image `[B, 3, H, W]` -> logits `[B, H/4, W/4, classes]` (model dtype)."""
        x = x.to(self.cls_w.dtype).contiguous(memory_format=torch.channels_last)
        feats = []
        for st in self.stages:
            pe = st.patch_embeddings
            e = pe.proj(x)
            bsz, c, h, w = e.shape
            t = pe.layer_norm(e.permute(0, 2, 3, 1).reshape(bsz, h * w, c))
            del e
            if self.kernels:
                y = st.blocks[0].layernorm_before(t)
                norms = [*(b.layernorm_before for b in st.blocks[1:]), st.layer_norm]
                for b, norm in zip(st.blocks, norms, strict=True):
                    t, y = self._block_kernels(b, t, y, hw=(h, w), norm=norm)
                t = y
            else:
                for b in st.blocks:
                    t = self._block(b, t, h, w)
                t = st.layer_norm(t)
            feats.append(t.view(bsz, h, w, c))
            del t
            x = feats[-1].permute(0, 3, 1, 2)  # channels-last view for the next patch embedding
        del x  # the lateral list now owns the local references
        h4, w4 = feats[0].shape[1:3]
        acc = None
        for i in range(len(feats)):
            y = F.linear(feats.pop(0), getattr(self, f"head_w{i}"))  # consume each lateral at its own resolution
            if i and acc is not None and self._up_add(acc, y):
                del y
                continue
            if i:
                y = F.interpolate(y.permute(0, 3, 1, 2), (h4, w4), mode="bilinear", align_corners=False)
                y = y.permute(0, 2, 3, 1)
            acc = y.contiguous() if acc is None else acc.add_(y)
            del y
        assert acc is not None  # noqa: S101 - four stages
        return F.linear(F.relu_(acc.add_(self.head_b)), self.cls_w, self.cls_b)

    def _up_add(self, acc: torch.Tensor, y: torch.Tensor) -> bool:
        """Kernels: `acc += resize(y)` (fp16 NHWC) as one `seg_up` kernel, PyTorch's fp16 resize then add."""
        h4, w4 = acc.shape[1:3]
        if not (self.kernels and acc.dtype == y.dtype == torch.float16 and y.shape[-1] % 2 == 0 and y.is_contiguous()):
            return False
        from fastforks.kernels import seg_up  # noqa: PLC0415 - kernels backend only

        seg_up.up_add(y, acc, acc, (h4, w4), relu=False)
        return True


class Portable(Runner):
    """Plain PyTorch (SDPA attention, folded head): float32, or fp16 with channels-last convs on CUDA."""

    dtypes = ("float32", "float16")
    batch = None
    Params = Params

    def __init__(self, ctx: Context) -> None:
        """Build the network."""
        super().__init__(ctx)
        self.net = _Net(pretrained(ctx), ctx.torch_dtype, kernels=False).to(ctx.device)
        self.acc = False
        self.fused = False  # kernels: logits resize and argmax by `seg_up`

    def _input(self, image: torch.Tensor) -> tuple[torch.Tensor, tuple[tuple[int, int], ...]]:
        """The network input and the logits' resize steps (to the input size, then the image)."""
        h, w = image.shape[-2:]
        size = target_size(h, w, self.ctx.params.resize)
        size = (max(size[0], _MIN_SIDE), max(size[1], _MIN_SIDE))  # very thin images (aspect > 70): stretched
        fixed = self.ctx.params.resize[0] == "fixed"  # HF processor: PIL resize, logits straight to the image size
        steps = ((h, w),) if fixed else (size, (h, w))
        return scale(resize(image, size, pil=fixed), self.ctx.io), steps

    def _scores(self, image: torch.Tensor) -> tuple[torch.Tensor, tuple[tuple[int, int], ...]]:
        """Logits at 1/4 size `[B, classes, h, w]` and their resize steps (`_input`)."""
        x, steps = self._input(image)
        s = self._forward(x).permute(0, 3, 1, 2)
        return (s if self.fused else s.contiguous()), steps  # NCHW: faster PyTorch bilinear upsampling

    def _forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.acc:
            with fp16_accumulate():
                return self.net(x)
        return self.net(x)

    def _run(self, image: torch.Tensor) -> torch.Tensor:
        s, sizes = self._scores(image)
        return upsample(s, sizes, fused=self.fused)

    def __call__(self, image: torch.Tensor) -> dict[str, torch.Tensor]:
        """Logits `[B, classes, H, W]` of a batch."""
        return {"logits": self._run(image)}

    def labels(self, image: torch.Tensor) -> torch.Tensor:
        """Labels `[B, H, W]` of a batch: the argmax of the logits, class chunk by chunk (no full-size logits)."""
        s, sizes = self._scores(image)
        return upsample_argmax(s, sizes, fused=self.fused)

    def module(self) -> torch.nn.Module:
        """The network with its input handling: `[B, 3, H, W]` in `[0, 1]` -> logits `[B, classes, H, W]`."""
        return Forward(self.net.eval(), lambda _net, image: self._run(image))


class Kernels(Portable):
    """fp16-accumulate GEMMs, depthwise conv + GELU in one kernel, fused upsampling; a CUDA graph per repeated shape."""

    def __init__(self, ctx: Context) -> None:  # noqa: D107 - see Portable
        Runner.__init__(self, ctx)
        self.net = _Net(pretrained(ctx), ctx.torch_dtype, kernels=True).to(ctx.device)
        self.acc = True
        self.fused = True
        self._graphs = SmallShapeGraphs(super()._forward, pixels=_GRAPH_PIXELS, graphs=_GRAPHS)

    def _forward(self, x: torch.Tensor) -> torch.Tensor:
        return self._graphs(x)

    def release_graphs(self) -> None:
        """Free the CUDA graphs and their memory pool."""
        self._graphs.release()

    module = Runner.module


RUNNERS = {"portable": Portable, "kernels": Kernels}
# FASTFORKS_MLX_GRAPH=1 (diagnostics, tools/mlx_core_ab.py): the exported-graph port the hand-written network replaced
GRAPH_RUNNERS = {"portable_mlx": mlx_wrap.port(Portable), "kernels_mlx": mlx_wrap.port(Portable)}
