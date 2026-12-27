"""Video Depth Anything runners: weights -> network and the portable / kernels forward passes of a whole video.

A runner call takes one video in time order (`[L, 3, H, W]`; the model's `video`; a batch of the model runs frame by
frame, `batch = 1`). Both runners follow upstream `infer_video_depth`:

- resize so that both sides are at least `short_side` and multiples of 14 (aspect kept, bicubic; videos wider than
  16:9 lower `short_side` by the aspect ratio, as upstream), normalise with the ImageNet mean / std
- windows of 32 frames every 22 frames (the video padded with copies of its last frame); in each window after the
  first, the first 10 frames are keyframes 0, 12, 24..31 of the previous window
- each window's depth: ReLU, bilinear (`align_corners=True`) to the frame size
- relative models: the window is aligned to the previous one by a least-squares scale + shift between its first two
  frames and the aligned keyframes 0 and 12 (sums in float32); the 8 overlapping frames blend linearly from the old
  to the new estimate; metric models skip the scale + shift.

The DINOv2 encoder runs per frame, so its features of frames already seen in the previous window (the keyframes, the
padding copies) are reused instead of recomputed: the same values, about a third less encoder work per window. The
aligned depth is one `[L, H, W]` float32 tensor on the device, or on the host when the results are NumPy arrays: then
the device holds one window of it, whatever the length of the video.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, cast

import torch
import torch.nn.functional as F
from torch import nn

from fastforks._core import arrays
from fastforks._core.half import pure_half
from fastforks._core.runner import host
from fastforks._core.tracing import in_onnx_export
from fastforks._core.upload import device_tensor
from fastforks.depth._runner import Forward, Runner, scale
from fastforks.shared import mlx_wrap
from fastforks.shared.depth_anything_v2 import DINOv2, fold_layer_scale, use_fast_vit, use_sdpa_attention
from fastforks.shared.depth_anything_v2.fused import FusedHead

from .net.dpt_temporal import DPTHeadTemporal
from .net.motion_module.attention import GEGLU, FeedForward
from .net.motion_module.motion_module import TemporalAttention
from .params import (
    ALIGN,
    INFER_LEN,
    INTERP_LEN,
    KEYFRAMES,
    OVERLAP,
    PATCH,
    STEP,
    Params,
    _key,
    network_size,
)

if TYPE_CHECKING:
    from fastforks.depth._api import Clip
    from fastforks.depth._runner import Context
    from fastforks.kernels.dpt_fused import DptFused

    from .net.motion_module.motion_module import TemporalModule, TemporalTransformerBlock

DECODE_BATCH = 4  # fixed: the upstream head's decoder micro-batch size
_OUTPUT_BATCH = 2  # fixed: bound the eager full-resolution output convolution workspace
_ENCODER_BATCH_BYTES = 192 << 20
_LARGE_FRAME_BYTES = 48 << 20
_ENCODER_BATCH = 8  # fixed: CUDA encoder chunk for bounded temporary activations
_LARGE_ENCODER_BATCH = 4  # fixed: smaller encoder chunk for high-resolution clips
_DIRECT_OUTPUT_BYTES = 128 << 20
_TEMPORAL_CUDA_BYTES = 128 << 20
_TEMPORAL_CHUNK_BYTES = 64 << 20
_CONFIGS = {  # fixed: upstream run.py model_configs (per `arch`)
    "vits": {"features": 64, "out_channels": [48, 96, 192, 384]},
}
_LAYERS = {"vits": [2, 5, 8, 11]}  # fixed: upstream intermediate_layer_idx (per `arch`)


class Net(nn.Module):
    """Upstream `VideoDepthAnything`: encoder + temporal DPT head (`forward` / `infer_video_depth`: the runners)."""

    def __init__(self, arch: str) -> None:
        """The network of one encoder size."""
        super().__init__()
        self.pretrained = DINOv2(model_name=arch)
        cfg = _CONFIGS[arch]
        self.head = DPTHeadTemporal(
            self.pretrained.embed_dim, cfg["features"], use_bn=False, out_channels=cfg["out_channels"]
        )


class SdpaTemporalAttention(TemporalAttention):
    """`TemporalAttention` with fused `scaled_dot_product_attention` (same maths as upstream's baddbmm / softmax)."""

    def _attention(self, query, key, value, attention_mask=None):  # noqa: ANN001, ANN202 - upstream signature
        if attention_mask is not None:  # upstream TemporalAttention asserts no mask
            msg = "TemporalAttention: no attention mask"
            raise ValueError(msg)
        q, k, v = (t.unflatten(0, (-1, self.heads)) for t in (query, key, value))  # [B, heads, frames, head_dim]
        out = F.scaled_dot_product_attention(q, k, v, scale=self.scale)
        return self.reshape_batch_dim_to_heads(out.flatten(0, 1))


class _DirectTemporalAttention(SdpaTemporalAttention):
    """Keep the position and head axes separate so SDPA can read the three projection views."""

    def reshape_heads_to_batch_dim(self, tensor: torch.Tensor) -> torch.Tensor:
        """Use `[positions, heads, frames, channels]` in the unsliced eager path."""
        if self._slice_size is None and _eager_gpu(tensor):
            return tensor.unflatten(-1, (self.heads, -1)).transpose(1, 2)
        return super().reshape_heads_to_batch_dim(tensor)

    def _attention(self, query, key, value, attention_mask=None):  # noqa: ANN001, ANN202 - upstream signature
        if query.ndim != 4 or attention_mask is not None:  # noqa: PLR2004 - direct `[positions, heads, frames, channels]`
            return super()._attention(query, key, value, attention_mask)
        if query.shape[-2] != INFER_LEN or key.shape[-2] != INFER_LEN:
            # Keep the original layout for variable-length and cached calls.
            q, k, v = (t.flatten(0, 1).contiguous() for t in (query, key, value))
            return super()._attention(q, k, v)
        out = F.scaled_dot_product_attention(query, key, value, scale=self.scale)
        return out.transpose(1, 2).flatten(2).contiguous()


def _eager_gpu(x: torch.Tensor) -> bool:
    return x.device.type in {"cuda", "mps"} and not (
        torch.compiler.is_compiling() or torch.jit.is_tracing() or in_onnx_export() or torch.is_grad_enabled()
    )


class _WorkspaceGEGLU(GEGLU):
    """Reuse the fresh GELU result during eager CUDA / MPS inference (MPS: float16 GELU, no float32 detour)."""

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """Apply the original gate and retain its contiguous output layout."""
        if not _eager_gpu(hidden_states):
            return super().forward(hidden_states)
        projected, gate = self.proj(hidden_states).chunk(2, dim=-1)
        return F.gelu(gate).mul_(projected)


class _ChunkedFeedForward(FeedForward):
    """Bound the GEGLU projection workspace while retaining all temporal attention tokens."""

    cuda_bands = False

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """Apply the independent token MLP in chunks into the final output."""
        x = hidden_states.reshape(-1, hidden_states.shape[-1])
        # GEGLU projects both gates to 4 C each.
        row_bytes = 8 * x.shape[-1] * x.element_size()
        rows = max(1, _TEMPORAL_CHUNK_BYTES // row_bytes)
        large_cuda = self.cuda_bands and x.is_cuda and x.shape[0] * row_bytes >= _TEMPORAL_CUDA_BYTES
        if x.shape[0] <= rows or not ((x.device.type == "mps" or large_cuda) and _eager_gpu(x)):
            return super().forward(hidden_states)
        out = x.new_empty(x.shape[0], cast("nn.Linear", self.net[-1]).out_features)
        for i in range(0, x.shape[0], rows):
            out[i : i + rows] = super().forward(x[i : i + rows])
        return out.view(*hidden_states.shape[:-1], -1)


class _DepthOutput(nn.Sequential):
    """Bound the full-resolution FP32 convolution workspace to two frames."""

    def forward(self, input: torch.Tensor) -> torch.Tensor:  # noqa: A002 - match nn.Sequential.forward
        """Project each frame independently, keeping the decoder's original output order."""
        project = super().forward
        if input.shape[0] <= _OUTPUT_BATCH or not _eager_gpu(input):
            return project(input)
        return torch.cat([project(frames) for frames in input.split(_OUTPUT_BATCH)])


def _cpu_net(ctx: Context) -> Net:
    net = Net(ctx.params.arch)
    net.load_state_dict(ctx.state_dict())
    # The direct layout reduces native reserve. The async allocator reserves more for a short clip with it.
    direct = ctx.mode == "kernels" and ctx.device.type == "cuda" and torch.cuda.get_allocator_backend() == "native"
    for m in net.modules():
        if isinstance(m, TemporalAttention):
            m.__class__ = _DirectTemporalAttention if direct else SdpaTemporalAttention
        elif ctx.dtype == "float16" and isinstance(m, GEGLU):
            m.__class__ = _WorkspaceGEGLU
        elif isinstance(m, FeedForward):
            m.__class__ = _ChunkedFeedForward
            cast("_ChunkedFeedForward", m).cuda_bands = ctx.mode == "kernels"
    if ctx.dtype == "float16":
        net.head.scratch.output_conv2.__class__ = _DepthOutput
    return net.eval()


def _scale_shift(p: torch.Tensor, t: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Upstream `compute_scale_and_shift_full` (all-ones mask): least squares `t ~ s * p + b`; `(1, 0)` if singular."""
    p, t = p.flatten().float(), t.flatten().float()
    host = "cpu" if p.device.type == "mps" else p.device  # MPS has no float64
    a00, a01, b0, b1 = torch.stack(((p * p).sum(), p.sum(), (p * t).sum(), t.sum())).to(host).double()
    a11 = float(p.numel())
    det = a00 * a11 - a01 * a01
    ok = det != 0
    safe = torch.where(ok, det, torch.ones_like(det))
    s = torch.where(ok, (a11 * b0 - a01 * b1) / safe, torch.ones_like(det))
    b = torch.where(ok, (-a01 * b0 + a00 * b1) / safe, torch.zeros_like(det))
    return s.float().to(p.device), b.float().to(p.device)


def _blend(
    out: torch.Tensor, depth: torch.Tensor, reference: list[torch.Tensor], *, metric: bool
) -> tuple[torch.Tensor, torch.Tensor]:
    """Align the window and blend its overlap with the previous one (in `out`) in the upstream operation order."""
    if metric:
        factor = torch.ones((), device=depth.device)
        shift = torch.zeros((), device=depth.device)
    else:
        factor, shift = _scale_shift(depth[:ALIGN], torch.stack(reference))
    for i in range(min(INTERP_LEN, depth.shape[0] - ALIGN)):
        frame = ALIGN + i
        weight = i / (INTERP_LEN - 1)
        out[frame] = out[frame] * (1 - weight) + (depth[frame] * factor + shift).clamp_min(0) * weight
    if depth.shape[0] > OVERLAP:
        out[OVERLAP : depth.shape[0]] = (depth[OVERLAP:] * factor + shift).clamp_min(0)
    return factor, shift


class _Video(Runner):
    """The windowing / alignment of `infer_video_depth`; subclasses run the encoder and the head."""

    batch = 1  # a batch is independent images; `DepthModel.video` passes the whole video
    video = True
    clip_frames = True  # `video` passes a `Clip`: one window of frames on the device, not the whole video
    Params = Params
    compiled_methods = ("_encode", "_window")  # the networks; the windowing loop stays eager
    net: Net

    def _encode(self, x: torch.Tensor) -> list[torch.Tensor]:
        """Normalised frames `[n, 3, h, w]` -> `[tokens, cls] * 4` of the head's encoder layers."""
        feats = self.net.pretrained.get_intermediate_layers(x, _LAYERS[self.ctx.params.arch], return_class_token=True)
        return [t for pair in feats for t in pair]

    def _window(self, feats: list[torch.Tensor], h: int, w: int, valid: int) -> torch.Tensor:
        """Encoder features of the 32 frames of a window -> float32 depth `[valid, h, w]` (ReLU)."""
        pairs = [(feats[i], feats[i + 1]) for i in range(0, len(feats), 2)]
        d = self.net.head(pairs, h // PATCH, w // PATCH, INFER_LEN, return_hidden_states=False)[0]
        return F.relu(d[:valid, 0]).float()  # upstream resizes to (h, w) first: the same size, an exact copy

    def _encode_frames(self, image: torch.Tensor | Clip, ids: list[int], size: tuple[int, int]) -> list[torch.Tensor]:
        frames = F.interpolate(image[ids], size, mode="bicubic", align_corners=False)
        return self._encode(scale(frames, self.ctx.io))

    def _write_window(
        self, out: torch.Tensor, depth: torch.Tensor, reference: list[torch.Tensor], *, more: bool
    ) -> None:
        """The window's frames into `out` (from its first frame on), aligned to the window before it."""
        depth = F.interpolate(depth[:, None], out.shape[-2:], mode="bilinear", align_corners=True)[:, 0]
        if reference:
            factor, shift = _blend(out, depth, reference, metric=self.ctx.params.metric)
            if more:
                reference[1] = (depth[KEYFRAMES[1]] * factor + shift).clamp_min(0)
        else:
            out[: depth.shape[0]] = depth
            if more:
                reference.extend((depth[0].clone(), depth[KEYFRAMES[1]].clone()))

    def _video(self, image: torch.Tensor | Clip) -> torch.Tensor:
        """`[L, 3, H, W]` RGB in `[0, 1]` (one video in time order) -> aligned float32 depth `[L, H, W]`.

        `image[ids]` is all the loop reads of the frames: a `Clip` converts and moves only those to the device.
        """
        n, _, hh, ww = image.shape
        h, w = network_size(hh, ww, self.ctx.params.short_side)
        # NumPy results: the device holds one window (`part`), its finished frames go to the host
        split = not isinstance(image, torch.Tensor) and arrays.get_outputs() == "numpy" and image.device.type != "cpu"
        out = torch.empty((n, hh, ww), device="cpu" if split else image.device, dtype=torch.float32)
        part = torch.empty((min(n, INFER_LEN) if split else 0, hh, ww), device=image.device, dtype=torch.float32)
        cache_ids: list[int] = []
        cache: list[torch.Tensor] = []
        ids: list[int] = []
        ref: list[torch.Tensor] = []
        # An overlap containing only the alignment anchors yields no new or blended output.
        end = max(1, n - ALIGN)
        for start in range(0, end, STEP):
            valid = min(INFER_LEN, n - start)
            more = start + STEP < end
            prev, ids = ids, [min(start + i, n - 1) for i in range(INFER_LEN)]  # padded with the last frame
            if prev:
                ids[:OVERLAP] = [prev[k] for k in KEYFRAMES]
            uniq = sorted(set(ids))
            new = [i for i in uniq if i not in cache_ids]
            pool_ids, pool = cache_ids + new, cache
            if new:  # the last window may hold only seen frames (keyframes and padding)
                fresh = self._encode_frames(image, new, (h, w))
                pool = [torch.cat((c, f)) for c, f in zip(cache, fresh, strict=True)] if cache else fresh
                del fresh
            pos = {f: k for k, f in enumerate(pool_ids)}
            if ids == pool_ids:
                window = pool
            else:
                sel = device_tensor([pos[i] for i in ids], device=image.device)
                window = [t[sel] for t in pool]
            # Only these keyframes can reappear in the next window. The head consumes
            # the assembled window; release the full encoder pool before it runs.
            cache_ids = sorted({ids[k] for k in KEYFRAMES}) if more else []
            keep = device_tensor([pos[i] for i in cache_ids], device=image.device, dtype=torch.long)
            cache = [t[keep] for t in pool] if cache_ids else []
            del pool
            d = self._window(window, h, w, valid)
            del window
            if split:
                self._write_window(part, d, ref, more=more)
                stop = STEP if more else valid  # the next window still blends the frames after `STEP`
                out[start : start + stop] = part[:stop]
                if more:
                    part[:OVERLAP] = part[STEP : STEP + OVERLAP]
            else:
                self._write_window(out[start:], d, ref, more=more)
            del d
        return out

    @host
    def __call__(self, image: torch.Tensor | Clip, intrinsics: torch.Tensor | None) -> dict[str, torch.Tensor]:  # noqa: ARG002 - unused
        """Relative inverse depth (metric depth for metric checkpoints) of one video (the batch, in time order)."""
        return {_key(self.ctx): self._video(image)}


class Portable(_Video):
    """Plain PyTorch with fused SDPA attention (encoder and temporal modules).

    float32, or the network in fp16 (no autocast; the last output conv runs in fp32), channels-last on CUDA and NCHW
    on MPS (channels-last ran the head 25 % slower there: 827 ms against 630 ms per 32-frame window at 480x640).
    """

    dtypes = ("float32", "float16")

    def __init__(self, ctx: Context) -> None:
        """Build the network."""
        super().__init__(ctx)
        self.net = _cpu_net(ctx).to(ctx.device)
        use_sdpa_attention(self.net.pretrained)
        fold_layer_scale(self.net.pretrained)
        self.half = ctx.dtype == "float16"
        if self.half:
            pure_half(self.net, fp32=[self.net.head.scratch.output_conv2], channels_last=ctx.device.type != "mps")
            if ctx.device.type != "mps":
                self.net.head.fastforks_layout = torch.channels_last  # token maps as the convs store them

    def _encode(self, x: torch.Tensor) -> list[torch.Tensor]:
        return super()._encode(x.half() if self.half else x)

    def module(self) -> torch.nn.Module:
        """The network with its windowing: a video `[L, 3, H, W]` in `[0, 1]` -> depth `[L, H, W]`."""
        return Forward(self.net, lambda _net, image: self._video(image))


def _temporal(module: nn.Module, frames: torch.Tensor) -> torch.Tensor:
    """Run a temporal module on one clip and return its refined feature maps."""
    temporal, _ = module(frames.transpose(0, 1).unsqueeze(0), None, None, None)
    return temporal[0].transpose(0, 1)


class _FrameMotion:
    """A motion module (ape encoding, one transformer block) on `frame_attn` and `dpt_fused` GEMMs.

    NHWC `[F, gh, gw, C]` fp16 in and out. The token rows stay frame-major `[F, gh * gw, C]` throughout (no layout
    copies): GroupNorm, proj_in, per attention block LayerNorm + positional encoding, one packed q / k / v GEMM, the
    across-frames attention and the output projection added in place; the GEGLU feed-forward in row chunks (bounded
    `[rows, 8 C]` workspace); proj_out with the module input added in its epilogue.
    """

    def __init__(self, module: nn.Module, k: DptFused) -> None:
        from fastforks.kernels import frame_attn  # noqa: PLC0415 - gated lib

        tt = cast("TemporalModule", module).temporal_transformer
        (blk,) = cast("list[TemporalTransformerBlock]", list(tt.transformer_blocks))
        self.k, self.fa = k, frame_attn
        self.gn = (tt.norm.num_groups, tt.norm.weight, tt.norm.bias, tt.norm.eps)
        self.proj_in, self.proj_out = (tt.proj_in.weight, tt.proj_in.bias), (tt.proj_out.weight, tt.proj_out.bias)
        attention = cast("list[TemporalAttention]", list(blk.attention_blocks))
        norms = cast("list[nn.LayerNorm]", list(blk.norms))
        self.attn = []
        for a, n in zip(attention, norms, strict=True):
            if a.pos_encoder is None:
                msg = "Frame attention requires an absolute position table"
                raise ValueError(msg)
            pe = cast("torch.Tensor", a.pos_encoder.pe)[0].to(torch.float16).contiguous()
            qkv = torch.cat([a.to_q.weight, a.to_k.weight, a.to_v.weight]).contiguous()
            out = cast("nn.Linear", a.to_out[0])
            self.attn.append(((n.weight, n.bias, n.eps), pe, qkv, (out.weight, out.bias), a.heads, a.scale))
        self.ff_norm = (blk.ff_norm.weight, blk.ff_norm.bias, blk.ff_norm.eps)
        ff1 = cast("GEGLU", blk.ff.net[0]).proj
        ff2 = cast("nn.Linear", blk.ff.net[2])
        self.ff1 = (ff1.weight, ff1.bias)
        self.ff2 = (ff2.weight, ff2.bias)
        # GEGLU projection chunks of half the L2 (>= 16 MB): the fa_geglu and ff2 reads mostly hit L2
        # (RTX 5060 Ti, 32 MB L2: 64 -> 16 MB chunks = -0.9 ms per 32-frame window)
        l2 = torch.cuda.get_device_properties(tt.proj_in.weight.device).L2_cache_size
        self.ff_chunk = min(_TEMPORAL_CHUNK_BYTES, max(16 << 20, l2 // 2))

    @staticmethod
    def supported(module: nn.Module) -> bool:
        """Whether `module` has the structure this path computes (else the module runs)."""
        tt = cast("TemporalModule", module).temporal_transformer
        if len(tt.transformer_blocks) != 1:
            return False
        blk = cast("TemporalTransformerBlock", tt.transformer_blocks[0])
        return all(
            a.pos_encoder is not None
            and a.group_norm is None
            and a.to_q.bias is None
            and a.to_k.bias is None
            and a.to_v.bias is None
            and isinstance(a.to_out[0], nn.Linear)
            for a in cast("list[TemporalAttention]", list(blk.attention_blocks))
        ) and isinstance(blk.ff.net[0], GEGLU)

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        """Refined NHWC maps of one clip's `[F, gh, gw, C]` (F <= 32)."""
        k, fa = self.k, self.fa
        f, gh, gw, c = x.shape
        p, m = gh * gw, x.numel() // c
        groups, gw_, gb, eps = self.gn
        h = k.gemm(fa.group_norm(x, groups, gw_, gb, eps).view(m, c), *self.proj_in)
        for ln, pe, wqkv, (wo, bo), heads, sc in self.attn:
            qkv = k.gemm(fa.layer_norm(h, *ln, pe=pe[:f], positions=p), wqkv)
            k.gemm(fa.attention(qkv, f, p, heads, sc), wo, bo, res=h, out=h)
            del qkv
        n = fa.layer_norm(h, *self.ff_norm)
        rows = max(1, self.ff_chunk // (16 * c))  # the [rows, 8 C] fp16 GEGLU projection
        for i in range(0, m, rows):
            u = k.gemm(n[i : i + rows], *self.ff1)
            k.gemm(fa.geglu(u), *self.ff2, res=h[i : i + rows], out=h[i : i + rows])
            del u
        del n
        return k.gemm(h, *self.proj_out, res=x.view(m, c)).view(f, gh, gw, c)


class _TemporalHead(FusedHead):
    """`DPTHeadTemporal` on the `dpt_fused` head (dense NHWC fp16), the fp16 motion modules between its stages.

    The motion modules run on the channels-last views of the NHWC maps (or, with the gated `frame_attn` lib, as
    `_FrameMotion` on the NHWC maps themselves). After the last one, the fusion blocks and the output convs decode
    `DECODE_BATCH` frames at a time and only the window's valid prefix (the frames are independent there).
    """

    def __init__(self, head: DPTHeadTemporal, device: torch.device, k: DptFused) -> None:
        super().__init__(head, device, k)
        self.motion = head.motion_modules
        self.frame: list[_FrameMotion | None] = []

    def use_frame_attn(self) -> None:
        """Run the motion modules on `frame_attn` (after the head's fp16 conversion)."""
        self.frame = [_FrameMotion(mm, self.k) if _FrameMotion.supported(mm) else None for mm in self.motion]

    def _temporal(self, i: int, x: torch.Tensor) -> torch.Tensor:
        fast = self.frame[i] if self.frame else None
        if fast is not None and x.shape[0] <= INFER_LEN and x.is_contiguous():
            return fast(x)
        y = _temporal(self.motion[i], x.permute(0, 3, 1, 2))
        return y.permute(0, 2, 3, 1).contiguous()

    def _lateral(self, i: int, t: torch.Tensor, gh: int, gw: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Layer `i` tokens -> its `layer*_rn` map and that map's ReLU (motion modules 0 / 1 on layers 3 / 4)."""
        k = self.k
        (wp, bp), rz, rn = self.projects[i], self.resize[i], self.rn[i]
        x = k.gemm(t.contiguous(), wp, bp).view(t.shape[0], gh, gw, -1)
        if rz is not None and rz[0] == "deconv":
            _, wg, bg, s = rz
            x = k.gemm(x, wg, bg, shuffle=(gh, gw, s, s))
        elif rz is not None:
            x = self._conv(x, rz[1:])
        if i >= 2:  # noqa: PLR2004 - layers 3 and 4 pass the first two motion modules
            x = self._temporal(i - 2, x)
        r = x.new_empty((*x.shape[:3], rn[0].shape[0]))
        return self._conv(x, rn, y2=r), r

    def _size(self, i: int, gh: int, gw: int) -> tuple[int, int]:
        """Height, width of layer `i`'s map."""
        rz = self.resize[i]
        if rz is None:
            return gh, gw
        if rz[0] == "deconv":
            return rz[3] * gh, rz[3] * gw
        w, _, pad, stride = rz[1:]
        return (gh + 2 * pad - w.shape[1]) // stride + 1, (gw + 2 * pad - w.shape[2]) // stride + 1

    def window(self, tokens: list[torch.Tensor], gh: int, gw: int, valid: int) -> torch.Tensor:
        """Tokens `[32, gh * gw, C]` of the 4 layers -> ReLU depth `[valid, 14 gh, 14 gw]` (fp32).

        Layers 1 and 2 feed only the per-frame decoder: their maps are built per decoded slice of valid frames.
        """
        high = self._lateral(2, tokens[2], gh, gw)
        coarse, relu = self._lateral(3, tokens[3], gh, gw)
        p = self._fuse(3, coarse, None, relu, (high[0].shape[1], high[0].shape[2]))
        del coarse, relu
        p = self._temporal(2, p)
        p = self._fuse(2, p, *high, self._size(1, gh, gw))
        del high
        p = self._temporal(3, p)
        low = self._size(0, gh, gw)
        out = []
        for start in range(0, valid, DECODE_BATCH):
            s = slice(start, min(start + DECODE_BATCH, valid))
            q = self._fuse(1, p[s], *self._lateral(1, tokens[1][s], gh, gw), low)
            q = self._fuse(0, q, *self._lateral(0, tokens[0][s], gh, gw), (2 * low[0], 2 * low[1]))
            q = self._conv(q, self.oc1)
            out.append(self._output(q, gh, gw))
            del q
        return out[0] if len(out) == 1 else torch.cat(out)


class Kernels(_Video):
    """fp16 network: the fast DINOv2 (`use_fast_vit`, `dpt_fused` epilogues) and the `dpt_fused` head.

    `use_fast_vit`: fused GEMMs and flash attention; the head: `_TemporalHead` (the 1-channel output conv in
    fp32), SDPA temporal attention in its motion modules.
    """

    replays = False  # no CUDA graphs

    def __init__(self, ctx: Context) -> None:
        """Build the network, convert the encoder and the head."""
        from fastforks.kernels.dpt_fused import load as load_dpt_fused  # noqa: PLC0415 - torch runners only

        super().__init__(ctx)
        net = _cpu_net(ctx)
        k = load_dpt_fused(ctx.device)
        self.head = _TemporalHead(net.head, ctx.device, k)
        for name in ("projects", "resize_layers", "scratch"):  # converted into `self.head`
            delattr(net.head, name)
        self.net = net.to(ctx.device)
        use_fast_vit(self.net.pretrained, fused=k)
        pure_half(self.net.head)
        if "frame_attn" in ctx.card.kernel_libs_on(ctx.device):  # gated: motion modules on NHWC rows (kgap_trt/vda2)
            self.head.use_frame_attn()

    def _encode_frames(self, image: torch.Tensor | Clip, ids: list[int], size: tuple[int, int]) -> list[torch.Tensor]:
        # Clip reads convert each requested RGB frame to float32. Bound that full-resolution copy as well as the
        # encoder's intermediate activations.
        frame_bytes = math.prod(image.shape[1:]) * torch.float32.itemsize
        batch = _LARGE_ENCODER_BATCH if frame_bytes >= _LARGE_FRAME_BYTES else _ENCODER_BATCH
        if len(ids) <= batch or len(ids) * frame_bytes <= _ENCODER_BATCH_BYTES:
            return super()._encode_frames(image, ids, size)
        output = []
        for start in range(0, len(ids), batch):
            part = super()._encode_frames(image, ids[start : start + batch], size)
            if not output:
                output = [t.new_empty((len(ids), *t.shape[1:])) for t in part]
            for dst, src in zip(output, part, strict=True):
                dst[start : start + src.shape[0]].copy_(src)
        return output

    def _write_window(
        self, out: torch.Tensor, depth: torch.Tensor, reference: list[torch.Tensor], *, more: bool
    ) -> None:
        size = out.shape[-2:]
        frames = depth.shape[0]
        if frames * math.prod(size) * out.element_size() < _DIRECT_OUTPUT_BYTES or not _eager_gpu(out):
            super()._write_window(out, depth, reference, more=more)
            return
        target = out[:frames]
        if not reference:
            torch.ops.aten.upsample_bilinear2d.out(depth[:, None], size, align_corners=True, out=target[:, None])
            if more:
                reference.extend((target[0].clone(), target[KEYFRAMES[1]].clone()))
            return

        # Alignment and overlap blending still consume the original resized values. Only the unblended tail writes
        # directly into the result.
        overlap = F.interpolate(depth[:OVERLAP, None], size, mode="bilinear", align_corners=True)[:, 0]
        factor, shift = _blend(out, overlap, reference, metric=self.ctx.params.metric)
        if frames > OVERLAP:
            tail = target[OVERLAP:]
            torch.ops.aten.upsample_bilinear2d.out(depth[OVERLAP:, None], size, align_corners=True, out=tail[:, None])
            tail.mul_(factor).add_(shift).clamp_min_(0)
        if more:
            # Keyframe 12 falls after the blended overlap and is already aligned in the written tail.
            reference[1] = target[KEYFRAMES[1]].clone()

    def _window(self, feats: list[torch.Tensor], h: int, w: int, valid: int) -> torch.Tensor:
        return self.head.window(feats[::2], h // PATCH, w // PATCH, valid)


RUNNERS = {
    "portable": Portable,
    "kernels": Kernels,
}
GRAPH_RUNNERS = {  # `FASTFORKS_MLX_GRAPH=1`: the exported-graph translation the hand port replaced
    "portable_mlx": mlx_wrap.port(Portable, attrs=(), methods=("_encode", "_window")),
    "kernels_mlx": mlx_wrap.port(Portable, attrs=(), methods=("_encode", "_window")),
}
