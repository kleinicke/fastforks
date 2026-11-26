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
aligned depth is written into one `[L, H, W]` float32 tensor on the device.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, cast

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from fastforks._core.half import pure_half
from fastforks._core.preprocess import mean_std
from fastforks._core.runner import host
from fastforks._core.tracing import in_onnx_export
from fastforks._core.upload import device_tensor
from fastforks.depth._runner import Forward, Runner, scale
from fastforks.shared import mlx_wrap
from fastforks.shared.depth_anything_v2 import DINOv2, fold_layer_scale, use_fast_vit, use_sdpa_attention

from .net.dpt_temporal import DPTHeadTemporal
from .net.motion_module.attention import GEGLU, FeedForward
from .net.motion_module.motion_module import TemporalAttention

if TYPE_CHECKING:
    from fastforks._core.mlx import mx
    from fastforks.depth._api import Clip
    from fastforks.depth._runner import Context

PATCH = 14  # fixed: the DINOv2 ViT-S/14 patch size of the checkpoints
INFER_LEN = 32  # fixed: upstream video_depth.py "infer settings, do not change" (the trained window)
OVERLAP = 10  # fixed: upstream infer settings
KEYFRAMES = (0, 12, 24, 25, 26, 27, 28, 29, 30, 31)  # fixed: upstream infer settings
INTERP_LEN = 8  # fixed: upstream infer settings
STEP = INFER_LEN - OVERLAP
DECODE_BATCH = 4  # fixed: the upstream head's decoder micro-batch size
_OUTPUT_BATCH = 2  # fixed: bound the eager full-resolution output convolution workspace
_ENCODER_BATCH_BYTES = 192 << 20
_LARGE_FRAME_BYTES = 48 << 20
_ENCODER_BATCH = 8  # fixed: CUDA encoder chunk for bounded temporary activations
_LARGE_ENCODER_BATCH = 4  # fixed: smaller encoder chunk for high-resolution clips
_DIRECT_OUTPUT_BYTES = 128 << 20
_TEMPORAL_CUDA_BYTES = 128 << 20
_TEMPORAL_CHUNK_BYTES = 64 << 20
ALIGN = OVERLAP - INTERP_LEN  # frames 0 and 1 of a window: keyframes 0 and 12 of the previous one
MAX_RATIO = 1.78  # fixed: upstream: "process video with ratio smaller than 16:9 due to memory limitation"
_CONFIGS = {  # fixed: upstream run.py model_configs (per `arch`)
    "vits": {"features": 64, "out_channels": [48, 96, 192, 384]},
}
_LAYERS = {"vits": [2, 5, 8, 11]}  # fixed: upstream intermediate_layer_idx (per `arch`)


@dataclass(frozen=True)
class Params:
    """Variant `params` + load options."""

    arch: str  # "vits"
    short_side: int  # lower bound of both resized sides (upstream input_size)
    metric: bool  # metric depth (no scale + shift alignment between windows)


def network_size(h: int, w: int, short_side: int) -> tuple[int, int]:
    """Upstream `infer_video_depth` resize for `h x w` frames (16:9 cap, then lower bound, multiples of 14)."""
    ratio = max(h, w) / min(h, w)
    if ratio > MAX_RATIO:
        short_side = round(int(short_side * 1.777 / ratio) / PATCH) * PATCH
    s = max(short_side / h, short_side / w)

    def multiple(x: float) -> int:
        y = round(x / PATCH) * PATCH
        return y if y >= short_side else math.ceil(x / PATCH) * PATCH

    return multiple(s * h), multiple(s * w)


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


def _key(ctx: Context) -> str:
    return "depth" if ctx.params.metric else "inverse_depth"


def _scale_shift(p: torch.Tensor, t: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Upstream `compute_scale_and_shift_full` (all-ones mask): least squares `t ~ s * p + b`; `(1, 0)` if singular."""
    p, t = p.flatten().float(), t.flatten().float()
    a00, a01, a11 = (p * p).sum().double(), p.sum().double(), float(p.numel())
    b0, b1 = (p * t).sum().double(), t.sum().double()
    det = a00 * a11 - a01 * a01
    ok = det != 0
    safe = torch.where(ok, det, torch.ones_like(det))
    s = torch.where(ok, (a11 * b0 - a01 * b1) / safe, torch.ones_like(det))
    b = torch.where(ok, (-a01 * b0 + a00 * b1) / safe, torch.zeros_like(det))
    return s.float(), b.float()


def _blend(
    out: torch.Tensor, depth: torch.Tensor, reference: list[torch.Tensor], start: int, *, metric: bool
) -> tuple[torch.Tensor, torch.Tensor]:
    """Align the window and blend the overlap in the upstream operation order."""
    if metric:
        factor = torch.ones((), device=depth.device)
        shift = torch.zeros((), device=depth.device)
    else:
        factor, shift = _scale_shift(depth[:ALIGN], torch.stack(reference))
    for i in range(min(INTERP_LEN, depth.shape[0] - ALIGN)):
        frame = start + ALIGN + i
        weight = i / (INTERP_LEN - 1)
        out[frame] = out[frame] * (1 - weight) + (depth[ALIGN + i] * factor + shift).clamp_min(0) * weight
    if depth.shape[0] > OVERLAP:
        out[start + OVERLAP : start + depth.shape[0]] = (depth[OVERLAP:] * factor + shift).clamp_min(0)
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
        self, out: torch.Tensor, depth: torch.Tensor, reference: list[torch.Tensor], start: int, *, more: bool
    ) -> None:
        depth = F.interpolate(depth[:, None], out.shape[-2:], mode="bilinear", align_corners=True)[:, 0]
        if reference:
            factor, shift = _blend(out, depth, reference, start, metric=self.ctx.params.metric)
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
        out = torch.empty((n, hh, ww), device=image.device, dtype=torch.float32)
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
            self._write_window(out, d, ref, start, more=more)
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


def _partial_head(head: DPTHeadTemporal, feats: list[torch.Tensor], h: int, w: int, valid: int) -> torch.Tensor:
    """Adapt ByteDance's DPT head to decode only the output prefix of a padded window.

    All four motion modules still see the full 32 frames. Only the operations after
    the last motion module can drop padded frames without changing the real frames.
    """
    ph, pw = h // PATCH, w // PATCH
    maps = []
    for i, tokens in enumerate(feats[::2]):
        x = tokens
        if head.use_clstoken:
            readout = feats[2 * i + 1].unsqueeze(1).expand_as(x)
            x = head.readout_projects[i](torch.cat((x, readout), -1))
        x = x.transpose(1, 2).reshape(INFER_LEN, x.shape[-1], ph, pw).contiguous(memory_format=head.fastforks_layout)
        maps.append(head.resize_layers[i](head.projects[i](x)))

    low, mid, high, coarse = maps
    del maps
    scratch = head.scratch
    low = scratch.layer1_rn(low)
    mid = scratch.layer2_rn(mid)
    high = scratch.layer3_rn(_temporal(head.motion_modules[0], high))
    coarse = scratch.layer4_rn(_temporal(head.motion_modules[1], coarse))
    path = scratch.refinenet4(coarse, size=high.shape[2:])
    del coarse
    path = _temporal(head.motion_modules[2], path)
    path = scratch.refinenet3(path, high, size=mid.shape[2:])
    del high
    path = _temporal(head.motion_modules[3], path)

    result = []
    for start in range(0, valid, DECODE_BATCH):
        section = slice(start, min(start + DECODE_BATCH, valid))
        x = scratch.refinenet2(path[section], mid[section], size=low.shape[2:])
        x = scratch.refinenet1(x, low[section])
        x = F.interpolate(scratch.output_conv1(x), (h, w), mode="bilinear", align_corners=True)
        with torch.autocast("cuda", enabled=False):
            depth = scratch.output_conv2(x.float()).to(x.dtype)
        result.append(F.relu(depth[:, 0]).float())
    return result[0] if len(result) == 1 else torch.cat(result)


class Kernels(_Video):
    """fp16 network: the `fastbb` DINOv2 (`use_fast_vit`) and the portable runner's fp16 head.

    `use_fast_vit`: fp16-accumulate GEMMs and flash attention; the head: SDPA temporal attention, the last output conv
    in fp32.
    """

    def __init__(self, ctx: Context) -> None:
        """Build the network, convert the encoder and the head."""
        super().__init__(ctx)
        self.net = _cpu_net(ctx).to(ctx.device)
        use_fast_vit(self.net.pretrained)
        pure_half(self.net.head, fp32=[self.net.head.scratch.output_conv2])
        self.net.head.fastforks_layout = torch.channels_last  # token maps as the convs store them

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
        self, out: torch.Tensor, depth: torch.Tensor, reference: list[torch.Tensor], start: int, *, more: bool
    ) -> None:
        size = out.shape[-2:]
        frames = depth.shape[0]
        if frames * math.prod(size) * out.element_size() < _DIRECT_OUTPUT_BYTES or not _eager_gpu(out):
            super()._write_window(out, depth, reference, start, more=more)
            return
        target = out[start : start + frames]
        if not reference:
            torch.ops.aten.upsample_bilinear2d.out(depth[:, None], size, align_corners=True, out=target[:, None])
            if more:
                reference.extend((target[0].clone(), target[KEYFRAMES[1]].clone()))
            return

        # Alignment and overlap blending still consume the original resized values. Only the unblended tail writes
        # directly into the result.
        overlap = F.interpolate(depth[:OVERLAP, None], size, mode="bilinear", align_corners=True)[:, 0]
        factor, shift = _blend(out, overlap, reference, start, metric=self.ctx.params.metric)
        if frames > OVERLAP:
            tail = target[OVERLAP:]
            torch.ops.aten.upsample_bilinear2d.out(depth[OVERLAP:, None], size, align_corners=True, out=tail[:, None])
            tail.mul_(factor).add_(shift).clamp_min_(0)
        if more:
            # Keyframe 12 falls after the blended overlap and is already aligned in the written tail.
            reference[1] = target[KEYFRAMES[1]].clone()

    def _window(self, feats: list[torch.Tensor], h: int, w: int, valid: int) -> torch.Tensor:
        """Use the shortened per-frame decoder for the last, possibly padded window."""
        if valid == INFER_LEN:
            return super()._window(feats, h, w, valid)
        return _partial_head(self.net.head, feats, h, w, valid)


def _numpy_scale_shift(p: np.ndarray, t: np.ndarray) -> tuple[float, float]:
    """`_scale_shift` on the host: least squares `t ~ s * p + b` (sums in float64); `(1, 0)` if singular."""
    p, t = p.ravel(), t.ravel()
    a00, a01, a11 = float((p * p).sum(dtype=np.float64)), float(p.sum(dtype=np.float64)), float(p.size)
    b0, b1 = float((p * t).sum(dtype=np.float64)), float(t.sum(dtype=np.float64))
    det = a00 * a11 - a01 * a01
    if det == 0:
        return 1.0, 0.0
    return (a11 * b0 - a01 * b1) / det, (-a01 * b0 + a00 * b1) / det


class MlxPortable(Runner):
    """Apple MLX (`device="mlx"`): the DINOv2 encoder and the temporal DPT head in MLX operations, float32 or fp16.

    NumPy in and out (`arrays`): the window loop of `_Video._video` (keyframe feature cache, alignment and blending)
    with the frame resize (bicubic + normalisation), the head's resizes and the blending in MLX, the two-frame
    least-squares fit on the host. The depth is kept on the host as one `[L, H, W]` float32 array.
    """

    dtypes = ("float32", "float16")
    arrays = "numpy"
    batch = 1  # a batch is independent images; `DepthModel.video` passes the whole video
    video = True
    clip_frames = True
    Params = Params
    cache_mb = 128  # the port's own buffer cache limit (MB); see the sweep in the commit message

    def __init__(self, ctx: Context) -> None:
        """Convert or read the cached weights and build the MLX network."""
        super().__init__(ctx)
        from fastforks._core.mlx import converted, request_cache  # noqa: PLC0415 - needs the mlx extra

        from . import mlx_net  # noqa: PLC0415

        p32 = converted(
            ctx, mlx_net.LAYOUT, lambda: mlx_net.prepare(ctx.state_dict()), dtype=ctx.dtype, fp32=mlx_net.dav2.fp32
        )
        self.engine = mlx_net.Engine(p32, ctx.params.arch, ctx.dtype)
        norm = mean_std(ctx.io)
        if norm is None:
            msg = f"video_depth_anything: the MLX runner normalises with a mean / std, the card has {ctx.io.input!r}"
            raise ValueError(msg)
        self.norm = norm
        request_cache(self, self.cache_mb)

    def _encode_frames(self, image: Clip | np.ndarray, ids: list[int], size: tuple[int, int]) -> list[mx.array]:
        from fastforks._core.mlx import mx  # noqa: PLC0415 - needs the mlx extra
        from fastforks.shared import mlx_resize  # noqa: PLC0415 - Metal kernels

        x = mlx_resize.bicubic(mx.array(image[ids]), size, *self.norm)
        return self.engine.encode(x)

    def _write(self, out: np.ndarray, d: mx.array, reference: list[np.ndarray], start: int, *, more: bool) -> None:
        """Resize a window's depth `[frames, h, w]` to the frame size, align it to the previous window and write it."""
        from fastforks._core.mlx import mx  # noqa: PLC0415 - needs the mlx extra
        from fastforks.shared import mlx_resize  # noqa: PLC0415 - Metal kernels

        frames = d.shape[0]
        depth = mlx_resize.bilinear_aligned(d[:, None], out.shape[-2:])[:, 0]
        if not reference:
            mx.eval(depth)
            host = np.asarray(depth)
            out[:frames] = host
            if more:
                reference.extend((host[0].copy(), host[KEYFRAMES[1]].copy()))
            return
        if self.ctx.params.metric:
            factor, shift = 1.0, 0.0
        else:
            head = np.asarray(depth[:ALIGN])
            factor, shift = _numpy_scale_shift(head, np.stack(reference))
        new = mx.maximum(depth[ALIGN:] * factor + shift, 0)  # float32, as torch's `depth * factor + shift`
        blend = min(INTERP_LEN, frames - ALIGN)
        if blend > 0:
            weight = np.arange(blend, dtype=np.float32) / np.float32(INTERP_LEN - 1)
            old = mx.array(out[start + ALIGN : start + ALIGN + blend])
            w = mx.array(weight)[:, None, None]
            mixed = old * (1 - w) + new[:blend] * w
            new = mx.concatenate([mixed, new[blend:]]) if frames - ALIGN > blend else mixed
        mx.eval(new)
        out[start + ALIGN : start + frames] = np.asarray(new)
        if more:
            reference[1] = out[start + KEYFRAMES[1]].copy()

    def __call__(  # ty: ignore[invalid-method-override] - an array runner: NumPy in and out
        self,
        image: Clip | np.ndarray,
        _intrinsics: np.ndarray | None,
    ) -> dict[str, np.ndarray]:
        """Relative inverse depth (metric depth for metric checkpoints) of one video `[L, 3, H, W]`, aligned."""
        from fastforks._core.mlx import mx  # noqa: PLC0415 - needs the mlx extra

        n, _, hh, ww = image.shape
        h, w = network_size(hh, ww, self.ctx.params.short_side)
        out = np.empty((n, hh, ww), np.float32)
        cache_ids: list[int] = []
        cache: list[mx.array] = []
        ids: list[int] = []
        ref: list[np.ndarray] = []
        end = max(1, n - ALIGN)
        for start in range(0, end, STEP):
            valid = min(INFER_LEN, n - start)
            more = start + STEP < end
            prev, ids = ids, [min(start + i, n - 1) for i in range(INFER_LEN)]  # padded with the last frame
            if prev:
                ids[:OVERLAP] = [prev[k] for k in KEYFRAMES]
            new = [i for i in sorted(set(ids)) if i not in cache_ids]
            pool_ids, pool = cache_ids + new, cache
            if new:  # the last window may hold only seen frames (keyframes and padding)
                fresh = self._encode_frames(image, new, (h, w))
                pool = [mx.concatenate((c, f)) for c, f in zip(cache, fresh, strict=True)] if cache else fresh
                del fresh
            pos = {f: k for k, f in enumerate(pool_ids)}
            if ids == pool_ids:
                window = pool
            else:
                sel = mx.array([pos[i] for i in ids], dtype=mx.int32)
                window = [mx.take(t, sel, axis=0) for t in pool]
            cache_ids = sorted({ids[k] for k in KEYFRAMES}) if more else []
            if cache_ids:
                keep = mx.array([pos[i] for i in cache_ids], dtype=mx.int32)
                cache = [mx.take(t, keep, axis=0) for t in pool]
                mx.eval(cache)
            else:
                cache = []
            del pool
            d = self.engine.window(window, h // PATCH, w // PATCH, valid)
            del window
            self._write(out, d, ref, start, more=more)
            del d
        return {_key(self.ctx): out}


RUNNERS = {
    "portable": Portable,
    "kernels": Kernels,
    "portable_mlx": MlxPortable,
    "kernels_mlx": MlxPortable,
}
GRAPH_RUNNERS = {  # `FASTFORKS_MLX_GRAPH=1`: the exported-graph translation the hand port replaced
    "portable_mlx": mlx_wrap.port(Portable, attrs=(), methods=("_encode", "_window")),
    "kernels_mlx": mlx_wrap.port(Portable, attrs=(), methods=("_encode", "_window")),
}
