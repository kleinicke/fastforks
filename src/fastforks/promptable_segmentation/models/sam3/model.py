"""SAM 3 runners: weights -> network, and the portable / kernels passes (image concepts; `video`: `video.py`).

Both follow upstream `Sam3Processor` / transformers `Sam3Model` (text and exemplar-box prompts) and its
post-processing:

- input: the image as uint8, `Resize((1008, 1008))` (antialiased bilinear on uint8, as torchvision), `/ 255`,
  normalised with mean / std 0.5; CPU: the uint8 resize itself (exact), CUDA: a float resize rounded to integers
- image: ViT trunk (windows of 24 x 24 tokens, 4 global layers, axial RoPE) + the neck's 4x / 2x / 1x levels
- text: CLIP byte-level BPE (pure Python, `tokenizer.py`), the real tokens through the CLIP text encoder, projected
- exemplar boxes (optional, positive or negative): normalised by the image size, `(cx, cy, w, h)`, encoded by the
  geometry encoder (ROI align on the 72 x 72 level, see `net/sam3.py`); boxes without text use the text "visual"
- prompt: the text tokens + the geometry encoder's box tokens and CLS token (always run, as upstream)
- DETR encoder on the 72 x 72 level, decoder with 200 queries + presence token, dot-product scores, mask decoder
- output (the API): score = sigmoid(logit) * sigmoid(presence), kept above `threshold` (upstream
  `confidence_threshold` 0.5), boxes scaled to the input size, mask logits bilinearly upsampled to the input size and
  thresholded at 0

Portable runs the trunk, neck, text encoder, DETR encoder, mask decoder and every attention block in float16 on CUDA;
the residual streams, norms and MLPs of the geometry encoder and DETR decoder, and the scoring, in
float32. Kernels (`fast.py`) replaces the trunk and neck by fp16 kernels and
runs the heads' float16 linear layers on the fused GEMM.

`video` (frame-0 points / boxes / masks) loads the tracker on its first call: the frames go through the same
trunk (kernels: the fused trunk) and the tracker's own neck (kernels: the neck kernels), the tracker heads
in float32 and its memory modules in the compute dtype.
"""

from __future__ import annotations

import bisect
import sys
import threading
from functools import partial
from itertools import islice
from typing import TYPE_CHECKING, cast

import numpy as np
import torch
import torch.nn.functional as F

from fastforks._core.checkpoint import load_mapped_safetensors, load_strict
from fastforks._core.errors import InputError, OptionsError
from fastforks._core.patch import override
from fastforks._core.runner import host
from fastforks._core.upload import device_tensor, to_device
from fastforks.promptable_segmentation._runner import (
    Context,
    FilteredConcepts,
    Forward,
    Runner,
    StoredVideoFrames,
    scale,
)
from fastforks.shared import mlx_wrap
from fastforks.shared.activations import linear_relu
from fastforks.shared.clip_tokenizer import ClipTokenizer
from fastforks.shared.cuda_graphs import GraphCache, graph_replay_allowed
from fastforks.shared.frame_prefetch import prefetch_tensors, stepped
from fastforks.shared.host_blocks import StreamedModuleList
from fastforks.shared.host_copies import store_frames
from fastforks.shared.pil_resize import pil_bilinear
from fastforks.shared.spatial_rope import spatial_attention
from fastforks.shared.text_cache import TextCache

from .decoder import prepare_decoder
from .host_masks import sparse_foreground
from .native import detector_state, is_native, multiplex_state
from .net.multiplex import MemoryLayer, MultiplexTrackerModel
from .net.sam3 import (
    UNUSED,
    Attention,
    ClipTextModel,
    Exemplars,
    FpnLayer,
    Neck,
    Sam3,
    TextEncoder,
    VisionEncoder,
    ViT,
    cxcywh_to_xyxy,
    grid_position_encoding,
    roi_weights,
    rope_pairs,
    rope_tables,
)
from .net.tracker import TrackerModel
from .params import BOX_BUCKET, CONTEXT, GRID, LOGIT_CLAMP, MASK, ROI, SIZE, VISUAL, WINDOW, Params
from .session31 import concept_video
from .session_masks import MemoryMasks, SessionMasks
from .session_nms import score_order_nms
from .session_output import PendingFrame
from .session_policy import CONFIRM_FRAMES
from .video import Tracker
from .video31 import MultiplexTracker, supplied_mask_logits

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Iterator
    from pathlib import Path

    from .net.sam3 import DecoderMLP, Mlp, PromptVisionLayer

PATCH = 14  # fixed: ViT patch size
GLOBAL_LAYERS = (7, 15, 23, 31)  # fixed: ViT layers with global attention
VOCAB = 49408  # fixed: CLIP vocabulary
QUERIES = 200  # fixed: DETR queries
_BITS = tuple(1 << i for i in range(7, -1, -1))  # as `np.packbits`: the first pixel is the highest bit
_MASK_RESIZE_PIXELS = 8 << 20  # at most 32 MiB of fp32 resize output per group, except for one oversized mask
BUCKETS = (8, 16, CONTEXT)  # fixed: kernels pads the tokens to one of these counts (one CUDA graph each)
PREFIX = "detector_model."  # fixed: the image detector's keys in model.safetensors (the rest is the video tracker)
TRACKER = ("tracker_model.", "tracker_neck.")  # the video tracker's keys (not loaded); every other tensor must fit
TRACKER_UNUSED = ("fpn_layers.3.",)  # fixed: the tracker neck's 0.5x level (upstream drops it)


def build() -> Sam3:
    """The SAM 3 image detector (untrained; build under `torch.device("meta")` to skip initialisation)."""
    vit = ViT(dim=1024, depth=32, heads=16, mlp=4736, patch=PATCH, window=WINDOW, globals_=GLOBAL_LAYERS)
    text = ClipTextModel(vocab=VOCAB, context=CONTEXT, dim=1024, depth=24, heads=16, mlp=4096)
    return Sam3(VisionEncoder(vit, Neck(1024, 256)), TextEncoder(text))


def _mapped_detector(ctx: Context) -> bool:
    """Consider independent checkpoint mappings only for the verified Linux CUDA detector."""
    return (
        sys.platform == "linux"
        and ctx.device.type == "cuda"
        and ctx.variant.ref == "sam3@1"
        and not ctx.params.stream
        and ctx.user_weights is None
        and ctx.user_state is None
    )


def _detector_state(path: Path, expected: set[str]) -> dict[str, torch.Tensor]:
    """Give large detector tensors independent COW mappings so consumed source pages can leave RSS."""

    def rename(key: str) -> str | None:
        name = key.removeprefix(PREFIX)
        return None if name not in expected and name.startswith((*TRACKER, *UNUSED)) else name

    return load_mapped_safetensors(path, rename=rename)


def _image_mlp(mlp: Mlp, x: torch.Tensor) -> torch.Tensor:
    """Image encoder feed-forward block with the first projection and ReLU combined."""
    return mlp.fc2(linear_relu(mlp.fc1, x))


def _axis_bias(mlp: DecoderMLP, x: torch.Tensor) -> torch.Tensor:
    """Two-layer box bias projection on one coordinate axis."""
    if x.numel() != QUERIES * GRID * 2 and not mlp.layer1.weight.is_contiguous():
        # Keep the original reduction order on other grids and batches, including with TF32 enabled.
        return mlp.layer2(F.relu(F.linear(x, mlp.layer1.weight.contiguous(), mlp.layer1.bias)))
    return mlp.layer2(linear_relu(mlp.layer1, x))


def _detector_relu(net: Sam3) -> None:
    """Fuse the wide image and box position ReLUs, leaving the short prompt MLPs alone."""
    for layer in net.detr_encoder.layers:
        mlp = cast("PromptVisionLayer", layer).mlp
        if mlp.act is F.relu:
            override(mlp, _image_mlp)
    decoder = net.detr_decoder
    for axis in (decoder.box_rpb_embed_x, decoder.box_rpb_embed_y):
        if axis.layer3 is None:
            override(axis, _axis_bias)


def load_net(ctx: Context) -> Sam3:
    """`build()` with the checkpoint's detector weights (CPU, float32; the tracker's keys are skipped)."""
    sd = None if _mapped_detector(ctx) else ctx.state_dict(0, strip="")
    if sd is not None:  # a native facebookresearch/sam3 file (SAM 3.1) or the transformers one
        sd = detector_state(sd) if is_native(sd) else {k.removeprefix(PREFIX): v for k, v in sd.items()}
    with torch.device("meta"):
        net = build()
    if sd is None:
        sd = _detector_state(ctx.weights()[0], set(net.state_dict()))
    load_strict(net, sd, f"{ctx.variant.ref} checkpoint", unused=(*TRACKER, *UNUSED), assign=True)
    if ctx.device.type == "cuda":
        _detector_relu(net)
    return net.eval()


def _stream_text(net: Sam3, device: torch.device) -> None:
    """Keep the 24 text layers (600 MB in float16) in host memory: they run once per new prompt."""
    encoder = net.text_encoder.text_model.encoder
    encoder.layers = StreamedModuleList(encoder.layers, device)  # ty: ignore[invalid-assignment]


def load_tracker(ctx: Context) -> tuple[TrackerModel, Neck]:
    """The video tracker (`tracker_model.*`) and its neck (`tracker_neck.*`; CPU, float32)."""
    sd = ctx.state_dict(0, strip="")
    what = f"{ctx.variant.ref} checkpoint"
    if is_native(sd):
        msg = (
            f"{what}: SAM 3 video needs the transformers tracker weights. Load sam3.1 for the native multiplex tracker."
        )
        raise OptionsError(msg)
    with torch.device("meta"):
        tracker, neck = TrackerModel(), Neck(1024, 256)
    for mod, prefix, unused in ((tracker, TRACKER[0], ()), (neck, TRACKER[1], TRACKER_UNUSED)):
        part = {k.removeprefix(prefix): v for k, v in sd.items() if k.startswith(prefix)}
        load_strict(mod, part, what, unused=unused, assign=True)
    return tracker.eval(), neck.eval()


def half_parts(net: Sam3) -> list[torch.nn.Module]:
    """The detector parts that run in float16 on CUDA.

    The DETR encoder, the mask decoder, and the attention blocks of the geometry encoder and the DETR decoder (their
    residual streams, norms and MLPs stay float32).
    """
    attn = [m for m in (*net.geometry_encoder.modules(), *net.detr_decoder.modules()) if isinstance(m, Attention)]
    return [net.detr_encoder, net.mask_decoder, *attn]


def _pool_axes(boxes: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """SAM 3 ROI alignment on a square grid, batching the two axes and all exemplars on the CPU."""
    if not len(boxes):
        return roi_weights(boxes, GRID, GRID)
    xyxy = cxcywh_to_xyxy(boxes) * GRID
    start, end = xyxy.view(-1, 2, 2).unbind(1)
    step = (end - start).clamp_min(1).reshape(-1, 1, 1) / ROI
    samples = step.ceil()
    index = torch.arange(int(samples.max()), dtype=torch.float32)
    bins = torch.arange(ROI, dtype=torch.float32)[:, None]
    pos = start.reshape(-1, 1, 1) + bins * step + (index + 0.5) * step / samples
    # Extra samples in shorter bins contribute zero. Preserve the reference accumulation order.
    inside = (index < samples) & (pos >= -1) & (pos <= GRID)
    pos = pos.clamp_(0, GRID - 1)
    lower = pos.long()
    fraction = pos - lower
    weights = torch.zeros(len(step), ROI, GRID, dtype=torch.float32)
    weights.scatter_add_(2, lower, (1 - fraction) * inside)
    weights.scatter_add_(2, (lower + 1).clamp_max_(GRID - 1), fraction * inside)
    cols, rows = weights.div_(samples).view(-1, 2, ROI, GRID).unbind(1)
    return rows.contiguous(), cols.contiguous()


def exemplars(boxes: torch.Tensor, labels: torch.Tensor | None, device: torch.device, pad: int = 0) -> Exemplars:
    """Exemplar boxes `[N, 4]` (normalised `x0, y0, x1, y1`, float32) and labels `[N]` (1 / 0; `None`: all 1).

    `pad >= N`: padded to `pad` boxes (zero boxes and ROI weights, label 0), marked in `valid` (`None` without `pad`).
    """
    boxes = boxes.float().cpu()
    n = boxes.shape[0]
    x0, y0, x1, y1 = boxes.unbind(-1)  # as Sam3Processor: box_xyxy_to_cxcywh
    cxcywh = torch.stack([(x0 + x1) / 2, (y0 + y1) / 2, (x1 - x0), (y1 - y0)], dim=-1)
    lab = torch.ones(n, dtype=torch.long) if labels is None else labels.long().cpu()
    pool_y, pool_x = _pool_axes(cxcywh)
    valid = None
    if pad:
        extra = pad - n
        cxcywh = F.pad(cxcywh, (0, 0, 0, extra))
        lab = F.pad(lab, (0, extra))
        pool_y, pool_x = F.pad(pool_y, (0, 0, 0, 0, 0, extra)), F.pad(pool_x, (0, 0, 0, 0, 0, extra))
        valid = to_device((torch.arange(pad) < n).float()[None], device)
    return Exemplars(
        to_device(cxcywh[None], device),
        to_device(lab[None], device),
        to_device(pool_y[None], device),
        to_device(pool_x[None], device),
        valid,
    )


def prepare(image: torch.Tensor, ctx: Context, *, exact: bool) -> torch.Tensor:
    """`[1, 3, H, W]` uint8 RGB or floats in `[0, 1]` -> the normalised float32 `[1, 3, 1008, 1008]` input.

    `exact`: the uint8 resize of upstream (CPU only); else a float resize rounded to integers (within 1 / 255).
    """
    u = image if image.dtype == torch.uint8 else (image * 255).round_()
    if exact:
        x = F.interpolate(u.to(torch.uint8), (SIZE, SIZE), mode="bilinear", antialias=True, align_corners=False)
    else:
        x = (
            F.interpolate(u.float(), (SIZE, SIZE), mode="bilinear", antialias=True, align_corners=False)
            .round_()
            .clamp_(0, 255)
        )
    return scale(x.float().div_(255), ctx.io)


def _session_image(image: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    """Pillow byte resize and normalization used by text-prompted video sessions."""
    byte = image if image.dtype == torch.uint8 else (image * 255).round().to(torch.uint8)
    return pil_bilinear(byte, (SIZE, SIZE)).float().div_(255).half().sub_(0.5).mul_(2).to(dtype)


def _spatial_cross(  # noqa: PLR0913, PLR0917 - MemoryLayer.cross
    q: torch.Tensor,
    image_keys: torch.Tensor,
    memory_keys: torch.Tensor,
    pos: torch.Tensor,
    value: torch.Tensor,
    rope: torch.Tensor,
    pointers: int,
) -> torch.Tensor:
    return spatial_attention(q, image_keys + memory_keys + pos, value, rope, pointers)


class _Sam3(Runner):
    """Text and / or exemplar-box prompt -> all instances; the detector heads in float32 (shared by both backends)."""

    Params = Params
    uint8_input = True
    prompts = frozenset({"text", "boxes", "points", "masks"})  # boxes: exemplars of the concept
    mask_size = (MASK, MASK)
    low_res_clamp = LOGIT_CLAMP
    min_iou = 0.8  # fixed: as SAM 2, whose decoder it is
    compiled_methods = ("embed", "detect")  # text features are cached outside the compiled detector
    video = streams_video = True
    video_prompts = frozenset({"points", "boxes", "masks"})  # the tracker's prompts (frame 0)
    _supplied_logits = staticmethod(supplied_mask_logits)
    net: Sam3
    _multiplex: tuple[MultiplexTracker, object, object] | None = None
    _video: tuple[Tracker, object] | None = None  # the tracker, its neck as the backend runs it

    def __init__(self, ctx: Context) -> None:
        """Tokenizer (weight files 1, 2), the 72 x 72 position encoding."""
        super().__init__(ctx)
        if ctx.params.stream and ctx.device.type != "cuda":
            msg = "SAM 3 stream=True requires CUDA for image encoder transfers"
            raise OptionsError(msg)
        files = ctx.weights()
        self.text_video = ctx.variant.ref == "sam3.1@1"
        self.video_embeddings = True
        self.tokenizer = ClipTokenizer(files[1], files[2], CONTEXT)
        self._text = TextCache[str, torch.Tensor](ctx.device, 32)
        self.pos = grid_position_encoding(GRID, GRID, ctx.device)

    @property
    def direct_concepts(self) -> bool:
        """Compiled encoders and decoders still exchange complete pyramids."""
        return self.ctx.device.type == "cuda" and not hasattr(self, "_ff_eager")

    @host
    def image_concepts(
        self,
        image: torch.Tensor,
        text: str | None,
        boxes: torch.Tensor | None,
        labels: torch.Tensor | None,
        *,
        threshold: float,
    ) -> dict[str, torch.Tensor]:
        """Avoid both high-resolution convolutions if there are no matching queries."""
        ex = None if boxes is None or not len(boxes) else exemplars(boxes, labels, self.ctx.device)
        result = self._detect_frame(
            self._image_trunk(image), VISUAL if text is None else text, threshold=threshold, ex=ex
        )
        keep = result.pop("queries")
        result["scores"] = result["scores"].index_select(0, keep)
        return self.select_concepts(FilteredConcepts(result, threshold), threshold)

    def _image_trunk(self, image: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    def _prompt_features(self, features: dict[str, torch.Tensor]) -> None:
        """Save image-only attention and no-box geometry for subsequent eager prompts."""
        top = features["fpn2"].flatten(2).transpose(1, 2)
        pos = self.pos.flatten(2).transpose(1, 2).expand(top.shape[0], -1, -1)
        layer = cast("PromptVisionLayer", self.net.detr_encoder.layers[0])
        dtype = layer.mlp.fc1.weight.dtype
        features["first_image"] = layer.attend_image(top.to(dtype), pos.to(dtype))
        features["text_geometry"] = self.net.geometry_encoder(top.float(), pos)

    def text(self, ids: torch.Tensor) -> torch.Tensor:
        """Token ids `[1, T]` -> projected text features `[1, T, 256]` float32."""
        net = self.net
        h = net.text_encoder.text_model(ids)
        return net.text_projection(h.float())

    def segment_concept(
        self,
        features: dict[str, torch.Tensor],
        text: str | None,
        boxes: torch.Tensor | None = None,
        labels: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Every query's prediction for a text and / or exemplar-box prompt on one image.

        Args:
            features: `embed` output.
            text: The concept; `None`: "visual" (boxes only, as upstream).
            boxes: Exemplar boxes `[N, 4]` normalised `x0, y0, x1, y1` (CPU float32), or `None`.
            labels: `[N]` 1 (positive) / 0 (negative); `None`: all positive.

        Returns:
            `scores [200]` (sigmoid(logit) * sigmoid(presence)), `boxes [200, 4]` (normalised `x0, y0, x1, y1`),
            `pred_masks [200, 288, 288]` mask logits, all float32.
        """
        return self._segment_concept(features, text, boxes, labels)

    def _segment_concept(
        self,
        features: dict[str, torch.Tensor],
        text: str | None,
        boxes: torch.Tensor | None,
        labels: torch.Tensor | None,
        *,
        skip_masks_below: float | None = None,
    ) -> dict[str, torch.Tensor]:
        dev = self.ctx.device
        encoded = self._text.get(VISUAL if text is None else text, self._encode_text)
        ex = None if boxes is None or not len(boxes) else exemplars(boxes, labels, dev)
        fpn = [features["fpn0"], features["fpn1"], features["fpn2"]]
        return self.detect(
            encoded,
            fpn,
            ex=ex,
            skip_masks_below=skip_masks_below,
            text_geometry=features.get("text_geometry"),
            first_image=features.get("first_image"),
        )

    def _encode_text(self, prompt: str) -> torch.Tensor:
        return self.text(device_tensor([self.tokenizer(prompt)], device=self.ctx.device))

    def concept(
        self,
        ids: torch.Tensor,
        fpn: list[torch.Tensor],
        valid: torch.Tensor | None = None,
        ex: Exemplars | None = None,
        *,
        skip_masks_below: float | None = None,
    ) -> dict[str, torch.Tensor]:
        """`segment_concept` on token ids `[1, T]` and the neck levels; `valid [1, T]` float marks padding with 0."""
        return self.detect(self.text(ids), fpn, valid, ex, skip_masks_below=skip_masks_below)

    def detect(  # noqa: PLR0913 - detector inputs and optional reusable geometry
        self,
        encoded: torch.Tensor,
        fpn: list[torch.Tensor],
        valid: torch.Tensor | None = None,
        ex: Exemplars | None = None,
        *,
        skip_masks_below: float | None = None,
        text_geometry: torch.Tensor | None = None,
        first_image: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Run the detector with precomputed text features and the image pyramid."""
        if torch.compiler.is_compiling():
            skip_masks_below = None
        logits, presence, boxes, masks = self.net.detect(
            fpn,
            self.pos,
            encoded,
            valid,
            ex,
            skip_masks_below=skip_masks_below,
            text_geometry=text_geometry,
            first_image=first_image,
        )
        out = {"scores": (logits.sigmoid() * presence.sigmoid())[0], "boxes": boxes[0], "pred_masks": masks[0]}
        # Only the single-image eager detector gathers every tensor before mask projection.
        if skip_masks_below is not None and logits.shape[0] == 1 and logits.is_cuda:
            return FilteredConcepts(out, skip_masks_below)
        return out

    def predict(  # noqa: PLR0913 - the interface's signature
        self,
        features: dict[str, torch.Tensor],
        size: tuple[int, int],
        *,
        points: torch.Tensor | None,
        labels: torch.Tensor | None,
        boxes: torch.Tensor | None,
        masks: torch.Tensor | None,
        multimask: bool,
    ) -> dict[str, torch.Tensor]:
        """The object under the clicks and / or in a previous mask, from the tracker's frame-0 decoder.

        Transformers `Sam3TrackerModel` (3.1: the interactive half of its multiplex tracker, in bfloat16 as `video`).
        `boxes` is never given: the boxes of a SAM 3 image call are exemplars (`segment_concept`).

        Raises:
            InputError: Embeddings saved by a version without clicks.
        """
        del boxes
        mux = self.ctx.variant.ref == "sam3.1@1"
        engine, neck = self._multiplex_tracker()[:2] if mux else self._tracker()
        bf16 = mux and self.multiplex_bf16
        if "click2" not in features:  # kept in the call's features for its next group of prompts
            if "trunk" not in features:
                msg = "these embeddings are from a fastforks version without clicks for SAM 3: embed the image again"
                raise InputError(msg)
            levels = self._track_levels(features["trunk"], neck)
            with torch.autocast(self.ctx.device.type, dtype=torch.bfloat16, enabled=bf16):
                levels = engine.click_levels(levels if bf16 else [x.float() for x in levels])
            features |= {f"click{i}": x for i, x in enumerate(levels)}
        coords = None if points is None else self._to_input(points, size)
        labs = None if labels is None else labels.int()
        fine = [features["click0"], features["click1"]]
        with torch.autocast(self.ctx.device.type, dtype=torch.bfloat16, enabled=bf16):
            low, iou, _, _ = engine.decode(features["click2"], fine, coords, labs, masks, multimask)
        return {"pred_masks": low, "iou_scores": iou}

    def _to_input(self, points: torch.Tensor, size: tuple[int, int]) -> torch.Tensor:
        """`[P, N, 2]` points in pixels of the image -> pixels of the network input."""
        return points.float() / device_tensor([size[1], size[0]], device=self.ctx.device, dtype=torch.float32) * SIZE

    def upsample(self, pred_masks: torch.Tensor, size: tuple[int, int]) -> torch.Tensor:
        """Mask logits `[P, M, 288, 288]` -> `[P, M, H, W]` (bilinear, as upstream post-processing)."""
        return F.interpolate(pred_masks, size, mode="bilinear", align_corners=False)

    def _tracker(self) -> tuple[Tracker, object]:
        """The tracker and its neck, loaded on the first `video` call (image use does not hold them).

        The heads run in float32, the memory modules and the neck in the compute dtype.
        """
        if self._video is None:
            ctx = self.ctx
            m, neck = load_tracker(ctx)
            for mod in (m.memory_attention, m.memory_encoder):
                mod.to(ctx.torch_dtype)
            m = m.to(ctx.device)
            self._video = (Tracker(m, ctx.torch_dtype), self._track_neck(neck))
        return self._video

    def _multiplex_tracker(self) -> tuple[MultiplexTracker, object, object]:
        if self._multiplex is None:
            ctx = self.ctx
            state = ctx.state_dict(0, strip="")
            what = f"{ctx.variant.ref} multiplex tracker"
            with torch.device("meta"):
                model = MultiplexTrackerModel()
                necks = [Neck(1024, 256), Neck(1024, 256)]
            tracker, interactive, propagation = multiplex_state(state)
            load_strict(model, tracker, what, assign=True)
            for neck, weights in zip(necks, (interactive, propagation), strict=True):
                load_strict(neck, weights, what, assign=True)
            engine = MultiplexTracker(model.float().to(ctx.device).eval(), bf16_positions=self.multiplex_bf16)
            if self.multiplex_bf16:
                for layer in model.memory_attention.layers:
                    if isinstance(layer, MemoryLayer):
                        layer.attend = spatial_attention
                        layer.cross = _spatial_cross
            engine.mask_logits = self._supplied_logits
            self._multiplex = (
                engine,
                self._track_neck(necks[0]),
                self._track_neck(necks[1]),
            )
        return self._multiplex

    def _track_neck(self, neck: Neck) -> object:
        """The tracker neck as the backend runs it."""
        raise NotImplementedError

    @staticmethod
    def session_memory(low: torch.Tensor) -> SessionMasks:
        """Prepare per-frame mask memory for the active multiplex groups."""
        return MemoryMasks(low)

    def _detection_level(self, trunk: torch.Tensor, index: int) -> torch.Tensor:
        return self.net.vision_encoder.neck.fpn_layers[index](trunk)

    def session_detect(self, trunk: torch.Tensor, text: str) -> dict[str, torch.Tensor]:
        """Score the coarse image level before building fine levels for passing queries."""
        return self._detect_frame(trunk, text)

    def _detect_frame(
        self, trunk: torch.Tensor, text: str, *, threshold: float | None = None, ex: Exemplars | None = None
    ) -> dict[str, torch.Tensor]:
        """Share coarse scoring and lazy mask features between video and single-image detection."""
        top = self._detection_level(trunk, -1)
        state = self.net.score_queries(top, self.pos, self._text.get(text, self._encode_text), exemplars=ex)
        scores = (state.logits.sigmoid() * state.presence.sigmoid())[0]
        if threshold is None:
            order = scores.argsort(descending=True)
            queries = order[scores[order] > 0.4]  # noqa: PLR2004 - released video proposal threshold
        else:
            # Image masks are projected in original query order, then sorted by select_concepts.
            queries = (scores > threshold).nonzero().flatten()
        if len(queries):
            fpn = [self._detection_level(trunk, 0), self._detection_level(trunk, 1), top]
            del trunk
            masks = self.net.project_masks(state, fpn, queries)[0]
        else:
            masks = scores.new_empty((0, *self.mask_size))
        return {"scores": scores, "queries": queries, "boxes": state.boxes[0, queries], "pred_masks": masks}

    @property
    def multiplex_bf16(self) -> bool:
        """Use BF16 tracker arithmetic on devices with native support."""
        dev = self.ctx.device
        return (
            dev.type == "cuda"
            and self.ctx.torch_dtype != torch.float32
            and torch.cuda.get_device_capability(dev)[0] >= 8  # noqa: PLR2004 - native bfloat16
        )

    def _video_trunks(
        self, frames: Callable[[int], torch.Tensor], n_frames: int, *, text: bool
    ) -> Iterator[torch.Tensor]:
        values = prefetch_tensors(frames, n_frames, self.ctx.device)
        if isinstance(frames, StoredVideoFrames):
            return values
        # SAM 3 uses single-frame projections for its object scores. Keep the same
        # accumulation order whether the features are retained or consumed immediately.
        if not self.text_video:
            return (self._track_trunk(frame) for frame in values)
        return self._track_trunks(values, session=text)

    @host
    def embed_video(
        self, frames: Callable[[int], torch.Tensor], n_frames: int, *, text: bool
    ) -> tuple[torch.Tensor, ...]:
        """Retain the per-frame trunk outputs in host memory, preserving their execution dtype."""
        trunks = self._video_trunks(frames, n_frames, text=text)
        return store_frames(trunks, n_frames, self.ctx.device)

    @host
    def track_concept(
        self, frames: Callable[[int], torch.Tensor], n_frames: int, size: tuple[int, int], text: str, max_objects: int
    ) -> Iterator[dict[str, torch.Tensor]]:
        """Yield confirmed text-prompted instances on the CPU."""
        if n_frames < CONFIRM_FRAMES:
            self.tokenizer(text)
            for _ in prefetch_tensors(frames, n_frames, self.ctx.device):
                yield PendingFrame.empty(size).resolve(np.empty(0, dtype=np.bool_))
            return
        yield from concept_video(
            self, self._video_trunks(frames, n_frames, text=True), size, n_frames, text, max_objects=max_objects
        )

    @staticmethod
    def session_masks(logits: torch.Tensor, size: tuple[int, int]) -> np.ndarray:
        """The thresholded masks as packed bits on the host, without full-frame logits of every track at once."""
        h, w = size
        group = max(1, _MASK_RESIZE_PIXELS // (h * w))

        def pack(low: torch.Tensor) -> np.ndarray:
            on = F.interpolate(low.float(), size, mode="bilinear", align_corners=False)[:, 0] > 0
            if not on.is_cuda:
                return np.packbits(on.cpu().numpy(), axis=-1)
            # Packed on the device: an eighth of the copy, and no host pass over the pixels.
            bits = F.pad(on, (0, -w % 8)).unflatten(-1, (-1, 8))
            packed = (bits * device_tensor(_BITS, device=on.device, dtype=torch.uint8)).sum(-1, dtype=torch.uint8)
            return packed.cpu().numpy()

        if len(logits) <= group:
            return pack(logits)
        packed = np.empty((len(logits), h, (w + 7) // 8), dtype=np.uint8)
        for start in range(0, len(logits), group):
            packed[start : start + group] = pack(logits[start : start + group])
        return packed

    @staticmethod
    def session_nms(  # noqa: PLR0913 - score threshold, overlap metric and query order
        scores: torch.Tensor,
        masks: torch.Tensor,
        cutoff: float,
        threshold: float,
        *,
        iom: bool,
        presorted: bool = False,
    ) -> torch.Tensor:
        """Select detector proposals in the upstream score order."""
        return score_order_nms(scores, masks, cutoff, threshold, iom=iom, presorted=presorted)

    def _track_trunk(self, image: torch.Tensor, *, session: bool = False) -> torch.Tensor:
        raise NotImplementedError

    def _track_trunks(self, frames: Iterable[torch.Tensor], *, session: bool = False) -> Iterator[torch.Tensor]:
        for frame in frames:
            with torch.autocast(self.ctx.device.type, enabled=False):
                trunk = self._track_trunk(frame, session=session)
            yield trunk

    def _track_levels(self, trunk: torch.Tensor, neck: object, *, coarse_only: bool = False) -> list[torch.Tensor]:
        raise NotImplementedError

    def _exclusive_masks(self, logits: torch.Tensor, size: tuple[int, int]) -> torch.Tensor:
        """Find the winning object in bounded groups, keeping the earlier object for tied logits."""
        if logits.device.type == "cpu" and logits.dtype == torch.float32 and logits.shape[1] == 1:
            result = sparse_foreground(logits[:, 0].detach().numpy(), size)
            if result is not None:
                return torch.from_numpy(result[:, None])
        group = max(1, _MASK_RESIZE_PIXELS // (size[0] * size[1]))
        best, winner = self.upsample(logits[:group], size).max(0, keepdim=True)
        for start in range(group, len(logits), group):
            values, index = self.upsample(logits[start : start + group], size).max(0, keepdim=True)
            take = values > best
            winner = torch.where(take, index + start, winner)
            best = torch.maximum(best, values)
        objects = torch.arange(len(logits), device=logits.device)[:, None, None, None]
        return (objects == winner) & (best > 0)

    def _multiplex_frames(
        self,
        trunks: Iterable[torch.Tensor],
        interactive: object,
        propagation: object | None,
        *,
        bf16: bool,
        mask_prompt: bool,
    ) -> Iterator[tuple[list[torch.Tensor] | None, list[torch.Tensor]]]:
        for t, trunk in enumerate(trunks):
            with torch.autocast(self.ctx.device.type, enabled=False):
                initial = self._track_levels(trunk, interactive, coarse_only=mask_prompt) if t == 0 else None
                levels = self._track_levels(trunk, propagation, coarse_only=t == 0) if propagation is not None else []
            if not bf16:
                initial = None if initial is None else [x.float() for x in initial]
                levels = [x.float() for x in levels]
            yield initial, levels

    @property
    def owned_video_frames(self) -> bool:
        """SAM 3.1's are."""
        return self.ctx.variant.ref == "sam3.1@1"

    def _frame_out(
        self, low: torch.Tensor, obj: torch.Tensor, size: tuple[int, int], *, mux: bool
    ) -> dict[str, torch.Tensor]:
        binary = self._exclusive_masks(low, size) if mux and len(low) > 1 else self.binary_masks(low, size)
        return {"masks": binary[:, 0], "pred_masks": low[:, 0], "object_score_logits": obj[:, 0]}

    @host
    def track_frames(  # noqa: PLR0913 - one argument per prompt kind
        self,
        frames: Callable[[int], torch.Tensor],
        n_frames: int,
        size: tuple[int, int],
        *,
        points: torch.Tensor | None,
        labels: torch.Tensor | None,
        boxes: torch.Tensor | None,
        masks: torch.Tensor | None,
    ) -> Iterator[dict[str, torch.Tensor]]:
        """Transformers `Sam3TrackerVideoModel`: frame 0 prompts, then forward propagation (`video.py`)."""
        mux = self.ctx.variant.ref == "sam3.1@1"
        dev = self.ctx.device
        coords = labs = mask = None
        if masks is not None:
            mask = masks[:, None] if mux else masks.float()[:, None]
            if not mux and mask.shape[-2:] != (SIZE, SIZE):
                mask = F.interpolate(mask, (SIZE, SIZE), mode="bilinear", align_corners=False, antialias=True)
                mask = (mask >= 0.5).float()  # noqa: PLR2004 - upstream processor
        else:
            cs, ls = [], []
            if boxes is not None:
                cs.append(self._to_input(boxes.view(-1, 2, 2), size))
                ls.append(device_tensor([[2, 3]], device=dev).expand(boxes.shape[0], 2))
            if points is not None and labels is not None:
                cs.append(self._to_input(points, size))
                ls.append(labels)
            coords, labs = torch.cat(cs, 1), torch.cat(ls, 1).int()
        if mux and n_frames == 1 and mask is not None:
            # Supplied masks determine the first output. Pointers and memory are only read by later frames.
            low = self._supplied_logits(mask, size)
            if mask.device.type == "cpu":
                present = torch.from_numpy(mask.detach().numpy().any(axis=(1, 2, 3)))[:, None]
            else:
                present = mask.flatten(1).any(1, keepdim=True)
            yield self._frame_out(low, present.float() * 20 - 10, size, mux=True)
            return
        if mux:
            multiplex, interactive, propagation = self._multiplex_tracker()

            use_bf16 = self.multiplex_bf16
            features = self._multiplex_frames(
                self._video_trunks(frames, n_frames, text=False),
                interactive,
                propagation if n_frames > 1 else None,
                bf16=use_bf16,
                mask_prompt=mask is not None,
            )
            steps = multiplex.run(features, n_frames, coords=coords, labels=labs, mask=mask, size=size)
            yield from stepped(
                (self._frame_out(low, obj, size, mux=True) for low, obj in steps),
                lambda: torch.autocast(dev.type, dtype=torch.bfloat16, enabled=use_bf16),
            )
            return
        tracker, neck = self._tracker()
        md = tracker.m.mask_decoder

        def feats(x: torch.Tensor) -> dict[str, torch.Tensor]:
            l0, l1, l2 = self._track_levels(x, neck)
            # Cast each feature just before projection so the two full-resolution fp32 maps never overlap.
            return {"feat_s0": md.conv_s0(l0.float()), "feat_s1": md.conv_s1(l1.float()), "raw": l2.float()}

        levels = (feats(x) for x in self._video_trunks(frames, n_frames, text=False))
        for low, obj in tracker.run(levels, n_frames, coords=coords, labels=labs, mask=mask):
            yield self._frame_out(low, obj, size, mux=False)


class Portable(_Sam3):
    """Plain PyTorch; float16 on CUDA except parts of the geometry encoder, DETR decoder and scoring (`half_parts`)."""

    mask_resize_pixels = _MASK_RESIZE_PIXELS
    dtypes = ("float32", "float16")

    def __init__(self, ctx: Context) -> None:
        """Build the network (q / k / v packed), the RoPE tables."""
        super().__init__(ctx)
        net = load_net(ctx)
        net.vision_encoder.backbone.pack(
            cpu_fused_mlp=ctx.device.type == "cpu"
            and torch.backends.cpu.get_cpu_capability() in {"AVX2", "AVX512"}
            and torch.backends.mkldnn.is_available()
            and hasattr(torch.ops.mkldnn, "_linear_pointwise")
        )
        for mod in (net.vision_encoder, net.text_encoder, *half_parts(net)):
            mod.to(ctx.torch_dtype)
        if ctx.params.stream:
            trunk = net.vision_encoder.backbone
            trunk.layers = StreamedModuleList(trunk.layers, ctx.device)  # ty: ignore[invalid-assignment]
            _stream_text(net, ctx.device)
        self.net = net.to(ctx.device)
        prepare_decoder(self.net.detr_decoder)
        dt = ctx.torch_dtype
        win = rope_pairs(*rope_tables(WINDOW, 1.0, ctx.device), dt)
        self.ropes = {WINDOW: win, 0: rope_pairs(*rope_tables(GRID, WINDOW / GRID, ctx.device), dt)}

    def _image_trunk(self, image: torch.Tensor, *, exact: bool = False) -> torch.Tensor:
        x = prepare(image, self.ctx, exact=exact)
        return self.net.vision_encoder.backbone(x, self.ropes).permute(0, 3, 1, 2)

    def _encode(self, image: torch.Tensor, *, exact: bool) -> list[torch.Tensor]:
        return self.net.vision_encoder.neck(self._image_trunk(image, exact=exact))

    def embed(self, image: torch.Tensor) -> dict[str, torch.Tensor]:
        """Neck levels `fpn0 [1, 256, 288, 288]`, `fpn1 [.., 144, 144]`, `fpn2 [.., 72, 72]` (compute dtype).

        And `trunk [1, 1024, 72, 72]`, from which clicks (`predict`) compute the tracker's own levels.
        """
        trunk = self._image_trunk(image, exact=image.device.type == "cpu")
        fpn = self.net.vision_encoder.neck(trunk)
        return {f"fpn{i}": f for i, f in enumerate(fpn)} | {"trunk": trunk}

    @host
    def embed_for_prompts(self, image: torch.Tensor) -> dict[str, torch.Tensor]:
        """Retain prompt-independent detector work with a reusable embedding."""
        features = self.embed(image)
        if self.ctx.device.type in {"cpu", "cuda"}:
            self._prompt_features(features)
        return features

    @host
    def selected_concepts(
        self,
        features: dict[str, torch.Tensor],
        text: str | None,
        boxes: torch.Tensor | None,
        labels: torch.Tensor | None,
        *,
        threshold: float,
    ) -> dict[str, torch.Tensor]:
        """Decode the passing queries on eager CPU and CUDA calls."""
        if self.ctx.device.type not in {"cpu", "cuda"} or threshold == 0:
            return super().selected_concepts(features, text, boxes, labels, threshold=threshold)
        out = self._segment_concept(features, text, boxes, labels, skip_masks_below=threshold)
        return self.select_concepts(out, threshold) if out["scores"].numel() else out

    def module(self) -> torch.nn.Module:
        """The image encoder: `[1, 3, H, W]` in `[0, 1]` -> the neck levels `fpn0`, `fpn1`, `fpn2` (as `embed`)."""
        if self.ctx.params.stream:
            msg = "Image encoder export requires resident weights; reload with stream=False"
            raise NotImplementedError(msg)
        return Forward(
            self.net.vision_encoder,
            lambda _net, image: tuple(f.float() for f in self._encode(image, exact=False)),
            output_names=("fpn0", "fpn1", "fpn2"),
        )

    def networks(self) -> tuple[torch.nn.Module, ...]:
        """The whole model (vision and text encoders, DETR decoder, mask head; the tracker once loaded)."""
        if self._multiplex is not None:
            tracker, init, prop = self._multiplex
            return self.net, tracker.m, cast("Neck", init), cast("Neck", prop)
        return (self.net,) if self._video is None else (self.net, self._video[0].m, cast("Neck", self._video[1]))

    def _track_neck(self, neck: Neck) -> object:
        return neck.to(self.ctx.device, self.ctx.torch_dtype)

    def _track_trunk(self, image: torch.Tensor, *, session: bool = False) -> torch.Tensor:
        if session:
            x = _session_image(image, self.ctx.torch_dtype)
        else:
            x = prepare(image, self.ctx, exact=image.device.type == "cpu")
        # Legacy SAM 3 propagation needs the original FP32 accumulation order for its object scores.
        multiplex = self.ctx.variant.ref == "sam3.1@1"
        return self.net.vision_encoder.backbone(x, self.ropes, allow_fused_mlp=multiplex).permute(0, 3, 1, 2)

    def _track_levels(self, trunk: torch.Tensor, neck: object, *, coarse_only: bool = False) -> list[torch.Tensor]:
        layers = cast("Neck", neck).fpn_layers
        return [layers[-1](trunk)] if coarse_only else [layer(trunk) for layer in layers]


class Kernels(_Sam3):
    """Fused fp16 trunk and neck (see `fast.py`), the other parts as `Portable` with fused GEMMs.

    The heads run as one CUDA graph per token bucket (`BUCKETS`: the text features, computed once per prompt, are padded
    and the padding is masked out) and box bucket (none, or 1-16 exemplar boxes padded to `BOX_BUCKET` and
    masked out), so at most six graphs and their outputs stay allocated; more than 16 boxes run without a graph. Calls
    of one model from several threads are serialised (the graphs share static buffers), and a call on another stream
    first waits for the previous call's work on them.
    """

    def __init__(self, ctx: Context) -> None:
        """Check the kernel libraries, build on the CPU, convert the trunk and neck, move the rest to the device."""
        super().__init__(ctx)
        from fastforks.kernels import cudnn_hacc, flash_hacc  # noqa: PLC0415 - optional kernel libraries
        from fastforks.kernels.sam3_resize import normalized_rgb  # noqa: PLC0415

        from .fast import FastEncoder, pixel_decode  # noqa: PLC0415 - needs the kernel libraries

        flash_hacc.load(ctx.device)  # BackendUnavailableError before the 3.4 GB checkpoint is read
        cudnn_hacc.load(ctx.device)
        net = load_net(ctx)
        self.encoder = FastEncoder(
            net.vision_encoder,
            ctx.device,
            stream=ctx.params.stream,
            consume=_mapped_detector(ctx),
        )
        override(net.mask_decoder.pixel_decoder, pixel_decode)
        self.prepare = normalized_rgb
        # one graph per token bucket, with / without boxes
        self.cache = GraphCache(self._graph_forward, graphs=2 * len(BUCKETS), share_inputs=(2, 3, 4))
        self.lock = threading.Lock()
        del net.vision_encoder
        if ctx.params.stream:
            net.text_encoder.half()
            _stream_text(net, ctx.device)
        for mod in (net.text_encoder, *half_parts(net)):
            mod.to(ctx.device, torch.float16)  # cast per tensor on the way: no float16 host copy
        self.net = net.to(ctx.device)
        prepare_decoder(self.net.detr_decoder)
        for conv in net.mask_decoder.pixel_decoder.conv_layers:  # `pixel_decode`'s cudnn_hacc layout
            conv = cast("torch.nn.Conv2d", conv)
            conv.weight.data = conv.weight.data.contiguous(memory_format=torch.channels_last)

    def _image_trunk(self, image: torch.Tensor) -> torch.Tensor:
        return self.encoder.trunk(self.prepare(image, SIZE)).permute(0, 3, 1, 2)

    @host
    def image_concepts(
        self,
        image: torch.Tensor,
        text: str | None,
        boxes: torch.Tensor | None,
        labels: torch.Tensor | None,
        *,
        threshold: float,
    ) -> dict[str, torch.Tensor]:
        """Keep graph requests on their static pyramid inputs and probe eager attention for overflow."""
        from fastforks._core.kernels import checked  # noqa: PLC0415 - kernels only

        n = 0 if boxes is None else len(boxes)
        if (
            self.ctx.params.cuda_graphs
            and n <= BOX_BUCKET
            and graph_replay_allowed()
            and not self.cache.rejected(self._prompt(text, n)[1])  # else: skip the finest levels without a match
        ):
            features = self.embed(image)
            del features["trunk"]
            return self.selected_concepts(features, text, boxes, labels, threshold=threshold)
        with self.lock:
            return checked(super().image_concepts, image, text, boxes, labels, threshold=threshold)

    def embed(self, image: torch.Tensor) -> dict[str, torch.Tensor]:
        """As `Portable.embed` (float16, channels-last)."""
        trunk = self._image_trunk(image)
        fpn = self._track_levels(trunk, self.encoder.neck)
        return {f"fpn{i}": f for i, f in enumerate(fpn)} | {"trunk": trunk}

    @host
    def embed_for_prompts(self, image: torch.Tensor) -> dict[str, torch.Tensor]:
        """`embed` and the image-only work of the first prompt."""
        features = self.embed(image)
        self._prompt_features(features)
        return features

    def binary_masks(self, pred_masks: torch.Tensor, size: tuple[int, int]) -> torch.Tensor:
        """Threshold bilinearly resized logits directly in the output mask without a full-size float image."""
        from fastforks.kernels.sam3_fpn import bilinear_mask  # noqa: PLC0415 - kernels backend only

        return bilinear_mask(pred_masks, size)

    def _tracker(self) -> tuple[Tracker, object]:
        first_call = self._video is None
        tracker, neck = super()._tracker()
        if first_call:
            from .fast import tracker_attention  # noqa: PLC0415 - kernels backend only
            from .net.tracker import RoPEAttention  # noqa: PLC0415

            for mod in tracker.m.memory_attention.modules():
                if isinstance(mod, RoPEAttention):
                    override(mod, tracker_attention)
        return tracker, neck

    def _track_neck(self, neck: Neck) -> object:
        layers = cast("list[FpnLayer]", list(neck.fpn_layers))
        return [self.encoder._fpn(f, self.ctx.device) for f in layers]  # noqa: SLF001 - the encoder's converter

    def _detection_level(self, trunk: torch.Tensor, index: int) -> torch.Tensor:
        return self.encoder._level(self.encoder.neck[index], trunk)  # noqa: SLF001 - packed pyramid kernel

    def _encode_track_frames(self, frames: tuple[torch.Tensor, ...], *, session: bool) -> torch.Tensor:
        if session:
            images = [_session_image(x, self.ctx.torch_dtype) for x in frames]
        elif self.ctx.variant.ref == "sam3.1@1":
            images = [prepare(x, self.ctx, exact=False) for x in frames]
        else:
            images = [self.prepare(x, SIZE) for x in frames]
        return self.encoder.trunk(images[0] if len(images) == 1 else torch.cat(images)).permute(0, 3, 1, 2)

    def _track_trunk(self, image: torch.Tensor, *, session: bool = False) -> torch.Tensor:
        return self._encode_track_frames((image,), session=session)

    def _track_trunks(self, frames: Iterable[torch.Tensor], *, session: bool = False) -> Iterator[torch.Tensor]:
        # Two images reuse streamed block weights while bounding activation memory.
        iterator = iter(frames)
        while group := tuple(islice(iterator, 2)):
            with torch.autocast(self.ctx.device.type, enabled=False):
                trunks = self._encode_track_frames(group, session=session)
            yield from trunks.split(1)

    def _track_levels(self, trunk: torch.Tensor, neck: object, *, coarse_only: bool = False) -> list[torch.Tensor]:
        ops = cast("list[list[tuple[str, torch.Tensor, torch.Tensor]]]", neck)
        return [self.encoder._level(o, trunk) for o in (ops[-1:] if coarse_only else ops)]  # noqa: SLF001 - the encoder's neck kernels

    def selected_concepts(
        self,
        features: dict[str, torch.Tensor],
        text: str | None,
        boxes: torch.Tensor | None,
        labels: torch.Tensor | None,
        *,
        threshold: float,
    ) -> dict[str, torch.Tensor]:
        """Gather only surviving masks before the graph buffers are reused."""
        return self.segment_concept(features, text, boxes, labels, threshold=threshold)

    def segment_concept(
        self,
        features: dict[str, torch.Tensor],
        text: str | None,
        boxes: torch.Tensor | None = None,
        labels: torch.Tensor | None = None,
        *,
        threshold: float | None = None,
    ) -> dict[str, torch.Tensor]:
        """As `_Sam3.segment_concept`, as one CUDA graph per token and box bucket."""
        fpn = [features["fpn0"], features["fpn1"], features["fpn2"]]
        n = 0 if boxes is None else len(boxes)
        post = None if threshold is None else partial(self.select_concepts, threshold=threshold)

        def eager() -> dict[str, torch.Tensor]:
            raw = self._segment_concept(features, text, boxes, labels, skip_masks_below=threshold or None)
            return raw if post is None or not raw["scores"].numel() else post(raw)

        if not self.ctx.params.cuda_graphs or n > BOX_BUCKET or not graph_replay_allowed():
            with self.lock:
                return eager()
        ids, key = self._prompt(text, n)
        bucket = key[0]
        valid = (torch.arange(bucket) < len(ids)).float()[None]
        ex = None if boxes is None or not n else exemplars(boxes, labels, self.ctx.device, BOX_BUCKET)
        with self.lock:
            encoded = self._text.get(VISUAL if text is None else text, self._encode_text)
            out = self.cache.run(
                key,
                F.pad(encoded, (0, 0, 0, bucket - len(ids))),
                to_device(valid, self.ctx.device),
                *fpn,
                *(f for f in ex or () if f is not None),
                post=post,
            )
            return eager() if out is None else out

    def _prompt(self, text: str | None, boxes: int) -> tuple[list[int], tuple[int, int]]:
        """The prompt's token ids and its graph's key: the token and box buckets."""
        ids = self.tokenizer(VISUAL if text is None else text)
        return ids, (BUCKETS[bisect.bisect_left(BUCKETS, len(ids))], BOX_BUCKET if boxes else 0)

    def release_graphs(self) -> None:
        """Release the detector's prompt-bucket graphs and their device memory."""
        self.cache.release()

    def _graph_forward(self, text: torch.Tensor, valid: torch.Tensor, *rest: torch.Tensor) -> dict[str, torch.Tensor]:
        """`detect` on the cache's static inputs: text features, padding mask, three neck levels, exemplar fields."""
        return self.detect(text, list(rest[:3]), valid, Exemplars(*rest[3:]) if rest[3:] else None)


RUNNERS = {"portable": Portable, "kernels": Kernels}  # `device="mlx"`: `mlx.py` (imports no torch)
# FASTFORKS_MLX_GRAPH=1 (diagnostics, tools/mlx_core_ab.py): the exported-graph port the hand-written network replaced
GRAPH_RUNNERS = {"portable_mlx": mlx_wrap.port(Portable, attrs=(), methods=("embed",), net_attr="net")}
