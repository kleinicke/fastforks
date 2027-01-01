"""Per-model parity with golden outputs of the reference implementation (tools/golden/<family>.py).

Goldens live outside git (`FASTFORKS_GOLDEN_PATH`), identified by the SHA-256 in each family's `golden.toml`, which
also holds the family's tolerances and the kernel builds a GPU run validated (`--record`); the tests are skipped
without them. `FASTFORKS_REQUIRE_GOLDENS` turns a missing golden into a failure: `1` for all, or the path of a file
listing the required refs (CI: the goldens `tools/fetch_goldens.py --required` selected). CPU: portable float32 must
match the reference closely. GPU: every backend must stay within the fp16 tolerance of the float32 reference (the main
output; `gpu_extra` tolerances cover all other stored outputs; `gpu_min_score` (pose, matching): the
points whose reference confidence is below it are not position-compared, as the pose argmax decoders pick between
near-equal peaks of unsure keypoints and a matching warp is undefined outside the overlap), and `kernels` must not hand
any work to PyTorch (`fastforks._core.kernels.fallbacks()`). Kernels families on `cudnn_hacc` are checked on two calls:
the first call of a new size (torch convolutions until a geometry's plan is built) and one with every plan built. A
boolean option named like a stored output (MoGe `normals`) is on. The GPU test also makes the checks of
`tests/loaded_checks.py` on the model it has loaded.
"""

from __future__ import annotations

import ast
import collections
import datetime as dt
import gc
import hashlib
import importlib.util
import json
import math
import os
import re
import sys
import tomllib
import warnings
from pathlib import Path
from types import MappingProxyType
from typing import TYPE_CHECKING, Any

import numpy as np
import pytest
import torch

import goldens
import loaded_checks
from fastforks import (
    calibration,
    classification,
    depth,
    detection,
    edges,
    features,
    flow,
    interpolation,
    matching,
    matting,
    multiview,
    ocr,
    pose,
    promptable_segmentation,
    restoration,
    retrieval,
    segmentation,
    stereo,
    tracking,
    vision_language,
    volume,
)
from fastforks._core import kernels, registry
from fastforks._core import model as core_model
from fastforks._core.errors import BackendUnavailableError, WeightsDownloadError, WeightsError
from fastforks._core.image import to_rgb_batch
from fastforks._core.preprocess import resize_crop, scale
from fastforks._core.tasks import spec
from fastforks.multiview._gaussians import FIELDS as GAUSSIAN_FIELDS
from fastforks.promptable_segmentation._api import _normalised
from synth import clip, clip_prompts, concepts, image, pair, prompt_kwargs, prompts, scene, size, texts

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping

FAMILIES = goldens.load_all(registry.TASKS)
GOLDEN = {ref: e for fam in FAMILIES.values() for ref, e in fam["refs"].items()}
FAMILY = {ref: name for name, fam in FAMILIES.items() for ref in fam["refs"]}
TASK = {ref: FAMILIES[fam]["task"] for ref, fam in FAMILY.items()}
# features goldens: the synthetic image resized to 112 x 168 (DINOv2) / 112 x 176 (DINOv3 ViT) / 128 x 160
# (ConvNeXt); HF hidden_states 0, 1 (families that have them)
FEATURES_SIZE = 112
FEATURES_LAYERS = (0, 1)
VIDEO_SIZE = (128, 128)  # video encoders (V-JEPA 2): the clip of `synth.clip(8)` resized to this
API: dict[str, Any] = {
    "stereo": stereo,
    "depth": depth,
    "classification": classification,
    "segmentation": segmentation,
    "features": features,
    "promptable_segmentation": promptable_segmentation,
    "detection": detection,
    "multiview": multiview,
    "pose": pose,
    "flow": flow,
    "matching": matching,
    "matting": matting,
    "edges": edges,
    "ocr": ocr,
    "interpolation": interpolation,
    "retrieval": retrieval,
    "calibration": calibration,
    "restoration": restoration,
    "tracking": tracking,
    "vision_language": vision_language,
    "volume": volume,
}
SCENE_INPUTS = ("intrinsics", "cam_to_world", "depth_range")  # multiview: passed only where the model requires them
HEAVY_CPU = "FASTFORKS_HEAVY_CPU_TESTS"  # 1: every CPU case, also those left out of the release suite for time / RAM


def _smallest(family: str) -> str:
    refs, task = list(FAMILIES[family]["refs"]), FAMILIES[family]["task"]
    return min(refs, key=lambda r: sum(w.size or 0 for w in registry.resolve(task, r)[1].weights))


SMALLEST = sorted(_smallest(f) for f in FAMILIES)  # the CPU sweeps (batch, sizes, export, weights) use these

# CPU parity runs on the smallest variant of each family plus the variants below, whose code path differs from it; the
# others differ only in size or weights (the GPU goldens check every variant; FASTFORKS_HEAVY_CPU_TESTS=1: all on CPU)
CPU_ALSO = {
    "aanet-plus-sceneflow@1": "AANet+ (plus = true)",
    "bridgedepth-rvc-pretrain@1": "ConvNeXt-T + DPT feature encoder (smallest: ResNet)",
    "c-foundationstereo-s@1": "arch fs (smallest: ffs)",
    "cas-gwcnet-gc-sceneflow@1": "arch gc (smallest: arch c)",
    "da3metric-large@1": "arch metric (smallest: any-view)",
    "da3mono-large@1": "arch mono (smallest: any-view)",
    "deim-n-coco@1": "DEIM: SiLU decoder MLPs, the authors' checkpoint keys (smallest: ReLU, transformers keys)",
    "depth-anything-v2-metric-hypersim-s@1": "metric head: sigmoid * max_depth (smallest: relative, ReLU)",
    "dinov2-vits14@1": "no register tokens (smallest: registers)",
    "dinov2-vitg14-reg@1": "fused SwiGLU FFN (ViT-g only)",
    "dinov3-vith16plus@1": "gated SwiGLU FFN (ViT-H+ only)",
    "distill-any-depth-l@1": "DepthAnything checkpoint layout, renamed on load (smallest: DepthAnythingV2 keys)",
    "fast-acvnet-plus-generalization@1": "Fast-ACVNet+ (plus = true)",
    "gwcnet-gc-sceneflow@1": "concat volume (smallest: group-wise only)",
    "hitnet-middlebury-d400@1": "RGB input, 6 levels (smallest: grey, 5 levels)",
    "hrnet-w48-fcn-ade20k@1": "HRNet-W48 backbone + FCN head (smallest: ResNet-101 + separable ASPP)",
    "mask-rcnn-r50-fpn-3x-coco@1": "mask head (smallest: Faster R-CNN, boxes only)",
    "mocha-v2-sceneflow@1": "mccv = false (smallest: true)",
    "raft-large@1": "residual blocks, convex upsampling, two GRUs (smallest: bottleneck, bilinear, one)",
    "retinaface-resnet50@1": "ResNet-50 backbone, ReLU FPN / SSH (smallest: MobileNet-0.25, LeakyReLU)",
    "rtmo-l@1": "CSPRep blocks without the 1 x 1 output conv (smallest: with it)",
    "rtmpose-t-face6@1": "1 : 1 crop, 106 keypoints (smallest: 3 : 4 crop, 17)",
    "rtmw-m@1": "RTMW: PAFPN neck and two-scale head (smallest: backbone and SimCC head only)",
    "sam3.1@1": "the native facebookresearch/sam3 checkpoint, renamed on load (smallest: transformers keys)",
    "moge-3-vitl@1": "MoGe version 3 (smallest: version 2)",
    "resnet50.tv2_in1k@1": "bottleneck blocks (smallest: ResNet-18, basic blocks)",
}
# Smallest variants whose CPU parity takes about a minute or more (a large fixed network input): only with
# FASTFORKS_HEAVY_CPU_TESTS=1. The release suite still runs them on the CPU (test_export, test_batch, ...), and the GPU
# goldens check their parity at the fp16 tolerance.
CPU_HEAVY = {
    "sam-3d-body-dinov3-h@1": "ViT-H+ at 512 px, three passes per person (needs about 8 GB of RAM)",
    "vggt-1b@1": "1.2 B parameters on 4 views at 392 x 518 (CPU ~200 s)",
    "nnfoundation-vit@1": "0.67 B parameter ViT on 13824 tokens (192^3 voxels, CPU ~130 s)",
    "mapanything-apache@1": "4 views at 392 x 518 (CPU ~170 s)",
    "mvsanywhere@1": "4 views at 480 x 640 (CPU ~75 s)",
    "vit_so400m_patch14_siglip_378.webli_ft_in1k@1": "SigLIP So400m at 378 px (CPU ~55 s)",
    "marigold-depth-v1-1@1": "Stable Diffusion UNet, 4 steps at 768 px (CPU ~40 s)",
    "marigold-normals-v1-1@1": "Stable Diffusion UNet, 1 step at 768 px (CPU ~20 s)",
    "marigold-normals-lcm-v0-1@1": "Stable Diffusion UNet, 1 step at 768 px (CPU ~20 s)",
    "lotus-normal-d-v1-1@1": "Stable Diffusion UNet, 1 step at 768 px (CPU ~20 s)",
    "stablenormal-turbo@1": "Stable Diffusion UNet + ControlNet encoder, 1 step at 768 px (CPU ~25 s)",
    "romav2@1": "DINOv3 ViT-L at 800 px + two-view ViT + refiners at 1280 px (CPU ~60 s)",
    "marigold-v2-depth@1": "20 B NF4 transformer expanded per linear in bf16 (8.4 GB of weights; CPU many minutes)",
    "seedvr2-3b@1": "3 B bf16 transformer + 3-D VAE (bf16 only, 6.8 GB of weights; CPU minutes per call)",
    "seedvr2-7b@1": "7 B bf16 transformer + 3-D VAE (bf16 only, 16 GB of weights; CPU many minutes per call)",
}
CPU_REFS = set(SMALLEST) - set(CPU_HEAVY) | set(CPU_ALSO)
# The CPU sweeps outside the goldens run with fewer iterations and smaller network inputs: the same code, less work
# (the goldens check the defaults).
_SWEEP_OPTIONS: dict[str, dict[str, Any]] = {
    "marigold": {"steps": 1, "long_side": 256},
    "marigold_normals": {"long_side": 256},
    "lotus": {"long_side": 256},
    "stablenormal": {"long_side": 256},
    "moge": {"resolution_level": 0},
    "unik3d": {"resolution_level": 0},
    "zoedepth": {"flip": False},
    # Unroll two full refinement passes for export. The normal stopping rule depends on the input.
    "loopmap": {"long_side": 128, "max_steps": 2, "cutoff": 0.0},
    "vggt": {"long_side": 224},
    "vggt_omega": {"area_side": 256},
    "mapanything": {"long_side": 224},
    "mvsanywhere": {"long_side": 320},
    "midas": {"input_size": 256},
    "depth_anything_v2": {"short_side": 252},
    "video_depth_anything": {"short_side": 252},
    "depth_anything_3": {"long_side": 252},
    "depth_anything_3_multiview": {"long_side": 252},
    "defom_stereo": {"iters": 2, "scale_iters": 1},
    "romav2": {"coarse_size": 256, "fine_size": 384},
    "marigold_v2": {"long_side": 128},
    "pointdit": {"tokens": 256, "steps": 1},
}
# Refs left out of the CPU sweeps (batch, sizes, export, ...) for time: a fixed large network input, so the sweep
# options cannot shrink the work; only with FASTFORKS_HEAVY_CPU_TESTS=1. test_cpu_portable still runs.
SWEEP_HEAVY = {
    "depth-pro@1": "two DINOv2-L encoders at a fixed 1536 px (CPU ~65 s per forward; the sweeps took ~560 s)",
    "metric3d-vit-large@1": "ViT-L at a fixed network input (the sweeps took ~260 s; compile + export > 13 GB RSS)",
    "sapiens-seg-0.3b-goliath@1": "a fixed 1024 x 768 network input (the sweeps took ~105 s)",
    "sapiens2-seg-0.4b@1": "a fixed 1024 x 768 network input (CPU ~25 s per forward)",
    "sapiens2-normal-0.4b@1": "a fixed 1024 x 768 network input (CPU ~25 s per forward)",
    "sapiens2-pose-0.4b@1": "a fixed 1024 x 768 crop per person (CPU ~25 s per person)",
    "marigold-v2-depth@1": "a 20 B transformer: every forward expands 8.4 GB of NF4 weights (CPU minutes per call)",
    "seedvr2-3b@1": "a 3 B transformer in bf16 (CPU minutes per call)",
    "seedvr2-7b@1": "a 7 B transformer in bf16 (CPU many minutes per call)",
}


def sweep_options(ref: str) -> dict[str, Any]:
    """Options of a ref in the CPU sweeps: 2 iterations (iterative models) and the family's smaller network input."""
    card = API[TASK[ref]].model_card(ref)
    return ({"iters": 2} if "iters" in card.options else {}) | _SWEEP_OPTIONS.get(FAMILY[ref], {})


SWEEP: dict[str, Any] = {}  # the model of the current ref in the CPU sweeps (at most one; conftest empties it)


def sweep_model(ref: str) -> Any:
    """The portable CPU model of `ref` with `sweep_options`, skipped if its weights are not available locally.

    Loaded once for consecutive tests of the same ref: conftest runs the ref-parametrized tests of modules that set
    `LOAD_ONCE` next to each other, and drops the model after the last of them. Tests must not modify it (monkeypatch is
    fine: it is undone before the next test).
    """
    if ref in SWEEP_HEAVY and not os.environ.get(HEAVY_CPU):
        pytest.skip(f"{SWEEP_HEAVY[ref]}; {HEAVY_CPU}=1 runs it")
    if ref not in SWEEP:
        SWEEP.clear()
        gc.collect()  # the previous model's memory first
        card, variant = registry.resolve(TASK[ref], ref)
        try:
            registry.weights(card, variant, allow_download=False)
        except WeightsError as e:
            pytest.skip(f"weights of {ref} not available locally: {e}")
        SWEEP[ref] = API[TASK[ref]].load(ref, device="cpu", **(sweep_options(ref) or {}))
    return SWEEP[ref]


def options(ref: str, want: dict[str, np.ndarray]) -> dict[str, Any]:
    """The ref's golden.toml `options` (`[name, value]` rows, e.g. R-CNN `score_threshold`), plus the boolean options
    that switch on an output the golden stores (e.g. MoGe `normals`)."""
    card = API[TASK[ref]].model_card(ref)
    rows = GOLDEN[ref].get("options", [])
    assert isinstance(rows, list)
    return dict(rows) | {k: True for k in want if isinstance(card.options.get(k), bool)}


def run(  # noqa: PLR0913 - the golden run's settings
    ref: str,
    *,
    device: str,
    mode: str = "portable",
    dtype: str | None = None,
    opts: dict[str, Any] | None = None,
    want: dict[str, np.ndarray] | None = None,
    built: bool = False,
    loaded: Callable[[Any], None] | None = None,
    called: Callable[[Any], None] | None = None,
) -> tuple[list[dict[str, torch.Tensor]], Any]:
    """The model's output maps of each call on the golden's input, and its backend.

    The input is the synthetic image / pair, or the real image a golden stores as `input` (RGB; `want` supplies it).
    `built`: a second call too, with the plans and tables the first one built. `loaded` and `called` get the model
    after the load and after the calls.
    """
    m = API[TASK[ref]].load(ref, mode=mode, device=device, dtype=dtype, **(opts or {}))
    if loaded is not None:
        loaded(m)
    result = calls_of(m, ref, want, built=built)
    if called is not None:
        called(m)
    return result


def calls_of(
    m: Any, ref: str, want: dict[str, np.ndarray] | None, *, built: bool = False
) -> tuple[list[dict[str, torch.Tensor]], Any]:
    """`run` on a loaded model `m`."""
    calls = [forward(m, ref, want)]
    if built:
        calls.append(forward(m, ref, want))
    return [c for c, _ in calls], calls[-1][1]


def _scene(m: Any) -> tuple[Any, dict[str, torch.Tensor]]:
    """A multiview model on `synth.scene()` (with the cameras / depth range it requires): result and maps."""
    s = scene()
    given = {k: s[k] for k in SCENE_INPUTS if getattr(m._runner, k) == "required"}
    r = m(list(s["images"]), **given)
    maps = {k: getattr(r, k) for k in spec("multiview").standard if k not in {*given, "gaussians"}} | dict(r.extras)
    g = r.gaussians  # feed-forward splatting: the per-pixel Gaussians (golden option voxel_size = 0)
    return r, maps | ({f"gaussians.{k}": getattr(g, k) for k in GAUSSIAN_FIELDS} if g else {})


def forward(m: Any, ref: str, want: dict[str, np.ndarray] | None) -> tuple[dict[str, torch.Tensor], Any]:  # noqa: C901, PLR0912, PLR0915 - one branch per task
    """One call of `m` on the golden's input: its output maps and backend."""
    task = TASK[ref]
    if task == "volume" and "features" in m.variant.outputs:  # encoders: the deepest map is the main output
        assert want is not None, "volume goldens store their volume"
        r = m(want["input"])
        *rest, last = (f.float().cpu() for f in r.features)
        maps = {"features": last, **{f"features.{i}": f for i, f in enumerate(rest)}}
        return {k: v for k, v in maps.items() if k in want}, r.backend  # large full-resolution maps may be left out
    if task == "volume" and "mask" in m.variant.outputs:  # promptable: one positive point
        assert want is not None, "volume goldens store their volume and prompt"
        r = m(want["input"], point=tuple(want["point"].tolist()))
        return {"mask": r.mask.float().cpu()}, r.backend
    if task == "volume":  # the golden's CT crop and spacing
        assert want is not None, "volume goldens store their volume and spacing"
        r = m(want["input"], spacing=tuple(want["spacing"].tolist()))
        return {"labels": r.labels.float().cpu()}, r.backend
    img = want["input"].round().astype(np.uint8) if want and "input" in want else image()
    if task == "stereo":
        r = m(*pair(*size(m.variant.io.min_size)))
        maps = {"disparity": r.disparity, "confidence": r.confidence, **r.extras}
    elif task == "depth":
        with warnings.catch_warnings():  # metric3d / da3metric without intrinsics: the golden is the assumed camera
            warnings.filterwarnings("ignore", message=".*without intrinsics")
            kw = prompt_kwargs(m)
            if m.card.name == "OMNI-DC":  # the reference got the map nearest-resized to the image
                (h, w), d = img.shape[:2], kw["prompt_depth"]
                kw["prompt_depth"] = d[np.arange(h) * d.shape[0] // h][:, np.arange(w) * d.shape[1] // w]
            r = m(img, **kw)
        maps = {**{k: getattr(r, k) for k in spec("depth").standard}, **r.extras}
        for k in ("inverse_depth", "depth"):  # video models: a moving clip of two windows, every 4th pixel
            if want is not None and f"video_{k}" in want:
                small = depth.load(
                    ref, device=m.backend.device, mode=m.backend.mode, dtype=m.backend.dtype, short_side=140
                )
                maps[f"video_{k}"] = getattr(small.video(clip(33, w=240)), k)[:, ::4, ::4]
    elif (
        task == "multiview" and m._runner.max_views == 1 and want and "input" in want
    ):  # image-to-3D: the golden's view
        r = m([img])
        maps = dict(r.extras)
    elif task == "multiview":
        r, maps = _scene(m)
    elif task == "classification":
        r = m(img)
        maps = {"logits": r.logits}
    elif task == "features":
        layers = FEATURES_LAYERS if "hidden_states" in m.variant.outputs else ()
        if m._runner.video:  # video encoders: the 8-frame synthetic clip at 128 x 128 (the reference's rotary grid)
            r = m.video(clip(8), size=VIDEO_SIZE, layers=layers)
        else:
            r = m(img, size=FEATURES_SIZE, layers=layers)
        maps = {"last_hidden_state": r.last_hidden_state, "pooler_output": r.pooler_output}
        maps |= {f"hidden_states.{i}": r.hidden_states[i] for i in r.layers} if r.hidden_states else {}
    elif task == "promptable_segmentation" and "text" in m.prompts:  # every query's raw output, stored masks only
        assert want is not None, "concept goldens store their input image and the selected queries"
        emb = m.get_image_embeddings(img)
        maps = {}
        for prefix, p in concepts().items():  # key prefix per prompt (text, exemplar boxes, both)
            if "input_boxes" in p and "boxes" not in m.prompts:  # text-only concept models (CLIPSeg)
                continue
            boxes, labels = m._check_exemplars(p.get("input_boxes"), p.get("input_boxes_labels"), p.get("text"))
            boxes = _normalised(boxes, emb.image_size)
            with m._session():
                out = m._runner.segment_concept(m._features(emb), p.get("text"), boxes, labels)
            if isinstance(out["scores"], np.ndarray):  # an array runner (MLX)
                out = {k: torch.from_numpy(np.ascontiguousarray(v)).to(m.device) for k, v in out.items()}
            q = torch.from_numpy(want[f"{prefix}mask_query"]).long().to(m.device)
            maps |= {f"{prefix}{k}": out[k] for k in ("scores", "boxes")} | {
                f"{prefix}pred_masks": out["pred_masks"][q]
            }
        return {k: v.float().cpu() for k, v in maps.items()}, m.backend
    elif task == "promptable_segmentation" and "reference" in m.prompts:  # in-context: the golden's reference + mask
        assert want is not None, "in-context goldens store their reference image and mask"
        ref_img = want["reference"].round().astype(np.uint8)
        r = m(img, reference_images=ref_img, reference_masks=want["reference_mask"] > 0.5)
        maps = {"similarity": r.similarity, "masks": r.masks}
    elif task == "promptable_segmentation":  # one embedding, the fixed prompts (key prefix per prompt)
        emb = m.get_image_embeddings(img)
        assert isinstance(emb, promptable_segmentation.ImageEmbeddings)
        maps = {}
        for prefix, p in prompts().items():
            pr = m(emb, **p)
            maps |= {f"{prefix}pred_masks": pr.pred_masks, f"{prefix}iou_scores": pr.iou_scores}
        if want is not None and "video_pred_masks" in want:  # video goldens: `video` on the synth clip per prompt
            for prefix, p in clip_prompts().items():
                tr = m.video(clip(), **p)
                maps |= {f"{prefix}pred_masks": tr.pred_masks, f"{prefix}object_score_logits": tr.object_score_logits}
        if want is not None and "samurai_box_pred_masks" in want:  # SAMURAI: the box prompt on a longer clip
            b = m.backend
            sm = API[TASK[ref]].load(ref, mode=b.mode, device=b.device, dtype=b.dtype, samurai=True)
            tr = sm.video(clip(len(want["samurai_box_object_score_logits"])), **clip_prompts()["video_box_"])
            maps |= {"samurai_box_pred_masks": tr.pred_masks, "samurai_box_object_score_logits": tr.object_score_logits}
        return {k: v.float().cpu() for k, v in maps.items()}, m.backend
    elif task == "detection":  # instances in score order; labels and masks stored as float
        r = m(img)
        assert isinstance(r, detection.DetectionResult)
        maps = {k: getattr(r, k) for k in spec("detection").standard}
    elif task == "pose":  # the golden's person boxes; they come back as `boxes`
        assert want is not None, "pose goldens store their input image and person boxes"
        r = m(img, boxes=want["boxes"]) if m.needs_boxes else m(img)
        maps = {k: getattr(r, k) for k in spec("pose").standard if getattr(r, k, None) is not None}
        if want is not None:  # mesh models: also the outputs of their own that the golden stores
            maps |= {k: getattr(r, k) for k in want if k != "input" and k not in maps and hasattr(r, k)}
    elif task == "tracking":  # tests/synth.py clip() and the golden's queries
        assert want is not None, "tracking goldens store their queries"
        r = m(clip(), want["queries"])
        maps = {k: getattr(r, k) for k in spec(task).standard if getattr(r, k) is not None}
    elif task in {"flow", "matching", "interpolation"}:  # the golden's image pair
        assert want is not None, f"{task} goldens store their image pair"
        r = m(img, want["input2"].round().astype(np.uint8))
        maps = {k: getattr(r, k, None) for k in spec(task).standard}  # sparse matchers: no warp / certainty
    elif task == "edges":
        r = m(img)
        maps = {"edges": r.edges}
    elif task == "vision_language":
        r = m(img)
        maps = {"token_ids": r.token_ids}
    elif task == "ocr":  # texts as code points (`goldens.text_codes`)
        r = m(img)
        maps = {"boxes": r.boxes, "scores": r.scores, "texts": torch.from_numpy(goldens.text_codes(r.texts))}
    elif task == "matting":  # trimap- / mask-guided models: the golden's trimap or mask; video: `video` on the clip
        guide = {k: want[k].round().astype(np.uint8) for k in ("trimap", "mask") if want and k in want}
        r = m(img, **guide)
        maps = {"alpha": r.alpha}
        if want is not None and "video_alpha" in want:
            maps["video_alpha"] = m.video(clip(), mask=guide["mask"]).alpha
    elif task == "retrieval":
        r = m(img)
        maps = {"descriptor": r.descriptor}
        if m._runner.text:
            maps["text"] = m.encode_text(texts())
    elif task == "calibration":
        r = m(img)
        maps = {k: getattr(r, k) for k in spec(task).standard if getattr(r, k) is not None}
    elif task == "restoration":  # inpainting models: the golden's mask
        r = m(img, mask=want["mask"].round().astype(np.uint8)) if want and "mask" in want else m(img)
        maps = {"image": r.image}
    else:
        r = m(img, logits=True)
        assert r.logits is not None
        # mask classification: goldens hold upstream's class probabilities (log space would amplify noise near 0)
        maps = {"logits": r.logits.exp() if m._runner.probabilities else r.logits}
    return {
        k: torch.as_tensor(np.array(v) if isinstance(v, np.ndarray) else v).float().cpu()
        for k, v in maps.items()
        if v is not None
    }, r.backend


# stored inputs of a golden (the image(s); tracking queries; a matting trimap; an inpainting mask; an in-context
# reference and its mask; per concept prompt, the queries whose masks are kept; a volume's point prompt)
INPUTS = (
    "input",
    "spacing",
    "input2",
    "queries",
    "trimap",
    "mask",
    "reference",
    "reference_mask",
    "point",
    *(f"{prefix}mask_query" for prefix in concepts()),
)


def outputs(ref: str, want: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """The golden's outputs: everything but its stored inputs (a key the task returns, e.g. a volume mask, is one)."""
    out = spec(TASK[ref]).standard
    return {k: v for k, v in want.items() if k not in INPUTS or k in out}


def primary(ref: str, maps: dict[str, np.ndarray]) -> str:
    # the map the GPU tolerances apply to: the first standard output, else (extras only: a triplane) the first one
    std = spec(TASK[ref]).standard
    return next(k for k in (*std, *maps) if k in maps and (k in std or k not in INPUTS))


def tolerance(ref: str, mode: str | None = None) -> dict[str, float]:
    """The family's `[tolerance]`; a `[refs]` entry may override `gpu_mean`, `gpu_p99`, `gpu_extra`, `cpu_extra` and
    `cpu_outliers`.

    `gpu_mean_<mode>` / `gpu_p99_<mode>` / `gpu_extra_<mode>` (family or ref) bound one mode only, e.g. a kernels
    path that is much closer to the reference than portable fp16, so a bound fitted to portable would not catch a
    kernels regression. Sparse matchers take `gpu_min_recall_<mode>` / `gpu_min_match_<mode>` the same way (a
    kernels path that keeps different
    keypoints than portable but matches better on the task).
    """
    own = {
        k: v
        for k, v in GOLDEN[ref].items()
        if k.startswith(("gpu_mean", "gpu_p99", "gpu_extra", "cpu_extra", "cpu_outliers"))
    }
    tol = FAMILIES[FAMILY[ref]]["tolerance"] | own
    keys = ("gpu_mean", "gpu_p99", "gpu_extra", "gpu_min_recall", "gpu_min_match")
    return tol | {k: tol[f"{k}_{mode}"] for k in keys if f"{k}_{mode}" in tol}


_VERIFIED: set[tuple[str, int, int, str]] = set()  # (path, mtime, size, sha) verified in this process


def golden(ref: str) -> dict[str, np.ndarray]:
    """The golden of `ref` this OS compares with: its per-OS file if it has one (`goldens.platform_golden`)."""
    root = os.environ.get("FASTFORKS_GOLDEN_PATH")
    name, sha256 = goldens.platform_golden(ref, GOLDEN[ref])
    path = Path(root or ".") / name
    if not root or not path.is_file():
        why = f"golden {name} not available (set FASTFORKS_GOLDEN_PATH)"
        if _required(ref):
            pytest.fail(why)
        pytest.skip(why)
    st = path.stat()
    key = (str(path), st.st_mtime_ns, st.st_size, sha256)
    if key not in _VERIFIED:  # a golden is compared by up to five tests (cpu, gpu x 2, module, mlx): hash it once
        assert hashlib.sha256(path.read_bytes()).hexdigest() == sha256, f"{path} does not match golden.toml"
        _VERIFIED.add(key)
    with np.load(path) as z:
        return dict(z)


def _required(ref: str) -> bool:
    if GOLDEN[ref].get("gated", False):  # not every golden of gated weights is published
        return False
    req = os.environ.get("FASTFORKS_REQUIRE_GOLDENS", "")
    if req in {"", "0"}:
        return False
    if req == "1":
        return True
    return (
        ref in Path(req).read_text(encoding="utf-8").split()
    )  # a missing list file fails the test: the CI setup is broken


def run_or_skip(ref: str, **kw: Any) -> tuple[list[dict[str, torch.Tensor]], Any]:
    """`run`, skipped if the weights are gated (HTTP 401 / 403) and not in FASTFORKS_WEIGHTS_PATH (SAM 3).

    Only refs marked `gated = true` in their golden.toml skip, also with FASTFORKS_REQUIRE_GOLDENS (CI has no Hugging
    Face login); a 401 / 403 of any other ref fails.
    """
    try:
        return run(ref, **kw)
    except WeightsDownloadError as e:
        gated = GOLDEN[ref].get("gated", False) and any(f"HTTP Error {c}" in str(e) for c in (401, 403))
        if not gated:
            raise
        pytest.skip(f"{ref}: gated weights, not in FASTFORKS_WEIGHTS_PATH")


NEAR = 1.0  # px: a golden keypoint is recalled by an output keypoint this close (sparse matchers)


def sparse_parity(
    want: dict[str, np.ndarray], got: dict[str, torch.Tensor]
) -> tuple[float, float, np.ndarray, np.ndarray]:
    """Sparse matchers (`pairs`): the keypoint order (score ties) and the float noise differ between backends, so each
    golden keypoint is paired with its nearest output keypoint and vice versa. The recall (share of the golden
    keypoints of both images within `NEAR` px), the match agreement (the smaller of the shares of golden and output
    matches whose two keypoints pair up with a match of the other side), the distances of the recalled keypoints and
    the |score diff| of the agreeing matches."""
    near, dist = [], []
    for k in ("keypoints1", "keypoints2"):
        d = torch.cdist(torch.from_numpy(want[k]).double(), got[k].double())
        if d.numel() == 0:
            return 0.0, 0.0, np.zeros(1), np.zeros(0)
        to_got, to_want = d.min(1), d.min(0)
        dist.append(to_got.values.numpy())
        near.append(
            (
                to_got.indices.numpy(),
                to_got.values.numpy() <= NEAR,
                to_want.indices.numpy(),
                to_want.values.numpy() <= NEAR,
            )
        )
    pw, pg = want["pairs"].astype(np.int64), got["pairs"].numpy().astype(np.int64)
    index_g = {(int(i), int(j)): n for n, (i, j) in enumerate(pg)}
    index_w = {(int(i), int(j)) for i, j in pw}
    (g1, ok1, w1, okw1), (g2, ok2, w2, okw2) = near
    hits = [index_g.get((int(g1[i]), int(g2[j]))) if ok1[i] and ok2[j] else None for i, j in pw]
    back = [okw1[i] and okw2[j] and (int(w1[i]), int(w2[j])) in index_w for i, j in pg]
    agree = min(np.mean([h is not None for h in hits]) if len(pw) else 1.0, np.mean(back) if len(pg) else 1.0)
    scores = got["scores"].numpy()
    ds = [abs(float(scores[h]) - float(want["scores"][n])) for n, h in enumerate(hits) if h is not None]
    d = np.concatenate(dist)
    return float((d <= NEAR).mean()), float(agree), d[d <= NEAR], np.array(ds)


def cpu_parity(ref: str, want: dict[str, np.ndarray], got: dict[str, torch.Tensor]) -> list[str]:
    """Per output: shape, max / mean |diff| against the golden and the bound (masks: the fraction of differing pixels);
    the rows of the outputs out of bounds come first, marked `FAIL`."""
    tol = tolerance(ref)  # optional cpu_rtol: maps with huge values (DINOv3 ViT-L hidden states ~1e5: 1 ulp > atol)
    rows = tol.get("cpu_extra", [])  # optional [key, atol] rows: one output bound looser than cpu_atol
    assert isinstance(rows, list)
    atol, rtol = dict(rows), tol.get("cpu_rtol", 0)
    outliers = tol.get("cpu_outliers", 0.0)  # optional: the fraction of elements allowed beyond atol (quantized maps)
    if "pairs" in want:  # sparse matchers: keypoint and match sets, not element-wise
        recall, agree, d, scores = sparse_parity(want, got)
        ds = scores.max(initial=0)
        bad = recall < tol["cpu_min_recall"] or agree < tol["cpu_min_match"] or ds > tol["cpu_atol"]
        line = (
            f"{'FAIL ' * bool(bad)}keypoints recall {recall:.4f} (min {tol['cpu_min_recall']}),"
            f" matches {agree:.4f} (min"
            f" {tol['cpu_min_match']}), max |keypoint diff| {d.max(initial=0):.3g}, max |score diff| {ds:.3g} (atol"
            f" {tol['cpu_atol']})"
        )
        return [line]
    lines = []
    for k, v in sorted(want.items()):
        g = got[k].numpy()
        if g.shape != v.shape:
            lines.append(f"FAIL {k}: shape {g.shape}, golden {v.shape}")
            continue
        if k in {"labels", "mask"} and "cpu_label_mismatch" in tol:  # volume label maps / masks: argmax ties at class
            # borders flip voxels (detection class labels compare like any output)
            frac = float((g != v).mean())
            bound = tol["cpu_label_mismatch"]
            lines.append(f"{'FAIL ' * (frac > bound)}{k} {v.shape}: {frac:.2e} of the voxels differ (bound {bound})")
            continue
        if k in spec(TASK[ref]).bool_outputs:  # thresholded maps: float noise right at the threshold flips pixels
            frac = float(((g > 0.5) != (v > 0.5)).mean())  # stored as 0 / 1
            bound = tol.get("cpu_mask_mismatch", 0.0)
            lines.append(f"{'FAIL ' * (frac > bound)}{k} {v.shape}: {frac:.2e} of the pixels differ (bound {bound})")
            continue
        a = atol.get(k, tol["cpu_atol"])
        with np.errstate(invalid="ignore"):  # inf - inf
            err = np.abs(g.astype(np.float64) - v)
            ok = (err <= a + rtol * np.abs(v)) | (g == v) | (np.isnan(g) & np.isnan(v))  # as assert_allclose
        fin = np.where(np.isfinite(err), err, -1.0)
        worst = tuple(int(i) for i in np.unravel_index(int(np.argmax(fin)), fin.shape)) if fin.size else ()
        bad = float((~ok).mean()) > outliers
        lines.append(
            f"{'FAIL ' * bad}{k} {v.shape}: max |diff| {fin.max(initial=0):.3g} at {worst}, mean"
            f" {fin[fin >= 0].mean() if (fin >= 0).any() else 0:.3g}, {int((~ok).sum())} out of bounds (atol {a},"
            f" rtol {rtol}, outliers {outliers}), |golden| max {np.abs(v).max(initial=0):.3g}"
        )
    return sorted(lines, key=lambda line: not line.startswith("FAIL"))


@pytest.mark.slow
@pytest.mark.model
@pytest.mark.parametrize("ref", sorted(GOLDEN))
def test_cpu_portable(ref, record_property):
    """Portable float32 on the CPU matches the golden within `cpu_atol`. Release suite: the refs in `CPU_REFS`; every
    output's error is recorded (`record_property("parity", ...)`, in JUnit XML) and listed on a failure."""
    if ref not in CPU_REFS and not os.environ.get(HEAVY_CPU):
        why = CPU_HEAVY.get(ref, "same code as a CPU-checked variant (size / weights only); the GPU goldens check it")
        pytest.skip(f"{why}; {HEAVY_CPU}=1 runs it")
    want = golden(ref)
    (got,), _ = run_or_skip(ref, device="cpu", opts=options(ref, want), want=want)
    want = outputs(ref, want)
    assert set(got) == set(want), f"outputs {sorted(got)}, golden {sorted(want)}"
    lines = cpu_parity(ref, want, got)
    record_property("parity", lines)
    assert not any(line.startswith("FAIL") for line in lines), f"{ref} vs golden:\n" + "\n".join(lines)


MIN_SURE = 1 / 3  # share of a golden's points `gpu_min_score` must keep (pose goldens: 42% .. 85% of the keypoints)
SCORE = {"pose": "keypoint_scores", "matching": "certainty"}  # the confidence `gpu_min_score` applies to


def sure_mask(score: np.ndarray, shape: tuple[int, ...]) -> np.ndarray:
    """The mask `score` broadcast to an output with one more axis (pose `[P, K, 2]`, matching `[B, 2, H, W]`)."""
    axis = next(i for i in reversed(range(len(shape))) if shape[:i] + shape[i + 1 :] == score.shape)
    return np.broadcast_to(np.expand_dims(score, axis), shape)


def paired_detections(want: dict[str, np.ndarray], got: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """`got`'s instances in the golden's order: near-equal scores swap places between backends (fp16), so each golden
    box in turn takes the closest (L1) box not yet taken. Masks add their mean |diff| (x 1000 px): duplicate queries
    can give near-equal boxes with different masks (rf-detr-seg-xl: two full-image tables). Other counts are left to
    the shape check."""
    n = want["boxes"].shape[0]
    if n == 0 or tuple(got["boxes"].shape) != want["boxes"].shape:
        return got
    dist = torch.cdist(torch.from_numpy(want["boxes"]).double(), got["boxes"].double(), p=1)
    if "masks" in want and tuple(got.get("masks", torch.empty(0)).shape) == want["masks"].shape:
        w, g = torch.from_numpy(want["masks"]).flatten(1).double(), got["masks"].flatten(1).double()
        dist += 1000 * torch.cdist(w, g, p=1) / w.shape[1]
    order: list[int] = []
    for row in dist:
        row[order] = float("inf")
        order.append(int(row.argmin()))
    return {k: v[order] if v.ndim and v.shape[0] == n else v for k, v in got.items()}


def gpu_errors(ref: str, mode: str, want: dict[str, np.ndarray], got: dict[str, torch.Tensor]) -> dict[str, Any]:
    """The measures the GPU golden check bounds, of `got` against the golden's outputs `want` (shapes must match).

    `err`: the error map of the primary output (sparse matchers: the distances of the recalled keypoints); `rows`:
    `{output: (mean, p99, bound mean, bound p99)}`, the primary output first, then every other stored output with its
    `gpu_extra` bounds (NaN if it has none: `_check` fails); sparse matchers add `recall` / `match` (with `min_recall`
    / `min_match`), the score-masked tasks `sure` (the share of the points the score mask keeps).
    `tools/mlx_core_ab.py` records them as the A/B's quality column.
    """
    if TASK[ref] == "detection":
        got = paired_detections(want, got)
    key = primary(ref, want)
    tol = tolerance(ref, mode)
    rows = tol.get("gpu_extra", [])  # [name, mean, p99] of |diff| / median of the nonzero |reference| values
    assert isinstance(rows, list)
    extra = {k: (mean, p99) for k, mean, p99 in rows}

    def bounded(k: str, diff: np.ndarray) -> tuple[float, float, float, float]:
        nz = np.abs(want[k])[want[k] != 0]
        e = np.abs(diff) / (np.median(nz) if nz.size else 1.0)  # all-zero reference: absolute
        return (*_mean_p99(e), *extra.get(k, (float("nan"), float("nan"))))

    out: dict[str, Any] = {"primary": "keypoints" if "pairs" in want else key, "rows": {}}
    if "pairs" in want:  # sparse matchers: the distances of the recalled keypoints
        recall, agree, err, scores = sparse_parity(want, got)
        out |= {
            "recall": recall,
            "match": agree,
            "min_recall": tol["gpu_min_recall"],
            "min_match": tol["gpu_min_match"],
        }
        out["rows"]["keypoints"] = (*_mean_p99(err), tol["gpu_mean"], tol["gpu_p99"])
        out["rows"]["scores"] = bounded("scores", scores)
        return out | {"err": err}
    unit = np.median(np.abs(want[key])) if tol.get("relative") else 1.0  # scale-free outputs (relative depth)
    err = np.abs(got[key].numpy() - want[key]) / unit
    if key in {"labels", "mask"}:  # volume label maps / masks: the share of differing voxels (mean), p99 0 below 1 %
        err = (err > 0).astype(np.float64)
    if "gpu_min_score" in tol:  # unsure points: pose argmax ties, matching pixels outside the overlap
        sure = sure_mask(want[SCORE[TASK[ref]]] >= tol["gpu_min_score"], err.shape)
        out["sure"] = float(sure.mean())
        err = err[sure]
    out["rows"][key] = (*_mean_p99(err), tol["gpu_mean"], tol["gpu_p99"])
    out["rows"] |= {k: bounded(k, got[k].numpy() - want[k]) for k in want if k != key}
    return out | {"err": err}


def _mean_p99(err: np.ndarray) -> tuple[float, float]:
    """Mean and 99th percentile of an error map (NaN for an empty one: no bound holds)."""
    if not err.size:
        return float("nan"), float("nan")
    return float(err.mean()), float(np.percentile(err, 99))


def _check(  # noqa: PLR0913, PLR0917 - internal
    ref: str,
    mode: str,
    want: dict[str, np.ndarray],
    got: dict[str, torch.Tensor],
    what: str,
    proved: Mapping[str, tuple[float, float]] = MappingProxyType({}),
) -> np.ndarray:
    """Assert `got` within the GPU tolerances of the golden, or within 1.1 x the errors with which these kernels are
    `proved` not worse on real inputs (`goldens.proved`); the error map of the primary output."""
    if TASK[ref] == "detection":
        got = paired_detections(want, got)
    for k in want.keys() & got.keys() if "pairs" not in want else ():  # e.g. the same detections (not sparse counts)
        assert tuple(got[k].shape) == want[k].shape, f"{what}{k}: shape {tuple(got[k].shape)}, golden {want[k].shape}"
    if TASK[ref] == "features":  # hidden states are not compared below: at least no fp16 overflow
        assert all(bool(torch.isfinite(v).all()) for v in got.values()), f"{what}non-finite features"
    q = gpu_errors(ref, mode, want, got)
    if "recall" in q:
        assert q["recall"] >= q["min_recall"], f"{what}keypoints: recall {q['recall']:.4f}"
        assert q["match"] >= q["min_match"], f"{what}matches: agreement {q['match']:.4f}"
    if "sure" in q:
        assert q["sure"] >= MIN_SURE, f"{what}{q['primary']}: the score mask keeps {q['sure']:.0%} of the points"
    for k, (mean, p99, bound_mean, bound_p99) in q["rows"].items():
        assert np.isfinite(bound_mean), f"{what}{k}: no `gpu_extra` row in golden.toml (mean {mean:.2g}, p99 {p99:.2g})"
        proof = [1.1 * x for x in proved.get(k, (0.0, 0.0))]
        assert mean < max(bound_mean, proof[0]), f"{what}{k}: mean |diff| {mean:.3g}, p99 {p99:.3g}"
        assert p99 < max(bound_p99, proof[1]), f"{what}{k}: p99 |diff| {p99:.3g}, mean {mean:.3g}"
    return q["err"]


def gpu_built(ref: str, mode: str) -> bool:
    """Kernels on `cudnn_hacc`: the GPU check also runs a call with every plan built (`run(..., built=True)`)."""
    return mode == "kernels" and "cudnn_hacc" in API[TASK[ref]].model_card(ref).kernel_libs


def gpu_parity(
    ref: str, mode: str, want: dict[str, np.ndarray], calls: list[dict[str, torch.Tensor]], backend: Any
) -> np.ndarray:
    """The GPU golden check of a model's `calls` (`run(..., built=...)`, fallbacks reset before them): the backend is
    the mode asked for, the kernel libraries handed no work to PyTorch, every call is within the tolerances. The error
    map of the last call's primary output. tools/merge_check.py runs it on the model it then times."""
    want = outputs(ref, want)
    assert backend.mode == mode
    assert bool(backend.kernels) == (mode == "kernels")
    assert kernels.fallbacks() == {}, "kernel libraries handed work to PyTorch"
    err = np.zeros(0)
    proved = goldens.proved(ref, backend.kernels)
    for i, got in enumerate(calls):  # kernels on cudnn_hacc: the first call of the size, then every plan built
        err = _check(ref, mode, want, got, f"call {i + 1}: ", proved)
    return err


@pytest.mark.model
@pytest.mark.gpu
@pytest.mark.parametrize("mode", ["portable", "kernels"])
@pytest.mark.parametrize("ref", sorted(GOLDEN))
def test_gpu(ref, mode, request, monkeypatch, caplog):
    if not torch.cuda.is_available():
        pytest.skip("no CUDA")
    want = golden(ref)
    if mode not in API[TASK[ref]].model_card(ref).modes:
        pytest.skip(f"{ref} has no {mode}")
    kernels.reset_fallbacks()
    launched: set[str] = set()
    used_libraries: set[str] = set()
    record = mode == "kernels" and request.config.getoption("--record")
    if mode == "kernels":  # test-only hooks: actual calls, including model loading and CUDA graph capture
        from fastforks.kernels.cudnn_hacc import _backend  # noqa: PLC0415 - cuDNN is not a CubinModule

        real = kernels.CubinModule.launch
        execute = _backend.execute

        def spy(self, kernel, *a, **kw):
            library = self.tag.split("@")[0]
            launched.add(f"{library}:{kernel}")
            used_libraries.add(library)
            return real(self, kernel, *a, **kw)

        def spy_cudnn(*a, **kw):
            used_libraries.add("cudnn_hacc")
            return execute(*a, **kw)

        monkeypatch.setattr(kernels.CubinModule, "launch", spy)
        monkeypatch.setattr(_backend, "execute", spy_cudnn)
    base = loaded_checks.before_load()
    problems: list[str] = []
    weights: list[Any] = []
    operations: collections.Counter[str] = collections.Counter()

    first = loaded_checks.FirstRun(request, ref, mode)

    def called(model: Any) -> None:
        first.model(model)
        problems.extend(loaded_checks.problems(model))
        weights.extend(loaded_checks.weights(model))
        if mode == "kernels":
            operations.update(_operations(ref, model, want, monkeypatch, record=record))

    with first.weights():
        calls, backend = run_or_skip(
            ref,
            mode=mode,
            device="cuda",
            opts=options(ref, want),
            want=want,
            built=gpu_built(ref, mode),
            loaded=lambda _: problems.extend(loaded_checks.memory_problems(ref, mode, base)),
            called=called,
        )
    first.outputs(calls)
    problems.extend(loaded_checks.leaked(weights))
    logged = (r.getMessage() for r in caplog.get_records("call"))
    problems.extend(m for m in logged if "graph capture failed" in m and "OutOfMemoryError" not in m)
    err = gpu_parity(ref, mode, want, calls, backend)
    assert not problems, "; ".join(problems)
    card = API[TASK[ref]].model_card(ref)
    declared = set(card.kernel_libs_on(torch.device("cuda")))
    _declared_launches(ref, declared, used_libraries)
    if mode == "kernels" and not record:
        _no_more_operations(ref, operations)
    if record:
        _record(ref, card, backend, launched, err, operations)


def _record(  # noqa: PLR0913, PLR0917 - one kernels run
    ref: str, card: Any, backend: Any, launched: set[str], err: np.ndarray, operations: collections.Counter[str]
) -> None:
    """Write this run's validation record of `ref`."""
    declared = set(card.kernel_libs_on(torch.device("cuda")))
    # A run without a target-specific library provides no evidence for that library's symbols.
    symbols = {k: v for k, v in _used_symbols(ref).items() if k in declared}
    for lib in {x.split(":")[0] for x in launched if x.split(":")[1] not in symbols.get(x.split(":")[0], {})}:
        # launched through a library wrapper or an f-string the scan cannot see: count the whole library; a launched
        # function without a manifest hash (e.g. a macro-generated export) drops the library's hashes, so its exact
        # build stays required (test_kernels_validated)
        m = _manifest(lib)
        hashed = m is not None and all(x[len(lib) + 1 :] in m.symbols for x in launched if x.startswith(f"{lib}:"))
        if m is not None and hashed:
            symbols[lib] = dict(m.symbols)
        else:
            symbols.pop(lib, None)
    store = goldens.load(FAMILY[ref], TASK[ref])
    rec = {
        "kernels": sorted(backend.kernels),
        "symbols": symbols,
        "gpu": torch.cuda.get_device_name(),
        "torch": torch.__version__,
        "date": dt.datetime.now(dt.timezone.utc).date().isoformat(),
        "mean_px": round(float(err.mean()), 5),
        "p99_px": round(float(np.percentile(err, 99)), 5),
        "operations": operations.total(),
    }
    old = store["validated"].get(ref, {})
    subset = torch.cuda.get_device_capability() if declared != set(card.kernel_libs) else None
    store["validated"][ref] = goldens.record_validation(old, rec, subset=subset)
    goldens.dump(FAMILY[ref], store, TASK[ref])


def _recorded_operations(ref: str) -> float:
    """The fewest GPU operations of a call recorded on this OS and GPU with this PyTorch version (no record: infinity).

    Another version can split one of its operations in two, and some libraries exist on Linux only.
    """
    entry, slot = FAMILIES[FAMILY[ref]]["validated"].get(ref, {}), goldens.os_slot()
    others = {k: v for k, v in entry.items() if k not in goldens.OS_SLOTS}
    records = goldens.validated_records({slot: entry[slot]} if slot in entry else {} if slot else others)
    now = torch.cuda.get_device_name(), torch.__version__.split(".")[:2]
    same = [r for r in records if (r["gpu"], r["torch"].split(".")[:2]) == now]
    return min((r["operations"] for r in same if "operations" in r), default=math.inf)


def _operations(ref: str, model: Any, want: Any, monkeypatch: Any, *, record: bool) -> collections.Counter[str]:
    """The GPU operations of one golden call, the fewest of two if they are recorded or too many.

    The first calls of a process also fill tables that all models share.
    """

    def count() -> collections.Counter[str]:
        return loaded_checks.gpu_operations(lambda: calls_of(model, ref, want), model, monkeypatch)

    first = count()
    if not record and first.total() <= _recorded_operations(ref):
        return first
    return min(first, count(), key=collections.Counter.total)


def _no_more_operations(ref: str, operations: collections.Counter[str]) -> None:
    """A call gives this GPU no more operations than when it was recorded: slower code with the same output."""
    now, recorded = operations.total(), _recorded_operations(ref)
    if now > recorded:
        pytest.fail(f"{ref}: {now} GPU operations per call, {recorded} recorded: {operations.most_common()}")


def _declared_launches(ref: str, declared: set[str], observed: set[str]) -> None:
    """Reject executed libraries that the card cannot fetch or validate."""
    assert observed <= declared, f"{ref}: launched undeclared kernel libraries: {sorted(observed - declared)}"


# The MPS run covers one variant per family by default (the card's first, the cross-device subset of the speed survey)
# so the whole run fits in about an hour; FASTFORKS_MPS_FULL=1 runs every variant.
MPS_REFS = (
    sorted(GOLDEN)
    if os.environ.get("FASTFORKS_MPS_FULL")
    else sorted({next(iter(fam["refs"])) for fam in FAMILIES.values() if fam["refs"]})
)


def apple_proved(ref: str, device: str) -> dict[str, tuple[float, float]]:
    """`mps_proved` / `mlx_proved` of a `[refs]` entry, `[output, mean, p99]` rows: golden errors on that device only,
    which real images show to be harmless. `_check` lets 1.1 x them pass."""
    rows = GOLDEN[ref].get(f"{device}_proved", [])
    assert isinstance(rows, list)
    return {k: (mean, p99) for k, mean, p99 in rows}


@pytest.mark.model
@pytest.mark.mps
@pytest.mark.parametrize("ref", MPS_REFS)
def test_mps(ref):
    """Portable on Apple MPS, in every dtype the card validates there, and the Metal kernels backend if the family has
    one, within the GPU tolerances of the golden (or `mps_proved`)."""
    if not torch.backends.mps.is_available():
        pytest.skip("no MPS")
    card = API[TASK[ref]].model_card(ref)
    if not card.portable_mps_dtypes and not card.mps_kernel_libs:
        pytest.skip(f"{ref} is not validated on MPS")
    want = golden(ref)
    runs = [("portable", d) for d in card.portable_mps_dtypes]
    runs += [("kernels", card.kernels_dtype_on(torch.device("mps")))] if card.mps_kernel_libs else []
    for mode, dtype in runs:
        (got,), backend = run_or_skip(ref, device="mps", mode=mode, dtype=dtype, opts=options(ref, want), want=want)
        assert (backend.mode, str(backend.dtype)) == (mode, dtype)
        assert len(backend.kernels) == len(card.mps_kernel_libs) if mode == "kernels" else not backend.kernels
        _check(ref, mode, outputs(ref, want), got, f"{mode} {dtype}: ", apple_proved(ref, "mps"))


@pytest.mark.model
@pytest.mark.mlx
@pytest.mark.parametrize("ref", sorted(GOLDEN))
def test_mlx(ref):
    """Apple MLX (`device="mlx"`): every mode and dtype the card declares, within the GPU tolerances of the golden
    (or `mlx_proved`)."""
    card = API[TASK[ref]].model_card(ref)
    runs = [(mode, d) for mode in ("portable", "kernels") for d in card.mlx_dtypes(mode)]
    if not runs:
        pytest.skip(f"{ref} has no MLX port")
    if importlib.util.find_spec("mlx") is None:
        pytest.skip("no mlx")
    want = golden(ref)
    for mode, dtype in runs:
        (got,), backend = run_or_skip(ref, device="mlx", mode=mode, dtype=dtype, opts=options(ref, want), want=want)
        assert (backend.mode, backend.device, str(backend.dtype)) == (mode, "mlx", dtype)
        assert len(backend.kernels) == len(card.mlx_kernel_libs) if mode == "kernels" else not backend.kernels
        _check(ref, mode, outputs(ref, want), got, f"{mode} {dtype}: ", apple_proved(ref, "mlx"))


@pytest.mark.model
@pytest.mark.mlx
@pytest.mark.slow
@pytest.mark.parametrize("ref", ["yolox-tiny@1"])
def test_mlx_graph_switch(ref, monkeypatch):
    """`FASTFORKS_MLX_GRAPH=1` still builds the exported-graph runner the hand-written MLX network replaced, and it
    stays within the GPU tolerances of the golden, as the hand-written one does (`tools/mlx_core_ab.py` needs it)."""
    if importlib.util.find_spec("mlx") is None:
        pytest.skip("no mlx")
    want = golden(ref)
    graph = registry.import_model(API[TASK[ref]].model_card(ref)).GRAPH_RUNNERS["portable_mlx"]
    built = []
    build = core_model._build_mlx

    def spy(*a, **kw):
        model = build(*a, **kw)
        built.append(model._runner)
        return model

    monkeypatch.setattr(core_model, "_build_mlx", spy)
    for switch in ("0", "1"):
        monkeypatch.setenv("FASTFORKS_MLX_GRAPH", switch)
        (got,), _ = run_or_skip(ref, device="mlx", mode="portable", dtype="float32", opts=options(ref, want), want=want)
        _check(ref, "portable", outputs(ref, want), got, f"FASTFORKS_MLX_GRAPH={switch}: ")
    assert len(built) == 2
    assert not isinstance(built[0], graph)
    assert isinstance(built[1], graph)


def _manifest(lib: str) -> kernels.KernelManifest | None:
    path = kernels.platform_manifest(Path(kernels.__file__).parents[1] / "kernels" / lib / "manifest.toml")
    return kernels.read_manifest(path) if path.is_file() else None  # None: cuDNN libraries (tagged by version)


def _wrapper_symbols(lib: str, symbols: set[str], text: str) -> set[str]:
    """The `symbols` that `lib`'s Python wrappers named in `text` launch.

    Each top-level function or class of the wrapper module named there adds the symbol names it quotes, those its
    f-string launch names can form (`launch(f"...")`, any word characters for each `{...}`) and those of the module
    functions it calls. One that launches a name from a variable that it neither quotes nor picks from quoted names
    counts as all of `symbols`."""
    path = Path(kernels.__file__).parents[1] / "kernels" / lib / "__init__.py"
    if not path.is_file():
        return set(symbols)
    tree = ast.parse(path.read_text(encoding="utf-8"))
    defs = {d.name: d for d in tree.body if isinstance(d, ast.FunctionDef | ast.ClassDef)}
    own, calls = {}, {}
    for name, d in defs.items():
        nodes = list(ast.walk(d))
        launched = [
            n.args[0] if n.args else None
            for n in nodes
            if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr == "launch"
        ]
        computed = any(not isinstance(a, ast.Constant | ast.JoinedStr) for a in launched)
        quoted = {n.value for n in nodes if isinstance(n, ast.Constant) and n.value in symbols}
        formed = {s for a in launched if isinstance(a, ast.JoinedStr) for s in symbols if _forms(a, s)}
        formatted = any(isinstance(n, ast.JoinedStr) for n in nodes)
        own[name] = set(symbols) if computed and (formatted or not quoted) else quoted | formed
        calls[name] = {n.id for n in nodes if isinstance(n, ast.Name) and n.id in defs}
    todo, seen, used = [n for n in defs if re.search(rf"\b{n}\b", text)], set(), set()
    while todo:
        name = todo.pop()
        if name not in seen:
            seen.add(name)
            used |= own[name]
            todo += calls[name]
    return used


def _forms(fstring: ast.JoinedStr, symbol: str) -> bool:
    """Whether the f-string can be `symbol`: its literal parts in order, word characters for each `{...}`."""
    parts = [re.escape(v.value) if isinstance(v, ast.Constant) else r"\w*" for v in fstring.values]
    return re.fullmatch("".join(parts), symbol) is not None


def _used_symbols(ref: str) -> dict[str, dict[str, str]]:
    """`{lib: {symbol: hash}}` of the kernel functions the family's code names (quoted) in its own files and in the
    `shared` modules it uses; for a library it names none of, the functions its wrappers named in those files and in
    the task's own modules launch (none found: the whole library). The launches seen while recording are checked to
    be inside this set."""
    card = API[TASK[ref]].model_card(ref)
    src = Path(kernels.__file__).parents[1]
    files = list((src / TASK[ref] / "models" / FAMILY[ref]).rglob("*.py"))
    for name in card.uses:
        mod = src / "shared" / name
        files += list(mod.rglob("*.py")) if mod.is_dir() else [mod.with_suffix(".py")]
    text = "\n".join(f.read_text(encoding="utf-8") for f in [*files, *(src / TASK[ref]).glob("*.py")] if f.is_file())
    quoted = set(
        re.findall(r"""["'](\w+)["']""", "\n".join(f.read_text(encoding="utf-8") for f in files if f.is_file()))
    )
    used = {}
    for lib in card.kernel_libs:
        m = _manifest(lib)
        if m is not None:
            names = (
                {n for n in m.symbols if n in quoted} or _wrapper_symbols(lib, set(m.symbols), text) or set(m.symbols)
            )
            used[lib] = {n: m.symbols[n] for n in names}
    return used


@pytest.mark.model
@pytest.mark.gpu
@pytest.mark.parametrize("ref", sorted(r for r in GOLDEN if TASK[r] == "classification"))
def test_gpu_module(ref):
    """Portable `module()` runs without the fp16-accumulate switch of the call: both stay within the GPU tolerance."""
    if not torch.cuda.is_available():
        pytest.skip("no CUDA")
    g = golden(ref)
    want = g["logits"]
    img = g["input"].round().astype(np.uint8) if "input" in g else image()  # the golden's own input, if stored
    m = classification.load(ref, mode="portable", device="cuda")
    try:
        module = m.module()
    except BackendUnavailableError as e:
        pytest.skip(str(e))
    io = m.variant.io
    with torch.inference_mode():
        got = module(scale(resize_crop(to_rgb_batch(img, m.device), io), io))[0].float().cpu().numpy()
    tol = tolerance(ref)
    for name, ref_logits in (("golden", want), ("call", m(img).logits.cpu().numpy())):
        err = np.abs(got - ref_logits)
        assert err.mean() < tol["gpu_mean"], f"module vs {name}: mean |diff| {err.mean():.3g}"
        assert np.percentile(err, 99) < tol["gpu_p99"], f"module vs {name}: p99 |diff| {np.percentile(err, 99):.3g}"


def _built(tag: str) -> str:
    """`lib@build:target` -> `lib@build`."""
    return tag.rsplit(":", 1)[0]


def _validation_manifest(lib: str, targets: tuple[str, ...]) -> kernels.KernelManifest | None:
    """Check optional kernels on the host that ships their target, even on a CPU-only test machine."""
    manifest = _manifest(lib)
    if not targets or manifest is None:
        return manifest
    system = "win32" if sys.platform == "win32" else "linux"
    archs = {t.split(":")[1] for t in targets if t.startswith(system + ":")}
    if not archs:
        return None
    if system == "linux" and archs.isdisjoint(manifest.files):
        # Both Linux manifests use the same platform label. An Orin-only operation (sm_87)
        # cannot validate the desktop build, or vice versa. Keep checking PTX / compatible
        # SASS targets unless all requested architectures are native to the other build.
        sibling = "manifest.toml" if manifest.system == "linux-aarch64" else "manifest.aarch64.toml"
        path = Path(kernels.__file__).parents[1] / "kernels" / lib / sibling
        if path.is_file() and archs.issubset(kernels.read_manifest(path).files):
            return None
    return manifest


@pytest.mark.parametrize("machine", ["x86_64", "aarch64"])
def test_linux_validation_distinguishes_desktop_and_jetson(monkeypatch, tmp_path, machine):
    """On a copy of a library with a build for both hosts."""
    lib = tmp_path / "kernels" / "flow_upsample"
    lib.mkdir(parents=True)
    desktop = (Path(kernels.__file__).parents[1] / "kernels" / "flow_upsample" / "manifest.toml").read_text()
    (lib / "manifest.toml").write_text(desktop)
    orin_build = {"name": "flow_upsample", "build_id": "abc", "toolkit": "12.6", "kind": "cubin", "os": "linux-aarch64"}
    files = f'[files]\nsm_87 = {{ name = "a.fatbin", sha256 = "{"0" * 64}", size = 1 }}\n'
    (lib / "manifest.aarch64.toml").write_text(
        "".join(f'{k} = "{v}"\n' for k, v in orin_build.items()) + 'url = "https://x/{lib}/{file}"\n' + files
    )
    monkeypatch.setattr(kernels, "__file__", str(tmp_path / "_core" / "kernels.py"))
    monkeypatch.setattr(kernels.sys, "platform", "linux")
    monkeypatch.setattr(kernels.platform, "machine", lambda: machine)
    orin = machine == "aarch64"
    assert _validation_manifest("flow_upsample", ()) is not None
    assert (_validation_manifest("flow_upsample", ("linux:sm_87",)) is not None) == orin
    assert (_validation_manifest("flow_upsample", ("linux:sm_120",)) is not None) != orin
    assert _validation_manifest("flow_upsample", ("linux:sm_87", "linux:sm_120")) is not None
    assert _validation_manifest("flow_upsample", ("linux:sm_121",)) is not None
    assert _validation_manifest("flow_upsample", ("win32:sm_89",)) is None


@pytest.mark.builds
@pytest.mark.parametrize("ref", sorted(GOLDEN))
def test_kernels_validated(ref):
    """Every kernels variant was GPU-validated with the kernel builds in the current manifests (no GPU needed)."""
    card = API[TASK[ref]].model_card(ref)
    if "kernels" not in card.modes:
        return
    records = goldens.validated_records(FAMILIES[FAMILY[ref]]["validated"].get(ref, {}))
    assert records, f"{ref}: max never validated; run the GPU goldens with --record"
    manifests = {lib: _validation_manifest(lib, card.kernel_targets.get(lib, ())) for lib in card.kernel_libs}
    if sys.platform == "win32" and any(m is not None and kernels.platform_reason(m) for m in manifests.values()):
        return  # a library has no Windows build yet (a Linux .so): kernels mode cannot run here, nothing to validate
    current = _used_symbols(ref)
    for lib, manifest in manifests.items():
        if manifest is None:
            continue
        problems = [_unvalidated(ref, lib, manifest.tag, current, rec) for rec in records]  # either OS's record
        if None not in problems:
            _skip_unrecordable_on_windows(ref, card)
        assert None in problems, "; ".join(p for p in problems if p)


def test_wrapper_symbols():
    """A library called through its Python wrappers: only the functions those wrappers launch count as used."""
    symbols = set(_manifest("vol_norm").symbols)
    assert _wrapper_symbols("vol_norm", symbols, "vol_norm.normalize_ct_(out, x)") == {"vol_ct_norm_f", "vol_ct_norm_h"}
    assert _wrapper_symbols("vol_norm", symbols, "no wrapper named") == set()
    flash = set(_manifest("flash_hacc").symbols)  # f-string launch names: the symbols each can form
    attention = _wrapper_symbols("flash_hacc", flash, "flash_hacc.attention(q, k, v)")
    assert {"flash64s", "flash40b", "flash64s_rp"} <= attention
    assert not any(s.startswith("varlen") for s in attention)
    assert _wrapper_symbols("flash_hacc", flash, "flash_hacc.varlen(q)") == {s for s in flash if s.startswith("varlen")}


def _skip_unrecordable_on_windows(ref: str, card: Any) -> None:
    """Windows, no Windows record yet and the weights are not local: skip, as the GPU goldens that would record it do.

    Linux keeps failing (the committed records are checked there, no weights needed); a Windows record that exists
    but is stale still fails.
    """
    if sys.platform != "win32" or "windows" in FAMILIES[FAMILY[ref]]["validated"].get(ref, {}):
        return
    _, variant = registry.resolve(TASK[ref], ref)
    try:
        registry.weights(card, variant, allow_download=False)
    except WeightsError as e:
        pytest.skip(f"weights of {ref} not available locally (no Windows record to check): {e}")


def _unvalidated(ref: str, lib: str, tag: str, current: dict[str, dict[str, str]], rec: dict) -> str | None:
    """Why `rec` (one OS's validation record) does not validate build `tag` of `lib`; None if it does."""
    recorded = {_built(t) for t in rec.get("kernels", ())}
    old = rec.get("symbols", {}).get(lib)
    if tag not in recorded and old is not None:  # another build: valid if every function in use is unchanged
        if not set(current[lib]) <= set(old):
            return f"{ref}: {lib} uses unrecorded functions; rerun --record"
        changed = sorted(n for n in current[lib] if current[lib][n] != old[n])
        return f"{ref}: {lib} functions changed since validation: {changed}; rerun --record" if changed else None
    if tag not in recorded:
        return f"{ref}: {tag} not validated (recorded {sorted(recorded)}); rerun GPU goldens --record"
    return None


def test_every_variant_has_a_golden():
    refs = {v.ref for task in registry.TASKS for card, v in registry.cards(task).values()}
    assert refs == set(GOLDEN), f"no golden: {sorted(refs - set(GOLDEN))}; stale: {sorted(set(GOLDEN) - refs)}"
    for ref, fam in FAMILY.items():
        assert API[TASK[ref]].model_card(ref).family == fam, f"{ref} is in {fam}/golden.toml"


def _empty_store(tmp_path, monkeypatch):
    """Point `goldens` at an empty family `fam` and an empty record file."""
    monkeypatch.setattr(goldens, "SRC", tmp_path)
    monkeypatch.setattr(goldens, "RECORDS", tmp_path / "validated.json")
    (tmp_path / "stereo" / "models" / "fam").mkdir(parents=True)


REF = {"sha256": "aa"}


def test_dump_keeps_the_records_of_other_families(tmp_path, monkeypatch):
    """`--record` replaces one family's records; a build's function hashes are stored once, whoever used which."""
    _empty_store(tmp_path, monkeypatch)
    whole = {"kernels": ["lib@abc:sm_120"], "symbols": {"lib": {"k2": "22", "k1": "11"}}, "mean_px": 0.01}
    part = {"kernels": ["lib@abc:sm_120"], "symbols": {"lib": {"k1": "11"}}, "mean_px": 0.02}
    other = {"other@1": part | {"windows": whole}}
    goldens.dump_records(other)
    store = {"tolerance": dict(goldens.DEFAULT_TOLERANCE), "refs": {"fam-a@1": REF}, "validated": {"fam-a@1": whole}}
    goldens.dump("fam", store)
    assert goldens.load("fam") == store
    assert goldens.load_records() == other | {"fam-a@1": whole}
    text = goldens.RECORDS.read_text(encoding="utf-8")
    assert text.count('"22"') == 1
    assert len(text.splitlines()) == 7  # one line per build and ref
    store["validated"].clear()  # a new golden: validate again
    goldens.dump("fam", store)
    assert goldens.load_records() == other


def test_dump_keeps_multi_line_arrays(tmp_path, monkeypatch):
    """A hand-written multi-line `[tolerance]` array (nlf's `gpu_extra`) stays as written (`--record` crashed on it)."""
    _empty_store(tmp_path, monkeypatch)
    extra = '# per output\ngpu_extra = [\n  ["boxes", 1e-6, 1e-5],  # px\n  ["scores", 0.002, 0.005],\n]'
    goldens.path("fam").write_text(f"[tolerance]\ncpu_atol = 0.002\n{extra}\n", encoding="utf-8")
    store = goldens.load("fam")
    store |= {"refs": {"fam-a@1": REF}, "validated": {"fam-a@1": {"kernels": ["lib@abc:sm_120"], "mean_px": 0.01}}}
    goldens.dump("fam", store)
    assert extra in goldens.path("fam").read_text(encoding="utf-8")
    assert goldens.load("fam") == store


def test_subset_validation_preserves_full_run_and_other_targets(tmp_path, monkeypatch):
    _empty_store(tmp_path, monkeypatch)
    full = {"kernels": ["lib@a:sm_120", "special@b:sm_120"]}
    narrower = {"kernels": ["lib@a:sm_89"]}
    other = {"kernels": ["lib@c:sm_87"]}
    monkeypatch.setattr(goldens, "os_slot", lambda: None)
    entry = goldens.record_validation(full, narrower, subset=(8, 9))
    monkeypatch.setattr(goldens, "os_slot", lambda: "aarch64")
    entry = goldens.record_validation(entry, other, subset=(8, 7))
    monkeypatch.setattr(goldens, "os_slot", lambda: None)
    assert goldens.record_validation(entry, full) == entry
    assert entry["aarch64"] == other
    assert goldens.validated_records(entry) == [full, other, narrower]
    store = {"tolerance": dict(goldens.DEFAULT_TOLERANCE), "refs": {"fam@1": REF}, "validated": {"fam@1": entry}}
    goldens.dump("fam", store)
    assert goldens.load("fam") == store


def test_dump_writes_the_windows_record_next_to_the_linux_one(tmp_path, monkeypatch):
    """A Windows `--record` lands in the record's `windows`: the Linux keys stay, the file loads back unchanged
    and is written with LF line endings on every OS."""
    _empty_store(tmp_path, monkeypatch)
    linux = {"kernels": ["lib@abc:sm_120"], "symbols": {"lib": {"k": "11"}}, "mean_px": 0.01}
    win = {"kernels": ["lib@def:sm_120"], "symbols": {"lib": {"k": "22"}}, "mean_px": 0.01}
    store = {
        "tolerance": dict(goldens.DEFAULT_TOLERANCE),
        "refs": {"fam-a@1": REF},
        "validated": {"fam-a@1": linux | {"windows": win}},
    }
    goldens.dump("fam", store)
    assert b"\r" not in goldens.path("fam").read_bytes() + goldens.RECORDS.read_bytes()
    assert goldens.load("fam") == store
    assert goldens.validated_records(store["validated"]["fam-a@1"]) == [linux, win]
    assert goldens.validated_records({"windows": win}) == [win]


def test_a_proof_holds_for_its_kernel_builds_and_errors_only(tmp_path, monkeypatch):
    """A model over a golden limit passes with the builds of its proof, up to 1.1 x the errors measured with it."""
    monkeypatch.setattr(goldens, "PROOFS", tmp_path / "not_worse.json")
    assert goldens.proved("fam-a@1", ["lib@abc:sm_120"]) == {}
    proof = {"kernels": ["lib@abc:sm_120", "ln@1:sm_120"], "golden": {"depth": [0.5, 2.0]}}
    goldens.PROOFS.write_text(json.dumps({"fam-a@1": proof}))
    assert goldens.proved("fam-a@1", ["lib@abc:sm_120"]) == {"depth": (0.5, 2.0)}
    for builds in ([], ["lib@new:sm_120"], ["lib@abc:sm_120", "other@1:sm_120"]):  # portable, rebuilt, one more
        assert goldens.proved("fam-a@1", builds) == {}
    ref = next(r for r in GOLDEN if TASK[r] == "depth")
    rows = {"depth": (0.52, 2.1, 0.4, 1.0)}
    monkeypatch.setattr(sys.modules[__name__], "gpu_errors", lambda *_: {"rows": rows, "err": np.zeros(1)})
    _check(ref, "kernels", {}, {}, "", {"depth": (0.5, 2.0)})
    with pytest.raises(AssertionError, match="mean"):
        _check(ref, "kernels", {}, {}, "")
    rows["depth"] = (0.52, 2.3, 0.4, 1.0)
    with pytest.raises(AssertionError, match="p99"):
        _check(ref, "kernels", {}, {}, "", {"depth": (0.5, 2.0)})


def test_per_os_golden(tmp_path, monkeypatch):
    """A `[refs."<ref>".windows]` golden: written as a sub-table by `_common.write` run on Windows, read there only.

    The ref's own golden, its tolerances and the Linux validation record stay; only the Windows record is dropped.
    """
    spec = importlib.util.spec_from_file_location("_common", Path(goldens.__file__).parent / "golden" / "_common.py")
    assert spec is not None
    assert spec.loader is not None
    common = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(common)
    _empty_store(tmp_path, monkeypatch)
    monkeypatch.setenv("FASTFORKS_GOLDEN_PATH", str(tmp_path / "g"))
    own = {"sha256": "aa", "upstream": "u", "settings": "s", "gpu_mean": 0.5}
    linux, win = {"mean_px": 0.01}, {"mean_px": 0.02}
    store = {"tolerance": dict(goldens.DEFAULT_TOLERANCE), "refs": {"fam-a@1": own}, "validated": {}}
    store["validated"]["fam-a@1"] = linux | {"windows": win}
    goldens.dump("fam", store)
    monkeypatch.setattr(goldens.sys, "platform", "win32")
    monkeypatch.setenv("FASTFORKS_GOLDEN_OS", "windows")
    common.write("fam-a@1", {"x": np.ones(2)}, family="fam", upstream="u", patch=None, settings="win")
    after = goldens.load("fam")
    entry = after["refs"]["fam-a@1"]
    assert {k: v for k, v in entry.items() if k != "windows"} == own
    assert entry["windows"]["settings"] == "win"
    assert after["validated"]["fam-a@1"] == linux
    assert b'[refs."fam-a@1".windows]\n' in goldens.path("fam").read_bytes()
    data = (tmp_path / "g" / "fam-a@1.windows.npz").read_bytes()
    assert entry["windows"]["sha256"] == hashlib.sha256(data).hexdigest()
    assert goldens.platform_golden("fam-a@1", entry) == (
        "fam-a@1.windows.npz",
        hashlib.sha256(data).hexdigest(),
    )
    monkeypatch.setattr(goldens.sys, "platform", "linux")
    assert goldens.platform_golden("fam-a@1", entry) == ("fam-a@1.npz", "aa")
    with pytest.raises(SystemExit, match="per-OS golden"):  # a Windows golden comes from a Windows run
        common.write("fam-a@1", {"x": np.ones(2)}, family="fam", upstream="u", patch=None, settings="x")
    monkeypatch.delenv("FASTFORKS_GOLDEN_OS")  # new numerics: a new file, the tests read that one
    for _ in range(2):
        common.write("fam-a@1", {"x": np.zeros(2)}, family="fam", upstream="u", patch=None, settings="x")
        name, sha = goldens.platform_golden("fam-a@1", goldens.load("fam")["refs"]["fam-a@1"])
        assert name == f"fam-a@1-{sha[:8]}.npz"
        assert hashlib.sha256((tmp_path / "g" / name).read_bytes()).hexdigest() == sha


def test_a_record_validates_its_build_or_unchanged_functions():
    """`test_kernels_validated` takes either OS's record: the build itself, or another build with the same functions."""
    cur = {"lib": {"k": "11"}}
    rec = {"kernels": ["lib@abc:sm_120"], "symbols": {"lib": {"k": "11"}}}
    assert _unvalidated("r", "lib", "lib@abc", cur, rec) is None
    assert _unvalidated("r", "lib", "lib@new", cur, rec) is None  # same function hashes
    assert "changed" in _unvalidated("r", "lib", "lib@new", {"lib": {"k": "99"}}, rec)
    assert "not validated" in _unvalidated("r", "lib", "lib@new", cur, {"kernels": ["lib@abc:sm_120"]})


def test_gpu_limits_are_measured():
    """`--record` starts a family with limits for disparity in pixels; other outputs need ones near their own error."""
    keys, in_pixels_or_tokens = ("gpu_mean", "gpu_p99"), {"cellpose_sam", "florence2"}
    default = [goldens.DEFAULT_TOLERANCE[k] for k in keys]
    left = []
    for path in goldens.SRC.glob("*/models/*/golden.toml"):
        limits = tomllib.loads(path.read_text(encoding="utf-8")).get("tolerance", {})
        if path.parts[-4] != "stereo" and [limits.get(k) for k in keys] == default:
            left.append(path.parent.name)
    assert set(left) <= in_pixels_or_tokens


def test_dump_keeps_notes(tmp_path, monkeypatch):
    """A `--record` rewrite keeps hand-written comments and the lines of unchanged values (format, trailing note)."""
    _empty_store(tmp_path, monkeypatch)
    goldens.path("fam").write_text(
        "[tolerance]\n# measured on X\ncpu_atol = 0.0010  # why\ngpu_mean = 0.5\n", encoding="utf-8"
    )
    store = goldens.load("fam")
    store["tolerance"]["gpu_mean"] = 0.25
    store["refs"]["fam-a@1"] = REF
    store["validated"]["fam-a@1"] = {"mean_px": 0.01}
    goldens.dump("fam", store)
    text = goldens.path("fam").read_text(encoding="utf-8")
    assert "# measured on X\ncpu_atol = 0.0010  # why\ngpu_mean = 0.25\n" in text
    assert goldens.load("fam") == store


def test_min_score_tasks():
    """`gpu_min_score` only in tasks with a confidence output, which masks both output layouts along the right axis."""
    for ref in GOLDEN:
        if "gpu_min_score" in tolerance(ref):
            assert TASK[ref] in SCORE, f"{ref}: gpu_min_score, but {TASK[ref]} has no confidence output in SCORE"
            assert SCORE[TASK[ref]] in spec(TASK[ref]).standard, f"{ref}: {SCORE[TASK[ref]]} is no {TASK[ref]} output"
    pose = sure_mask(np.array([[True, False, True]]), (1, 3, 2))  # keypoint scores [P, K] -> keypoints [P, K, 2]
    assert pose[0, :, 0].tolist() == pose[0, :, 1].tolist() == [True, False, True]
    match = sure_mask(np.array([[[True, False]]]), (1, 2, 1, 2))  # certainty [B, H, W] -> warp [B, 2, H, W]
    assert match[0, :, 0].tolist() == [[True, False], [True, False]]
