"""Reproduce the FP32 multiplex video fixture for SAM 3.1 with the original tracker.

Use the CUDA environment for facebookresearch/sam3 at 0570b3a5be9c4e694f23d85232fb55f4a6f1f7fc.

    PYTHONPATH=/path/to/sam3 FASTFORKS_GOLDEN_PATH=... python tools/golden/sam31_video.py sam3.1_multiplex.pt

Reads a locally authorized checkpoint. Compare the printed digest with SAM31_VIDEO_SHA256 in
tests/test_promptable_segmentation_video.py. Different devices or framework builds can change the FP32 output.
"""

from __future__ import annotations

import contextlib
import hashlib
import os
import sys
from pathlib import Path
from typing import TYPE_CHECKING

import _common  # noqa: F401 - add tests/ for synth
import numpy as np
import torch
import torch.nn.functional as F

# The sibling sam3.py generates image fixtures and would shadow the upstream package.
sys.path.remove(str(Path(__file__).resolve().parent))
from sam3.model import decoder, vitdet, vl_combiner
from sam3.model_builder import build_sam3_multiplex_video_model

from synth import clip, clip_prompts, multiplex_clip

if TYPE_CHECKING:
    from sam3.model.video_tracking_multiplex_demo import Sam3VideoTrackingMultiplexDemo


def tracker(checkpoint: str) -> Sam3VideoTrackingMultiplexDemo:
    """Load only the tracker and its shared vision backbone, allowing FP32 attention in the reference."""
    torch.manual_seed(0)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    decoder.sdpa_kernel = vl_combiner.sdpa_kernel = lambda *_a, **_k: contextlib.nullcontext()
    vitdet.addmm_act = lambda act, lin, x: act()(lin(x))
    model = build_sam3_multiplex_video_model(checkpoint_path=None, load_from_HF=False, strict_state_dict_loading=False)
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    weights = {}
    for k, v in state.get("model", state).items():
        if k.startswith("tracker.model."):
            weights[k.removeprefix("tracker.model.")] = v
        elif k.startswith("detector.backbone.vision_backbone."):
            weights[k.removeprefix("detector.")] = v
    model.load_state_dict(weights, strict=True)
    model = model.cuda().eval()
    forward = model.forward_image
    # The standalone tracker uses only the tracker neck.
    model.forward_image = lambda img, *_args, **kw: forward(img, **{**kw, "need_sam3_out": False})
    return model


def run(
    model: Sam3VideoTrackingMultiplexDemo, frames: list[np.ndarray], prompts: list, *, masks: bool = False
) -> tuple[np.ndarray, np.ndarray]:
    """Collect mask logits and object scores in frame order."""
    h, w = frames[0].shape[:2]
    u = torch.from_numpy(np.stack(frames)).permute(0, 3, 1, 2).contiguous()
    x = F.interpolate(u, (1008, 1008), mode="bilinear", antialias=True, align_corners=False)
    state = model.init_state(h, w, len(frames))
    state["images"] = (x.float() / 255 - 0.5) / 0.5
    if masks:
        model.add_new_masks(state, 0, list(range(1, len(prompts) + 1)), torch.from_numpy(np.stack(prompts)).float())
    else:
        for i, (points, labels) in enumerate(prompts, 1):
            pts = torch.tensor(points, dtype=torch.float32) / torch.tensor([w, h])
            model.add_new_points(state, 0, i, pts, torch.tensor(labels, dtype=torch.int32), clear_old_points=True)
    model.propagate_in_video_preflight(state, run_mem_encoder=True)
    lows, objs = {}, {}
    for t, _, low, _, obj in model.propagate_in_video(state, 0, None, reverse=False, tqdm_disable=True):
        lows[t], objs[t] = low.float().cpu(), obj.float().cpu()
    return torch.stack([lows[i][:, 0] for i in range(len(frames))]).numpy(), torch.stack(
        [objs[i][:, 0] for i in range(len(frames))]
    ).numpy()


def main() -> None:
    path = Path(os.environ["FASTFORKS_GOLDEN_PATH"]) / "sam3.1-video@1.npz"
    model = tracker(sys.argv[1])
    res = {}
    with torch.inference_mode():
        frames = clip()
        for prefix, p in clip_prompts().items():
            if "input_points" in p:
                low, obj = run(model, frames, [(p["input_points"], p["input_labels"])])
            elif "input_boxes" in p:
                b = p["input_boxes"]
                low, obj = run(model, frames, [([b[:2], b[2:]], [2, 3])])
            else:
                low, obj = run(model, frames, [p["input_masks"]], masks=True)
            res[f"{prefix}pred_masks"], res[f"{prefix}object_score_logits"] = low[:, 0], obj[:, 0]
        frames, _, centres = multiplex_clip(3)
        res["multi3pt_pred_masks"], res["multi3pt_object_score_logits"] = run(
            model, frames, [([c.tolist()], [1]) for c in centres]
        )
        frames, masks, _ = multiplex_clip(20)
        res["multi20_pred_masks"], res["multi20_object_score_logits"] = run(model, frames, list(masks), masks=True)
    with path.open("xb") as f:
        np.savez(f, **res)
    print(path, hashlib.sha256(path.read_bytes()).hexdigest())


if __name__ == "__main__":
    main()
