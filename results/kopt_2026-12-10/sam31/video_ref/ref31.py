"""SAM 3.1 multiplex tracker reference (facebookresearch/sam3 @0570b3a, exp 007 venv).

python ref31.py fp32|bf16 OUT.npz [speed]
fp32: TF32 off, the decoder's FLASH-only sdpa context disabled. bf16: autocast as Sam3MultiplexVideoPredictor.
"""

import contextlib
import json
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, "/home/florian/projects/experiments/017-fastforks-lib/wt-v042k/tests")
sys.path.insert(0, "/home/florian/.cache/ff_r5_tmp/tmp_v042k")
from mclip import mclip  # noqa: E402
from synth import clip, clip_prompts  # noqa: E402

import sam3.model.decoder as dec  # noqa: E402
from sam3.model_builder import build_sam3_multiplex_video_model  # noqa: E402

mode, out_path = sys.argv[1], sys.argv[2]
speed = len(sys.argv) > 3
torch.manual_seed(0)
if mode == "fp32":
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    dec.sdpa_kernel = lambda *a, **k: contextlib.nullcontext()
    import sam3.model.vitdet as vitdet
    import sam3.model.vl_combiner as vlc

    vlc.sdpa_kernel = dec.sdpa_kernel
    vitdet.addmm_act = lambda act, lin, x: act()(lin(x))  # the bf16 fused addmm + GELU, in fp32
ctx = torch.autocast("cuda", dtype=torch.bfloat16) if mode == "bf16" else contextlib.nullcontext()

model = build_sam3_multiplex_video_model(checkpoint_path=None, load_from_HF=False, strict_state_dict_loading=False)
sd = torch.load("/home/florian/projects/data/gated_models/sam3.1/sam3.1_multiplex.pt", map_location="cpu", weights_only=True)
sd = sd.get("model", sd)
st = {}
for k, v in sd.items():
    if k.startswith("tracker.model."):
        st[k.removeprefix("tracker.model.")] = v
    elif k.startswith("detector.backbone.vision_backbone."):
        st[k.removeprefix("detector.")] = v
missing, unexpected = model.load_state_dict(st, strict=False)
print("missing", len(missing), missing[:20])
print("unexpected", len(unexpected), unexpected[:20])
model = model.cuda().eval()
_fwd = model.forward_image  # standalone, the demo asks for the detector neck too, whose flat keys break its loop
model.forward_image = lambda img, need_sam3_out=False, **k: _fwd(img, need_sam3_out=False, **k)
for a in ("non_overlap_masks_for_output", "fill_hole_area", "clear_non_cond_mem_around_input",
          "clear_non_cond_mem_for_multi_obj", "input_mask_size", "low_res_mask_size", "always_start_from_first_ann_frame",
          "add_all_frames_to_correct_as_cond", "binarize_mask_from_pts_for_mem_enc", "use_memory_selection"):
    print(a, getattr(model, a, "<none>"))


def prep(frames):
    """uint8 HWC frames -> normalised [T, 3, 1008, 1008] (CPU uint8 antialiased resize, as fastforks / torchvision)."""
    u = torch.from_numpy(np.stack(frames)).permute(0, 3, 1, 2).contiguous()
    x = F.interpolate(u, (1008, 1008), mode="bilinear", antialias=True, align_corners=False)
    return (x.float() / 255 - 0.5) / 0.5


def run(frames, prompts, kind):
    """prompts: list per object; kind point / box / mask. -> low [T, P, 288, 288], obj [T, P], assignments."""
    h, w = frames[0].shape[:2]
    with ctx:
        state = model.init_state(h, w, len(frames))
        state["images"] = prep(frames)
        if kind == "mask":
            masks = torch.from_numpy(np.stack(prompts)).float()
            model.add_new_masks(state, 0, list(range(1, len(prompts) + 1)), masks)
        else:
            for i, p in enumerate(prompts):
                pts = torch.tensor(p["points"], dtype=torch.float32) / torch.tensor([w, h])
                model.add_new_points(state, 0, i + 1, pts, torch.tensor(p["labels"], dtype=torch.int32), True)
        model.propagate_in_video_preflight(state, run_mem_encoder=True)
        lows, objs = {}, {}
        for t, ids, low, vid, obj in model.propagate_in_video(state, 0, None, False, tqdm_disable=True):
            lows[t], objs[t] = low.float().cpu(), obj.float().cpu()
        torch.cuda.synchronize()
    ms = state["multiplex_state"]
    return (torch.stack([lows[i][:, 0] for i in range(len(frames))]).numpy(),
            torch.stack([objs[i][:, 0] for i in range(len(frames))]).numpy(), ms.assignments)


res = {}
with torch.inference_mode():
    if not speed:
        frames = clip()
        for prefix, p in clip_prompts().items():
            if "input_points" in p:
                low, obj, asg = run(frames, [{"points": p["input_points"], "labels": p["input_labels"]}], "point")
            elif "input_boxes" in p:
                b = p["input_boxes"]
                low, obj, asg = run(frames, [{"points": [b[:2], b[2:]], "labels": [2, 3]}], "box")
            else:
                low, obj, asg = run(frames, [p["input_masks"]], "mask")
            res[f"{prefix}pred_masks"], res[f"{prefix}object_score_logits"] = low[:, 0], obj[:, 0]
            print(prefix, "obj", np.round(obj[:, 0], 3), "px", (low[:, 0] > 0).sum((1, 2)), "asg", asg)
        fr, masks, c0 = mclip(3)
        low, obj, asg = run(fr, [{"points": [c.tolist()], "labels": [1]} for c in c0], "point")
        res["multi3pt_pred_masks"], res["multi3pt_object_score_logits"] = low, obj
        print("multi3pt obj", np.round(obj, 2).tolist(), "asg", asg)
        fr, masks, c0 = mclip(20)
        low, obj, asg = run(fr, list(masks), "mask")
        res["multi20_pred_masks"], res["multi20_object_score_logits"] = low, obj
        print("multi20 obj", np.round(obj[-1], 2).tolist(), "asg", asg)
        np.savez(out_path, **{k: v.astype(np.float32) for k, v in res.items()})
    else:
        rows = []
        for k in (1, 16, 128):
            fr, masks, c0 = mclip(k, n=16, h=480, w=640)
            run(fr[:4], list(masks), "mask")  # warm-up
            times = []
            torch.cuda.reset_peak_memory_stats()
            for _ in range(3):
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                run(fr, list(masks), "mask")
                times.append((time.perf_counter() - t0) * 1000 / len(fr))
            rows.append({"objects": k, "ms_per_frame": float(np.median(times)), "runs": times,
                         "peak_alloc_mb": torch.cuda.max_memory_allocated() >> 20,
                         "peak_reserved_mb": torch.cuda.max_memory_reserved() >> 20})
            print(rows[-1], flush=True)
        with open(out_path, "w") as f:
            json.dump({"mode": mode, "input": "16x480x640", "rows": rows}, f)
