"""Speed + peak memory of Meta's original SAM 3D Body code (facebookresearch/sam-3d-body) on CUDA, one person.

    VENV/python results/2026-12-02_sam3d_original_speed.py --tier fp16|fp32 --out ROWS.jsonl

Venv: torch of the library's venv plus omegaconf, yacs, einops, roma, opencv 4.10 (see the golden tool). Same shims as
tools/golden/sam3dbody.py (training-only imports stubbed, DINOv3 builder from the dinov3 checkout instead of torch.hub), but
on CUDA and without its float32 override for `fp16`: `fp16` is the checkpoint config's own precision (USE_FP16, authors'
default; backbone in float16), `fp32` forces float32 as the golden does. The timed call is `process_one_image(image,
bboxes=BOX)` on the golden input (skimage camera.png, grey repeated to RGB, host uint8 array), i.e. the whole original call
(crop on the CPU, network, MHR). Protocol as tools/speed_check.py: first call, 3 warm-up, peak reset, median of 3 rounds x
median of 5, CUDA-synchronised.
"""

import argparse
import json
import statistics
import subprocess
import sys
import time
import types
from pathlib import Path

import numpy as np
import torch
from torch import nn

UP = Path("/home/florian/.cache/ff_r5_tmp/sam3d_up/sam-3d-body")
DINOV3 = Path("/home/florian/projects/experiments/017-fastforks-lib/upstream/dinov3-src")
WEIGHTS = next(Path("/home/florian/.cache/huggingface/hub/models--facebook--sam-3d-body-dinov3/snapshots").iterdir())
CAMERA = Path("/home/florian/.cache/ff_r5_tmp/sam3d/camera.png")
BOX = np.array([[0.0, 62.0, 335.0, 510.0]], dtype=np.float32)
COMMIT = "b5c765a0d89d789985e186d396315e7590887b94"


class _Anything:
    def __init__(self, *_, **__):
        pass


class _Lightning(nn.Module):
    def save_hyperparameters(self, *_, **__):
        pass

    @property
    def device(self):
        return next(self.parameters()).device


def _stub(name, **attrs):
    m = types.ModuleType(name)
    m.__dict__.update(attrs)
    sys.modules[name] = m
    return m


def shim():
    loggers = _stub("pytorch_lightning.loggers", TensorBoardLogger=_Anything, WandbLogger=_Anything)
    util = _stub("pytorch_lightning.utilities", rank_zero_only=lambda f: f)
    _stub("pytorch_lightning", LightningModule=_Lightning, loggers=loggers, utilities=util,
          callbacks=types.SimpleNamespace(ModelCheckpoint=_Anything))
    _stub("wandb")
    _stub("braceexpand", braceexpand=None)
    sys.path.insert(0, str(DINOV3))
    from dinov3.hub import backbones

    def hub_load(repo, name, *_, source=None, **kw):
        return getattr(backbones, name)(**kw)

    load = torch.load
    torch.hub.load = hub_load
    torch.load = lambda *a, **k: load(*a, **(k | {"weights_only": True, "mmap": True}))
    import os

    os.environ["MOMENTUM_ENABLED"] = "0"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--tier", choices=["fp16", "fp32"], required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    import cv2

    assert cv2.__version__.startswith("4.10"), cv2.__version__
    image = np.ascontiguousarray(cv2.cvtColor(cv2.imread(str(CAMERA), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB))
    shim()
    sys.path.insert(0, str(UP))
    import sam_3d_body
    from sam_3d_body.models.meta_arch import base_model

    t0 = time.perf_counter()
    if a.tier == "fp32":
        base_model.BaseModel.convert_to_fp16 = lambda _: torch.float32
    model, cfg = sam_3d_body.load_sam_3d_body(
        str(WEIGHTS / "model.ckpt"), device="cuda", mhr_path=str(WEIGHTS / "assets" / "mhr_model.pt"))
    if a.tier == "fp32":
        model.backbone_dtype = torch.float32
        model.backbone.float()
    est = sam_3d_body.SAM3DBodyEstimator(sam_3d_body_model=model, model_cfg=cfg)
    torch.cuda.synchronize()
    load_s = time.perf_counter() - t0
    bb = str(model.backbone_dtype)

    def call():
        with torch.inference_mode():
            r = est.process_one_image(image, bboxes=BOX)
        torch.cuda.synchronize()
        return r

    torch.cuda.reset_peak_memory_stats()
    t = time.perf_counter()
    call()
    first = time.perf_counter() - t
    pfa, pfr = torch.cuda.max_memory_allocated() / 2**20, torch.cuda.max_memory_reserved() / 2**20
    for _ in range(3):
        call()
    torch.cuda.reset_peak_memory_stats()
    rounds, all_t = [], []
    for _ in range(3):
        ts = []
        for _ in range(5):
            t = time.perf_counter()
            call()
            ts.append((time.perf_counter() - t) * 1e3)
        rounds.append(statistics.median(ts))
        all_t += ts
    ms = statistics.median(rounds)
    pa, pr = torch.cuda.max_memory_allocated() / 2**20, torch.cuda.max_memory_reserved() / 2**20
    ff = subprocess.run(["git", "log", "-1", "--format=%h"], capture_output=True, text=True).stdout.strip()
    row = {
        "ref": "sam-3d-body-dinov3-h", "task": "pose",
        "mode": "upstream" if a.tier == "fp16" else "upstream-default",
        "tier": "upstream16" if a.tier == "fp16" else "upstream",
        "dtype": "float16" if a.tier == "fp16" else "float32",
        "how": "authors config (USE_FP16)" if a.tier == "fp16" else "fp32 (golden's override)",
        "note": f"torch {torch.__version__}; original code, whole process_one_image call (host crop, network, MHR on the GPU); "
                f"backbone dtype {bb}; DINOv3 builder from the dinov3 checkout, training-only imports stubbed",
        "input": "512x512", "scene": "camera.png (scikit-image), one person (golden box 0,62,335,510)",
        "ms": round(ms, 3), "ms_min": round(min(all_t), 3), "rounds": [round(r, 3) for r in rounds], "runs": 15,
        "noise": round((max(rounds) - min(rounds)) / ms, 4),
        "load_s": round(load_s, 2), "first_call_s": round(first, 3),
        "peak_alloc_mb": round(pa), "peak_reserved_mb": round(pr),
        "peak_first_alloc_mb": round(pfa), "peak_first_reserved_mb": round(pfr),
        "protocol": "first call, 3 warm-up, peak reset, median of 3 rounds x median of 5",
        "gpu": torch.cuda.get_device_name(), "torch": torch.__version__, "date": time.strftime("%F"),
        "commit": f"facebookresearch/sam-3d-body {COMMIT}", "ff_commit": ff,
        "command": f"results/2026-12-02_sam3d_original_speed.py --tier {a.tier}",
    }
    with a.out.open("a") as f:
        f.write(json.dumps(row) + "\n")
    print(json.dumps(row))


if __name__ == "__main__":
    main()
