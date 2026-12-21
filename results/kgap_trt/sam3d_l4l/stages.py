"""sam-3d-body-dinov3-h kernels, one person (the docs row's workload): whole call vs the stages, and the backbone
alone on one 512x512 crop (what the TRT row measures: `module()` = backbone + "no mask" embedding, one crop).

usage: stages.py    (camera.png 512x512 grey, box 0,62,335,510; median of 7 x 5 calls; stage times with syncs)
"""
import collections, json, statistics, time, warnings
import numpy as np
import torch
warnings.filterwarnings("ignore")
import fastforks

from PIL import Image

img = np.repeat(np.array(Image.open("/home/florian/.cache/ff_r5_tmp/sam3d/camera.png").convert("L"))[..., None], 3, -1)
scene = "skimage camera.png (512x512 grey as RGB)"
box_list = [[0.0, 62.0, 335.0, 510.0]]
# the measured graph workload (linux_graph_defaults: f32 CHW contiguous image + f32 [1, 4] CUDA boxes) replays the
# decoder passes' CUDA graphs; a uint8 HWC NumPy image + list box runs them eagerly
image_t = torch.from_numpy(img).permute(2, 0, 1).float().div(255).contiguous().cuda()
boxes_t = torch.tensor(box_list, dtype=torch.float32).cuda()
m = fastforks.load("sam-3d-body-dinov3-h", mode="kernels", device="cuda")
run = m._runner
est = run.estimator


def med(f, n=5, reps=7):
    for _ in range(3): f()
    torch.cuda.synchronize()
    r = []
    for _ in range(reps):
        torch.cuda.synchronize(); t = time.perf_counter()
        for _ in range(n): f()
        torch.cuda.synchronize(); r.append((time.perf_counter() - t) / n * 1e3)
    return statistics.median(r)


with torch.inference_mode():
    eager = med(lambda: m(img, boxes=box_list))
    import os
    from fastforks._core import linux_graph_defaults as lgd
    from fastforks._core.linux_graph_defaults import PoseBoxes
    admitted = lgd.allows(m, PoseBoxes(image_t, boxes_t))
    why = {"kernels": sorted(m.backend.kernels), "omp": os.getenv("OMP_NUM_THREADS"), "threads": torch.get_num_threads()}
    if not admitted:  # this unit's runtime profile is not the measured one: force the measured replay route
        lgd.allows = lambda *a, **k: True
    call = lambda: m(image_t, boxes=boxes_t)
    torch.cuda.reset_peak_memory_stats()
    total = med(call)
    peak = torch.cuda.max_memory_allocated() >> 20, torch.cuda.max_memory_reserved() >> 20
    x = torch.randn(1, 3, 512, 512, device="cuda")
    bb = med(lambda: est.embed(x))
    bb_raw = med(lambda: est.backbone(x.half()))
    # stage split of the graph call: wrap with syncs (adds host time, removes CPU/GPU overlap)
    acc = collections.defaultdict(list)
    def wrap(obj, name, label):
        f = getattr(obj, name)
        def g(*a, **k):
            torch.cuda.synchronize(); t = time.perf_counter()
            out = f(*a, **k)
            torch.cuda.synchronize(); acc[label].append((time.perf_counter() - t) * 1e3)
            return out
        setattr(obj, name, g)
    wrap(est, "features", "features (backbone on crops)")
    wrap(est, "decode", "decode passes")
    wrap(est, "_prompted", "prompted pass (incl. its decode)")
    wrap(est.rigs[False], "pose", "final body pose (mesh)")
    for _ in range(3): call()
    acc.clear()
    n = 7
    for _ in range(n): call()
    stages = {k: round(sum(v) / n, 2) for k, v in acc.items()}
    counts = {k: len(v) // n for k, v in acc.items()}
print("L4L", json.dumps({"ref": "sam-3d-body-dinov3-h", "scene": scene, "people": 1, "call_ms_graphs": round(total, 2), "call_ms_numpy_eager": round(eager, 2), "graphs_admitted_natively": admitted, "runtime": why,
                         "peak_alloc_mb": peak[0], "peak_reserved_mb": peak[1],
                         "backbone_embed_1crop_ms": round(bb, 2), "backbone_tokens_1crop_ms": round(bb_raw, 2),
                         "trt_ms_module_1crop": 29.627, "stages_ms_per_call": stages, "stage_calls_per_call": counts,
                         "date": time.strftime("%Y-%m-%d"), "gpu": torch.cuda.get_device_name()}, indent=1), flush=True)
