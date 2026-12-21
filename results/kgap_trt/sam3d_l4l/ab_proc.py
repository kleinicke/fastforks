"""sam-3d-body-dinov3-h kernels, 1 person: base (float32 cross-attention key / values: `half_context_` disabled)
vs new (the working tree) in one process, A B A B. Graphs: the measured workload (f32 CHW + CUDA boxes; admission
forced, this unit's thread settings differ from the measured profile); eager: uint8 NumPy + list box.
usage: ab_proc.py"""
import json, statistics, time, warnings
import numpy as np
import torch
from PIL import Image
warnings.filterwarnings("ignore")
import fastforks
from fastforks._core import linux_graph_defaults as lgd
from fastforks.pose.models.sam3dbody import net as N

lgd.allows = lambda *a, **k: True
img = np.repeat(np.array(Image.open("/home/florian/.cache/ff_r5_tmp/sam3d/camera.png").convert("L"))[..., None], 3, -1)
image_t = torch.from_numpy(img).permute(2, 0, 1).float().div(255).contiguous().cuda()
boxes_t = torch.tensor([[0.0, 62.0, 335.0, 510.0]], device="cuda")
box_list = [[0.0, 62.0, 335.0, 510.0]]
models = {}
for v in ("base", "new"):
    real = N.Attention.half_context_
    if v == "base":
        N.Attention.half_context_ = lambda self: None
    torch.cuda.synchronize(); before = torch.cuda.memory_allocated()
    models[v] = fastforks.load("sam-3d-body-dinov3-h", mode="kernels", device="cuda")
    torch.cuda.synchronize(); models[v + "_resident_mb"] = (torch.cuda.memory_allocated() - before) >> 20
    N.Attention.half_context_ = real


def med(f, n=5, reps=7):
    for _ in range(3): f()
    torch.cuda.synchronize(); r = []
    for _ in range(reps):
        torch.cuda.synchronize(); t = time.perf_counter()
        for _ in range(n): f()
        torch.cuda.synchronize(); r.append((time.perf_counter() - t) / n * 1e3)
    return statistics.median(r)


res, outs = {}, {}
KEYS = ("keypoints", "keypoints_3d", "vertices")
with torch.inference_mode():
    for v in ("base", "new", "base", "new"):
        m = models[v]
        torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats(); start = torch.cuda.memory_allocated()
        res.setdefault(v + "_graphs_ms", []).append(round(med(lambda: m(image_t, boxes=boxes_t)), 2))
        res.setdefault(v + "_call_peak_over_resident_mb", []).append((torch.cuda.max_memory_allocated() - start) >> 20)
        res.setdefault(v + "_eager_ms", []).append(round(med(lambda: m(img, boxes=box_list)), 2))
        o = m(image_t, boxes=boxes_t)
        outs.setdefault(v, {k: getattr(o, k).float().clone() for k in KEYS})
diff = {}
for k in KEYS:
    d = (outs["new"][k] - outs["base"][k]).abs().flatten()
    diff[k] = {"mean": float(d.mean()), "p99": float(d.quantile(0.99)), "max": float(d.max())}
res["resident_mb"] = {v: models[v + "_resident_mb"] for v in ("base", "new")}
print("AB", json.dumps({"res": res, "diff_new_vs_base": diff, "date": time.strftime("%Y-%m-%d"),
                        "gpu": torch.cuda.get_device_name()}, indent=1), flush=True)
