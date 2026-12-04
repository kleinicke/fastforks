"""sam-3d-body-dinov3-h kernels, 1 person: CUDA kernel time by name (eager call, so every kernel is visible), split
into the backbone (`features`) and the rest via record_function ranges. usage: prof.py"""
import time, warnings
import numpy as np
import torch
from PIL import Image
warnings.filterwarnings("ignore")
import fastforks
from torch.profiler import ProfilerActivity, profile, record_function

img = np.repeat(np.array(Image.open("/home/florian/.cache/ff_r5_tmp/sam3d/camera.png").convert("L"))[..., None], 3, -1)
m = fastforks.load("sam-3d-body-dinov3-h", mode="kernels", device="cuda")
est = m._runner.estimator
for name in ("features", "decode"):
    f = getattr(est, name)
    def g(*a, _f=f, _n=name, **k):
        with record_function("S_" + _n):
            return _f(*a, **k)
    setattr(est, name, g)
call = lambda: m(img, boxes=[[0.0, 62.0, 335.0, 510.0]])
with torch.inference_mode():
    for _ in range(3): call()
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as p:
        for _ in range(3): call()
        torch.cuda.synchronize()
ev = p.key_averages()
for key in ("S_features", "S_decode"):
    for e in ev:
        if e.key == key:
            print(f"RANGE {key}: device {e.device_time_total / 3e3:.2f} ms/call, cpu {e.cpu_time_total / 3e3:.2f} ms/call, n {e.count // 3}")
tot = sum(e.self_device_time_total for e in ev) / 3e3
print(f"ALL device self time {tot:.2f} ms/call")
rows = sorted(ev, key=lambda e: -e.self_device_time_total)[:40]
for e in rows:
    if e.self_device_time_total:
        print(f"{e.self_device_time_total / 3e3:8.3f} ms  n={e.count // 3:5d}  {e.key[:110]}")
print("date", time.strftime("%Y-%m-%d"), torch.cuda.get_device_name())
