"""sam-3d-body-dinov3-h kernels, 1 person (camera.png grey, box 0 62 335 510): aten ops by input shape (device time)
inside the decoder passes (`estimator.decode`), eager. usage: ops.py [TOPN]"""
import sys
import warnings

import numpy as np
import torch
from PIL import Image
from torch.profiler import ProfilerActivity, profile, record_function

import fastforks

warnings.filterwarnings("ignore")
topn = int(sys.argv[1]) if len(sys.argv) > 1 else 50
img = np.repeat(np.array(Image.open("/home/florian/.cache/ff_r5_tmp/sam3d/camera.png").convert("L"))[..., None], 3, -1)
m = fastforks.load("sam-3d-body-dinov3-h", mode="kernels", device="cuda")
est = m._runner.estimator
f = est.decode


def g(*a, **k):
    with record_function("S_decode"):
        return f(*a, **k)


est.decode = g


def call():
    return m(img, boxes=[[0.0, 62.0, 335.0, 510.0]])


with torch.inference_mode():
    for _ in range(3):
        call()
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA], record_shapes=True) as p:
        call()
        torch.cuda.synchronize()
for e in p.key_averages():
    if e.key == "S_decode":
        print("S_decode device ms", e.device_time_total / 1e3, "calls", e.count)
print(p.key_averages(group_by_input_shape=True).table(sort_by="device_time_total", row_limit=topn,
                                                       max_name_column_width=40, max_shapes_column_width=100))
