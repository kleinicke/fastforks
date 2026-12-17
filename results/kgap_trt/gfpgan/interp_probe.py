"""Print every F.interpolate input of one gfpgan-v1.4 kernels call: shape, strides, channels-last flag."""
import warnings

import torch
import torch.nn.functional as F

import fastforks
from fastforks._core.bench import synthetic_image

warnings.filterwarnings("ignore")
orig = F.interpolate


def probe(x, *a, **k):
    y = orig(x, *a, **k)
    print(tuple(x.shape), x.stride(), x.is_contiguous(memory_format=torch.channels_last), "->", y.stride(), k.get("scale_factor"))
    return y


m = fastforks.load("gfpgan-v1.4", mode="kernels", device="cuda", cuda_graphs=False)
img = synthetic_image(512, 512, torch.device("cuda"))
with torch.inference_mode():
    m(img)
    torch.cuda.synchronize()
    import fastforks.restoration.models.gfpgan.model as gm
    gm.F.interpolate = probe
    m(img)
    torch.cuda.synchronize()
