"""Which ops of one gfpgan-v1.4 kernels call return a batch stride other than C*H*W (N = 1)."""
import warnings

import torch

import fastforks
from fastforks._core.bench import synthetic_image
import fastforks.restoration.models.gfpgan.model as gm

warnings.filterwarnings("ignore")
m = fastforks.load("gfpgan-v1.4", mode="kernels", device="cuda", cuda_graphs=False)
img = synthetic_image(512, 512, torch.device("cuda"))


def bad(t):
    return t.dim() == 4 and t.stride(0) != t[0].numel()


oh, ow, om = gm._hacc, gm._cuda_weights, gm._modconv


def hacc(x, w, b, p, g):
    y = oh(x, w, b, p, g)
    print("hacc in", tuple(x.shape), x.stride(), "w", tuple(w.shape), w.stride(), "out", y.stride(), "BAD" if bad(y) else "")
    return y


def modconv(mm, x, *a):
    y = om(mm, x, *a)
    print("modconv in", tuple(x.shape), x.stride(), "out", tuple(y.shape), y.stride(), "BAD" if bad(y) else "")
    return y


with torch.inference_mode():
    m(img)
    gm._hacc, gm._modconv = hacc, modconv
    m(img)
    torch.cuda.synchronize()
