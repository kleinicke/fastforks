"""Experiment: the D-FINE float32 head Linears as TF32 GEMMs, the flag set only around each call (graphs stay on)."""
import torch
import torch.nn.functional as F
from fastforks.detection.models.dfine import model as dm

_init = dm.Kernels.__init__


def _tf32_linear(self, x):
    m = torch.backends.cuda.matmul
    old = m.allow_tf32
    m.allow_tf32 = True
    try:
        return F.linear(x, self.weight, self.bias)
    finally:
        m.allow_tf32 = old


def patched_init(self, ctx):
    _init(self, ctx)
    for h in self.float_heads():
        for mod in h.modules():
            if isinstance(mod, torch.nn.Linear) and mod.weight.dtype == torch.float32:
                mod.forward = _tf32_linear.__get__(mod)


def apply():
    dm.Kernels.__init__ = patched_init
