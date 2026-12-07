"""Why the golden run does not reach mask_up: runner type, use_mask_up, calls per API path."""
import sys
import torch
import fastforks
from fastforks._core import cards as _c
from fastforks.kernels import mask_up
_o = _c.ModelCard.kernel_libs_on
_c.ModelCard.kernel_libs_on = lambda s, d: (*_o(s, d), "mask_up")
N = {"classify": 0, "sigmoid_rows": 0}
for k in N:
    def w(*a, _f=getattr(mask_up, k), _k=k, **kw):
        N[_k] += 1
        return _f(*a, **kw)
    setattr(mask_up, k, w)
from fastforks.segmentation.models.oneformer import model as om
r0 = om.Portable._head
def head(self, image):
    h = r0(self, image)
    print("head", h[0].dtype, tuple(h[0].shape), h[0].is_contiguous(), h[1].dtype, h[1].shape, h[2], h[3], tuple(image.shape), torch.is_grad_enabled(), file=sys.stderr)
    return h
om.Portable._head = head
m = fastforks.load("oneformer-swinl-ade20k", mode="kernels", device="cuda")
print(type(m._runner), getattr(m._runner, "use_mask_up", None), m._runner.ctx.torch_dtype)
sys.path.insert(0, "tests")
import synth
img = synth.pair()[0] if hasattr(synth, "pair") else None
print("img", type(img), getattr(img, "shape", None))
for lg in (True, False):
    r = m(img, logits=lg)
    torch.cuda.synchronize()
    print("logits", lg, N)
