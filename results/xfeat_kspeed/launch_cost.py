"""Host cost (us) of the bn_relu launch paths. Capped unit, GPU lock."""

import ctypes
import time

import torch

from fastforks._core import kernels as K
from fastforks.kernels import keypoint_nms


def host_us(fn, n=2000):
    for _ in range(50):
        fn()
    torch.cuda.synchronize()
    t = time.perf_counter()
    for _ in range(n):
        fn()
    dt = time.perf_counter() - t
    torch.cuda.synchronize()
    return round(dt / n * 1e6, 2)


y = torch.rand(1, 64, 16, 16, device="cuda")
mean, inv = torch.zeros(64, device="cuda"), torch.ones(64, device="cuda")
lib = keypoint_nms.load(y.device)
grid, block = K.linear(y.numel() // 4)
f = keypoint_nms.BnRelu(y.device)
print("BnRelu (prepared)", host_us(lambda: f(y, mean, inv)))
prep = lib.prepare("bn_relu")
print("PreparedLaunch", host_us(lambda: prep(grid, block, y, mean, inv, 64, 64, 4096)))
print("CubinModule.launch", host_us(lambda: lib.launch("bn_relu", grid, block, y, mean, inv, 64, 64, 4096)))
cu = K._libcuda()  # noqa: SLF001
func = lib._funcs["bn_relu"]  # noqa: SLF001
vals = [ctypes.c_void_p(), ctypes.c_void_p(mean.data_ptr()), ctypes.c_void_p(inv.data_ptr()), ctypes.c_int64(64),
        ctypes.c_int(64), ctypes.c_int64(4096)]
params = (ctypes.c_void_p * 6)(*[ctypes.addressof(v) for v in vals])


def lean():
    vals[0].value = y.data_ptr()
    stream = torch._C._cuda_getCurrentRawStream(torch._C._cuda_getDevice())  # noqa: SLF001
    cu.cuLaunchKernel(func, *grid, *block, 0, stream, params, None)


print("lean kernelParams", host_us(lean))
print("relu_ (aten floor)", host_us(lambda: torch.relu_(y)))
