"""OneFormer Swin-L GEMM shapes (fp16, fp16 accumulation as in kernels mode): cuBLAS default vs cuBLASLt
(preferred_blas_library) for addmm / bmm; median of 5 x 20 calls after warm-up, max |diff| vs default. usage: mb0.py"""
import statistics

import torch

torch.backends.cuda.matmul.allow_fp16_accumulation = True
SH = [(2880, 768, 3072), (3456, 768, 2304), (2880, 3072, 768), (3456, 768, 768), (15120, 256, 1024), (15120, 1024, 256),
      (46080, 192, 768), (46080, 768, 192), (48384, 192, 576), (46080, 256, 256), (15120, 256, 256), (11520, 1536, 384),
      (11520, 384, 1536), (720, 1536, 6144), (12096, 384, 1152)]


def t(fn):
    for _ in range(5):
        fn()
    torch.cuda.synchronize()
    r = []
    for _ in range(5):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record()
        for _ in range(20):
            fn()
        b.record()
        torch.cuda.synchronize()
        r.append(a.elapsed_time(b) / 20)
    return statistics.median(r)


g = torch.Generator(device="cuda").manual_seed(0)
tot = {"default": 0.0, "cublaslt": 0.0}
with torch.inference_mode():
    for m, k, n in SH:
        x = torch.randn(m, k, device="cuda", generator=g, dtype=torch.float16)
        w = torch.randn(n, k, device="cuda", generator=g, dtype=torch.float16) / k**0.5
        bias = torch.randn(n, device="cuda", generator=g, dtype=torch.float16)
        res = {}
        for lib in ("default", "cublaslt"):
            torch.backends.cuda.preferred_blas_library(lib)
            res[lib] = (t(lambda: torch.nn.functional.linear(x, w, bias)), torch.nn.functional.linear(x, w, bias))
            tot[lib] += res[lib][0]
        d = (res["default"][1].float() - res["cublaslt"][1].float()).abs().max().item()
        tf = 2 * m * k * n / res["default"][0] / 1e9
        print(f"{m}x{k}x{n}: default {res['default'][0]:.4f} ms ({tf:.0f} TF) cublaslt {res['cublaslt'][0]:.4f} ms max|d| {d:.3g}")
    q = torch.randn(1, 250, 256, device="cuda", generator=g, dtype=torch.float16)
    f = torch.randn(1, 256, 46080, device="cuda", generator=g, dtype=torch.float16)
    for lib in ("default", "cublaslt"):
        torch.backends.cuda.preferred_blas_library(lib)
        print(f"bmm 250x256x46080 {lib}: {t(lambda: torch.bmm(q, f)):.4f} ms")
print({k: round(v, 3) for k, v in tot.items()}, torch.cuda.get_device_name(), torch.__version__)
