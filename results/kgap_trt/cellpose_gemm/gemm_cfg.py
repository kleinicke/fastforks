"""cellpose-sam ViT-L GEMMs (M = 4 tiles x 1024 tokens): dpt_fused fp32-accumulate tiles cfg 6 (64x64, current) vs
cfg 5 (128x64) vs cuBLAS (F.linear, fp32 accumulate) + torch epilogue. Median us of 50 calls x 7; one JSON row each."""
import json, statistics, subprocess, time
import torch, torch.nn.functional as F
from fastforks.kernels.dpt_fused import ACT_GELU, DptFused, _rows, current_stream

commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip() + "+wt"
k = DptFused(torch.device("cuda"))
torch.manual_seed(0)


def dpt(cfg, x, w, b, act, res):
    m, kk = x.numel() // x.shape[-1], x.shape[-1]
    y = x.new_empty((*x.shape[:-1], w.shape[0]))
    e = k._epi(m, w.shape[0], y, b, None, res, None, None, act)
    k._check(k.lib.dpt_gemm(cfg, m, w.shape[0], kk, x.data_ptr(), _rows(x, m, kk, "x"), w.data_ptr(), e, current_stream()), "gemm")
    return y


def timeit(f):
    for _ in range(5): f()
    torch.cuda.synchronize(); ts = []
    for _ in range(7):
        s = torch.cuda.Event(enable_timing=True); e = torch.cuda.Event(enable_timing=True); s.record()
        for _ in range(50): f()
        e.record(); torch.cuda.synchronize(); ts.append(s.elapsed_time(e) / 50 * 1e3)
    return round(statistics.median(ts), 1)


for M in (1024, 4096, 16384):
    for name, n, kk, act in (("proj", 1024, 1024, 0), ("fc1_gelu", 4096, 1024, ACT_GELU), ("fc2", 1024, 4096, 0), ("qkv", 3072, 1024, 0)):
        x = torch.randn(M, kk, device="cuda", dtype=torch.float16)
        w = (torch.randn(n, kk, device="cuda") / kk**0.5).half()
        b = torch.randn(n, device="cuda", dtype=torch.float16)
        res = torch.randn(M, n, device="cuda", dtype=torch.float16) if act == 0 else None
        ref = F.linear(x.float(), w.float(), b.float()); ref = F.gelu(ref) if act else ref + res.float()
        row = dict(M=M, gemm=name, N=n, K=kk)
        for cfg in (6, 5):
            y = dpt(cfg, x, w, b, act, res)
            row[f"cfg{cfg}_us"] = timeit(lambda: dpt(cfg, x, w, b, act, res))
            row[f"cfg{cfg}_maxerr"] = float((y.float() - ref).abs().max())
        def cub():
            y = F.linear(x, w, b)
            return F.gelu(y) if act else y.add_(res)
        row["cublas_us"] = timeit(cub)
        row["cublas_maxerr"] = float((cub().float() - ref).abs().max())
        row["tflops_best"] = round(2 * M * n * kk / min(row["cfg6_us"], row["cfg5_us"], row["cublas_us"]) / 1e6, 1)
        row.update(commit=commit, gpu=torch.cuda.get_device_name(), torch=torch.__version__, date=time.strftime("%Y-%m-%d"))
        print("GEMM", json.dumps(row), flush=True)
