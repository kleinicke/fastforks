"""Shipped kernels path (CUDA graph) with the fp32 head GEMMs as TF32 (TF32=1: the flag set around each head Linear, `tf32patch.py`) or fp32. One process per variant. usage: tf32.py REF:HxW ..."""
import json, os, statistics, subprocess, sys, time, warnings
import torch
import fastforks
if os.environ.get("TF32") == "1":  # probe: only the head Linears (tf32patch.py)
    sys.path.insert(0, os.path.dirname(__file__)); import tf32patch; tf32patch.apply()
if os.environ.get("TF32_HEADS") == "0":  # the shipped switch off (whole forward in tf32_matmul when on)
    from fastforks.detection import _rtdetr_runner
    _rtdetr_runner.Kernels.tf32_heads = False
from fastforks._core.bench import BenchSize, bench_inputs
warnings.filterwarnings("ignore")
commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
for spec in sys.argv[1:]:
    ref, hw = spec.split(":"); H, W = map(int, hw.split("x"))
    m = fastforks.load(ref, mode="kernels", device="cuda")
    args, kw = bench_inputs(m, BenchSize(H, W, 1))
    with torch.inference_mode():
        for _ in range(20): m(*args, **kw)
        ts = []
        for _ in range(7):
            torch.cuda.synchronize(); t = time.perf_counter()
            for _ in range(100): m(*args, **kw)
            torch.cuda.synchronize(); ts.append((time.perf_counter() - t) * 10)
    print("TF32", json.dumps(dict(ref=ref, size=hw, tf32=os.environ.get("TF32") == "1", tf32_heads=os.environ.get("TF32_HEADS", "1") == "1", ms=round(statistics.median(ts), 3),
          commit=commit, gpu=torch.cuda.get_device_name(), date=time.strftime("%Y-%m-%d"))), flush=True)
    del m; torch.cuda.empty_cache()
