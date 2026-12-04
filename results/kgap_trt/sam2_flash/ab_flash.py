"""SAM 2 kernels encoder attention at head dims 96 / 72: SDPA (base) vs flash_hacc native kernels (new: the blocks
after the patch-grid ones; new-all: every block; new-m2: tiles=2), one process, A B A B.
usage: ab_flash.py REF ..."""
import dataclasses, gc, json, statistics, subprocess, sys, time, types, warnings
import torch, fastforks
from fastforks._core.bench import BenchSize, bench_inputs
from fastforks.kernels import flash_hacc
from fastforks.promptable_segmentation.models.sam2 import fused

warnings.filterwarnings("ignore")
REAL = flash_hacc.attention


def setv(m, v):
    enc = m._runner.encoder
    first = min(enc.stage_ends) + 1
    tiles = 2 if v == "new-m2" else 1
    fused.flash_hacc = types.SimpleNamespace(
        attention=lambda q, k, vv, tiles=1, scale_dim=None: REAL(q, k, vv, tiles=2 if v == "new-m2" else tiles, scale_dim=scale_dim),
        HEAD_DIM=flash_hacc.HEAD_DIM, NATIVE_DIMS=flash_hacc.NATIVE_DIMS)
    for i, b in enumerate(enc.blocks):
        d = b.dim_out // b.heads
        if d in flash_hacc.NATIVE_DIMS:
            on = v != "base" and (i > first or v == "new-all")
            b.dp = d if on else None
    m._runner.release_graphs()


def med(f, n=15, warm=4):
    for _ in range(warm): f()
    ts = []
    for _ in range(n):
        torch.cuda.synchronize(); t = time.perf_counter(); f(); torch.cuda.synchronize(); ts.append(time.perf_counter() - t)
    return round(statistics.median(ts) * 1e3, 3)


def tensors(o):
    if isinstance(o, torch.Tensor): return [o]
    if dataclasses.is_dataclass(o): o = [getattr(o, f.name) for f in dataclasses.fields(o)]
    if isinstance(o, dict): o = list(o.values())
    if isinstance(o, (list, tuple)): return [t for x in o for t in tensors(x)]
    return []


commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip() + "+wt"
for ref in sys.argv[1:]:
    m = fastforks.load(ref, mode="kernels", device="cuda")
    args, kw = bench_inputs(m, BenchSize(1024, 1024, 1))
    res, outs = {}, {}
    with torch.inference_mode():
        for v in ("base", "new", "base", "new", "new-all", "new-m2"):
            setv(m, v)
            res.setdefault(v + "_ms", []).append(med(lambda: m(*args, **kw)))
            gc.collect(); torch.cuda.synchronize(); torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats(); s = torch.cuda.memory_allocated()
            o = m(*args, **kw); torch.cuda.synchronize()
            res.setdefault(v + "_peak_over_resident_mb", []).append((torch.cuda.max_memory_allocated() - s) >> 20)
            outs.setdefault(v, [t.float().clone() for t in tensors(o)])
    diff = [dict(shape=list(a.shape), max_abs=float((a - b).abs().max()), sign_agree=float(((a > 0) == (b > 0)).float().mean()))
            for a, b in zip(outs["base"], outs["new"]) if a.numel()]
    print("AB", json.dumps(dict(ref=ref, input="1024x1024", res=res, new_vs_base=diff, commit=commit,
          gpu=torch.cuda.get_device_name(), date=time.strftime("%Y-%m-%d"))), flush=True)
    del m; gc.collect(); torch.cuda.empty_cache()
