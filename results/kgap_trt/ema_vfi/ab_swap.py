"""End-to-end A/B of the ema-vfi attention without the batch-swap cat (base: HEAD `_attention` on `cat(swap(x))`).

usage: ab.py REF H W [B]
Kernels mode (no CUDA graph), bench inputs; median of 7 x 5 calls, base / new twice in one process; GPU kernel time of one
call from torch.profiler; outputs compared bit for bit.
"""
import dataclasses, json, statistics, subprocess, sys, time, warnings
import torch, fastforks
from fastforks._core.bench import BenchSize, bench_inputs
from fastforks.interpolation.models.ema_vfi import model as em
warnings.filterwarnings("ignore")
ref, h, w = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
bsz = int(sys.argv[4]) if len(sys.argv) > 4 else 1
NEW = em._attention


def _old(m, x1, x2, cor, mask):  # the HEAD version (e1253b447)
    b, n, c = x1.shape
    heads, md = m.num_heads, m.motion_dim
    q = m.q(x1).reshape(b, n, heads, c // heads).transpose(1, 2)
    k, v = m.kv(x2).reshape(b, n, 2, heads, c // heads).permute(2, 0, 3, 1, 4)
    cor_ = m.cor_embed(cor)
    ce = cor_.reshape(b, n, heads, md // heads).transpose(1, 2)
    attn = q @ k.transpose(-2, -1)
    del q, k
    attn = attn.mul_(m.scale)
    if mask is not None:
        nw = mask.shape[0]
        attn = attn.view(b // nw, nw, heads, n, n).add_(mask[None, :, None].to(attn.dtype)).view(b, heads, n, n)
    attn = attn.softmax(dim=-1)
    out = attn @ torch.cat((v, ce), -1)
    x = m.proj(out[..., : c // heads].transpose(1, 2).reshape(b, n, c))
    motion = m.motion_proj(out[..., c // heads :].transpose(1, 2).reshape(b, n, md) - cor_)
    return x, motion


def BASE(m, x, cor, mask):
    half = x.shape[0] // 2
    return _old(m, x, torch.cat((x[half:], x[:half])), cor, mask)


def setvar(var):
    em._attention = NEW if var == "new" else BASE


def med(fn, n=7, k=5):
    r = []
    for _ in range(n):
        torch.cuda.synchronize(); t = time.perf_counter()
        for _ in range(k): fn()
        torch.cuda.synchronize(); r.append((time.perf_counter() - t) / k * 1e3)
    return statistics.median(r)


def gpu_ms(fn):
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as p:
        fn(); torch.cuda.synchronize()
    return sum(e.device_time_total for e in p.key_averages()) / 1e3


def leaves(o):
    if isinstance(o, torch.Tensor): yield o
    elif isinstance(o, dict):
        for v in o.values(): yield from leaves(v)
    elif isinstance(o, (list, tuple)):
        for v in o: yield from leaves(v)
    elif dataclasses.is_dataclass(o):
        for f in dataclasses.fields(o): yield from leaves(getattr(o, f.name))
    elif hasattr(o, "__dict__"):
        for v in vars(o).values(): yield from leaves(v)


commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
m = fastforks.load(ref, mode="kernels", device="cuda", cuda_graphs=False)  # eager: the patch must take effect
args, kw = bench_inputs(m, BenchSize(h, w, bsz))
outs = {}
with torch.inference_mode():
    for var in ("base", "new", "base", "new"):
        setvar(var)
        call = lambda: m(*args, **kw)
        for _ in range(5): call()
        torch.cuda.synchronize(); torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
        ms = med(call)
        g = gpu_ms(call)
        outs[var] = [t.clone() for t in leaves(call())]
        print("AB", json.dumps({"ref": ref, "input": f"{bsz}x{h}x{w}", "var": var, "ms": round(ms, 3), "gpu_ms": round(g, 3),
                                "peak_alloc_mb": torch.cuda.max_memory_allocated() >> 20,
                                "peak_reserved_mb": torch.cuda.max_memory_reserved() >> 20,
                                "commit": commit, "date": time.strftime("%Y-%m-%d"), "gpu": torch.cuda.get_device_name()}), flush=True)
    a, b = outs["base"], outs["new"]
    eq = len(a) == len(b) and all(x.shape == y.shape and torch.equal(x, y) for x, y in zip(a, b))
    print("OUT_EQUAL", json.dumps({"ref": ref, "input": f"{bsz}x{h}x{w}", "n_tensors": len(a), "equal": eq}), flush=True)
