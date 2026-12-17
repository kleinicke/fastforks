"""SAM 2 kernels: base (F.max_pool2d pool, F.layer_norm fp16 affine, SDPA decoder attention) vs new (amax `_pool`,
`sr_norm` `_ln`, `_attention_math`), one process, A B A B, then new with one change reverted.
usage: ab_proc.py REF ..."""
import dataclasses, gc, json, statistics, subprocess, sys, time, warnings
import torch, torch.nn.functional as F, fastforks
from fastforks._core.bench import BenchSize, bench_inputs
from fastforks._core.patch import base_type, override
from fastforks.promptable_segmentation.models.sam2 import fused, model as sm
from fastforks.promptable_segmentation.models.sam2.net.transformer import Attention

warnings.filterwarnings("ignore")
NEW_POOL, NEW_LN = fused._pool, fused._ln
_half = {}


def old_pool(x):
    return F.max_pool2d(x.permute(0, 3, 1, 2), 2, 2).permute(0, 2, 3, 1)


def old_ln(x, n):
    k = id(n[0])
    if k not in _half:
        _half[k] = (n[0].half(), n[1].half())
    return F.layer_norm(x, (x.shape[-1],), *_half[k], n[2])


def up_attn(self, q, k, v):
    return Attention.forward(self, q, k, v)


def setv(m, pool, ln, attn):
    fused._pool, fused._ln = (NEW_POOL if pool else old_pool), (NEW_LN if ln else old_ln)
    r = m._runner
    for mod in r.net.sam_mask_decoder.modules():
        if base_type(mod) is Attention:  # the runner already overrode it (cached subclass)
            override(mod, sm._attention_math if attn else up_attn)
    r.release_graphs()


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
V = {"base": (0, 0, 0), "new": (1, 1, 1), "new-pool": (0, 1, 1), "new-ln": (1, 0, 1), "new-attn": (1, 1, 0)}
for ref in sys.argv[1:]:
    m = fastforks.load(ref, mode="kernels", device="cuda")
    args, kw = bench_inputs(m, BenchSize(1024, 1024, 1))
    res, outs = {}, {}
    with torch.inference_mode():
        for v in ("base", "new", "base", "new", "new-pool", "new-ln", "new-attn"):
            if ref.startswith("edgetam") and v in ("new-pool", "new-ln"): continue
            setv(m, *V[v])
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
