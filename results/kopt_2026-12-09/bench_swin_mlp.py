"""Fused swin_mlp kernel vs the unfused kernels-mode MLP (sr_norm LayerNorm, cuBLAS fp16-acc GEMMs, GELU, add_)."""
import os, torch, torch.nn.functional as F
from torch import nn
from fastforks._core.half import fp16_accumulate
from fastforks.shared.sr_layer_norm import fast_layer_norm
from fastforks.kernels import swin_mlp
torch.manual_seed(0)
def timeit(fn, n=30):
    for _ in range(5): fn()
    torch.cuda.synchronize(); ts = []
    for _ in range(n):
        s, e = torch.cuda.Event(True), torch.cuda.Event(True)
        s.record(); fn(); e.record(); e.synchronize(); ts.append(s.elapsed_time(e))
    ts.sort(); return ts[len(ts) // 2]
R = int(os.environ.get("ROWS", 270400))
with torch.inference_mode():
    for c, post in eval(os.environ.get("CASES", "[(180, False), (240, False), (144, False), (180, True)]")):
        dev = "cuda"
        norm = nn.LayerNorm(c).to(dev); fc1 = nn.Linear(c, 2 * c).to(dev); fc2 = nn.Linear(2 * c, c).to(dev)
        with torch.no_grad():
            norm.weight.uniform_(0.5, 1.5); norm.bias.uniform_(-.2, .2)
            for t in (fc1.weight, fc2.weight): t.mul_(float(os.environ.get("WSCALE", 1)))
        holder = nn.Sequential(norm, fc1, fc2).half()
        fast_layer_norm(holder, torch.device(dev))
        x0 = torch.randn(R, c, device=dev, dtype=torch.half) * 2
        def unfused(x):
            if post: return x.add_(norm(fc2(F.gelu(fc1(x)))))
            return x.add_(fc2(F.gelu(fc1(norm(x)))))
        x32 = x0.float()
        n32 = lambda t: F.layer_norm(t, (c,), norm.weight.float(), norm.bias.float(), norm.eps)
        if post: ref = x32 + n32(F.linear(F.gelu(F.linear(x32, fc1.weight.float(), fc1.bias.float())), fc2.weight.float(), fc2.bias.float()))
        else: ref = x32 + F.linear(F.gelu(F.linear(n32(x32), fc1.weight.float(), fc1.bias.float())), fc2.weight.float(), fc2.bias.float())
        line = [f"C={c} post={post} rows={R}:"]
        with fp16_accumulate():
            xu = x0.clone(); unfused(xu)
            e = (xu.float() - ref).abs(); line.append(f"unfused err max {e.max():.3g} mean {e.mean():.3g}")
            tc = timeit(lambda: x0.clone())
            torch.cuda.reset_peak_memory_stats(); b = torch.cuda.memory_allocated()
            tu = timeit(lambda: unfused(x0.clone())) - tc; pu = (torch.cuda.max_memory_allocated() - b) / 2**20
            line.append(f"{tu:.3f} ms {pu:.0f} MB")
            cp = swin_mlp.WIDTHS[c]
            for kname in [k for k in swin_mlp.CONFIGS if k.startswith(f"swin_mlp_{'post' if post else 'pre'}_{cp}")]:
                p = swin_mlp.prepare(fc1, fc2, norm, post=post); w = swin_mlp.CONFIGS[kname]; p = p._replace(kernel=kname, rows=16 * w, smem=p.smem + 2 * 16 * (w - p.rows // 16) * (swin_mlp.WIDTHS[c] + 8))
                xf = x0.clone(); swin_mlp.mlp_(xf, p)
                e = (xf.float() - ref).abs()
                torch.cuda.reset_peak_memory_stats(); b = torch.cuda.memory_allocated()
                tf = timeit(lambda: swin_mlp.mlp_(x0.clone(), p)) - tc; pf = (torch.cuda.max_memory_allocated() - b) / 2**20
                line.append(f"{kname[9:]} err max {e.max():.3g} mean {e.mean():.3g} {tf:.3f} ms {pf:.0f} MB")
        print(" | ".join(line), flush=True)
