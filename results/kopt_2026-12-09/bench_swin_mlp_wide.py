"""Wide swin_mlp variants (DRCT growth widths) vs the unfused kernels-mode MLP; AREG / ACC2 / warps experiment."""
import os, re, torch, torch.nn.functional as F
from pathlib import Path
from torch import nn
from fastforks._core.half import fp16_accumulate
from fastforks._core.kernels import cubin_library
from fastforks.shared.sr_layer_norm import fast_layer_norm
from fastforks.kernels import swin_mlp
src = Path(swin_mlp.__file__).with_name("swin_mlp.cu").read_text()
NAMES = re.findall(r"^SWIN_MLP\((\w+), (\d+), \d+, 16, (\d+), (\w+), (\d), (\w+)\)", src, re.M)
lib = cubin_library(Path(swin_mlp.__file__).with_name("manifest.toml"), {n[0]: "ppliippppppf" for n in NAMES})
torch.manual_seed(0)
def timeit(fn, n=30):
    for _ in range(5): fn()
    torch.cuda.synchronize(); ts = []
    for _ in range(n):
        s, e = torch.cuda.Event(True), torch.cuda.Event(True)
        s.record(); fn(); e.record(); e.synchronize(); ts.append(s.elapsed_time(e))
    ts.sort(); return ts[len(ts) // 2]
R = int(os.environ.get("ROWS", 270400))
dev = "cuda"
with torch.inference_mode():
    for c in eval(os.environ.get("WIDTHS", "[180, 212, 240, 244, 276, 308]")):
        cp = -(-c // 16) * 16
        norm = nn.LayerNorm(c).to(dev); fc1 = nn.Linear(c, 2 * c).to(dev); fc2 = nn.Linear(2 * c, c).to(dev)
        with torch.no_grad():
            norm.weight.uniform_(0.5, 1.5); norm.bias.uniform_(-.2, .2)
        holder = nn.Sequential(norm, fc1, fc2).half()
        fast_layer_norm(holder, torch.device(dev))
        x0 = torch.randn(R, c, device=dev, dtype=torch.half) * 2
        x32 = x0.float()
        ref = x32 + F.linear(F.gelu(F.linear(F.layer_norm(x32, (c,), norm.weight.float(), norm.bias.float(), norm.eps), fc1.weight.float(), fc1.bias.float())), fc2.weight.float(), fc2.bias.float())
        line = [f"C={c} rows={R}:"]
        with fp16_accumulate():
            unfused = lambda x: x.add_(fc2(F.gelu(fc1(norm(x)))))
            xu = x0.clone(); unfused(xu)
            e = (xu.float() - ref).abs(); line.append(f"unfused err max {e.max():.3g} mean {e.mean():.3g}")
            tc = timeit(lambda: x0.clone())
            torch.cuda.reset_peak_memory_stats(); b = torch.cuda.memory_allocated()
            tu = timeit(lambda: unfused(x0.clone())) - tc; pu = (torch.cuda.max_memory_allocated() - b) / 2**20
            line.append(f"{tu:.3f} ms {pu:.0f} MB")
            # padded weights as prepare() lays them out, for any CP
            hc, h = 16, 2 * c; hp = -(-h // hc) * hc
            w1 = torch.zeros(hp, cp, dtype=torch.half, device=dev); w1[:h, :c] = fc1.weight
            b1 = torch.zeros(hp, device=dev); b1[:h] = fc1.bias.float()
            w2 = torch.zeros(cp, hp, dtype=torch.half, device=dev); w2[:c, :h] = fc2.weight
            w2 = w2.view(cp, hp // hc, hc).transpose(0, 1).contiguous()
            b2, g, bt = fc2.bias.float().contiguous(), norm.weight.float().contiguous(), norm.bias.float().contiguous()
            for name, kcp, warps, post, acc2, areg in NAMES:
                if int(kcp) != cp or post == "true": continue
                warps = int(warps); rows = 16 * warps
                smem = 2 * (rows * (cp + 8) + 2 * hc * (cp + 8) + 2 * cp * (hc + 8))
                def run(x):
                    lib(x.device).launch(name, (-(-R // rows), 1, 1), (32 * warps, 1, 1), x, x, R, c, hp, w1, b1, w2, b2, g, bt, float(norm.eps), smem=smem)
                    return x
                xf = run(x0.clone()); e = (xf.float() - ref).abs()
                torch.cuda.reset_peak_memory_stats(); b = torch.cuda.memory_allocated()
                tf = timeit(lambda: run(x0.clone())) - tc; pf = (torch.cuda.max_memory_allocated() - b) / 2**20
                line.append(f"{name} err max {e.max():.3g} mean {e.mean():.3g} {tf:.3f} ms {pf:.0f} MB")
        print(" | ".join(line), flush=True)
