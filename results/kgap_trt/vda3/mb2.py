"""frame_attn follow-up microbench (VDA-s, one 32-frame window): per motion module the LN (+pe) and GEGLU kernel
times on the module's shapes, LN bit-equality vs torch, and the whole module per FF chunk size (error vs an fp32 copy
of the module, time median of 5 after 3 warm-ups, peak over the input). usage: mb2.py REF H W CHUNK_MB..."""
import copy
import statistics
import sys
import warnings

import torch
import torch.nn.functional as F

import fastforks
from fastforks.depth.models.video_depth_anything import model as vm
from fastforks.kernels import frame_attn as fa

warnings.filterwarnings("ignore")
ref, h, w = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
chunks = [int(v) for v in sys.argv[4:]] or [64]
m = fastforks.load(ref, mode="kernels", device="cuda")
cap = []
orig = vm._TemporalHead._temporal


def hook(self, i, x):
    cap.append((self, i, x.clone()))
    return orig(self, i, x)


def timed(fn, n=5):
    for _ in range(3):
        fn()
    torch.cuda.synchronize()
    base = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    ts = []
    for _ in range(n):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record()
        fn()
        b.record()
        torch.cuda.synchronize()
        ts.append(a.elapsed_time(b))
    return statistics.median(ts), (torch.cuda.max_memory_allocated() - base) / 2**20


def err(y, r):
    d = (y.float() - r).abs()
    return f"max {d.max().item():.4g} mean {d.mean().item():.3g}"


vm._TemporalHead._temporal = hook
g = torch.Generator(device="cuda").manual_seed(0)
x = torch.rand((32, 3, h, w), device="cuda", generator=g)
x = F.avg_pool2d(x, 9, 1, 4).clamp(0, 1)
tot_ln = tot_gg = 0.0
tot = dict.fromkeys(chunks, 0.0)
with torch.inference_mode():
    m.video(x)
    vm._TemporalHead._temporal = orig
    for head, i, inp in cap[:4]:
        mod = head.motion[i]
        f, gh, gw, c = inp.shape
        p, rows = gh * gw, f * gh * gw
        r = vm._temporal(copy.deepcopy(mod).float(), inp.permute(0, 3, 1, 2).float()).permute(0, 2, 3, 1)
        blk = mod.temporal_transformer.transformer_blocks[0]
        nrm, a = blk.norms[0], blk.attention_blocks[0]
        pe = a.pos_encoder.pe[0, :f].half().contiguous()
        hh = torch.randn((rows, c), device="cuda", dtype=torch.float16, generator=g)
        lt = (F.layer_norm(hh, (c,), nrm.weight, nrm.bias, nrm.eps).view(f, p, c) + pe[:, None]).view(-1, c)
        lk = fa.layer_norm(hh, nrm.weight, nrm.bias, nrm.eps, pe=pe, positions=p)
        lt0 = F.layer_norm(hh, (c,), nrm.weight, nrm.bias, nrm.eps)
        lk0 = fa.layer_norm(hh, nrm.weight, nrm.bias, nrm.eps)
        t_ln, _ = timed(lambda: fa.layer_norm(hh, nrm.weight, nrm.bias, nrm.eps, pe=pe, positions=p), 9)
        crow = max(1, (64 << 20) // (16 * c))
        u = torch.randn((min(rows, crow), 8 * c), device="cuda", dtype=torch.float16, generator=g)
        gt = F.gelu(u[:, 4 * c :]).mul_(u[:, : 4 * c])
        gk = fa.geglu(u)
        t_gg, _ = timed(lambda: fa.geglu(u), 9)
        t_gg *= rows / u.shape[0]
        tot_ln += 3 * t_ln
        tot_gg += t_gg
        print(
            f"motion {i} {tuple(inp.shape)}: ln+pe {t_ln:.3f} ms (x3 per module) bit-equal "
            f"{(lt == lk).float().mean().item():.4f}/{(lt0 == lk0).float().mean().item():.4f} {err(lk, lt.float())}; "
            f"geglu {t_gg:.3f} ms (whole module) bit-equal {(gt == gk).float().mean().item():.4f}"
        )
        for cm in chunks:
            vm._TEMPORAL_CHUNK_BYTES = cm << 20
            fm = vm._FrameMotion(mod, head.k, vm._FRAME_ACC32)
            y = fm(inp)
            ms, peak = timed(lambda fm=fm: fm(inp))
            tot[cm] += ms
            print(f"  chunk {cm:3d} MB: {ms:7.3f} ms peak+{peak:7.1f} MiB err {err(y, r)}")
    print(f"total per window: ln {tot_ln:.2f} ms, geglu {tot_gg:.2f} ms, module by chunk MB: "
          + ", ".join(f"{k} {v:.2f}" for k, v in tot.items()))
