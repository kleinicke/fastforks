"""frame_attn microbench on VDA-s motion modules: capture the 4 module inputs of one 32-frame window, then per module
the error vs an fp32 copy of the module (torch fp16 path, frame_attn acc16, frame_attn acc32), time (median of 5 after
3 warm-ups) and peak over the input; plus per-kernel checks against torch. usage: mb.py REF H W"""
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
m = fastforks.load(ref, mode="kernels", device="cuda")
cap = []
orig = vm._TemporalHead._temporal


def hook(self, i, x):
    cap.append((self, i, x.clone()))
    return orig(self, i, x)


def timed(fn):
    for _ in range(3):
        fn()
    torch.cuda.synchronize()
    base = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    ts = []
    for _ in range(5):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record()
        fn()
        b.record()
        torch.cuda.synchronize()
        ts.append(a.elapsed_time(b))
    return statistics.median(ts), (torch.cuda.max_memory_allocated() - base) / 2**20


def err(y, r):
    d = (y.float() - r).abs()
    return f"max {d.max().item():.4g} mean {d.mean().item():.3g} (ref std {r.std().item():.3g})"


vm._TemporalHead._temporal = hook
g = torch.Generator(device="cuda").manual_seed(0)
x = torch.rand((32, 3, h, w), device="cuda", generator=g)
x = F.avg_pool2d(x, 9, 1, 4).clamp(0, 1)
with torch.inference_mode():
    m.video(x)
    vm._TemporalHead._temporal = orig
    tot = {"torch": 0.0, "fa16": 0.0, "fa32": 0.0}
    for head, i, inp in cap[:4]:
        mod = head.motion[i]
        r = vm._temporal(copy.deepcopy(mod).float(), inp.permute(0, 3, 1, 2).float()).permute(0, 2, 3, 1)
        print(f"motion {i}: in {tuple(inp.shape)}")
        runs = {
            "torch": lambda: orig(head, i, inp),
            "fa16": vm._FrameMotion(mod, head.k, False),
            "fa32": vm._FrameMotion(mod, head.k, True),
        }
        for name, fn in runs.items():
            call = fn if name == "torch" else (lambda fn=fn: fn(inp))
            y = call()
            ms, peak = timed(call)
            tot[name] += ms
            print(f"  {name:5s} {ms:7.2f} ms peak+{peak:7.1f} MiB  err {err(y, r)}")
        if i == 3:  # per-kernel checks on the largest module
            tt = mod.temporal_transformer
            blk = tt.transformer_blocks[0]
            f, gh, gw, c = inp.shape
            p = gh * gw
            gt = F.group_norm(inp.permute(0, 3, 1, 2), 32, tt.norm.weight, tt.norm.bias, tt.norm.eps).permute(0, 2, 3, 1)
            gk = fa.group_norm(inp, 32, tt.norm.weight, tt.norm.bias, tt.norm.eps)
            print(f"  gn   bit-equal {(gt == gk).float().mean().item():.4f} {err(gk, gt.float())}")
            hh = torch.randn((f * p, c), device="cuda", dtype=torch.float16)
            nrm, a = blk.norms[0], blk.attention_blocks[0]
            pe = a.pos_encoder.pe[0, :f].half()
            lt = (F.layer_norm(hh, (c,), nrm.weight, nrm.bias, nrm.eps).view(f, p, c) + pe[:, None]).view(-1, c)
            lk = fa.layer_norm(hh, nrm.weight, nrm.bias, nrm.eps, pe=pe, positions=p)
            print(f"  ln   bit-equal {(lt == lk).float().mean().item():.4f} {err(lk, lt.float())}")
            u = torch.randn((f * p, 8 * c), device="cuda", dtype=torch.float16)
            ua, ug = u.chunk(2, -1)
            gt2 = F.gelu(ug).mul_(ua)
            gk2 = fa.geglu(u)
            print(f"  geglu bit-equal {(gt2 == gk2).float().mean().item():.4f} {err(gk2, gt2.float())}")
            for cc, heads in ((192, 8), (384, 8), (64, 8)):
                qkv = torch.randn((32 * p, 3 * cc), device="cuda", dtype=torch.float16)
                q, kk, v = (t.view(32, p, heads, -1).permute(1, 2, 0, 3) for t in qkv.chunk(3, -1))
                sc = (cc // heads) ** -0.5
                at = F.scaled_dot_product_attention(q, kk, v, scale=sc).permute(2, 0, 1, 3).reshape(32 * p, cc)
                r32 = F.scaled_dot_product_attention(q.float(), kk.float(), v.float(), scale=sc)
                r32 = r32.permute(2, 0, 1, 3).reshape(32 * p, cc)
                ak = fa.attention(qkv, 32, p, heads, sc)
                t_t, _ = timed(lambda: F.scaled_dot_product_attention(q, kk, v, scale=sc))
                t_k, _ = timed(lambda: fa.attention(qkv, 32, p, heads, sc))
                print(f"  attn C{cc} sdpa {t_t:.3f} ms err {err(at, r32)} | fa {t_k:.3f} ms err {err(ak, r32)}")
    print("total ms per window: " + ", ".join(f"{k} {v:.2f}" for k, v in tot.items()))
