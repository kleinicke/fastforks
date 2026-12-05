"""Microbench: the float16 / float32-out coarse similarity GEMM variants of LoFTR's coarse_matches: time, peak
memory over the inputs, and equality with the reference (float32 GEMM of the scaled features). usage: mb_coarse2.py"""
import torch

dev = torch.device("cuda")
torch.manual_seed(0)
L, S, C, T = 12288, 12288, 256, 0.1
f0 = torch.randn(L, C, device=dev).half()
f1 = torch.randn(S, C, device=dev).half()
a = 1 / (C * T)


def ref():
    s = C**0.5
    return ((f0.float() / s) @ (f1.float() / s).mT).div_(T)


def v_empty():
    lg = f0.new_empty(L, S, dtype=torch.float32)
    return torch.addmm(lg, f0, f1.mT, torch.float32, beta=0, alpha=a)


def v_out():
    lg = f0.new_empty(L, S, dtype=torch.float32)
    return torch.addmm(lg, f0, f1.mT, torch.float32, beta=0, alpha=a, out=lg)


def v_scalar():
    return torch.addmm(f0.new_zeros((), dtype=torch.float32), f0, f1.mT, torch.float32, beta=0, alpha=a)


def v_mm_mul():
    return torch.mm(f0, f1.mT, out_dtype=torch.float32).mul_(a)


def t(fn, k=5, r=7):
    for _ in range(3):
        fn()
    ts = []
    for _ in range(r):
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        s.record()
        for _ in range(k):
            fn()
        e.record()
        torch.cuda.synchronize()
        ts.append(s.elapsed_time(e) / k)
    return sorted(ts)[r // 2]


with torch.inference_mode():
    r0 = ref()
    for name, fn in (("ref", ref), ("empty", v_empty), ("out", v_out), ("scalar", v_scalar), ("mm_mul", v_mm_mul)):
        try:
            x = fn()
        except Exception as e:  # noqa: BLE001
            print(name, "failed", repr(e)[:300], flush=True)
            continue
        err = (x - r0).abs().max().item()
        del x
        torch.cuda.synchronize()
        base = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        y = fn()
        torch.cuda.synchronize()
        peak = (torch.cuda.max_memory_allocated() - base) / 2**20
        del y
        print(f"{name}: {t(fn):.3f} ms  peak +{peak:.0f} MiB  maxerr {err:.2e}", flush=True)
    # float32 inputs (no float16 features): does out_dtype float32 accept them?
    g0, g1 = f0.float(), f1.float()
    try:
        x = torch.addmm(g0.new_zeros(()), g0, g1.mT, torch.float32, beta=0, alpha=a)
        print("fp32 inputs ok, maxerr", (x - r0).abs().max().item())
    except Exception as e:  # noqa: BLE001
        print("fp32 inputs failed", repr(e)[:300])
