"""gimm-vfi kernels: full-size convblock on cudnn_hacc convs + PReLU / add passes (base) vs sr_conv epilogues
(SR_DECODER, new), same model instance, A B A B; plus one 1080p row band of the convblock alone.
usage: ab.py REF:HxW ..."""
import gc, json, statistics, subprocess, sys, time, warnings
import torch, fastforks
from fastforks._core.bench import BenchSize, bench_inputs
from fastforks._core.patch import base_type, override
from fastforks.interpolation.models.gimm_vfi import model as gm

warnings.filterwarnings("ignore")


def med(f, n=7, warm=2):
    for _ in range(warm): f()
    ts = []
    for _ in range(n):
        torch.cuda.synchronize(); t = time.perf_counter(); f(); torch.cuda.synchronize(); ts.append(time.perf_counter() - t)
    return round(statistics.median(ts) * 1e3, 2)


def resident():
    gc.collect(); torch.cuda.synchronize(); torch.cuda.empty_cache()
    return torch.cuda.memory_allocated()


def set_sr(cb, on):
    if on:
        gm._bind_sr(cb, torch.device("cuda")); override(cb, gm._sr_convblock)
    else:
        gm._SR_PLANS.pop(cb, None); override(cb, base_type(cb).forward)


commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip() + "+wt"
meta = dict(commit=commit, gpu=torch.cuda.get_device_name(), date=time.strftime("%Y-%m-%d"))
for i, spec in enumerate(sys.argv[1:]):
    ref, hw = spec.split(":"); H, W = map(int, hw.split("x"))
    m = fastforks.load(ref, mode="kernels", device="cuda")
    cb = m._runner.net.amt_final_decoder.convblock
    args, kw = bench_inputs(m, BenchSize(H, W, 1))
    with torch.inference_mode():
        if i == 0:
          with torch.autocast("cuda", torch.float16):  # one band: 307 rows x 1920 (KERNELS_BAND_PIXELS + 2 HALO), random input in the decoder's range
            torch.manual_seed(0)
            x = torch.randn(1, 273, 307, 1920, device="cuda", dtype=torch.float16).contiguous(memory_format=torch.channels_last)
            xp = torch.zeros(1, 280, 307, 1920, device="cuda", dtype=torch.float16).contiguous(memory_format=torch.channels_last)
            xp[:, :273] = x
            band = {}
            for flag in (False, True, False, True):
                set_sr(cb, flag)
                band.setdefault(str(flag), []).append(med(lambda: cb(xp if flag else x), n=10, warm=3))
            set_sr(cb, False); a = cb(x).float()
            set_sr(cb, True); b = cb(xp).float()
            d = (a - b).abs()
            print("BAND", json.dumps(dict(ms=band, maxdiff=float(d.max()), meandiff=float(d.mean()), ref_absmax=float(a.abs().max()), **meta)), flush=True)
            del x, xp, a, b, d
        res = {}
        for flag in (False, True, False, True):
            set_sr(cb, flag)
            res.setdefault(f"{flag}_ms", []).append(med(lambda: m(*args, **kw)))
            s = resident(); torch.cuda.reset_peak_memory_stats()
            m(*args, **kw); torch.cuda.synchronize()
            res.setdefault(f"{flag}_peak_over_resident_mb", []).append((torch.cuda.max_memory_allocated() - s) >> 20)
        outs = {}
        for flag in (False, True):
            set_sr(cb, flag)
            o = m(*args, **kw)
            outs[flag] = next(iter(o.values())).float() if isinstance(o, dict) else o.frame.float()
        d = (outs[False] - outs[True]).abs()
    print("AB", json.dumps(dict(ref=ref, input=f"{H}x{W}", res=res, maxdiff=float(d.max()), meandiff=float(d.mean()), **meta)), flush=True)
    del m, outs; gc.collect(); torch.cuda.empty_cache()
