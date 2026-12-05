"""gimm-vfi kernels: RAFT fnet / cnet and the latent encoders (cnn_encoder, res_conv) as loaded (base), channels-last
(cl) and channels-last with float16-accumulation `cudnn_hacc` convs (hacc), same model instance.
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


commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip() + "+wt"
meta = dict(commit=commit, gpu=torch.cuda.get_device_name(), date=time.strftime("%Y-%m-%d"))
VARIANTS = ("base", "cl", "hacc")
for spec in sys.argv[1:]:
    ref, hw = spec.split(":"); H, W = map(int, hw.split("x"))
    m = fastforks.load(ref, mode="kernels", device="cuda")
    net = m._runner.net
    mods = [net.flow_estimator.fnet, net.flow_estimator.cnet, net.cnn_encoder, net.res_conv]
    convs = [c for mod in mods for c in mod.modules()
             if isinstance(c, torch.nn.Conv2d) and c.padding_mode == "zeros" and c.groups == 1 and c.bias is not None]
    for c in convs:
        c.w16 = c.weight.detach().half().contiguous(memory_format=torch.channels_last)
        c.b16 = c.bias.detach().half()

    def setv(v):
        fmt = torch.contiguous_format if v == "base" else torch.channels_last
        for mod in mods: mod.to(memory_format=fmt)
        for c in convs:
            if v == "hacc": override(c, gm._hacc_conv)
            else: c.__class__ = base_type(c)
        if m._runner.graphs is not None: m._runner.graphs.release()

    args, kw = bench_inputs(m, BenchSize(H, W, 1))
    with torch.inference_mode():
        res = {}
        for v in VARIANTS + VARIANTS:
            setv(v)
            res.setdefault(f"{v}_ms", []).append(med(lambda: m(*args, **kw)))
            s = resident(); torch.cuda.reset_peak_memory_stats()
            m(*args, **kw); torch.cuda.synchronize()
            res.setdefault(f"{v}_peak_over_resident_mb", []).append((torch.cuda.max_memory_allocated() - s) >> 20)
        outs = {}
        for v in VARIANTS:
            setv(v)
            o = m(*args, **kw)
            outs[v] = next(iter(o.values())).float() if isinstance(o, dict) else o.frame.float()
        diffs = {v: [float((outs[v] - outs["base"]).abs().max()), float((outs[v] - outs["base"]).abs().mean())] for v in VARIANTS[1:]}
    print("AB", json.dumps(dict(ref=ref, input=f"{H}x{W}", nconvs=len(convs), res=res, maxdiff_meandiff=diffs, **meta)), flush=True)
    del m, outs; gc.collect(); torch.cuda.empty_cache()
