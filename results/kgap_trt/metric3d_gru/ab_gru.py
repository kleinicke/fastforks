"""metric3d-vit-large kernels: ConvGRU as is vs convz+convr merged into one conv (+ lerp epilogue). usage: ab_gru.py H W"""
import gc, json, statistics, subprocess, sys, time
import torch, torch.nn as nn, fastforks
from fastforks._core.bench import BenchSize, bench_inputs
from fastforks._core.patch import override
from fastforks.depth.models.metric3d import model as mm
from fastforks.depth.models.metric3d.net.raft_depth_normal_dpt5 import ConvGRU

H, W = int(sys.argv[1]), int(sys.argv[2])
commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip() + "+wt"
DT = {}


def merged_gru(gru, hidden, cz, cr, cq, *inputs):
    if not mm._eager_cuda(hidden):
        return ConvGRU.forward(gru, hidden, cz, cr, cq, *inputs)
    parts = (hidden, *inputs)
    shape = (hidden.shape[0], sum(p.shape[1] for p in parts), *hidden.shape[2:])
    packed = torch.empty(shape, dtype=hidden.dtype, device=hidden.device, memory_format=torch.channels_last)
    start = 0
    for part in parts:
        packed[:, start : start + part.shape[1]].copy_(part)
        start += part.shape[1]
    hc = hidden.shape[1]
    zr = gru.convzr(packed)
    DT.setdefault("dtypes", [str(t.dtype) for t in (hidden, cz, cr, cq, zr, packed)])
    update = torch.sigmoid(zr[:, :hc] + cz)
    reset = torch.sigmoid(zr[:, hc:] + cr)
    del zr
    torch.mul(reset, hidden, out=packed[:, :hc])
    del reset
    candidate = torch.tanh(gru.convq(packed) + cq)
    del packed
    if VARIANT == "merged+lerp" and candidate.dtype == hidden.dtype == update.dtype:
        return torch.lerp(hidden, candidate, update)
    return (1 - update) * hidden + update * candidate


def merge(m):
    for g in m._runner.net.decoder.modules():
        if isinstance(g, ConvGRU) and not hasattr(g, "convzr"):
            z, r = g.convz, g.convr
            c = nn.Conv2d(z.in_channels, 2 * z.out_channels, z.kernel_size, padding=z.padding).to(z.weight.device)
            c.weight.data = torch.cat([z.weight.data, r.weight.data]).contiguous(memory_format=torch.channels_last)
            c.bias.data = torch.cat([z.bias.data, r.bias.data])
            override(c, mm._hacc_forward)
            g.convzr = c
            override(g, merged_gru)


def med(f, n=9, warm=3):
    for _ in range(warm): f()
    ts = []
    for _ in range(n):
        torch.cuda.synchronize(); t = time.perf_counter(); f(); torch.cuda.synchronize(); ts.append(time.perf_counter() - t)
    return round(statistics.median(ts) * 1e3, 3)


ref = None
for VARIANT in ("base", "merged", "merged+lerp", "base", "merged", "merged+lerp"):
    m = fastforks.load("metric3d-vit-large", mode="kernels", device="cuda")
    if VARIANT != "base":
        merge(m)
    args, kw = bench_inputs(m, BenchSize(H, W, 8))
    with torch.inference_mode():
        out = m(*args, **kw)
        d = out.depth.float()
        if ref is None: ref = d
        rel = ((d - ref).abs() / ref.abs().clamp_min(1e-6))
        ms = med(lambda: m(*args, **kw))
        gc.collect(); torch.cuda.synchronize(); torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats(); b0 = torch.cuda.memory_allocated()
        m(*args, **kw); torch.cuda.synchronize()
        peak = [round((torch.cuda.max_memory_allocated() - b0) / 2**20), round(torch.cuda.max_memory_reserved() / 2**20)]
    print("AB", json.dumps(dict(ref="metric3d-vit-large", input=f"{H}x{W}", variant=VARIANT, ms=ms, peak_mb=peak, depth_mean_rel_vs_base=float(rel.mean()), depth_max_rel=float(rel.max()), dtypes=DT.get("dtypes"), commit=commit, gpu=torch.cuda.get_device_name(), date=time.strftime("%Y-%m-%d"))), flush=True)
    del m; gc.collect(); torch.cuda.empty_cache()
