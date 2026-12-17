"""Per-conv tile sweep of fvm_conv's fused implicit-GEMM conv inside one model (kernels mode, eager).

usage: sweep.py REF H W [B]
Records every `conv_ops._conv_impl` call (all fvm_conv users: detection `FusedConvs`, the classification fx passes,
`conv_fused_into`) of one model call, except the direct 8-channel stem path, then times each unique call with every tile
cfg (CUDA events, median of 5 x n calls) and checks bit equality against the shape rule (cfg -1).
Prints SHAPE lines (one per unique call, with M = N*P*Q, K, C, R*S) and a TOTAL line (rule vs per-shape best,
weighted by call count).
"""
import collections, json, statistics, subprocess, sys, time, warnings
import torch, fastforks
from fastforks._core.bench import BenchSize, bench_inputs
from fastforks._optimize import conv_ops
warnings.filterwarnings("ignore")
ref, h, w = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
bsz = int(sys.argv[4]) if len(sys.argv) > 4 else 1
CFGS = [-1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 13, 14, 15]
commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
impl = conv_ops._conv_impl
calls = collections.OrderedDict()


def rec(x, wt, b, res, pad, st, act, cfg, out):
    n, c = x.shape[:2]
    stem = c == 8 and wt.shape[0] <= 16 and res is None and out is None and cfg < 0
    if cfg < 0 and not stem and c != 8:
        key = (tuple(x.shape), tuple(x.stride()), tuple(wt.shape), tuple(pad), tuple(st), act, res is not None,
               None if out is None else tuple(out.stride()))
        if key not in calls:
            calls[key] = [0, (x.clone(), wt, b, None if res is None else res.clone(), pad, st, act,
                              None if out is None else out.clone())]
        calls[key][0] += 1
    return impl(x, wt, b, res, pad, st, act, cfg, out)


conv_ops._conv_impl = rec
m = fastforks.load(ref, mode="kernels", device="cuda")
args, kw = bench_inputs(m, BenchSize(h, w, bsz))
with torch.inference_mode():
    m(*args, **kw); torch.cuda.synchronize()
    conv_ops._conv_impl = impl
    print("NCALLS", sum(v[0] for v in calls.values()), len(calls), flush=True)
    tot = collections.Counter()
    for key, (cnt, (x, wt, b, res, pad, st, act, out)) in calls.items():
        run = lambda cfg: impl(x, wt, b, res, pad, st, act, cfg, out)
        base = run(-1).clone()
        t0 = torch.cuda.Event(enable_timing=True); t1 = torch.cuda.Event(enable_timing=True)
        t0.record(); run(-1); t1.record(); torch.cuda.synchronize()
        reps = max(3, min(20, int(3000 / max(t0.elapsed_time(t1) * 1e3, 1))))
        row = {}
        for cfg in CFGS:
            try:
                y = run(cfg).clone()
            except Exception:  # noqa: BLE001 - CUTLASS cannot implement this geometry with this tile
                row[cfg] = None; continue
            exact = bool(torch.equal(y, base))
            for _ in range(3): run(cfg)
            ts = []
            for _ in range(5):
                e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                e0.record()
                for _ in range(reps): run(cfg)
                e1.record(); torch.cuda.synchronize(); ts.append(e0.elapsed_time(e1) / reps * 1e3)
            row[cfg] = (round(statistics.median(ts), 2), exact)
        ok = {c: v for c, v in row.items() if v is not None and c != -1}
        best = min(ok, key=lambda c: ok[c][0])
        tot["rule"] += cnt * row[-1][0]; tot["best"] += cnt * ok[best][0]
        nb, _, hh, ww = x.shape; k, c, r, s = wt.shape
        p_, q_ = (hh + 2 * pad[0] - r) // st[0] + 1, (ww + 2 * pad[1] - s) // st[1] + 1
        print("SHAPE", json.dumps({"ref": ref, "x": key[0], "w": key[2], "pad": key[3], "stride": key[4], "act": act,
                                   "res": key[6], "out": key[7] is not None, "M": nb * p_ * q_, "K": k, "C": c, "RS": r * s,
                                   "count": cnt, "rule_us": row[-1][0], "best_cfg": best, "best_us": ok[best][0],
                                   "all": row}), flush=True)
    print("TOTAL", json.dumps({"ref": ref, "input": f"{bsz}x{h}x{w}", "rule_us": round(tot["rule"], 1),
                               "best_us": round(tot["best"], 1), "commit": commit, "date": time.strftime("%Y-%m-%d"),
                               "gpu": torch.cuda.get_device_name()}), flush=True)
