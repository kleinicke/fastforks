"""rtmw-x-384 `_precise_conv` (cuDNN fp32-accumulate conv + `affine_act` pass) vs the CUTLASS fp32-accumulate fused conv
(pad_conv `pc_conv` cfg 6 / 7: bias + act in the epilogue, one rounding) per conv shape of one 1080p call.
Times only the conv (the epilogue act is `none` / ReLU here: the pad_conv build has no SiLU yet; the act costs nothing
in the epilogue). usage: shapes_ab.py"""
import collections, ctypes, json, statistics, subprocess, time, warnings
import torch, torch.nn.functional as F, fastforks
from fastforks._core.bench import BenchSize, bench_inputs
from fastforks._core.kernels import current_stream
from fastforks._optimize import conv_ops
from fastforks.kernels import pad_conv
from fastforks.pose.models.rtmpose import model as rm

warnings.filterwarnings("ignore")
shapes = collections.Counter()
orig = rm._precise_conv


def rec(x, w, b, residual, padding, stride, act, cfg=-1, *, channels):
    if w.shape[1] >= channels:
        shapes[(tuple(x.shape), tuple(w.shape), tuple(padding), tuple(stride), residual is not None, b is not None, act)] += 1
    return orig(x, w, b, residual, padding, stride, act, cfg, channels=channels)


rm._precise_conv = rec
m = fastforks.load("rtmw-x-384", mode="kernels", device="cuda")
args, kw = bench_inputs(m, BenchSize(1080, 1920, 1))
m.release_graphs() if hasattr(m, "release_graphs") else None
with torch.inference_mode():
    m(*args, **kw)
torch.cuda.synchronize()
print("SHAPES", len(shapes), sum(shapes.values()), flush=True)


def med(f, n=50, warm=10):
    for _ in range(warm): f()
    torch.cuda.synchronize()
    st, en = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    ts = []
    for _ in range(n):
        st.record(); f(); en.record(); en.synchronize(); ts.append(st.elapsed_time(en))
    return statistics.median(ts)


pk = pad_conv.load(torch.device("cuda"))
lib = pk.lib
rows, tot = [], collections.defaultdict(float)
with torch.inference_mode():
    for (xs, ws, pad, st, has_res, has_b, act), cnt in sorted(shapes.items(), key=lambda kv: -kv[1]):
        n, c, h, w_ = xs
        k, _, r, s = ws
        x = torch.randn(xs, device="cuda").half().contiguous(memory_format=torch.channels_last)
        wt = (torch.randn(ws, device="cuda") * 0.05).half().contiguous(memory_format=torch.channels_last)
        b = torch.randn(k, device="cuda").half()
        one, bf = torch.ones(k, device="cuda"), b.float()
        res = None
        y0 = F.conv2d(x, wt, None, st, pad)
        p, q = y0.shape[2:]
        if has_res:
            res = torch.randn_like(y0).contiguous(memory_format=torch.channels_last)

        def cud():
            if has_res:
                return F.conv2d(x, wt, b, st, pad).add_(res)
            return conv_ops.affine_act(F.conv2d(x, wt, None, st, pad).contiguous(memory_format=torch.channels_last), one, bf, act)

        y = torch.empty((n, p, q, k), device="cuda", dtype=torch.half)
        e = pad_conv.PadEpiArgs()
        e.bias, e.y, e.ldy, e.act = b.data_ptr(), y.data_ptr(), k, 1 if act == 1 else 0
        if res is not None:
            e.res, e.lres = res.data_ptr(), k
        g = (ctypes.c_int * 11)(n, h, w_, c, k, r, s, pad[0], pad[1], st[0], st[1])
        xp, wp = x.data_ptr(), wt.data_ptr()
        row = dict(x=xs, w=ws, stride=st, res=has_res, act=act, count=cnt, cudnn=med(cud))
        for cfg in (6, 7):
            rc = lib.pc_conv(cfg, xp, wp, g, ctypes.byref(e), current_stream())
            row[f"cfg{cfg}"] = med(lambda: lib.pc_conv(cfg, xp, wp, g, ctypes.byref(e), current_stream())) if rc == 0 else None
            if rc == 0:
                ref = F.conv2d(x.float(), wt.float(), b.float(), st, pad)
                if has_res: ref = ref + res.float()
                if act == 1: ref = ref.relu()
                row[f"cfg{cfg}_maxerr"] = float((y.permute(0, 3, 1, 2).float() - ref).abs().max())
        best = min(v for kk, v in row.items() if kk in ("cfg6", "cfg7") and v is not None) if (row["cfg6"] or row["cfg7"]) else row["cudnn"]
        tot["cudnn"] += cnt * row["cudnn"]; tot["best_cutlass"] += cnt * min(best, row["cudnn"])
        rows.append(row)
        print("ROW", json.dumps(row), flush=True)
commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
print("TOTAL", json.dumps(dict(tot, commit=commit, gpu=torch.cuda.get_device_name(), date=time.strftime("%Y-%m-%d"),
      note="sum over one 1080p call of per-shape medians (ms); best_cutlass = min(cuDNN, cfg6, cfg7) per shape")), flush=True)
