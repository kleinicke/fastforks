"""O87: ppocrv6 depthwise layers on ocr_levels.depthwise_nhwc (now K 3 / act 4 / row stride 2 too) vs fvm_conv dwconv.
Shapes recorded from one full page call; bitwise check. usage: o87_v6_dw.py REF"""
import statistics
import sys
import time
import warnings

import torch

import fastforks
from fastforks._optimize import conv_ops
from fastforks.kernels import ocr_levels
from fastforks.ocr._api import text_page

warnings.filterwarnings("ignore")
seen = {}
orig = ocr_levels.depthwise_nhwc


def rec(x, w, bias, padding, act, **kw):
    key = (tuple(x.shape), tuple(w.shape), tuple(padding), act, tuple(kw.get("stride", (1, 1))))
    if key not in seen:
        seen[key] = [x.clone(memory_format=torch.channels_last), w, bias, 0]
    seen[key][3] += 1
    return orig(x, w, bias, padding, act, **kw)


ocr_levels.depthwise_nhwc = rec
m = fastforks.load(sys.argv[1], mode="kernels", device="cuda")
img = torch.from_numpy(text_page(1080, 1920)).permute(2, 0, 1).cuda()[None].contiguous()


def med(f, n=5, rounds=3, warm=3):
    for _ in range(warm):
        f()
    rs = []
    for _ in range(rounds):
        ts = []
        for _ in range(n):
            torch.cuda.synchronize()
            t = time.perf_counter()
            f()
            torch.cuda.synchronize()
            ts.append(time.perf_counter() - t)
        rs.append(statistics.median(ts))
    return statistics.median(rs) * 1e6


with torch.inference_mode():
    m._runner(img)
    torch.cuda.synchronize()
    tot0 = tot1 = 0.0
    for (xs, ws, pd, act, st), (x, w, b, cnt) in seen.items():
        y1 = orig(x, w, b, pd, act, stride=st)
        if y1 is None:
            continue
        y0 = conv_ops.dwconv(x, w, b, st, pd, act)
        t0 = med(lambda: conv_ops.dwconv(x, w, b, st, pd, act))
        t1 = med(lambda: orig(x, w, b, pd, act, stride=st))
        tot0 += cnt * t0
        tot1 += cnt * t1
        print(f"x {xs} w {ws} s {st} p {pd} act {act} x{cnt}: dwconv {t0:.1f} us, dw_nhwc {t1:.1f} us, "
              f"bitwise {torch.equal(y0, y1)}", flush=True)
    print(f"sum over layers x count: dwconv {tot0:.0f} us, dw_nhwc {tot1:.0f} us")
