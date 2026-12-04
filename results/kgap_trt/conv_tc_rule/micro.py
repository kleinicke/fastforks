"""Small-C 3x3 dense convs: gconv2 (`ops.conv_tc`, the to_conv_tc route) vs CUTLASS `ops.conv_fused`, fp16 NHWC, relu,
stride 1 and 2. Median us of 7 x 50 calls (CUDA events). Also: which shapes hrnet-w48 sends to conv_tc at 1080p."""
import itertools, json, statistics, subprocess, time
import torch
from fastforks._optimize import ops

torch.manual_seed(0)
CL = torch.channels_last


def t_us(f, n=50, rep=7):
    for _ in range(10): f()
    ts = []
    for _ in range(rep):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record()
        for _ in range(n): f()
        b.record(); b.synchronize(); ts.append(a.elapsed_time(b) * 1e3 / n)
    return round(statistics.median(ts), 2)


rows = []
for (c, k), (n, h, w), s in itertools.product(
    [(16, 16), (16, 32), (16, 48), (32, 16), (32, 32), (32, 48), (32, 64), (48, 16), (48, 32), (48, 48), (48, 64), (48, 96), (16, 64), (32, 96)],
    [(1, 64, 48), (4, 64, 48), (8, 64, 48), (16, 64, 48), (1, 270, 480), (1, 540, 960)],
    (1, 2),
):
    x = torch.randn(n, c, h, w, device="cuda", dtype=torch.half).contiguous(memory_format=CL)
    wt = (torch.randn(k, c, 3, 3, device="cuda", dtype=torch.half) * 0.05).contiguous(memory_format=CL)
    b = torch.randn(k, device="cuda", dtype=torch.half) * 0.1
    tc = t_us(lambda: ops.conv_tc(x, wt, b, (s, s), (1, 1), 1))
    fu = t_us(lambda: ops.conv_fused(x, wt, b, None, (1, 1), (s, s), 1))
    d = (ops.conv_tc(x, wt, b, (s, s), (1, 1), 1).float() - ops.conv_fused(x, wt, b, None, (1, 1), (s, s), 1).float()).abs().max().item()
    rows.append(dict(c=c, k=k, n=n, h=h, w=w, stride=s, conv_tc_us=tc, conv_fused_us=fu, ratio=round(fu / tc, 3), maxdiff=d))
    print(json.dumps(rows[-1]), flush=True)
commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
print(json.dumps(dict(commit=commit, gpu=torch.cuda.get_device_name(), date=time.strftime("%Y-%m-%d"))))
