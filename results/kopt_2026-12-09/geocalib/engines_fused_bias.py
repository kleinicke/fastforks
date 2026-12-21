"""Every conv + bias engine cuDNN offers for a geometry: error vs fp32 and time, next to the conv plan (+ bias add)."""
import torch, torch.nn.functional as F
from fastforks.kernels import cudnn_hacc
from fastforks.kernels.cudnn_hacc import _backend
cudnn_hacc.load(torch.device("cuda"))
inst = cudnn_hacc._instance()
real = cudnn_hacc._bias_configs
def timeit(fn, n=20):
    for _ in range(3): fn()
    ts = []
    for _ in range(n):
        s, e = torch.cuda.Event(True), torch.cuda.Event(True); s.record(); fn(); e.record(); e.synchronize(); ts.append(s.elapsed_time(e))
    return sorted(ts)[n // 2]
torch.manual_seed(0)
for k, cin, cout, h, w_ in ((1, 64, 1, 320, 480), (1, 32, 1, 320, 480), (3, 3, 64, 320, 480), (3, 64, 64, 320, 480), (3, 256, 256, 307, 1920), (1, 512, 512, 80, 120), (3, 32, 32, 1088, 1920)):
    x = (torch.randn(1, cin, h, w_, device="cuda") * 2).half().contiguous(memory_format=torch.channels_last)
    w = (torch.randn(cout, cin, k, k, device="cuda") / (cin * k * k) ** 0.5 * 4).half().contiguous(memory_format=torch.channels_last)
    b = (torch.randn(cout, device="cuda") * 20).half()
    ref = F.conv2d(x.float(), w.float(), b.float(), padding=k // 2)
    def go(fuse):
        return cudnn_hacc.conv_half_acc(x, w, b, (k // 2,) * 2, (1, 1), (1, 1), fuse_bias=fuse)
    inst._plans.clear(); cudnn_hacc._bias_configs = real
    y = go(False); e = (y.float() - ref).abs(); p = list(inst._plans.values())[-1]
    line = [f"k{k} {cin}->{cout} {h}x{w_}: conv eng {p.engine} {timeit(lambda: go(False)):.3f} ms err {float(e.max()):.3g}/{float(e.mean()):.3g}"]
    seen, start = set(), 0
    while start < 40:
        cudnn_hacc._bias_configs = lambda g, s=start: iter(_backend.heuristics(g, _backend.HEUR_A)[s:])
        inst._plans.clear()
        try:
            y = go(True)
        except Exception as ex:
            line.append(f"#{start} error {ex}"); break
        p = list(inst._plans.values())[-1]
        if not p.bias: break
        if p.engine not in seen:
            seen.add(p.engine); e = (y.float() - ref).abs()
            line.append(f"#{start} eng {p.engine} {timeit(lambda: go(True)):.3f} ms err {float(e.max()):.3g}/{float(e.mean()):.3g}")
        start += 1
    print("\n   ".join(line), flush=True)
