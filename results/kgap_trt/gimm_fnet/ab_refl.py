"""gimm-vfi kernels: the reflect-padded convs (latent encoders' output convs) on cuDNN (base), on `cudnn_hacc` after
`F.pad` (fpad) and after a channels-last slice-copy padding (slice), same model instance.
usage: ab_refl.py REF:HxW ..."""
import gc, json, statistics, subprocess, sys, time, warnings
import torch, fastforks
import torch.nn.functional as F
from fastforks._core.bench import BenchSize, bench_inputs
from fastforks._core.patch import base_type, override
from fastforks.kernels import cudnn_hacc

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


def fpad(conv, x):
    ph, pw = conv.padding
    x = F.pad(x.half(), (pw, pw, ph, ph), mode="reflect")
    return cudnn_hacc.conv_half_acc(x, conv.w16, conv.b16, (0, 0), conv.stride, conv.dilation, fuse_bias=True)


def slicepad(conv, x):
    p = conv.padding[0]
    x = x.half()
    b, c, h, w = x.shape
    o = torch.empty((b, c, h + 2 * p, w + 2 * p), dtype=x.dtype, device=x.device, memory_format=torch.channels_last)
    o[:, :, p:p + h, p:p + w] = x
    o[:, :, :p, p:p + w] = x[:, :, 1:p + 1].flip(2)
    o[:, :, h + p:, p:p + w] = x[:, :, h - p - 1:h - 1].flip(2)
    o[:, :, :, :p] = o[:, :, :, p + 1:2 * p + 1].flip(3)
    o[:, :, :, w + p:] = o[:, :, :, w - 1:w + p - 1].flip(3)
    return cudnn_hacc.conv_half_acc(o, conv.w16, conv.b16, (0, 0), conv.stride, conv.dilation, fuse_bias=True)


# exactness of the slice padding against F.pad
xx = torch.randn(1, 8, 13, 17, device="cuda").contiguous(memory_format=torch.channels_last)
class C: padding, stride, dilation, w16, b16 = (1, 1), (1, 1), (1, 1), None, None
ref = F.pad(xx, (1, 1, 1, 1), mode="reflect")
cap = {}
_orig = cudnn_hacc.conv_half_acc
cudnn_hacc.conv_half_acc = lambda o, *a, **k: cap.setdefault("o", o)
slicepad(C, xx); cudnn_hacc.conv_half_acc = _orig
print("PAD_EXACT", bool(torch.equal(cap["o"].float(), ref.half().float())), flush=True)

commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip() + "+wt"
meta = dict(commit=commit, gpu=torch.cuda.get_device_name(), date=time.strftime("%Y-%m-%d"))
VARIANTS = ("base", "fpad", "slice")
for spec in sys.argv[1:]:
    ref, hw = spec.split(":"); H, W = map(int, hw.split("x"))
    m = fastforks.load(ref, mode="kernels", device="cuda")
    net = m._runner.net
    convs = [c for c in net.modules() if isinstance(c, torch.nn.Conv2d) and c.padding_mode == "reflect"]
    for c in convs:
        c.w16 = c.weight.detach().half().contiguous(memory_format=torch.channels_last)
        c.b16 = c.bias.detach().half()

    def setv(v):
        for c in convs:
            c.__class__ = base_type(c)
            if v != "base": override(c, fpad if v == "fpad" else slicepad)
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
    print("AB", json.dumps(dict(ref=ref, input=f"{H}x{W}", nconvs=len(convs), shapes=[list(c.weight.shape) for c in convs], res=res, maxdiff_meandiff=diffs, **meta)), flush=True)
    del m, outs; gc.collect(); torch.cuda.empty_cache()
