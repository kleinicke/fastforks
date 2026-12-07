"""LOG 209 sweep: `dw7_ln_c{C}` launch configs (LN_TX 4, rows per block <= 1536 / C) per ConvNeXt shape vs the V1
trunk's fs `dwconv7_nhwc` + `ln_gather_h` (B = 1) or fvm dwconv + `ln_gather_h` (B > 1). us per call inside a replayed
CUDA graph of 50 calls, median of 5 replays. Outputs of every config are checked bit-equal to the default config."""
import statistics
import subprocess

import torch

from fastforks._optimize import conv_ops
from fastforks.kernels import dw_conv, fs, fvm_seg
from fastforks.shared.convnext_trunk import Trunk

dev = torch.device("cuda")
mod = dw_conv.load(dev)
commit = subprocess.run(["git", "rev-parse", "--short=9", "HEAD"], capture_output=True, text=True).stdout.strip()
print(f"# {commit} + uncommitted, {torch.cuda.get_device_name()} ({torch.cuda.get_device_properties(0).multi_processor_count} SMs), torch {torch.__version__}")
tr = Trunk.__new__(Trunk)
tr.ops, tr.fs, tr.seg = conv_ops, fs.load(dev), fvm_seg.load(dev)
tr._idx, tr._old, tr.eps = torch.arange(1 << 20, dtype=torch.int32, device=dev), [], 1e-6


def bench(fn):
    for _ in range(3):
        fn()
    torch.cuda.synchronize()
    gr = torch.cuda.CUDAGraph()
    with torch.cuda.graph(gr):
        for _ in range(50):
            fn()
    for _ in range(3):
        gr.replay()
    meds = []
    for _ in range(5):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record()
        gr.replay()
        b.record()
        torch.cuda.synchronize()
        meds.append(a.elapsed_time(b) / 50 * 1e3)
    return statistics.median(meds)


g = torch.Generator(device=dev).manual_seed(0)
for name, bs, shapes in (
    ("tiny-224", 1, [(96, 56), (192, 28), (384, 14), (768, 7)]),
    ("base-224", 1, [(128, 56), (256, 28), (512, 14), (1024, 7)]),
    ("base-384", 1, [(128, 96), (256, 48), (512, 24), (1024, 12)]),
    ("base-448", 1, [(128, 112), (256, 56), (512, 28), (1024, 14)]),
    ("large-224", 1, [(192, 56), (384, 28), (768, 14), (1536, 7)]),
    ("base-224-b8", 8, [(128, 56), (256, 28), (512, 14), (1024, 7)]),
):
    for c, s in shapes:
        x = torch.randn(bs, c, s, s, generator=g, device=dev).half().contiguous(memory_format=torch.channels_last)
        w = (torch.randn(c, 1, 7, 7, generator=g, device=dev) * 0.1).half()
        b = (torch.randn(c, generator=g, device=dev) * 0.1).half()
        lw = (1 + 0.1 * torch.randn(c, generator=g, device=dev)).half()
        lb = (0.1 * torch.randn(c, generator=g, device=dev)).half()
        rsc = w[:, 0].permute(1, 2, 0).contiguous()
        dwf, dbf = rsc.reshape(49, -1).float().contiguous(), b.float()
        y = torch.empty(bs, s, s, c, dtype=torch.half, device=dev)

        def run(tx, rows, y=y):
            segs = s * -(-s // tx)
            mod.launch(f"dw7_ln_c{c}", (-(-segs // rows), bs, 1), (c // 8, rows, 1), x, c, rsc, b, lw, lb, 1e-6, y, s, s)
            return y

        ref = run(4, 1536 // c).clone()
        t_trunk = bench(lambda: tr._ln(tr._dw(x, rsc, b, dwf, dbf).permute(0, 2, 3, 1), (lw, lb)))
        res = []
        for tx in (4,):
            r = 1
            while r <= 1536 // c:
                yy = run(tx, r)
                assert torch.equal(yy, ref), (c, s, tx, r)
                res.append((bench(lambda tx=tx, r=r: run(tx, r)), tx, r))
                r *= 2
        res.sort()
        cur = next(t for t, tx, r in res if tx == 4 and r == max(rr for _, t2, rr in res if t2 == 4))
        top = " ".join(f"t{tx}r{r}:{t:.1f}" for t, tx, r in res[:4])
        allc = " ".join(f"t{tx}r{r}:{t:.1f}" for t, tx, r in sorted(res, key=lambda z: (z[1], z[2])))
        print(f"{name} | {bs} {c} {s} | trunk {t_trunk:.1f} | t4 max rows {cur:.1f} | best {top} | all {allc}", flush=True)
