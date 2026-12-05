"""Channel-slice copy into a channels-last buffer: fp16 elements vs the same bytes as int64."""
import statistics, torch
CL = torch.channels_last
def t(f, n=50):
    for _ in range(5): f()
    ts = []
    for _ in range(5):
        a, b = torch.cuda.Event(True), torch.cuda.Event(True)
        a.record()
        for _ in range(n): f()
        b.record(); torch.cuda.synchronize(); ts.append(a.elapsed_time(b) / n * 1e3)
    return statistics.median(ts)
def v64(x): return x.permute(0, 2, 3, 1).view(torch.int64)
for (n, c, mid, k, h, w) in [(6, 512, 1152, 192, 6, 672), (6, 1024, 1152, 192, 6, 672), (6, 1024, 2304, 384, 3, 672)]:
    buf = torch.empty((n, c + mid, h, w), dtype=torch.half, device="cuda", memory_format=CL)
    src = torch.randn((n, k, h, w), dtype=torch.half, device="cuda").contiguous(memory_format=CL)
    xs = torch.randn((n, c, h, w), dtype=torch.half, device="cuda").contiguous(memory_format=CL)
    o = buf[:, c:c + k]
    a = t(lambda: o.copy_(src)); b = t(lambda: v64(o).copy_(v64(src)))
    a2 = t(lambda: buf[:, :c].copy_(xs)); b2 = t(lambda: v64(buf[:, :c]).copy_(v64(xs)))
    o.zero_(); v64(o).copy_(v64(src)); ok = torch.equal(o, src)
    print(f"n{n} c{c} k{k} h{h} w{w}: slice k fp16 {a:.1f} us int64 {b:.1f} us | x copy fp16 {a2:.1f} int64 {b2:.1f} | equal {ok}")

for (n, c, h, w) in [(6, 1024, 6, 672), (6, 2048, 3, 672)]:
    x = torch.randn((n, c, h, w), dtype=torch.half, device="cuda").contiguous(memory_format=CL); y = torch.randn_like(x)
    buf = torch.empty((n, c + 1152, h, w), dtype=torch.half, device="cuda", memory_format=CL)
    o = buf[:, :c]
    a = t(lambda: torch.add(y, x)); b = t(lambda: torch.add(y, x, out=o)); cc = t(lambda: o.copy_(x))
    print(f"add c{c} h{h}: packed {a:.1f} us, into slice {b:.1f} us, slice copy {cc:.1f} us")
