"""retinaface-mobilenet0.25 1080p (kernels): where the wall time goes now (graph on): full call, the graphed
network + decode, select; and the eager kernel census (cuda_graphs=False). usage: prof.py [REF]"""
import collections, sys, time, warnings
import torch, fastforks
from torch.profiler import ProfilerActivity, profile
from fastforks._core.bench import BenchSize, bench_inputs

warnings.filterwarnings("ignore")
ref = sys.argv[1] if len(sys.argv) > 1 else "retinaface-mobilenet0.25"


def t(fn, n=50):
    for _ in range(5): fn()
    torch.cuda.synchronize(); s = time.perf_counter()
    for _ in range(n): fn()
    torch.cuda.synchronize(); return (time.perf_counter() - s) / n * 1e3


for graphs in (True, False):
    m = fastforks.load(ref, mode="kernels", device="cuda", cuda_graphs=graphs)
    args, kw = bench_inputs(m, BenchSize(1080, 1920, 1))
    r = m._runner
    img = args[0] if torch.is_tensor(args[0]) else None
    print(f"## graphs={graphs} args={[type(a).__name__ for a in args]} shape={getattr(img, 'shape', None)} dtype={getattr(img, 'dtype', None)}")
    with torch.inference_mode():
        print(f"full call {t(lambda: m(*args, **kw)):.3f} ms")
        x = torch.rand(1, 3, 1080, 1920, device="cuda")
        print(f"runner call {t(lambda: r(x, None)):.3f} ms")
        print(f"decoded {t(lambda: r.decoded(x)):.3f} ms")
        dec = r.decoded(x); d0 = tuple(v[0] for v in dec)
        a = r.ctx.params
        from fastforks.pose.models.retinaface.model import select
        print(f"select {t(lambda: select(d0, a.score_threshold, a.nms_iou, r.suppress)):.3f} ms  n_above={(d0[0] > a.score_threshold).sum().item()}")
        if not graphs:
            with profile(activities=[ProfilerActivity.CUDA, ProfilerActivity.CPU]) as p:
                for _ in range(5): m(*args, **kw)
                torch.cuda.synchronize()
            agg = collections.defaultdict(lambda: [0.0, 0])
            for e in p.events():
                if e.device_type == torch.autograd.DeviceType.CUDA:
                    g = agg[e.name[:130]]; g[0] += e.device_time_total / 5e3; g[1] += 1
            print(f"GPU {sum(v[0] for v in agg.values()):.3f} ms/call, {sum(v[1] for v in agg.values()) // 5} launches")
            for k, (tt, n) in sorted(agg.items(), key=lambda kv: -kv[1][0])[:40]:
                print(f"  {tt:8.3f} ms {n // 5:5d}x {k}")
    del m, r; torch.cuda.empty_cache()
print(torch.cuda.get_device_name(), time.strftime("%F"))
