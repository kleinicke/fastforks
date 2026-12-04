"""flowseek-t kernels: base (fp32 merge-head resize, BasicBlock add then ReLU) vs new (fp16 resize, `_basic_block`:
add + ReLU in one raft_flow pass); both instances in one process, A B A B. usage: ab.py REF:HxW [parts]"""
import dataclasses, gc, json, os, statistics, subprocess, sys, time, warnings
import torch, fastforks
import torch.nn.functional as F
from fastforks._core.bench import BenchSize, bench_inputs
from fastforks.flow.models.flowseek.net import BasicBlock, FlowSeek

warnings.filterwarnings("ignore")


def med(f, n=30, warm=6):
    for _ in range(warm): f()
    ts = []
    for _ in range(n):
        torch.cuda.synchronize(); t = time.perf_counter(); f(); torch.cuda.synchronize(); ts.append(time.perf_counter() - t)
    return round(statistics.median(ts) * 1e3, 3)


def resident():
    gc.collect(); torch.cuda.synchronize(); torch.cuda.empty_cache()
    return torch.cuda.memory_allocated()


def find_net(model):
    seen, todo = set(), [model]
    while todo:
        o = todo.pop()
        if id(o) in seen: continue
        seen.add(id(o))
        if isinstance(o, FlowSeek): return o
        d = getattr(o, "__dict__", None)
        if d: todo.extend(v for v in d.values() if not isinstance(v, (int, float, str, torch.Tensor)))
    raise RuntimeError("no FlowSeek")


commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip() + "+wt"
# fp16 vs fp32-then-cast bilinear resize, channels-last [1, 64, 296, 296] -> 1080x1920
f = torch.randn(1, 64, 296, 296, device="cuda").half().contiguous(memory_format=torch.channels_last)
a = F.interpolate(f.float(), (1080, 1920), mode="bilinear", align_corners=False).half()
b = F.interpolate(f, (1080, 1920), mode="bilinear", align_corners=False)
print("RESIZE equal", torch.equal(a, b), float((a.float() - b.float()).abs().max()), flush=True)
del f, a, b
parts = sys.argv[2:] or ["both"]
spec = sys.argv[1]
ref, hw = spec.split(":"); H, W = map(int, hw.split("x"))
for part in parts:
    models = {v: fastforks.load(ref, mode=os.environ.get("MODE", "kernels"), device="cuda") for v in ("base", "new")}
    net = find_net(models["base"])
    if part in ("both", "block"):
        net.half_resize = False
    for m in net.modules():
        if isinstance(m, BasicBlock) and part in ("both", "resize"):
            m.__class__ = BasicBlock
    args, kw = bench_inputs(models["base"], BenchSize(H, W, 1))
    res = {}
    with torch.inference_mode():
        for v in ("base", "new", "base", "new"):
            m = models[v]
            res.setdefault(v + "_ms", []).append(med(lambda: m(*args, **kw)))
            s = resident(); torch.cuda.reset_peak_memory_stats()
            m(*args, **kw); torch.cuda.synchronize()
            res.setdefault(v + "_peak_over_resident_mb", []).append((torch.cuda.max_memory_allocated() - s) >> 20)
        outs = {v: models[v](*args, **kw) for v in ("base", "new")}
        fl = {v: dataclasses.asdict(o) if dataclasses.is_dataclass(o) else dict(o) for v, o in outs.items()}
        diff = {k: float((a.float() - fl["new"][k].float()).abs().max()) for k, a in fl["base"].items()
                if torch.is_tensor(a) and a.is_floating_point()}
    print("AB", json.dumps(dict(ref=ref, mode=os.environ.get("MODE", "kernels"), part=part, input=f"{H}x{W}", res=res, maxdiff_new_vs_base=diff, commit=commit,
          gpu=torch.cuda.get_device_name(), date=time.strftime("%Y-%m-%d"))), flush=True)
    del models, m, outs, net; gc.collect(); torch.cuda.empty_cache()
