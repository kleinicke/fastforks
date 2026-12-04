"""gimm-vfi kernels: RAFT update loop on the module path (float16 update block, cuDNN convs; base) vs the RAFT kernels
engine (RAFT_ENGINE, new), same model instance, A B A B. usage: ab.py REF:HxW ..."""
import gc, json, statistics, subprocess, sys, time, warnings
import torch, fastforks
from fastforks._core.bench import BenchSize, bench_inputs
from fastforks.interpolation.models.gimm_vfi import model as gm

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


commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip() + "+wt"
meta = dict(commit=commit, gpu=torch.cuda.get_device_name(), date=time.strftime("%Y-%m-%d"))
for spec in sys.argv[1:]:
    ref, hw = spec.split(":"); H, W = map(int, hw.split("x"))
    m = fastforks.load(ref, mode="kernels", device="cuda")
    raft = m._runner.net.flow_estimator
    eng = gm._ENGINES[raft]

    def set_engine(on):
        if on: gm._ENGINES[raft] = eng
        else: gm._ENGINES.pop(raft, None)
        if m._runner.graphs is not None: m._runner.graphs.release()

    args, kw = bench_inputs(m, BenchSize(H, W, 1))
    with torch.inference_mode():
        res = {}
        for flag in (False, True, False, True):
            set_engine(flag)
            res.setdefault(f"{flag}_ms", []).append(med(lambda: m(*args, **kw)))
            s = resident(); torch.cuda.reset_peak_memory_stats()
            m(*args, **kw); torch.cuda.synchronize()
            res.setdefault(f"{flag}_peak_over_resident_mb", []).append((torch.cuda.max_memory_allocated() - s) >> 20)
        outs = {}
        for flag in (False, True):
            set_engine(flag)
            o = m(*args, **kw)
            outs[flag] = next(iter(o.values())).float() if isinstance(o, dict) else o.frame.float()
        d = (outs[False] - outs[True]).abs()
    print("AB", json.dumps(dict(ref=ref, input=f"{H}x{W}", res=res, maxdiff=float(d.max()), meandiff=float(d.mean()), **meta)), flush=True)
    del m, outs; gc.collect(); torch.cuda.empty_cache()
