"""parseq lean decoding A/B: the shipped call (eager, early stop; graphs are not admitted for parseq) with
`LeanDecoding` (lean) vs the module (base), same model instance; agreement on IIIT5K test crops (texts, scores) and
the AR token ids up to and including the first end token.
usage: ab.py REF:MODE ..."""
import glob, json, statistics, subprocess, sys, time, warnings
import numpy as np, torch, fastforks
from PIL import Image
from fastforks._core.bench import BenchSize, bench_inputs

warnings.filterwarnings("ignore")
N_CROPS = 300


def med(f, n=100, reps=7):
    for _ in range(20): f()
    torch.cuda.synchronize(); ts = []
    for _ in range(reps):
        t = time.perf_counter()
        for _ in range(n): f()
        torch.cuda.synchronize(); ts.append((time.perf_counter() - t) / n * 1e3)
    return round(statistics.median(ts), 3)


commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip() + "+wt"
meta = dict(commit=commit, gpu=torch.cuda.get_device_name(), date=time.strftime("%Y-%m-%d"))
files = sorted(glob.glob("/home/florian/projects/data/ocr/iiit5k/IIIT5K/test/*.png"))[:N_CROPS]
crops = [torch.from_numpy(np.asarray(Image.open(f).convert("RGB"))).permute(2, 0, 1)[None].cuda() for f in files]
for spec in sys.argv[1:]:
    ref, mode = spec.split(":")
    m = fastforks.load(ref, mode=mode, device="cuda")
    r = m._runner
    lean = r._lean
    def setv(v):
        r._lean = lean if v == "lean" else None
        r.release_graphs()
    args, kw = bench_inputs(m, BenchSize(32, 128, 1))
    res, agree = {}, {}
    with torch.inference_mode():
        for v in ("base", "lean", "base", "lean"):
            setv(v)
            res.setdefault(f"{v}_ms", []).append(med(lambda: m(*args, **kw)))
            torch.cuda.synchronize(); s = torch.cuda.memory_allocated(); torch.cuda.reset_peak_memory_stats()
            m(*args, **kw); torch.cuda.synchronize()
            res.setdefault(f"{v}_peak_over_resident_mb", []).append(round((torch.cuda.max_memory_allocated() - s) / 2**20, 1))
        outs = {}
        for v in ("base", "lean"):
            setv(v)
            outs[v] = [r(c) for c in crops]
        texts = sum(a["texts"][0] != b["texts"][0] for a, b in zip(outs["base"], outs["lean"]))
        sd = [abs(float(a["scores"][0]) - float(b["scores"][0])) for a, b in zip(outs["base"], outs["lean"])]
        # token ids of the AR stage (graph-free): lean vs the module
        tok = 0
        from fastforks.ocr.models.parseq.model import to_input
        for c in crops:
            x = to_input(c, fused=r.fused_resize).to(r.dtype)
            t0 = r.net._autoregressive(x, stop=True)[3][0]
            t1 = lean(x, stop=True)[1][0]
            e = int((t0 == r.net.eos).int().argmax()) or len(t0) - 1
            tok += int((t0[: e + 1] != t1[: e + 1]).any())
        agree = dict(crops=len(crops), text_mismatch=texts, score_maxdiff=max(sd), score_meandiff=sum(sd) / len(sd), ar_token_mismatch=tok)
    print("AB", json.dumps(dict(ref=ref, mode=mode, res=res, agree=agree, **meta)), flush=True)
    del m; torch.cuda.empty_cache()
