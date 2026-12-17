"""A/B: v6 Program keeping every intermediate (before) vs freeing after last use (after), same process.

usage: ab_live.py REF MODE [INPUTS]   INPUTS: comma list of page1080, white_2828x4000, white_4000x4000
Per input: full-call time (page1080 only: median of 9), peak allocated over the baseline and peak reserved, texts.
"""
import gc, json, os, statistics, subprocess, sys, time
import numpy as np, torch, fastforks
from PIL import Image
from fastforks.ocr._api import text_page
from fastforks.ocr.models.ppocrv6.net import Program

ref, mode = sys.argv[1:3]
want = (sys.argv[3] if len(sys.argv) > 3 else "page1080,white_2828x4000,white_4000x4000").split(",")
commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip() + "+wt"
SRC = "/home/florian/projects/experiments/017-fastforks-lib/upstream/PaddleOCR/tests/test_files/table.jpg"
base = Image.open(SRC).convert("RGB")
inputs = {"page1080": text_page(1080, 1920)}
page = Image.new("RGB", (2828, 4000), (255, 255, 255)); page.paste(base.resize((base.width * 2, base.height * 2), Image.BICUBIC), (300, 400))
inputs["white_2828x4000"] = np.asarray(page)
big = Image.new("RGB", (4000, 4000), (255, 255, 255)); big.paste(base.resize((base.width * 4, base.height * 4), Image.BICUBIC), (500, 1500))
inputs["white_4000x4000"] = np.asarray(big)

m = fastforks.load(ref, mode=mode, device="cuda", dtype="float16")
r = m._runner
progs = [p for net in (r.det, r.rec) for p in net.modules() if isinstance(p, Program)]
plans = {id(p): p._release for p in progs}


def set_tag(tag):
    for p in progs:
        p._release = plans[id(p)] if tag == "free" else [()] * len(p.steps)
    if hasattr(r, "release_graphs"):
        r.release_graphs()


def med(f, n=9, warm=3):
    for _ in range(warm): f()
    ts = []
    for _ in range(n):
        torch.cuda.synchronize(); t = time.perf_counter(); f(); torch.cuda.synchronize(); ts.append(time.perf_counter() - t)
    return round(statistics.median(ts) * 1e3, 2)


texts = {}
for key in want:
    img = torch.from_numpy(np.ascontiguousarray(inputs[key])).permute(2, 0, 1).contiguous().cuda()
    for tag in ("free", "keep"):
        set_tag(tag)
        row = {"ref": ref, "mode": mode, "dtype": "float16", "input": key, "hw": list(inputs[key].shape[:2]), "tag": tag,
               "commit": commit, "gpu": torch.cuda.get_device_name(), "date": time.strftime("%Y-%m-%d")}
        try:
            with torch.inference_mode():
                out = m(img)  # warm-up / graph capture
                gc.collect(); torch.cuda.synchronize(); torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats(); b = torch.cuda.memory_allocated()
                out = m(img); torch.cuda.synchronize()
                row["peak_mb"] = [round((torch.cuda.max_memory_allocated() - b) / 2**20), round(torch.cuda.max_memory_reserved() / 2**20)]
                if key == "page1080":
                    row["full_ms"] = med(lambda: m(img))
            row["lines"] = len(out.texts); texts[(key, tag)] = list(out.texts)
        except torch.OutOfMemoryError as e:
            row["error"] = f"OOM: {str(e)[:120]}"
        out = None; gc.collect(); torch.cuda.empty_cache()
        print("ROW", json.dumps(row), flush=True)
    if (key, "free") in texts and (key, "keep") in texts:
        print("CMP", ref, mode, key, "texts equal", texts[(key, "free")] == texts[(key, "keep")], flush=True)
