"""A/B: v5 DBHead local refinement full-resolution (old fp32 path) vs row strips (now every dtype), same process.

usage: ab_strips.py REF MODE DTYPE [INPUTS]   INPUTS: comma list of x8, white_2828x4000, white_4000x4000, page1080
Per input: full-call time (median of 5; 3 for the big pages), peak allocated over baseline + peak reserved, texts.
"""
import gc, json, statistics, subprocess, sys, time
import numpy as np, torch, fastforks
from PIL import Image
from fastforks.ocr._api import text_page
from fastforks.ocr.models.ppocrv5.net import heads

ref, mode, dtype = sys.argv[1:4]
want = (sys.argv[4] if len(sys.argv) > 4 else "page1080,x8,white_2828x4000,white_4000x4000").split(",")
commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip() + "+wt"
SRC = "/home/florian/projects/experiments/017-fastforks-lib/upstream/PaddleOCR/tests/test_files/table.jpg"
base = Image.open(SRC).convert("RGB")
inputs = {"page1080": text_page(1080, 1920), "x8": np.asarray(base.resize((base.width * 8, base.height * 8), Image.BICUBIC))}
page = Image.new("RGB", (2828, 4000), (255, 255, 255)); page.paste(base.resize((base.width * 2, base.height * 2), Image.BICUBIC), (300, 400))
inputs["white_2828x4000"] = np.asarray(page)
big = Image.new("RGB", (4000, 4000), (255, 255, 255)); big.paste(base.resize((base.width * 4, base.height * 4), Image.BICUBIC), (500, 1500))
inputs["white_4000x4000"] = np.asarray(big)

m = fastforks.load(ref, mode=mode, device="cuda", dtype=dtype)
new_rows, new_px = heads._LOCAL_STRIP_ROWS, heads._LOCAL_STRIP_PIXELS


def set_tag(tag):  # "full": no strips (the old fp32 path); "s128": 128-row strips (the old fp16 path); "strips": new
    heads._LOCAL_STRIP_ROWS = 10**6 if tag == "full" else new_rows
    heads._LOCAL_STRIP_PIXELS = 0 if tag == "s128" else new_px


def med(f, n, warm=2):
    for _ in range(warm): f()
    ts = []
    for _ in range(n):
        torch.cuda.synchronize(); t = time.perf_counter(); f(); torch.cuda.synchronize(); ts.append(time.perf_counter() - t)
    return round(statistics.median(ts) * 1e3, 2)


texts = {}
for key in want:
    img = torch.from_numpy(np.ascontiguousarray(inputs[key])).permute(2, 0, 1).contiguous().cuda()
    for tag in ("strips", "s128", "full"):
        set_tag(tag)
        row = {"ref": ref, "mode": mode, "dtype": dtype, "input": key, "hw": list(inputs[key].shape[:2]), "tag": tag,
               "commit": commit, "gpu": torch.cuda.get_device_name(), "date": time.strftime("%Y-%m-%d")}
        try:
            with torch.inference_mode():
                out = m(img)
                gc.collect(); torch.cuda.synchronize(); torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats(); b = torch.cuda.memory_allocated()
                out = m(img); torch.cuda.synchronize()
                row["peak_mb"] = [round((torch.cuda.max_memory_allocated() - b) / 2**20), round(torch.cuda.max_memory_reserved() / 2**20)]
                row["full_ms"] = med(lambda: m(img), 5 if key in ("page1080", "x8") else 3)
            row["lines"] = len(out.texts); texts[(key, tag)] = list(out.texts)
        except torch.OutOfMemoryError as e:
            row["error"] = "OOM: " + str(e)[:120]
        print("ROW", json.dumps(row), flush=True)
        gc.collect(); torch.cuda.empty_cache()
    got = {t: texts[(key, t)] for t in ("strips", "s128", "full") if (key, t) in texts}
    print("CMP", ref, mode, dtype, key, "texts equal", len({json.dumps(v) for v in got.values()}) == 1, sorted(got), flush=True)
