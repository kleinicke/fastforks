"""fp16 overflow sweep (CUDA): table.jpg at 1x/1.5x/2x/4x/6x/8x and a white page with the table, fp16 vs fp32.

usage: fp16_sweep.py REF MODE OUT.jsonl
Per input: text lines, texts, detector map NaN/inf/max, recogniser NaN/inf; portable also hooks every detector and
recogniser module for the largest finite |activation| and any non-finite output (fp16 headroom).
"""
import json, subprocess, sys, time, traceback
import numpy as np, torch, fastforks
from PIL import Image

ref, mode, out_path = sys.argv[1:4]
SRC = "/home/florian/projects/experiments/017-fastforks-lib/upstream/PaddleOCR/tests/test_files/table.jpg"
commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip() + "+wt"
base = Image.open(SRC).convert("RGB")
inputs = {}
for s in (1, 1.5, 2, 4, 6, 8):
    im = base if s == 1 else base.resize((round(base.width * s), round(base.height * s)), Image.BICUBIC)
    inputs[f"x{s}"] = np.asarray(im)
page = Image.new("RGB", (2828, 4000), (255, 255, 255))
page.paste(base.resize((base.width * 2, base.height * 2), Image.BICUBIC), (300, 400))
inputs["white_page_2828x4000"] = np.asarray(page)
big = Image.new("RGB", (4000, 4000), (255, 255, 255))
big.paste(base.resize((base.width * 4, base.height * 4), Image.BICUBIC), (500, 1500))
inputs["white_page_4000x4000"] = np.asarray(big)
import os
if os.environ.get("SWEEP_INPUTS"):
    inputs = {k: inputs[k] for k in os.environ["SWEEP_INPUTS"].split(",")}
NOHOOK = os.environ.get("NOHOOK") == "1"
if mode == "compiled":  # every size recompiles: the golden size and the largest page only
    inputs = {k: inputs[k] for k in ("x1", "white_page_4000x4000")}


def stats(t: torch.Tensor) -> dict:
    t = t.detach().float()
    fin = torch.isfinite(t)
    return {"nan": int(torch.isnan(t).sum()), "inf": int(torch.isinf(t).sum()),
            "max": round(float(t[fin].abs().max()), 4) if fin.any() else None}


rows = []
for dtype in os.environ.get("SWEEP_DTYPES", "float16,float32").split(","):
    try:
        m = fastforks.load(ref, mode="portable" if mode == "compiled" else mode, device="cuda", dtype=dtype)
        if mode == "compiled":
            m.compile()
    except Exception as e:  # noqa: BLE001
        rows.append({"ref": ref, "mode": mode, "dtype": dtype, "error": f"load: {type(e).__name__}: {e}"[:300]})
        continue
    r = m._runner
    rec_log, det_log, act = [], [], {"max": 0.0, "where": None, "nonfinite": []}
    det0, prec0 = r._detect, r._page_recogniser

    def det(x, det0=det0):
        y = det0(x); det_log.append(stats(y)); return y

    def prec(page, prec0=prec0):
        f = prec0(page)
        def g(x):
            y = f(x); rec_log.append(stats(y)); return y
        return g

    r._detect, r._page_recogniser = det, prec
    hooks = []
    if mode == "portable" and not NOHOOK:
        for net_name in ("det", "rec"):
            for name, mod in getattr(r, net_name).named_modules():
                if list(mod.children()):
                    continue
                def hook(mod, inp, out, name=f"{net_name}.{name}"):
                    if not isinstance(out, torch.Tensor) or not out.is_floating_point():
                        return
                    v = float(out.detach().abs().amax())  # one temporary; inf/nan propagate
                    if v != v or v == float("inf"):
                        if len(act["nonfinite"]) < 5:
                            act["nonfinite"].append(name)
                    elif v > act["max"]:
                        act["max"], act["where"] = v, name
                hooks.append(mod.register_forward_hook(hook))
    for key, arr in inputs.items():
        rec_log.clear(); det_log.clear(); act.update(max=0.0, where=None, nonfinite=[])
        img = torch.from_numpy(arr).permute(2, 0, 1).contiguous().cuda()
        row = {"ref": ref, "mode": mode, "dtype": dtype, "input": key, "hw": list(arr.shape[:2]), "commit": commit,
               "gpu": torch.cuda.get_device_name(), "date": time.strftime("%Y-%m-%d")}
        try:
            torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats(); base_mb = torch.cuda.memory_allocated()
            with torch.inference_mode():
                out = m(img)
            torch.cuda.synchronize()
            row["peak_mb"] = [round((torch.cuda.max_memory_allocated() - base_mb) / 2**20), round(torch.cuda.max_memory_reserved() / 2**20)]
            row["hooks"] = mode == "portable" and not NOHOOK
            row.update(lines=len(out.texts), texts=list(out.texts), det=det_log[:], rec_nonfinite=sum(d["nan"] + d["inf"] for d in rec_log),
                       rec_max=max((d["max"] or 0) for d in rec_log) if rec_log else None)
            if mode == "portable" and not NOHOOK:
                row.update(act_max=round(act["max"], 2), act_max_at=act["where"], act_nonfinite=act["nonfinite"])
        except Exception as e:  # noqa: BLE001
            row["error"] = f"{type(e).__name__}: {e}"[:300]
            row["hooks"] = mode == "portable" and not NOHOOK
            traceback.print_exc()
        rows.append(row)
        print("ROW", json.dumps({k: v for k, v in row.items() if k != "texts"}), flush=True)
    for h in hooks:
        h.remove()
    del m, r; torch.cuda.empty_cache()
with open(out_path, "a") as f:
    for row in rows:
        f.write(json.dumps(row) + "\n")
