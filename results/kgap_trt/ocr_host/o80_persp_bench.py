"""Old per-crop `perspective` vs batched `perspectives`: bitwise equal maps, times (CPU)."""
import importlib.util, pickle, statistics, time
import numpy as np
from fastforks.ocr import _crop as new, _db
spec = importlib.util.spec_from_file_location("crop_old", "/home/florian/.cache/ff_r5_tmp/o76/crop_old.py")
old = importlib.util.module_from_spec(spec); spec.loader.exec_module(old)
data = pickle.load(open("/home/florian/.cache/ff_r5_tmp/o76/data.pkl", "rb"))
def med(f, n=51):
    for _ in range(5): f()
    ts = []
    for _ in range(n):
        t = time.perf_counter(); f(); ts.append(time.perf_counter() - t)
    return statistics.median(ts) * 1e3
bad = 0
for ref, hw, size, pn, comps, bt, ur, mc in data:
    quads, _ = _db.boxes_from_rows(pn, comps, size, box_thresh=bt, unclip_ratio=ur, max_candidates=mc)
    src, sizes = new.crop_sources(quads.astype(np.int32))
    o = [old.perspective(p, *s) for p, s in zip(src, sizes)]
    n = new.perspectives(src, sizes)
    ok = o == n and all(type(v) is float for r in n for v in r)
    bad += not ok
    print(ref, hw, len(sizes), "equal" if ok else "DIFF", "%.3f -> %.3f ms" % (med(lambda: [old.perspective(p, *s) for p, s in zip(src, sizes)]), med(lambda: new.perspectives(src, sizes))), flush=True)
rng = np.random.default_rng(1)
skipped = 0
for trial in range(3000):  # random (rotated, skewed, degenerate-ish, huge / tiny) quads, sizes
    k = int(rng.integers(1, 30))
    src = rng.uniform(-50, 3000, (k, 4, 2)).astype(np.float32)
    if trial % 3 == 0:
        src = np.round(src)
    if trial % 7 == 0:
        src[:, 1] = src[:, 0] + rng.uniform(0, 1e-3, (k, 2)).astype(np.float32)
    sizes = [(int(a), int(b)) for a, b in rng.integers(1, 2000, (k, 2))]
    try:
        o = [old.perspective(p, *s) for p, s in zip(src, sizes)]
    except ZeroDivisionError:  # a zero pivot: the old code raises (no crop of real boxes has one)
        skipped += 1
        continue
    with np.errstate(all="ignore"):
        n = new.perspectives(src, sizes)
    if not all(np.array_equal(np.array(a), np.array(b), equal_nan=True) for a, b in zip(o, n)):
        bad += 1; print("random DIFF", trial)
print("empty", new.perspectives(np.zeros((0, 4, 2), np.float32), []))
print("skipped", skipped, "bad", bad)
