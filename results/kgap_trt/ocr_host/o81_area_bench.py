"""O81: old (base commit) vs new boxes_from_rows on dumped pages + area/length on random quads: bitwise, CPU times."""
import importlib.util, pickle, statistics, time
import numpy as np
from fastforks.ocr import _db as new
spec = importlib.util.spec_from_file_location("db_old", "/home/florian/.cache/ff_r5_tmp/o76/db_old.py")
old = importlib.util.module_from_spec(spec); spec.loader.exec_module(old)
data = pickle.load(open("/home/florian/.cache/ff_r5_tmp/o76/data.pkl", "rb"))
def med(f, n=41):
    for _ in range(5): f()
    ts = []
    for _ in range(n):
        t = time.perf_counter(); f(); ts.append(time.perf_counter() - t)
    return statistics.median(ts) * 1e3
def same(a, b):
    return all(np.array_equal(x, y) and x.dtype == y.dtype for x, y in zip(a, b))
bad = 0
for ref, hw, size, pn, comps, bt, ur, mc in data:
    run = lambda m: m.boxes_from_rows(pn, comps, size, box_thresh=bt, unclip_ratio=ur, max_candidates=mc)  # noqa
    ok = same(run(old), run(new)); bad += not ok
    for thr in (0.0, 0.9):  # also with every / few boxes kept
        bad += not same(old.boxes_from_rows(pn, comps, size, box_thresh=thr, unclip_ratio=ur, max_candidates=mc),
                        new.boxes_from_rows(pn, comps, size, box_thresh=thr, unclip_ratio=ur, max_candidates=mc))
    print(ref, hw, len(comps), "equal" if ok else "DIFF", "boxes %.3f -> %.3f" % (med(lambda: run(old)), med(lambda: run(new))), flush=True)
rng = np.random.default_rng(1)
for trial in range(20000):
    n = int(rng.integers(1, 30)); s = float(rng.choice([1, 10, 1000, 5000]))
    q = rng.uniform(-s, s, (n, 4, 2)).astype(np.float32)
    if trial % 3 == 0: q = np.round(q).astype(np.float32)
    if trial % 11 == 0: q[:, 1] = q[:, 0]
    a, l = new._area_length(q)
    ra = [old._contour_area(b) for b in q]; rl = [old._arc_length(b) for b in q]
    pa = [[(int(x), int(y)) for x, y in b] for b in q]
    pn = [[(x, y) for x, y in p] for p in q.astype(np.int64).tolist()]
    if a != ra or l != rl or pa != pn or any(type(v) is not int for p in pn for t in p for v in t):
        bad += 1; print("quad DIFF", trial)
print("bad", bad)
