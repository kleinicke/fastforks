"""O82: old (base commit) vs new boxes_from_rows on dumped pages + batched offset_rounds vs the old per-path
offset_round on random paths (convex, concave, collinear, repeated points, small/large deltas): bitwise, CPU times."""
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
    for thr, r in ((0.0, ur), (0.9, ur), (0.0, 0.5), (0.0, 3.0)):
        bad += not same(old.boxes_from_rows(pn, comps, size, box_thresh=thr, unclip_ratio=r, max_candidates=mc),
                        new.boxes_from_rows(pn, comps, size, box_thresh=thr, unclip_ratio=r, max_candidates=mc))
    print(ref, hw, len(comps), "equal" if ok else "DIFF", "boxes %.3f -> %.3f" % (med(lambda: run(old)), med(lambda: run(new))), flush=True)
rng = np.random.default_rng(2)
nodd = 0
for trial in range(20000):
    paths, ds = [], []
    for _ in range(int(rng.integers(1, 30))):
        kind = trial % 5
        s = int(rng.choice([2, 5, 50, 2000]))
        if kind == 0:  # random small polygons (concave, self-crossing, repeats)
            pts = rng.integers(0, s, (int(rng.integers(1, 7)), 2))
        else:  # truncated rotated rectangles, like the boxes
            c = rng.uniform(0, 2000, 2); a = rng.uniform(0, np.pi); L = rng.uniform(0.2, s, 2)
            u, v = np.array([np.cos(a), np.sin(a)]) * L[0], np.array([-np.sin(a), np.cos(a)]) * L[1]
            pts = np.array([c, c + u, c + u + v, c + v], np.float32).astype(np.int64)
            if kind == 1: pts = pts[::-1]
        paths.append([tuple(map(int, p)) for p in pts])
        ds.append(float(rng.choice([rng.uniform(0.3, 3), rng.uniform(3, 200)])))
    ref = [old.offset_round(p, d) for p, d in zip(paths, ds)]
    got = new.offset_rounds(paths, ds)
    if ref != got or any(type(v) is not int for g in got for pt in g for v in pt):
        bad += 1; print("offset DIFF", trial, flush=True)
print("bad", bad)
p0 = [d for d in data][0]
