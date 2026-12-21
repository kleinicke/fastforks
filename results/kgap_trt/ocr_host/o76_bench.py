"""Old vs new `_db` host DB steps on dumped pages: bitwise outputs and median times (CPU only)."""
import importlib.util
import pickle
import statistics
import sys
import time

import numpy as np

from fastforks.ocr import _db as new

spec = importlib.util.spec_from_file_location("db_old", "/home/florian/.cache/ff_r5_tmp/o76/db_old.py")
old = importlib.util.module_from_spec(spec)
spec.loader.exec_module(old)
data = pickle.load(open("/home/florian/.cache/ff_r5_tmp/o76/data.pkl", "rb"))


def med(f, n=31):
    for _ in range(5):
        f()
    ts = []
    for _ in range(n):
        t = time.perf_counter()
        f()
        ts.append(time.perf_counter() - t)
    return statistics.median(ts) * 1e3


def same(a, b):
    return all(np.array_equal(x, y) and x.dtype == y.dtype for x, y in zip(a, b))


bad = 0
for ref, hw, size, pn, comps, bt, ur, mc in data:
    run = lambda m: m.boxes_from_rows(pn, comps, size, box_thresh=bt, unclip_ratio=ur, max_candidates=mc)  # noqa
    ok = same(run(old), run(new))
    hulls = [old._component_hull(c) for c in comps]
    box, _ = old.mini_boxes(old.min_area_rect(hulls))
    grown = [old._union_hull(old.offset_round([(int(x), int(y)) for x, y in b], 2.0 + i % 7)) for i, b in enumerate(box)]
    ok_r = all(np.array_equal(old.min_area_rect(h), new.min_area_rect(h)) for h in (hulls, grown))
    bad += not (ok and ok_r)
    t = [med(lambda: run(old)), med(lambda: run(new)), med(lambda: old.min_area_rect(hulls)),
         med(lambda: new.min_area_rect(hulls)), med(lambda: old.min_area_rect(grown)), med(lambda: new.min_area_rect(grown))]
    print(ref, hw, len(comps), "equal" if ok and ok_r else "DIFF", "boxes %.3f -> %.3f | mar %.3f -> %.3f | grown %.3f -> %.3f" % tuple(t), flush=True)
# random hulls (incl. 1- and 2-point and collinear-dropping sets, ties)
rng = np.random.default_rng(0)
for trial in range(300):
    hs = []
    for _ in range(rng.integers(1, 40)):
        k = int(rng.integers(1, 60))
        s = int(rng.choice([3, 10, 100, 1000]))
        pts = [tuple(map(int, v)) for v in rng.integers(0, s, (k, 2))]
        hs.append(old.hull_order(pts))
    hs = [h for h in hs if h]
    if hs and not np.array_equal(old.min_area_rect(hs), new.min_area_rect(hs)):
        bad += 1
        print("random DIFF", trial)
# _hull and box_score on random inputs (boxes partly outside the map, fractional corners)
for trial in range(3000):
    k = int(rng.integers(1, 80)); sc = int(rng.choice([3, 10, 100, 2000]))
    pts = [tuple(map(int, v)) for v in rng.integers(-sc, sc, (k, 2))]
    if old._hull(pts) != new._hull(pts):
        bad += 1; print("hull DIFF", trial)
pred = rng.random((300, 400), dtype=np.float32)
for trial in range(3000):
    c = rng.uniform(-50, 450, 2); a = rng.uniform(0, np.pi); L = rng.uniform(0.5, 200, 2)
    u, v = np.array([np.cos(a), np.sin(a)]) * L[0], np.array([-np.sin(a), np.cos(a)]) * L[1]
    box = np.array([c, c + u, c + u + v, c + v], np.float32)
    if trial % 3 == 0:
        box = np.round(box).astype(np.float32)
    if old.box_score(pred, box) != new.box_score(pred, box):
        bad += 1; print("box_score DIFF", trial)
for trial in range(20000):  # axis-aligned rectangles (all corner orders), degenerate, off the map, fp16-valued maps
    pm = pred if trial % 2 else pred.astype(np.float16).astype(np.float32)
    x = np.sort(rng.uniform(-30, 430, 2)) if trial % 4 else np.sort(rng.integers(-30, 430, 2)).astype(float)
    y = np.sort(rng.uniform(-30, 330, 2)) if trial % 5 else np.repeat(rng.uniform(-30, 330), 2)
    if trial % 7 == 0:
        x = np.repeat(x[0], 2)
    box = np.array([[x[0], y[0]], [x[1], y[0]], [x[1], y[1]], [x[0], y[1]]], np.float32)
    box = np.roll(box, int(rng.integers(0, 4)), 0)
    if trial % 3 == 0:
        box = box[::-1].copy()
    if old.box_score(pm, box) != new.box_score(pm, box):
        bad += 1; print("rect box_score DIFF", trial, box.tolist())
# component hulls: random row spans (single pixels, single rows / columns, equal ends, wide and narrow)
for trial in range(20000):
    r = int(rng.integers(1, 40)); sc = int(rng.choice([1, 3, 20, 2000]))
    y = np.arange(r) + int(rng.integers(0, 500))
    a = rng.integers(0, sc, r) + (np.arange(r) * int(rng.integers(-3, 4)) if trial % 3 else 0)
    w = rng.integers(0, sc, r) if trial % 5 else np.zeros(r, np.int64)
    c = (y, a, a + w)
    if old._component_hull(c) != new._component_hull(c):
        bad += 1; print("comp hull DIFF", trial, c)
for ref, hw, size, pn, comps, bt, ur, mc in data:
    if [old._component_hull(c) for c in comps] != [new._component_hull(c) for c in comps]:
        bad += 1; print("comp hull DIFF page", ref, hw)
    print(ref, hw, "comp hulls %.3f -> %.3f" % (med(lambda: [old._component_hull(c) for c in comps]), med(lambda: [new._component_hull(c) for c in comps])))
print("bad", bad)
