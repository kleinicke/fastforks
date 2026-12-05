import importlib.util, statistics, time, sys
import numpy as np, torch
from fastforks.ocr import _runner as new
spec = importlib.util.spec_from_file_location("ro", "/home/florian/.cache/ff_r5_tmp/o76/runner_old.py")
old = importlib.util.module_from_spec(spec); spec.loader.exec_module(old)
rng = np.random.default_rng(0)
chars = [chr(0x4e00 + i) for i in range(18000)]
bad = 0
for t in range(300):
    B, T = int(rng.integers(1, 7)), int(rng.integers(1, 400))
    k = torch.from_numpy(rng.integers(0, int(rng.choice([2, 5, 18000])), (B, T)))
    p = torch.from_numpy(rng.random((B, T), dtype=np.float32))
    a, b = old.ctc_decode_best(p, k, chars), new.ctc_decode_best(p, k, chars)
    bad += a[0] != b[0] or not np.array_equal(a[1], b[1])
k = torch.from_numpy(rng.integers(0, 18000, (6, 240))); k[:, ::2] = 0; p = torch.from_numpy(rng.random((6, 240), dtype=np.float32))
def med(f):
    for _ in range(5): f()
    ts = []
    for _ in range(51):
        s = time.perf_counter(); f(); ts.append(time.perf_counter() - s)
    return statistics.median(ts) * 1e3
print("bad", bad, "old %.3f new %.3f ms per 6-line batch" % (med(lambda: old.ctc_decode_best(p, k, chars)), med(lambda: new.ctc_decode_best(p, k, chars))))
