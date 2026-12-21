"""Which numpy bilinear-matrix variant is bit-identical to torch's F.interpolate (CPU and CUDA conventions agree)?"""
import numpy as np, torch, torch.nn.functional as F
f = np.float32
def v64(n_in, n_out, ac):  # shared/mlx_bilinear._taps, geocalib host (align False)
    if ac: src = np.arange(n_out, dtype=np.float64) * ((n_in - 1) / (n_out - 1) if n_out > 1 else 0.0)
    else: src = np.maximum((np.arange(n_out, dtype=np.float64) + 0.5) * n_in / n_out - 0.5, 0.0)
    i0 = np.minimum(src.astype(np.int64), n_in - 1); i1 = np.minimum(i0 + 1, n_in - 1); w1 = (src - i0).astype(f)
    m = np.zeros((n_out, n_in), f); r = np.arange(n_out); np.add.at(m, (r, i0), f(1) - w1); np.add.at(m, (r, i1), w1); return m
def v32(n_in, n_out, ac):  # stablenormal / marigold_normals (False), omni_dc (True)
    if ac: src = np.arange(n_out, dtype=f) * (f(n_in - 1) / f(n_out - 1) if n_out > 1 else f(0))
    else: src = np.maximum((np.arange(n_out, dtype=f) + f(0.5)) * f(n_in / n_out) - f(0.5), f(0))
    i0 = np.minimum(src.astype(np.int64), n_in - 1); i1 = np.minimum(i0 + 1, n_in - 1); lam = (src - i0.astype(f)).astype(f)
    m = np.zeros((n_out, n_in), f); r = np.arange(n_out); np.add.at(m, (r, i0), f(1) - lam); np.add.at(m, (r, i1), lam); return m
def vfma(n_in, n_out, ac):  # float32 source index with torch's fused multiply-add (one rounding)
    if ac: return v32(n_in, n_out, ac)
    scale = np.float64(f(n_in) / f(n_out))
    src = np.maximum((np.arange(n_out, dtype=np.float64) + 0.5) * scale - 0.5, 0.0).astype(f)
    i0 = np.minimum(src.astype(np.int64), n_in - 1); i1 = np.minimum(i0 + 1, n_in - 1); lam = (src - i0.astype(f)).astype(f)
    m = np.zeros((n_out, n_in), f); r = np.arange(n_out); np.add.at(m, (r, i0), f(1) - lam); np.add.at(m, (r, i1), lam); return m
def ref(n_in, n_out, ac, dev):
    x = torch.eye(n_in, device=dev).view(n_in, 1, n_in, 1)
    return F.interpolate(x, size=(n_out, 1), mode="bilinear", align_corners=ac).view(n_in, n_out).T.cpu().numpy()
sizes = [(a, b) for a in (1, 2, 3, 7, 13, 37, 64, 97, 128, 255, 333, 518, 994, 1080, 1482) for b in (1, 3, 5, 14, 37, 64, 100, 224, 252, 480, 518, 640, 994, 1080, 1920)]
for dev in ["cpu"]:  # CUDA gives the same (checked once; GPU work only under the lock)
    for ac in (False, True):
        bad = {"v64": 0, "v32": 0, "vfma": 0}
        for a, b in sizes:
            r = ref(a, b, ac, dev)
            for name, fn in (("v64", v64), ("v32", v32), ("vfma", vfma)):
                bad[name] += int(not np.array_equal(fn(a, b, ac), r))
        print(dev, "align_corners", ac, "pairs", len(sizes), "not bit-identical:", bad)
