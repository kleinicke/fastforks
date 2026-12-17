"""Wall time per stage of one GEM-X call (kernels mode, float16)."""
import sys, time, numpy as np, torch
from PIL import Image
from fastforks import pose
from fastforks.pose.models.gemx import host, model as gm, soma
mode, dtype = sys.argv[1], sys.argv[2]
img = np.asarray(Image.open("/home/florian/projects/experiments/017-fastforks-lib/fastforks/.venv/lib/python3.12/site-packages/skimage/data/camera.png").convert("RGB"))
boxes = np.array([[0, 62, 335, 510]], np.float32)
m = pose.load("gem-x-body@1", mode=mode, device="cuda", dtype=dtype)
acc = {}
def wrap(obj, name, label):
    f = getattr(obj, name)
    def g(*a, **k):
        torch.cuda.synchronize(); t = time.perf_counter()
        r = f(*a, **k); torch.cuda.synchronize()
        acc[label] = acc.get(label, 0) + (time.perf_counter() - t) * 1000
        return r
    setattr(obj, name, g)
wrap(host, "prepare", "host.prepare (crop)")
r = m._runner
wrap(r.pose, "network", "network (backbone+head)")
def wrapc(cls, label, name="__call__"):
    f = getattr(cls, name)
    def g(*a, **k):
        torch.cuda.synchronize(); t = time.perf_counter()
        r = f(*a, **k); torch.cuda.synchronize()
        acc[label] = acc.get(label, 0) + (time.perf_counter() - t) * 1000
        return r
    setattr(cls, name, g)
wrapc(soma.Body, "SOMA body total")
wrapc(type(r.body.fit), "  fit (identity -> rest, bind)")
soma_pose = sys.modules["fastforks.pose.models.gemx.soma_pose"]
f = soma.pose
def pw(*a, **k):
    t = time.perf_counter(); x = f(*a, **k); acc["  pose (numpy)"] = acc.get("  pose (numpy)", 0) + (time.perf_counter() - t) * 1000; return x
soma.pose = pw
fc = soma.correctives
def cw(*a, **k):
    torch.cuda.synchronize(); t = time.perf_counter(); x = fc(*a, **k); torch.cuda.synchronize(); acc["  correctives"] = acc.get("  correctives", 0) + (time.perf_counter() - t) * 1000; return x
soma.correctives = cw
for _ in range(5): m(img, boxes=boxes)
acc.clear()
N = 20
t = time.perf_counter()
for _ in range(N): m(img, boxes=boxes)
tot = (time.perf_counter() - t) * 1000 / N
for k, v in acc.items(): print(f"{k:45s} {v / N:7.2f} ms")
print(f"{'total':45s} {tot:7.2f} ms")
