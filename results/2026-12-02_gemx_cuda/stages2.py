"""Wall time per stage of one GEM-X call after the merge (kernels, float16, 1 person)."""
import sys, time, numpy as np, torch
from PIL import Image
from fastforks import pose
from fastforks.pose.models.gemx import host, cuda
mode, dtype = sys.argv[1], sys.argv[2]
img = np.asarray(Image.open("/home/florian/projects/experiments/017-fastforks-lib/fastforks/.venv/lib/python3.12/site-packages/skimage/data/camera.png").convert("RGB"))
boxes = np.array([[0, 62, 335, 510]], np.float32)
m = pose.load("gem-x-body@1", mode=mode, device="cuda", dtype=dtype)
r = m._runner
acc = {}
def wrap(obj, name, label):
    f = getattr(obj, name)
    def g(*a, **k):
        torch.cuda.synchronize(); t = time.perf_counter()
        x = f(*a, **k); torch.cuda.synchronize()
        acc[label] = acc.get(label, 0) + (time.perf_counter() - t) * 1000
        return x
    setattr(obj, name, g)
wrap(cuda, "prepare", "crop")
wrap(host, "default_intrinsics", "intrinsics")
wrap(host, "translation", "translation")
wrap(host, "people", "people")
wrap(type(r.pose), "__call__", "network")
wrap(type(r.body), "__call__", "body")
x = torch.from_numpy(img).permute(2, 0, 1)[None].float().div(255).cuda()
b = torch.from_numpy(boxes).cuda()
for _ in range(5): r(x, b)
acc.clear(); N = 30
torch.cuda.synchronize(); t = time.perf_counter()
for _ in range(N): r(x, b)
torch.cuda.synchronize(); tot = (time.perf_counter() - t) * 1000 / N
print("total", round(tot, 2), {k: round(v / N, 2) for k, v in acc.items()})
