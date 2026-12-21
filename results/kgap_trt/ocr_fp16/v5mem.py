"""Where v5-server portable fp32 det peaks at a 2828x4000 page: per leaf module, transient peak and output size.

usage: v5mem.py REF DTYPE
"""
import sys, gc, json
import numpy as np, torch, fastforks
from PIL import Image
ref, dtype = sys.argv[1:3]
SRC = "/home/florian/projects/experiments/017-fastforks-lib/upstream/PaddleOCR/tests/test_files/table.jpg"
base = Image.open(SRC).convert("RGB")
page = Image.new("RGB", (2828, 4000), (255, 255, 255)); page.paste(base.resize((base.width * 2, base.height * 2), Image.BICUBIC), (300, 400))
img = torch.from_numpy(np.asarray(page).copy()).permute(2, 0, 1).contiguous().cuda()
m = fastforks.load(ref, mode="portable", device="cuda", dtype=dtype); r = m._runner
print("cudnn.benchmark", torch.backends.cudnn.benchmark, "allow_tf32", torch.backends.cudnn.allow_tf32)
rows, state = [], {}
def pre(mod, inp, name):
    torch.cuda.synchronize(); state[name] = torch.cuda.memory_allocated(); torch.cuda.reset_peak_memory_stats()
def post(mod, inp, out, name):
    torch.cuda.synchronize()
    o = out.numel() * out.element_size() if isinstance(out, torch.Tensor) else 0
    rows.append((name, type(mod).__name__, round((torch.cuda.max_memory_allocated() - state[name]) / 2**20), round(o / 2**20),
                 round(torch.cuda.memory_allocated() / 2**20), list(out.shape) if isinstance(out, torch.Tensor) else None))
for name, mod in r.det.named_modules():
    if list(mod.children()):
        continue
    mod.register_forward_pre_hook(lambda mo, i, n=name: pre(mo, i, n))
    mod.register_forward_hook(lambda mo, i, o, n=name: post(mo, i, o, n))
with torch.inference_mode():
    out = m(img)
print("lines", len(out.texts))
print("top transient (module peak over its input state, MB):")
for row in sorted(rows, key=lambda x: -x[2])[:15]: print("  ", row)
print("max live allocated during det (MB):", max(r[4] for r in rows))
