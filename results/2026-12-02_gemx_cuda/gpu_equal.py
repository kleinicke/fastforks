"""GPU crop and SOMA fit vs the NumPy code: crops must be identical, the fit within float noise."""
import numpy as np, torch
from PIL import Image
from fastforks.pose.models.gemx import cuda, host, soma_fit, soma_rig
w = "/home/florian/projects/data/pose/gemx"
rig = soma_rig.load(f"{w}/SOMA_neutral.npz", f"{w}/SOMA_template_rig.usda", f"{w}/SOMA_procedural_transforms.json")
dev = torch.device("cuda")
img = np.asarray(Image.open("/home/florian/projects/experiments/017-fastforks-lib/fastforks/.venv/lib/python3.12/site-packages/skimage/data/camera.png").convert("RGB"))
rng = np.random.default_rng(0)
boxes = host.square_boxes(np.array([[0, 62, 335, 510], [-40, -30, 200, 300], [300, 300, 600, 700], [100, 50, 140, 130]], np.float32))
a = host.prepare(img, boxes)
b = cuda.prepare(torch.from_numpy(img), boxes, dev).cpu().numpy()
print("crop max diff", np.abs(a - b).max())
f, g = soma_fit.Fitter(rig), cuda.GpuFitter(rig, dev)
ident = (rng.standard_normal((4, 128)) * 0.7).astype(np.float32)
p, q = f(ident), g(ident)
print("rest max diff m", np.abs(p.rest - q.rest.cpu().numpy()).max(), "bind max diff", np.abs(p.bind - q.bind).max())
