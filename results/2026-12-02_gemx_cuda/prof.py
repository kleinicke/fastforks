import cProfile, pstats, numpy as np, torch
from PIL import Image
from fastforks import pose
img = np.asarray(Image.open("/home/florian/projects/experiments/017-fastforks-lib/fastforks/.venv/lib/python3.12/site-packages/skimage/data/camera.png").convert("RGB"))
m = pose.load("gem-x-body@1", mode="kernels", device="cuda", dtype="float16"); r = m._runner
x = torch.from_numpy(img).permute(2, 0, 1)[None].float().div(255).cuda(); b = torch.tensor([[0, 62, 335, 510.]]).cuda()
for _ in range(5): r(x, b)
pr = cProfile.Profile(); pr.enable()
for _ in range(30): r(x, b); torch.cuda.synchronize()
pr.disable(); pstats.Stats(pr).sort_stats("tottime").print_stats(14)
