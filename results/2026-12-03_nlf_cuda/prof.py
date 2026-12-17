"""Where the time of portable nlf-l goes (host cameras, sampling, network, decode, placement). usage: prof.py DTYPE PEOPLE"""
import sys, time, numpy as np, torch
import fastforks.pose as task
import fastforks.pose.models.nlf.model as M
import fastforks.pose.models.nlf.host as host
dt, n = sys.argv[1], int(sys.argv[2])
m = task.load("nlf-l", dtype=dt)
run = next(v for v in vars(m).values() if isinstance(v, M.Portable))
H, W = 360, 640
img = torch.rand(1, 3, H, W, device="cuda")
boxes = torch.tensor([[20 + 100 * i, 30, 120 + 100 * i, 330] for i in range(n)], dtype=torch.float32)
def t(f, k=7):
    for _ in range(3): f()
    torch.cuda.synchronize(); xs=[]
    for _ in range(k):
        a=time.perf_counter(); f(); torch.cuda.synchronize(); xs.append((time.perf_counter()-a)*1e3)
    return sorted(xs)[k//2]
with torch.inference_mode():
    cams = host.crop_cameras(boxes.numpy(), W, H)
    lv = M.pyramid(img)
    crops = M.sample(lv, cams).to(run.ctx.torch_dtype)
    print("total", t(lambda: run(img, boxes)))
    print("cameras", t(lambda: host.crop_cameras(boxes.numpy(), W, H)))
    print("pyramid", t(lambda: M.pyramid(img)))
    print("sample", t(lambda: M.sample(lv, cams)))
    print("net", t(lambda: run.net(crops)))
    print("decoded", t(lambda: run._decoded(crops)))
    got = run._decoded(crops).cpu().numpy()
    print("people", t(lambda: host.people(got[..., :2], got[..., 2:5], got[..., 5], cams, W, H)))
