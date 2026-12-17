"""First steps of a v6 kernels detector program (1080x1920 text_page): op, attrs, input/output shapes, channels-last flags
and GPU ms per step. usage: det_stem.py REF [N] [B,W] (B,W: recogniser on a random Bx3x48xW batch)"""
import sys
import warnings

import torch

import fastforks
import fastforks.ocr.models.ppocrv6.net as N
from fastforks.ocr._api import text_page

warnings.filterwarnings("ignore")
img = torch.from_numpy(text_page(1080, 1920)).permute(2, 0, 1).cuda()[None].contiguous()
r = fastforks.load(sys.argv[1], mode="kernels", device="cuda")._runner
net, count = r.det, int(sys.argv[2]) if len(sys.argv) > 2 else 16


def cl(t):
    return "CL" if t.dim() == 4 and t.is_contiguous(memory_format=torch.channels_last) and not t.is_contiguous() else (
        "C" if t.is_contiguous() else "S")


with torch.inference_mode():
    page = r._det_input(r._levels(img))
    if len(sys.argv) > 3:
        b, w = map(int, sys.argv[3].split(","))
        net, page = r.rec, torch.randn(b, 3, 48, w, device="cuda", dtype=torch.float16)
    for _ in range(3):
        net(page)
    env = {net.input_id: page.contiguous(memory_format=net.memory_format)}
    for k, v in net.bufs.items():
        env[k] = getattr(net, v)
    env.update(net.consts)
    torch.cuda.synchronize()
    for at, (name, ins, attrs, outs) in enumerate(net.steps[:count]):
        args = [env.get(i) for i in ins]
        f = N._OPS[name]
        e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        times = []
        for _ in range(5):
            e0.record()
            out = f(*args, **attrs)
            e1.record()
            torch.cuda.synchronize()
            times.append(e0.elapsed_time(e1))
        env[outs[0]] = out
        outl = out if isinstance(out, (list, tuple)) else [out]
        desc = [(tuple(a.shape), cl(a)) for a in args if torch.is_tensor(a)]
        small = {k: v for k, v in attrs.items() if not torch.is_tensor(v)}
        o = outl[0]
        print(f"{at:3d} {name:18s} {sorted(times)[2]:.3f} ms  in={desc} out={(tuple(o.shape), cl(o)) if torch.is_tensor(o) else type(o)} {small}")
