"""Locate antialias data-path differences: fp32 positions of one failing case; fp16 1-D resizes vs numpy variants of
ATen's interpolate_aa_single_dim accumulation (exact weights from torch_resize's table)."""
import numpy as np
import torch
import torch.nn.functional as F

from fastforks.kernels import torch_resize as tr

f32, f16 = np.float32, np.float16
dev = torch.device("cuda")
torch.manual_seed(0)
with torch.inference_mode():
    for shape, size in (((1, 3, 210, 459), (46, 195)), ((1, 1, 210, 459), (46, 195)), ((1, 1, 1, 459), (1, 195)),
                        ((1, 1, 210, 1), (46, 1))):
        x = torch.rand(shape, device=dev)
        a, b = tr.antialias(x, size), F.interpolate(x, size, mode="bilinear", align_corners=False, antialias=True)
        d = torch.nonzero(a != b)
        print("f32", shape, size, "n", len(d), "rows", d[:, 2].unique().tolist()[:10], "cols", d[:, 3].unique().tolist()[:10])

    def variants(v, w):
        out = {}
        acc = f32(f16(f32(v[0]) * w[0]))
        for j in range(1, len(w)):
            acc = f32(acc + f32(f16(f32(v[j]) * w[j])))
        out["half prod, f32 add"] = acc
        acc = f32(f32(v[0]) * w[0])
        for j in range(1, len(w)):
            acc = f32(np.float64(v[j]) * np.float64(w[j]) + np.float64(acc))
        out["f32 fma"] = acc
        acc = f32(f32(v[0]) * w[0])
        for j in range(1, len(w)):
            acc = f32(acc + f32(f32(v[j]) * w[j]))
        out["f32 mul+add"] = acc
        acc = f16(f32(v[0]) * w[0])
        for j in range(1, len(w)):
            acc = f16(f32(acc) + f32(f16(f32(v[j]) * w[j])))
        out["all half"] = acc
        acc = f16(f32(v[0]) * w[0])
        for j in range(1, len(w)):
            acc = f16(f32(np.float64(v[j]) * np.float64(w[j]) + np.float64(acc)))
        out["half fma acc"] = acc
        return out

    eye = torch.eye(459, device=dev).view(1, 1, 459, 459)
    ref = F.interpolate(eye, (459, 195), mode="bilinear", align_corners=False, antialias=True)[0, 0, :, 163]
    w, span, _ = tr._table(459, 195, torch.float32, dev)
    s, k = span[163].tolist()
    print("col 163 span", s, k, "ours", w[163, :k].tolist(), "aten", ref[s - 1 : s + k + 1].tolist(),
          "aten nonzero", torch.nonzero(ref).flatten().tolist())
    for n_in, n_out, dt in ((265, 532, torch.half), (60, 261, torch.half), (339, 580, torch.half),
                            (607, 265, torch.half), (100, 37, torch.half), (459, 195, torch.float32)):
        x = torch.rand((1, 1, 1, n_in), device=dev).to(dt)
        ref = F.interpolate(x, (1, n_out), mode="bilinear", align_corners=False, antialias=True)[0, 0, 0].cpu().numpy()
        mine = tr.antialias(x, (1, n_out))[0, 0, 0].cpu().numpy()
        w, span, _ = tr._table(n_in, n_out, dt, dev)
        w, span, xv = w.cpu().numpy(), span.cpu().numpy(), x[0, 0, 0].cpu().numpy()
        good = {}
        for o in range(n_out):
            s, k = span[o]
            for name, v in variants(xv[s : s + k], w[o, :k]).items():
                good[name] = good.get(name, 0) + int((f16(v) if dt == torch.half else f32(v)) == ref[o])
        print("f16 1d", n_in, "->", n_out, "ours ok", int((mine == ref).sum()), "of", n_out, good)
