"""numpy emulation of ATen's antialias weight computation (upsample.cuh _compute_weights_span / _compute_weights)
vs the weights F.interpolate applies (identity-matrix resize along x). Variants: xmc plain sub or fma."""
import numpy as np
import torch
import torch.nn.functional as F

f32 = np.float32
dev = torch.device("cuda")
g = torch.Generator().manual_seed(3)
pairs = [(48, 91), (320, 1080), (64, 37), (517, 320), (4096, 320), (1920, 320), (1080, 320), (1000, 317), (333, 320)]
pairs += [tuple(int(v) for v in torch.randint(2, 900, (2,), generator=g)) for _ in range(30)]


def emul(n_in, n_out, half, fma_xmc):
    scale = f32(f32(n_in) / f32(n_out))
    support = f32(float(scale)) if scale >= 1 else f32(1.0)
    invscale = f32(1.0 / float(scale)) if scale >= 1 else f32(1.0)
    out = np.zeros((n_in, n_out), np.float32)
    for i in range(n_out):
        cd = float(scale) * (i + 0.5)
        center = f32(cd)
        xmin = max(int(float(f32(center - support)) + 0.5), 0)
        xsize = min(int(float(f32(center + support)) + 0.5), n_in) - xmin
        xmc = f32(xmin - cd) if fma_xmc else f32(f32(xmin) - center)
        ws, total = [], f32(0)
        for j in range(xsize):
            x = f32(f32(f32(f32(j) + xmc) + f32(0.5)) * invscale)
            x = -x if x < 0 else x
            w = f32(1) - x if x < 1 else f32(0)
            w = f32(w)
            ws.append(np.float16(w) if half else w)
            total = f32(total + w)
        for j in range(xsize):
            v = ws[j]
            if total != 0:
                v = np.float16(f32(f32(v) / f32(np.float16(total)))) if half else f32(v / total)
            out[xmin + j, i] = f32(v)
    return out


with torch.inference_mode():
    res = {(h, m): 0 for h in (0, 1) for m in (0, 1)}
    for n_in, n_out in pairs:
        for half in (0, 1):
            dt = torch.float16 if half else torch.float32
            eye = torch.eye(n_in, device=dev, dtype=dt).view(1, 1, n_in, n_in)
            ref = F.interpolate(eye, (n_in, n_out), mode="bilinear", align_corners=False, antialias=True)[0, 0]
            ref = ref.float().cpu().numpy()
            for m in (0, 1):
                e = emul(n_in, n_out, half, m)
                if not np.array_equal(e, ref):
                    res[half, m] += 1
                    if m == 1:
                        d = np.argwhere(e != ref)[0]
                        print("diff", n_in, n_out, "half" if half else "f32", "at", d, e[tuple(d)], ref[tuple(d)])
    print("differing tables (half, fma_xmc):", res, "of", len(pairs), "each")
