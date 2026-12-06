"""torch_resize.resize_crop vs `scale(resize_crop(x, io), io)`: antialias weight tables (identity matrix, bilinear and
bicubic, float32) and the whole classification preprocessing over random image sizes and the card io settings."""
import torch
import torch.nn.functional as F

from fastforks.kernels import torch_resize as tr

dev = torch.device("cuda")
g = torch.Generator().manual_seed(3)
pairs = [(48, 91), (224, 256), (224, 235), (1080, 235), (1920, 417), (1080, 256), (640, 248), (4000, 384), (517, 320)]
pairs += [tuple(int(v) for v in torch.randint(2, 900, (2,), generator=g)) for _ in range(150)]
with torch.inference_mode():
    for mode in ("bilinear", "bicubic"):
        bad = 0
        for n_in, n_out in pairs:
            if tr._taps(tr._scale(n_in, n_out), cubic=mode == "bicubic") > tr._MAX_TAPS:
                continue
            eye = torch.eye(n_in, device=dev).view(1, 1, n_in, n_in)
            ref = F.interpolate(eye, (n_in, n_out), mode=mode, align_corners=False, antialias=True)[0, 0]
            w, span, taps = tr._table(n_in, n_out, torch.float32, dev, cubic=mode == "bicubic")
            mine = torch.zeros((n_in, n_out), device=dev)
            for o in range(n_out):
                a, k = span[o].tolist()
                mine[a : a + k, o] = w[o, :k]
            if not torch.equal(mine.view(torch.int32), ref.view(torch.int32)):
                bad += 1
                d = (mine - ref).abs()
                print("table", mode, n_in, n_out, "max", d.max().item(), "n", int((d > 0).sum()))
        print(mode, "tables differing", bad, "of", len(pairs))

    mean, std = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
    m_t, s_t = (torch.tensor(v, device=dev).view(1, 3, 1, 1) for v in (mean, std))
    bad = n = 0
    hws = [(224, 224), (1080, 1920), (480, 640), (333, 517), (2000, 1500), (37, 90)]
    hws += [tuple(int(v) for v in torch.randint(30, 1500, (2,), generator=g)) for _ in range(30)]
    for h, w in hws:
        for mode, resize, crop in (("bilinear", 256, 224), ("bicubic", 235, 224), ("bicubic", 248, 224),
                                   ("bicubic", 384, 384), ("bilinear", 232, 224), ("bicubic", 342, 299)):
            x = torch.rand((2, 3, h, w), device=dev, generator=None) * 1.2 - 0.1
            size = (resize, max(1, int(w * resize / h))) if h <= w else (max(1, int(h * resize / w)), resize)
            if size[0] < crop or size[1] < crop or size == (h, w):
                continue
            r = F.interpolate(x, size=size, mode=mode, antialias=True, align_corners=None)
            if mode == "bicubic":
                r = r.clamp(0, 1)
            top, left = round((size[0] - crop) / 2), round((size[1] - crop) / 2)
            r = r[..., top : top + crop, left : left + crop]
            for kind in ("norm", "255", "none"):
                ref = (r - m_t) / s_t if kind == "norm" else r * 255.0 if kind == "255" else r
                got = tr.resize_crop(x, size, (top, left, crop, crop), cubic=mode == "bicubic",
                                     mul=255.0 if kind == "255" else None, norm=(mean, std) if kind == "norm" else None)
                n += 1
                if got is None:
                    print("not taken", (h, w), size, mode)
                    continue
                if not torch.equal(got.view(torch.int32), ref.contiguous().view(torch.int32)):
                    bad += 1
                    d = (got - ref).abs()
                    print("MISMATCH", (h, w), size, mode, kind, "max", d.max().item(), "n", int((d > 0).sum()))
    print("resize_crop mismatches", bad, "of", n)
