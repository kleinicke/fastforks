"""ATen's antialias weights, read off the resize of an identity matrix along x, vs torch_resize's aa_table; float32 and float16 weight tables."""
import torch
import torch.nn.functional as F

from fastforks.kernels import torch_resize as tr

dev = torch.device("cuda")
g = torch.Generator().manual_seed(3)
pairs = [(48, 91), (320, 1080), (64, 37), (517, 320), (4096, 320), (1920, 320), (1080, 320), (1000, 317), (333, 320)]
pairs += [tuple(int(v) for v in torch.randint(2, 900, (2,), generator=g)) for _ in range(150)]
with torch.inference_mode():
    refs = {}
    for n_in, n_out in pairs:
        for dt in (torch.float32, torch.float16):
            eye = torch.eye(n_in, device=dev, dtype=dt).view(1, 1, n_in, n_in)
            refs[n_in, n_out, dt] = F.interpolate(eye, (n_in, n_out), mode="bilinear", align_corners=False,
                                                  antialias=True)[0, 0].float()
    for mode in range(1):
        bad = 0
        for (n_in, n_out, dt), ref in refs.items():
            w, span, taps = tr._table(n_in, n_out, dt, dev)
            mine = torch.zeros((n_in, n_out), device=dev)
            for o in range(n_out):
                a, k = span[o].tolist()
                mine[a : a + k, o] = w[o, :k]
            bad += int((mine != ref).any())
        print("tables differing", bad, "of", len(refs))
