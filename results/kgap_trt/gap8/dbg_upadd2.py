import torch
from fastforks.kernels import halo_conv
from fastforks._optimize import cnn
CL = torch.channels_last
for special in ("none", "nan", "negzero"):
    c, h, w, scales = 32, 16, 24, (2, 1)
    a = torch.randn(1, c + 8, h, w, device="cuda").half().contiguous(memory_format=CL)[:, 8:]
    terms = [torch.randn(1, c, h // s, w // s, device="cuda").half().contiguous(memory_format=CL) for s in scales]
    if special == "nan":
        a[0, 0, 0, 0] = float("nan")
    if special == "negzero":
        a[0, 1, 0, 0] = -0.0
        for t in terms:
            t[0, 1, 0, 0] = -0.0
    v = a
    for t, s in zip(terms, scales):
        v = cnn.add_upsampled(v, t, s) if s > 1 else v + t
    for relu in (False, True):
        ref = torch.relu(v) if relu else v
        got = halo_conv.up_add(a, tuple(terms), scales, relu)
        bad = (got.view(torch.int16) != ref.view(torch.int16)).nonzero()
        print(special, relu, "nbad", len(bad), bad[:3].tolist(), [hex(got[tuple(b)].view(torch.int16).item() & 0xFFFF) + "/" + hex(ref[tuple(b)].view(torch.int16).item() & 0xFFFF) for b in bad[:3].tolist()])
