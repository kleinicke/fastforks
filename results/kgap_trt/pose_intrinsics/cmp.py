import torch
h = torch.load("/home/florian/.cache/ff_r5_tmp/i194dbg/head.pt"); n = torch.load("/home/florian/.cache/ff_r5_tmp/i194dbg/new.pt")
for key in sorted({k[:2] for k in h}):
    names = sorted(h[(*key, 0)])
    eq = all(torch.equal(h[(*key, i)][k], n[(*key, i)][k]) for i in (0, 1) for k in names)
    rerun = max((h[(*key, 0)][k].double() - h[(*key, 1)][k].double()).abs().max().item() for k in names if h[(*key, 0)][k].is_floating_point())
    diff = max((h[(*key, i)][k].double() - n[(*key, i)][k].double()).abs().max().item() for i in (0, 1) for k in names if h[(*key, 0)][k].is_floating_point())
    print(*key, f"outputs={len(names)}", "bit-equal to HEAD" if eq else f"max diff vs HEAD {diff:.3g} (HEAD rerun noise {rerun:.3g})")
