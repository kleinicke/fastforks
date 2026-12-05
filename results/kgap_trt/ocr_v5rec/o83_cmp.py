import sys, torch
a, b = torch.load(sys.argv[1]), torch.load(sys.argv[2])
for k in a: print(k, tuple(a[k].shape), "bitwise equal" if torch.equal(a[k], b[k]) else f"DIFF max {(a[k].float()-b[k].float()).abs().max()}")
