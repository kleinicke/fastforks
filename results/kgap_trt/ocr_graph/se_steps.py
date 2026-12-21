"""Print the ppocrv6 kernels program steps around each squeeze-excitation (hardsigmoid). usage: se_steps.py REF det|rec"""
import sys
import warnings

import fastforks

warnings.filterwarnings("ignore")
r = fastforks.load(sys.argv[1], mode="kernels", device="cuda")._runner
net = r.det if sys.argv[2] == "det" else r.rec
uses = {}
for _, ins, _, _ in net.steps:
    for i in ins:
        uses[i] = uses.get(i, 0) + 1
for at, (name, ins, attrs, outs) in enumerate(net.steps):
    if name == "hardsigmoid":
        for j in range(at - 4, at + 3):
            n, i, a, o = net.steps[j]
            shp = [tuple(getattr(net, net.bufs[k]).shape) if k in net.bufs else k for k in i]
            print(j, n, shp, {k: v for k, v in a.items() if k != "padding_algorithm"}, o, [uses.get(k) for k in o])
        print()
