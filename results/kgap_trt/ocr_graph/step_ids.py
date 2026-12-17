"""Step names with input / output ids of a v6 kernels program. usage: step_ids.py REF det|rec FIRST LAST"""
import sys
import warnings

import fastforks

warnings.filterwarnings("ignore")
r = fastforks.load(sys.argv[1], mode="kernels", device="cuda")._runner
net = getattr(r, sys.argv[2])
for at, (name, ins, attrs, outs) in enumerate(net.steps[int(sys.argv[3]) : int(sys.argv[4])], int(sys.argv[3])):
    tag = {i: "B" for i in ins if i in net.bufs} | {i: "K" for i in ins if i in net.consts}
    print(at, name, [f"{i}{tag.get(i, '')}" for i in ins], outs)
