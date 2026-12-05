"""cat_nhwc steps of v6 kernels programs with each source's producer (step index, op, uses). usage: cat_srcs.py REF..."""
import sys
import warnings

import fastforks

warnings.filterwarnings("ignore")
for ref in sys.argv[1:]:
    r = fastforks.load(ref, mode="kernels", device="cuda")._runner
    for part in ("det", "rec"):
        net = getattr(r, part)
        def wshape(ins: list[int], net=net) -> tuple:
            return tuple(getattr(net, net.bufs[ins[1]]).shape) if len(ins) > 1 and ins[1] in net.bufs else ()

        made = {outs[0]: (at, name, wshape(ins)) for at, (name, ins, _, outs) in enumerate(net.steps)}
        uses: dict[int, int] = {}
        for _, ins, _, _ in net.steps:
            for i in ins:
                uses[i] = uses.get(i, 0) + 1
        for at, (name, ins, attrs, _) in enumerate(net.steps):
            if name == "cat_nhwc":
                print(ref, part, at, attrs["shifts"], [(*made.get(i, (-1, "input", ())), uses.get(i)) for i in ins])
