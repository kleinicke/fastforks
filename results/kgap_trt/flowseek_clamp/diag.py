"""Why the blocks-only fvm path is not bit-equal on random weights at 131 x 150: rerun noise, then per-block diffs."""
import sys

import torch

sys.path.insert(0, "tests")
from test_flow_flowseek import _pair  # noqa: E402

from fastforks import flow  # noqa: E402
from fastforks._core.cards import ModelCard  # noqa: E402
from fastforks.flow.models.flowseek import model as fs  # noqa: E402
from fastforks.flow.models.flowseek.net import FlowSeek  # noqa: E402

torch.manual_seed(0)
sd = FlowSeek().state_dict()
sd |= {k.replace(".bn3.", ".downsample.1."): v for k, v in sd.items() if ".bn3." in k}
path = "/home/florian/.cache/ff_r5_tmp/tmp_fsdiag/random.pth"
torch.save(sd, path)
for h, w in ((131, 150), (128, 192), (384, 512)):
    a, b = (t.cuda() for t in _pair(h, w, batch=2))
    m0 = flow.load("flowseek-t", weights=path, mode="kernels", device="cuda", iters=2)
    want, want2 = m0(a, b).flow, m0(a, b).flow
    libs = ModelCard.kernel_libs_on
    ModelCard.kernel_libs_on = lambda card, device: (*libs(card, device), "fvm_conv")
    mh = fs._fvm_merge_head
    fs._fvm_merge_head = torch.nn.Sequential.forward
    m1 = flow.load("flowseek-t", weights=path, mode="kernels", device="cuda", iters=2)
    got = m1(a, b).flow
    print(h, w, "rerun", (want - want2).abs().max().item(), "blocks", (got - want).abs().max().item(), want.abs().mean().item())
    # per block: hook outputs
    outs = {}
    for name, mod in list(m0._runner.net.named_modules()):
        if type(mod).__name__ == "BasicBlock":
            mod.register_forward_hook(lambda m, i, o, name=name: outs.setdefault(name, []).append((i[0].clone(), o.clone())))
    m0(a, b)
    for name, ios in outs.items():
        x, y0 = ios[0]
        y1 = fs._fvm_block(dict(m0._runner.net.named_modules())[name], x)
        print(" ", name, tuple(x.shape), x.dtype, "min", x.min().item(), "maxdiff", (y1.float() - y0.float()).abs().max().item())
    ModelCard.kernel_libs_on = libs
    fs._fvm_merge_head = mh
