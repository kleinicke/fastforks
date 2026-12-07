"""det_cl: per projector conv, NCHW vs channels-last cuDNN output on the same captured input (bit-equal or not).
(the hooks stay registered, so every call of a ref logs its convs: the log keeps one row per conv / shape / outcome)

    python conv_diag.py H W REF...
"""

import json
import sys

import torch

import fastforks.detection.models.rfdetr.model as dm
from fastforks._core import linux_graph_defaults as lgd
from fastforks._core.bench import BenchSize, bench_inputs
from fastforks.detection import load
from fastforks.shared.rfdetr.net.models.backbone.projector import MultiScaleProjector

lgd.allows = lambda m, c=None: False
dm.channels_last_projector = lambda net: None
h, w = int(sys.argv[1]), int(sys.argv[2])
for ref in sys.argv[3:]:
    model = load(ref, mode="kernels", device="cuda")
    caps = []
    for m in model._runner.net.modules():
        if isinstance(m, MultiScaleProjector):
            for name, c in m.named_modules():
                if isinstance(c, torch.nn.Conv2d):
                    c.register_forward_pre_hook(lambda mod, i, name=name: caps.append((name, mod, i[0].detach().clone())))
    args, kw = bench_inputs(model, BenchSize(h, w))
    model(args[0], *args[1:], **kw)
    for name, conv, x in caps:
        with torch.no_grad():
            a = conv(x.contiguous())
            wcl = conv.weight.contiguous(memory_format=torch.channels_last)
            b = torch.nn.functional.conv2d(x.contiguous(memory_format=torch.channels_last), wcl, conv.bias, conv.stride, conv.padding, conv.dilation, conv.groups)
        print(json.dumps({"ref": ref, "conv": name, "x": list(x.shape), "w": list(conv.weight.shape), "stride": conv.stride,
                          "groups": conv.groups, "equal": bool(torch.equal(a, b)), "maxdiff": float((a.float() - b.float()).abs().amax())}), flush=True)
    del model
    torch.cuda.empty_cache()
