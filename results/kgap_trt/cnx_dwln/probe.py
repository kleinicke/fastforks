"""LOG 209 probe: why the fused path is (not) taken per ref."""
import sys
import warnings

import torch

import fastforks
from fastforks._core import cards as _c
from fastforks._core import linux_graph_defaults as _g

warnings.filterwarnings("ignore")
_a = _g.allows
_g.allows = lambda m, c=None: c is not None or _a(m, c)
_o = _c.ModelCard.kernel_libs_on
_c.ModelCard.kernel_libs_on = lambda s, d: (*_o(s, d), "dw_conv")
for ref in sys.argv[1:]:
    m = fastforks.load(ref, mode="kernels", device="cuda")
    print(ref, type(m).__mro__[:4], {k: getattr(m, k).__class__.__name__ for k in ("net", "model", "_runner") if hasattr(m, k)})
    net = m._runner.net
    print(" report", {k: v for k, v in getattr(net, "report", {}).items() if "cnx" in k or "convnext" in k or "dw" in k})
    mods = list(net.modules())
    blks = [x for x in mods if hasattr(x, "conv_dw")]
    print(" blocks", len(blks), "w_rsc", sum("_w_rsc" in b._buffers for b in blks), "dw_ln", sum("_dw_ln" in b.__dict__ for b in blks))
    if blks:
        b = blks[0]
        print(" ", type(b), type(b.norm), type(b.norm).__mro__[:3], getattr(b.norm, "_fast_norm", None), b.conv_dw, b.norm.weight.dtype if getattr(b.norm, "weight", None) is not None else None, type(b).forward)
    del m
