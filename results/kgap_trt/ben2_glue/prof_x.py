"""rescan/prof.py with EXTRA (comma-separated) libraries added to the card's `kernel_libs_on` (+ graph admission as
ab.py) and a census of the SDPA calls of the first call (q / k / v shapes, mask) printed before the profile.
usage: EXTRA=lib,... prof_x.py REF MODE H W [TOPN]"""
import os
import runpy
import sys
from collections import Counter

import torch.nn.functional as F

from fastforks._core import cards as _c
from fastforks._core import linux_graph_defaults as _g

_a = _g.allows
_g.allows = lambda m, c=None: c is not None or _a(m, c)
_o = _c.ModelCard.kernel_libs_on
extra = tuple(x for x in os.environ.get("EXTRA", "").split(",") if x)
_c.ModelCard.kernel_libs_on = lambda s, d: (*_o(s, d), *extra)
seen = Counter()
_sdpa = F.scaled_dot_product_attention


def sdpa(q, k, v, attn_mask=None, *a, **kw):
    seen[(tuple(q.shape), tuple(k.shape), str(q.dtype), None if attn_mask is None else tuple(attn_mask.shape),
          tuple(q.stride()))] += 1
    return _sdpa(q, k, v, attn_mask, *a, **kw)


F.scaled_dot_product_attention = sdpa
import torch  # noqa: E402

torch.nn.functional.scaled_dot_product_attention = sdpa
sys.argv = [sys.argv[0], *sys.argv[1:]]
_print = print
done = [False]


def hooked_print(*a, **kw):
    if not done[0]:
        done[0] = True
        for k, n in seen.items():
            _print(f"sdpa {n}x q{k[0]} k{k[1]} {k[2]} mask{k[3]} qstride{k[4]}")
    _print(*a, **kw)


import builtins  # noqa: E402

builtins.print = hooked_print
runpy.run_path("/home/florian/projects/experiments/017-fastforks-lib/wt-v031-clean/results/kgap_trt/rescan/prof.py",
               run_name="__main__")
