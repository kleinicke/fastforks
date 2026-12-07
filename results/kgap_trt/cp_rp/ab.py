"""Cellpose-SAM block attention on `sam_attention.attend_rp` (`flash_hacc.attention_rp`) screen, kernels mode, eager.

    python ab.py H W

Variants: base (shipped: `cellpose_ops.aug_prep` + cuDNN SDPA at the augmented head dim 128), r32 / r16 (attend_rp,
fp32 / fp16 scores). Timed: the network on 16 tiles `[16, 3, 256, 256]` fp16, and the full call on the bench image.
Protocol: first call, 3 warm-ups, peak reset, median of 3 rounds x median of 5. Output diff vs base (flows of the
tiles; the full call's outputs).
"""

import json
import statistics
import sys
import time
import warnings

import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

sys.path.insert(0, "/home/florian/projects/experiments/017-fastforks-lib/wt-v031-clean/results/kgap_trt/layout_scan")
import fastforks
from fastforks._core import linux_graph_defaults as _g
from fastforks._core.bench import BenchSize, bench_inputs
from fastforks.detection.models.cellpose_sam import model as cm
from fastforks.kernels import cellpose_ops
from fastforks.kernels.dpt_fused import ACT_GELU
from fastforks.shared import sam_attention as sa
from xtree import flat

warnings.filterwarnings("ignore")
h, w = int(sys.argv[1]), int(sys.argv[2])
_g.allows = lambda m, c=None: False
ST = {"v": "base"}


def _block(self, blk, x, tables, rel):  # noqa: ANN001, ANN202
    b, hh, ww, c = x.shape
    a, m, k = blk.attn, blk.mlp, self.gemm
    t = x.reshape(b, hh * ww, c)
    qkv = F.linear(F.layer_norm(t, (c,), blk.norm1.weight, blk.norm1.bias, 1e-6), a.qkv.weight, a.qkv.bias)
    o = None
    if ST["v"] != "base":
        o = sa.attend_rp(qkv, cm.HEADS, rel, (hh, ww), fp16_scores=ST["v"] == "r16")
        assert o is not None
    if o is None:
        qa, ka, v = cellpose_ops.aug_prep(self.ops, qkv, cm.HEADS, *tables)
        with sdpa_kernel(SDPBackend.CUDNN_ATTENTION):
            o = F.scaled_dot_product_attention(qa, ka, v, scale=1.0)
        o = o.transpose(1, 2).reshape(b, hh * ww, c)
    t = k.gemm(o, a.proj.weight, a.proj.bias, res=t)
    y = F.layer_norm(t, (c,), blk.norm2.weight, blk.norm2.bias, 1e-6)
    hid = k.gemm(y, m.lin1.weight, m.lin1.bias, act=ACT_GELU)
    return k.gemm(hid, m.lin2.weight, m.lin2.bias, res=t, out=t).view(b, hh, ww, c)


def _forward(self, tiles):  # noqa: ANN001, ANN202
    x = self.model.embed(tiles).contiguous()
    for blk, tables, rel in zip(self.model.encoder.blocks, self.tables, self.model.rel, strict=True):
        x = _block(self, blk, x, tables, rel)
    return self.model.head(x)


cm.Kernels._forward = _forward


def timed(fn):  # noqa: ANN001, ANN202
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    o = fn()
    torch.cuda.synchronize()
    first = (time.perf_counter() - t0) * 1e3
    for _ in range(3):
        fn()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    rs = []
    for _ in range(3):
        ts = []
        for _ in range(5):
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            fn()
            torch.cuda.synchronize()
            ts.append((time.perf_counter() - t0) * 1e3)
        rs.append(statistics.median(ts))
    return o, {"ms": round(statistics.median(rs), 3), "first_ms": round(first, 1),
               "peak_alloc_mb": torch.cuda.max_memory_allocated() >> 20,
               "peak_reserved_mb": torch.cuda.max_memory_reserved() >> 20}


m = fastforks.load("cellpose-sam", mode="kernels", device="cuda")
run = m._runner  # noqa: SLF001
args, kw = bench_inputs(m, BenchSize(h, w))
torch.manual_seed(0)
tiles = torch.rand(16, 3, 256, 256, device="cuda").half()
base = {}
with torch.inference_mode():
    for v in ("base", "r32", "r16", "base", "r32", "r16"):
        ST["v"] = v
        row = {"var": v}
        for side, fn in (("net", lambda: run.net(tiles)), ("call", lambda: m(*args, **kw))):
            o, r = timed(fn)
            o = {k: t.float().clone() for k, t in flat(o).items()}
            base.setdefault(side, o)
            r["maxdiff"] = {k: float((o[k] - base[side][k]).abs().max()) for k in o
                            if k in base[side] and o[k].shape == base[side][k].shape and o[k].numel() and o[k].is_floating_point()}
            r["shapes_same"] = all(o[k].shape == base[side][k].shape for k in o if k in base[side])
            row[side] = r
        print(json.dumps(row), flush=True)
