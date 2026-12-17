"""Prototype: conv + bias + residual in one cuDNN graph vs the conv + bias plan and a separate fp16 add_.

Usage: resfuse_proto.py  (fixed shapes of the SD2 VAE / UNet resnets)
"""

import ctypes
import statistics
import sys

import torch

from fastforks.kernels import cudnn_hacc
from fastforks.kernels.cudnn_hacc import _backend as B

torch.manual_seed(0)
dev = torch.device("cuda")
cudnn_hacc.load(dev)
inst = cudnn_hacc._instance()
h = inst.handle
B.set_stream(h, torch.cuda.current_stream().cuda_stream)


def graph(x, w, y, res_virtual_float):
    k = y.shape[1]
    ys = (list(y.shape), list(y.stride()))
    xt = B._tensor(1, list(x.shape), list(x.stride()))
    v1 = B._tensor(5, *ys, virtual=True)
    v2 = B.Desc(B._TENSOR).ints(B._TENSOR_UID, [7])
    v2.enum(B._TENSOR_DATA_TYPE, B._T_DATA_TYPE, B._FLOAT if res_virtual_float else B._HALF)
    v2.ints(B._TENSOR_ALIGNMENT, [16]).ints(B._TENSOR_DIMS, ys[0]).ints(B._TENSOR_STRIDES, ys[1])
    v2.set(B._TENSOR_VIRTUAL, B._T_BOOLEAN, ctypes.c_bool(True)).finalize()
    bt = B._tensor(4, [1, k, 1, 1], [k, 1, k, k])
    rt = B._tensor(6, *ys)
    yt = B._tensor(3, *ys)
    add = B.Desc(B._POINTWISE).enum(B._PW_MODE, B._T_POINTWISE_MODE, B._PW_ADD)
    add.enum(B._PW_MATH_PREC, B._T_DATA_TYPE, B._FLOAT).finalize()
    a1 = B.Desc(B._OP_POINTWISE).desc(B._OPPW_DESC, add).desc(B._OPPW_X, v1).desc(B._OPPW_B, bt).desc(B._OPPW_Y, v2)
    a1.finalize()
    a2 = B.Desc(B._OP_POINTWISE).desc(B._OPPW_DESC, add).desc(B._OPPW_X, v2).desc(B._OPPW_B, rt).desc(B._OPPW_Y, yt)
    a2.finalize()
    wt, cd = B.conv_descs(w=(list(w.shape), list(w.stride())), padding=[1, 1], stride=[1, 1], dilation=[1, 1], uid=2)
    one, zero = ctypes.c_float(1.0), ctypes.c_float(0.0)
    op = B.Desc(B._OP_CONV_FWD).desc(B._FWD_DESC, cd).desc(B._FWD_X, xt).desc(B._FWD_W, wt).desc(B._FWD_Y, v1)
    op.set(B._FWD_ALPHA, B._T_FLOAT, one).set(B._FWD_BETA, B._T_FLOAT, zero)
    ops = [op.finalize(), a1, a2]
    g = B.Desc(B._OPERATIONGRAPH).set(B._GRAPH_HANDLE, B._T_HANDLE, h.ptr)
    B._lib().set(g.ptr, B._GRAPH_OPS, B._T_BACKEND_DESCRIPTOR, 3, (B._VP * 3)(*(o.ptr for o in ops)))
    g.keep += [h, *ops]
    return g.finalize()


def pack(ptrs, ws):
    uids = (B._I64 * 5)(1, 2, 3, 4, 6)
    vp = B.Desc(B._VARIANT_PACK)
    lib = B._lib()
    lib.set(vp.ptr, B._PACK_UIDS, B._T_INT64, 5, uids)
    lib.set(vp.ptr, B._PACK_POINTERS, B._T_VOID_PTR, 5, (B._VP * 5)(*ptrs))
    lib.set(vp.ptr, B._PACK_WORKSPACE, B._T_VOID_PTR, 1, ctypes.byref(B._VP(ws)))
    return vp


def timeit(fn, n=5, rounds=3):
    for _ in range(3):
        fn()
    meds = []
    for _ in range(rounds):
        ts = []
        for _ in range(n):
            s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            s.record()
            fn()
            e.record()
            torch.cuda.synchronize()
            ts.append(s.elapsed_time(e))
        meds.append(statistics.median(ts))
    return statistics.median(meds)


SHAPES = [  # (n, c, h, w, k)
    (1, 128, 512, 768, 128),
    (1, 256, 256, 384, 256),
    (1, 512, 128, 192, 512),
    (1, 320, 124, 186, 320),
    (1, 640, 62, 93, 640),
    (1, 1280, 31, 47, 1280),
]
cl = torch.channels_last
RTC = len(sys.argv) > 1
import time
for n, c, hh, ww, k in SHAPES:
    x = torch.randn(n, c, hh, ww, device=dev, dtype=torch.float16).contiguous(memory_format=cl) * 0.5
    w = (torch.randn(k, c, 3, 3, device=dev, dtype=torch.float16) / (3 * c**0.5)).contiguous(memory_format=cl)
    b = torch.randn(k, device=dev, dtype=torch.float16) * 0.1
    r = torch.randn(n, k, hh, ww, device=dev, dtype=torch.float16).contiguous(memory_format=cl)

    def ref():
        y = cudnn_hacc.conv_half_acc(x, w, b, [1, 1], [1, 1], [1, 1], fuse_bias=True)
        return y.add_(r)

    def conv_only():
        return cudnn_hacc.conv_half_acc(x, w, b, [1, 1], [1, 1], [1, 1], fuse_bias=True)

    yref = ref()
    t_ref, t_conv = timeit(ref), timeit(conv_only)
    out = torch.empty_like(yref)
    for vf in (False, True):
        try:
            g = graph(x, w, out, vf)
        except B.CudnnError as e:
            print(f"{(c, hh, ww, k)} vf={vf}: graph failed {e}")
            continue
        got = None
        T0 = time.perf_counter()
        for limit in (1, 4, None):
            cfgs = B.heuristics(g, B.HEUR_A, limit) if limit else B.heuristics(g, B.HEUR_A)
            for cfg in cfgs:
                eng, notes = B.engine_info(cfg)
                if eng in (0, 8, 28) or (B.RUNTIME_COMPILATION in notes and not RTC):
                    continue
                try:
                    p, wsb = B.plan(h, cfg)
                except B.CudnnError:
                    continue
                got = (p, wsb, eng, B.name(eng, B.knobs(cfg)))
                break
            if got:
                break
        if not got:
            allc = B.heuristics(g, B.HEUR_A)
            print(f"{(c, hh, ww, k)} vf={vf}: no plan; {len(allc)} cfgs", [B.engine_info(q) for q in allc][:12])
            continue
        p, wsb, eng, nm = got
        print('plan build', time.perf_counter() - T0, 's')
        wsbuf = torch.empty(max(wsb, 1), device=dev, dtype=torch.uint8)
        vp = pack((x.data_ptr(), w.data_ptr(), out.data_ptr(), b.data_ptr(), r.data_ptr()), wsbuf.data_ptr())

        def fused():
            B.execute(h, p, vp)

        fused()
        torch.cuda.synchronize()
        d = (out.float() - yref.float()).abs()
        t_f = timeit(fused)
        print(
            f"{(n, c, hh, ww, k)} vf={vf} {nm}: conv+bias {t_conv:.3f} conv+bias+add {t_ref:.3f} fused {t_f:.3f} ms"
            f" | max diff {d.max().item():.3e} mean {d.mean().item():.3e} |ref| {yref.float().abs().mean().item():.3f}"
        )
    sys.stdout.flush()
