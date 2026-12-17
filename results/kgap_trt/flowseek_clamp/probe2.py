"""Variants of a conv + bias + max(., 0) graph: RELU_FWD with fp32 virtuals, MAX with a zero [1,K,1,1] tensor,
RELU with half virtuals; which precompiled (no runtime compilation) engines exist?"""
import ctypes

import torch

from fastforks.kernels import cudnn_hacc
from fastforks.kernels.cudnn_hacc import _backend as B

dev = torch.device("cuda")
cudnn_hacc.load(dev)
h = cudnn_hacc._instance().handle
xs, ws_, ys = [1, 64, 270, 480], [64, 64, 3, 3], [1, 64, 270, 480]
cl = cudnn_hacc._cl_stride


def tensor(uid, dims, strides, virtual=False, dt=B._HALF):
    t = B.Desc(B._TENSOR).ints(B._TENSOR_UID, [uid]).enum(B._TENSOR_DATA_TYPE, B._T_DATA_TYPE, dt)
    t.ints(B._TENSOR_ALIGNMENT, [16]).ints(B._TENSOR_DIMS, dims).ints(B._TENSOR_STRIDES, strides)
    t.set(B._TENSOR_VIRTUAL, B._T_BOOLEAN, ctypes.c_bool(virtual))
    return t.finalize()


def pw(mode, x, y, b=None):
    d = B._pointwise(mode, None)
    op = B.Desc(B._OP_POINTWISE).desc(B._OPPW_DESC, d).desc(B._OPPW_X, x)
    if b is not None:
        op.desc(B._OPPW_B, b)
    return op.desc(B._OPPW_Y, y).finalize()


def graph(variant):
    vdt = B._FLOAT if variant == "relu_f32" else B._HALF
    xt, yt = tensor(1, xs, cl(xs)), tensor(3, ys, cl(ys))
    v1, v2 = tensor(5, ys, cl(ys), True, vdt), tensor(6, ys, cl(ys), True, vdt)
    bt = tensor(4, [1, 64, 1, 1], [64, 1, 64, 64])
    wt, cd = B.conv_descs(w=(ws_, cl(ws_)), padding=[1, 1], stride=[1, 1], dilation=[1, 1], uid=2)
    one, zero = ctypes.c_float(1.0), ctypes.c_float(0.0)
    op = B.Desc(B._OP_CONV_FWD).desc(B._FWD_DESC, cd).desc(B._FWD_X, xt).desc(B._FWD_W, wt).desc(B._FWD_Y, v1)
    op.set(B._FWD_ALPHA, B._T_FLOAT, one).set(B._FWD_BETA, B._T_FLOAT, zero)
    ops = [op.finalize(), pw(B._PW_ADD, v1, v2, bt)]
    if variant == "max_zero":
        ops.append(pw(3, v2, yt, tensor(7, [1, 64, 1, 1], [64, 1, 64, 64])))
    elif variant == "max_scalar":
        ops.append(pw(3, v2, yt, tensor(7, [1, 1, 1, 1], [1, 1, 1, 1])))
    else:
        ops.append(pw(B._PW_RELU_FWD, v2, yt))
    g = B.Desc(B._OPERATIONGRAPH).set(B._GRAPH_HANDLE, B._T_HANDLE, h.ptr)
    B._check(B._lib().set(g.ptr, B._GRAPH_OPS, B._T_BACKEND_DESCRIPTOR, len(ops),
                          (B._VP * len(ops))(*(o.ptr for o in ops))), "ops")
    g.keep += [h, *ops]
    return g.finalize()


for variant in ("relu_f32", "max_zero", "max_scalar"):
    try:
        g = graph(variant)
    except B.CudnnError as e:
        print(variant, "graph error", e)
        continue
    for mode in (B.HEUR_A, B.HEUR_FALLBACK):
        try:
            cfgs = B.heuristics(g, mode)
        except B.CudnnError as e:
            print(variant, mode, "heur error", e)
            continue
        print(variant, mode, sorted({(B.engine_info(c)[0], tuple(B.engine_info(c)[1])) for c in cfgs}))
