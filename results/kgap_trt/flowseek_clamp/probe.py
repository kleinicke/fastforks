"""Which engines does cuDNN offer for conv -> add bias -> relu (fp16, half compute)? notes incl. runtime compilation."""
import logging

import torch

from fastforks.kernels import cudnn_hacc
from fastforks.kernels.cudnn_hacc import _backend as B

logging.basicConfig(level=logging.DEBUG)
dev = torch.device("cuda")
cudnn_hacc.load(dev)
inst = cudnn_hacc._instance()
x = torch.randn(1, 64, 270, 480, device=dev, dtype=torch.half).contiguous(memory_format=torch.channels_last)
w = torch.randn(64, 64, 3, 3, device=dev, dtype=torch.half).contiguous(memory_format=torch.channels_last)
y = [1, 64, 270, 480]
for relu in (None, 6):
    try:
        g = B.op_graph(inst.handle, x=(list(x.shape), list(x.stride())), w=(list(w.shape), list(w.stride())),
                       y=(y, cudnn_hacc._cl_stride(y)), padding=[1, 1], stride=[1, 1], dilation=[1, 1],
                       uids=(1, 2, 3), dgrad=False, cache=None, bias=(4, 5), relu=relu)
    except B.CudnnError as e:
        print("relu", relu, "graph error", e)
        continue
    for mode in (B.HEUR_A, B.HEUR_FALLBACK):
        try:
            cfgs = B.heuristics(g, mode)
        except B.CudnnError as e:
            print("relu", relu, "mode", mode, "heur error", e)
            continue
        out = []
        for c in cfgs:
            eng, notes = B.engine_info(c)
            try:
                B.plan(inst.handle, c)
                ok = "ok"
            except B.CudnnError as e:
                ok = f"ERR{e.status}"
            out.append((eng, tuple(notes), ok))
        print("relu", relu, "mode", mode, len(cfgs), out)
