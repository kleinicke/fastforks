"""Exhaustive check of sigmoid variants over every fp16 value vs torch.sigmoid (fp16 CUDA)."""
import torch
from fastforks.kernels import mask_up
x = torch.arange(65536, dtype=torch.int32).to(torch.int16).view(torch.float16).cuda()
ref = torch.sigmoid(x)
lib = mask_up.load(x.device)
for mode in (1,):
    out = torch.empty_like(x)
    lib.launch("sig_test", (256, 1, 1), (256, 1, 1), x, out, 65536)
    torch.cuda.synchronize()
    same = (out.view(torch.int16) == ref.view(torch.int16)) | (out.isnan() & ref.isnan())
    bad = (~same).nonzero().flatten()
    print(f"sigmoid mode {mode}: differing {bad.numel()}", [(float(x[i]), float(out[i]), float(ref[i])) for i in bad[:6].tolist()])
