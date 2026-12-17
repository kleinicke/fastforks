"""cudnn_hacc conv vs conv + bias plan: engine and error vs fp32 per channel count (1x1 and 3x3, 320 x 480)."""
import torch, torch.nn.functional as F
from fastforks.kernels import cudnn_hacc
from fastforks._core.half import fp16_accumulate
cudnn_hacc.load(torch.device("cuda"))
inst = cudnn_hacc._instance()
torch.manual_seed(0)
for k in (1, 3):
    for cin, cout in ((64, 1), (64, 2), (64, 3), (64, 4), (64, 8), (64, 16), (64, 64), (3, 64), (4, 64), (8, 64), (16, 64), (32, 1), (128, 1)):
        x = (torch.randn(1, cin, 320, 480, device="cuda") * 2).half().contiguous(memory_format=torch.channels_last)
        w = (torch.randn(cout, cin, k, k, device="cuda") / (cin * k * k) ** 0.5 * 4).half().contiguous(memory_format=torch.channels_last)
        b = (torch.randn(cout, device="cuda") * 20).half()
        ref = F.conv2d(x.float(), w.float(), b.float(), padding=k // 2)
        out = {}
        for fuse in (False, True):
            y = cudnn_hacc.conv_half_acc(x, w, b, (k // 2,) * 2, (1, 1), (1, 1), fuse_bias=fuse)
            e = (y.float() - ref).abs()
            plan = list(inst._plans.values())[-1]
            out[fuse] = (getattr(plan, "engine", None), getattr(plan, "bias", None), float(e.max()), float(e.mean()))
        flag = " <-- worse" if out[True][3] > 1.3 * out[False][3] else ""
        print(f"k{k} {cin:4d}->{cout:3d} |ref| {float(ref.abs().max()):7.2f} plain eng {out[False][0]} max {out[False][2]:.4g} mean {out[False][3]:.3g} | fused eng {out[True][0]} bias {out[True][1]} max {out[True][2]:.4g} mean {out[True][3]:.3g}{flag}", flush=True)
