"""vol_norm.residual_layer_norm_ vs PyTorch (x.addcmul_(gamma, branch); layer_norm(x fp32).half()) on the
nnfoundation-vit residual shape (13824 x 1056 and a 2048-wide case); median of 5 x 10 calls. With a branch the FP16
result is written over the branch (checked)."""
import statistics

import torch
import torch.nn.functional as F

from fastforks.kernels import vol_norm

torch.manual_seed(0)


def bench(f):
    for _ in range(3):
        f()
    meds = []
    for _ in range(5):
        torch.cuda.synchronize()
        s, e = torch.cuda.Event(True), torch.cuda.Event(True)
        s.record()
        for _ in range(10):
            f()
        e.record()
        torch.cuda.synchronize()
        meds.append(s.elapsed_time(e) / 10)
    return statistics.median(meds)


with torch.inference_mode():
    for n, c, with_branch in ((13824, 1056, True), (13824, 1056, False), (13824, 2048, True)):
        x0 = torch.randn(n, c, device="cuda") * 3 + 0.5
        br = (torch.randn(n, c, device="cuda") * 2).half()
        norm = torch.nn.LayerNorm(c).cuda().half()
        norm.weight.copy_(torch.rand(c) + 0.5)
        norm.bias.copy_(torch.randn(c) * 0.1)
        gamma = (torch.rand(c, device="cuda") * 0.2).half()
        xa, xb = x0.clone(), x0.clone()
        if with_branch:
            xa.addcmul_(gamma, br)
        ya = F.layer_norm(xa, (c,), norm.weight.float(), norm.bias.float(), norm.eps).half()
        bb = br.clone()
        yb = vol_norm.residual_layer_norm_(xb, bb if with_branch else None, gamma if with_branch else None, norm)
        assert (yb.data_ptr() == bb.data_ptr()) == with_branch
        dx = (xa - xb).abs().max().item()
        dy = (ya.float() - yb.float()).abs()
        neq = (ya != yb).float().mean().item()

        def torch_path(x=x0.clone()):
            if with_branch:
                x.addcmul_(gamma, br)
            return F.layer_norm(x, (c,), norm.weight.float(), norm.bias.float(), norm.eps).half()

        def fused(x=x0.clone(), b=br.clone()):  # b is overwritten by each call's output (timing only)
            return vol_norm.residual_layer_norm_(x, b if with_branch else None, gamma if with_branch else None, norm)

        print(f"{n}x{c} branch={with_branch}: residual max diff {dx:.1e}; y max diff {dy.max().item():.1e}, "
              f"differing {neq * 100:.3f} %; torch {bench(torch_path):.3f} ms, fused {bench(fused):.3f} ms", flush=True)
