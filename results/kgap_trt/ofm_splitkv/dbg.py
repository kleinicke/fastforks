import sys
sys.argv = ["x"]
import torch, torch.nn.functional as F
exec(open("/home/florian/projects/experiments/017-fastforks-lib/wt-v031-clean/results/kgap_trt/ofm_splitkv/mb0.py").read().split("with torch.inference_mode")[0])
q, k, v, keep = make(2880)
s, c = 2, 1440
ks = k[0].unflatten(1, (s, c)).transpose(0, 1); vs = v[0].unflatten(1, (s, c)).transpose(0, 1)
bias = torch.zeros(keep.shape, device=dev, dtype=q.dtype).masked_fill_(keep.logical_not(), float("-inf"))
bs = bias[0, 0].unflatten(1, (s, c)).transpose(0, 1)[:, None]
o, lse = torch.ops.aten._scaled_dot_product_efficient_attention(q.expand(s, -1, -1, -1), ks, vs, bs.expand(-1, H, -1, -1), True)[:2]
for i in range(s):
    r = F.scaled_dot_product_attention(q, k[:, :, i*c:(i+1)*c].contiguous(), v[:, :, i*c:(i+1)*c].contiguous(), attn_mask=keep[..., i*c:(i+1)*c])
    rows = keep[0, 0, :, i*c:(i+1)*c].any(-1)
    print("chunk", i, "out err (rows with keys)", (o[i:i+1][..., rows, :] - r[..., rows, :]).abs().max().item(), "nan", o[i].isnan().any().item())
o2, l2 = torch.ops.aten._scaled_dot_product_efficient_attention(q.expand(s, -1, -1, -1).contiguous(), ks.contiguous(), vs.contiguous(), bs.expand(-1, H, -1, -1).contiguous(), True)[:2]
print("views vs contiguous out", (o2 - o).abs().max().item(), "lse", (l2 - lse).abs().max().item())
print("ref NaN?", base(q, k, v, keep).isnan().any().item())
print("lse chunk0 rows0-4", lse[0, 0, :5].tolist()); print("lse chunk1 rows0-4", lse[1, 0, :5].tolist())
print("lse pad", lse[0, 0, 248:256].tolist())
out = split(q, k, v, keep, 2); ref = base(q, k, v, keep)
err = (out - ref).abs().amax(-1)[0]  # [H, Q]
print("rows with err > 1e-2:", (err.amax(0) > 1e-2).nonzero().flatten()[:20].tolist(), "count", (err.amax(0) > 1e-2).sum().item())
