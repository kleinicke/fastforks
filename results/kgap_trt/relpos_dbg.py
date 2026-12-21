import torch, fastforks.classification as c
m = c.load("coatnet_rmlp_2_rw_384.sw_in12k_ft_in1k", mode="kernels", device="cuda")
fm = m._runner.net
print("REPORT", {k: v for k, v in fm.report.items() if "rel" in k or "fused" in k})
net = fm.net if hasattr(fm, "net") else fm
print("NETTYPE", type(net))
g = getattr(net, "graph", None)
src = str(g) if g is not None else ""
print("GRAPHLINES", len(src.splitlines()), [l for l in src.splitlines() if "rel_bias" in l or "rel_coords" in l][:4])
n = 0
for name, mod in net.named_modules():
    if "RelPos" in type(mod).__name__:
        n += 1; print("MOD", name, type(mod).__mro__[0].__name__, hasattr(mod, "rel_bias_cached"))
print("NMOD", n)
for name, b in net.named_buffers():
    if "rel_bias" in name: print("BUF", name, b.dtype, tuple(b.shape), b.device); break
print("HALF", next(net.parameters()).dtype, "ctxdtype", m._runner.ctx.dtype)
