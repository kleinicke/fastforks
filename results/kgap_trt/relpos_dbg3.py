import gc, torch, fastforks.classification as c
out = open("/home/florian/.cache/ff_r5_tmp/tmp_rp/d3.txt", "w")
m = c.load("coatnet_rmlp_2_rw_384.sw_in12k_ft_in1k", mode="kernels", device="cuda")
t = next(o for o in gc.get_objects() if isinstance(o, torch.Tensor) and o.is_cuda and o.dtype == torch.float32 and o.dim() == 4 and o.shape[-1] == 576)
for r in gc.get_referrers(t)[:6]:
    d = r if isinstance(r, dict) else None
    print(type(r).__name__, (list(r.keys())[:4] if d else str(r)[:120]), file=out)
    for r2 in gc.get_referrers(r)[:3]:
        print("   <-", type(r2).__name__, getattr(r2, "__class__", None), str(r2)[:100].replace("\n", " "), file=out)
out.flush()
