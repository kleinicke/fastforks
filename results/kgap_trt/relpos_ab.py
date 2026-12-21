import torch, timm
from fastforks._optimize import blocks
name = "coatnet_rmlp_2_rw_384.sw_in12k_ft_in1k"
m = timm.create_model(name, pretrained=False).eval().cuda().half()
x = torch.randn(1, 3, 384, 384, device="cuda", dtype=torch.half)
with torch.no_grad():
    ref = m(x)
    n = blocks.cache_relpos_bias(m)
    out = m(x); out2 = m(x)
    print("patched", n, "bit-identical", torch.equal(ref, out), torch.equal(ref, out2))
