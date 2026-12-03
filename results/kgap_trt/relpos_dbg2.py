import torch, torch.nn.functional as F
out = open("/home/florian/.cache/ff_r5_tmp/tmp_rp/d2.txt", "w")
q = torch.randn(36, 8, 576, 32, device="cuda", dtype=torch.half)
def peak(mask):
    torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats(); b = torch.cuda.memory_allocated()
    F.scaled_dot_product_attention(q, q, q, attn_mask=mask); torch.cuda.synchronize()
    return (torch.cuda.max_memory_allocated() - b) / 2**20
base = torch.randn(1, 8, 576, 576, device="cuda", dtype=torch.half)
print("contig 4D", peak(base), file=out)
print("computed", peak(base + 0), file=out)
print("3D", peak(base[0]), file=out)
print("clone", peak(base.clone()), file=out)
out.flush()
