"""Is the fp16 bilinear resample (align_corners) bit-equal to upstream's float32 resample cast to fp16? metric3d shapes."""
import torch, torch.nn.functional as F
torch.manual_seed(0)
for src, dst in [((77, 133), (88, 152)), ((44, 76), (88, 152)), ((88, 152), (154, 266))]:
    for fmt in (torch.channels_last, torch.contiguous_format):
        x = torch.randn(1, 128, *src, device="cuda").half().contiguous(memory_format=fmt)
        a = F.interpolate(x, dst, mode="bilinear", align_corners=True)
        b = F.interpolate(x.float(), dst, mode="bilinear", align_corners=True).half()
        d = (a.float() - b.float()).abs()
        print(src, dst, "cl" if fmt == torch.channels_last else "nchw", a.dtype, "equal", torch.equal(a, b),
              "n_diff", int((d > 0).sum()), "max", float(d.max()), flush=True)
