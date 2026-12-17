"""Dump v5 kernels det map + rec logits for the speed page and a random rec batch: dump.py OUT [REF, default ppocrv5-server]"""
import sys, warnings, torch, fastforks
from fastforks.ocr import _runner as R
from fastforks.ocr._api import text_page
warnings.filterwarnings("ignore")
r = fastforks.load(sys.argv[2] if len(sys.argv) > 2 else "ppocrv5-server", mode="kernels", device="cuda")._runner
img = torch.from_numpy(text_page(1080, 1920)).permute(2, 0, 1).cuda()[None].contiguous()
g = torch.Generator(device="cuda").manual_seed(0)
xr = torch.rand(6, 3, 48, 2688, device="cuda", generator=g).half() * 2 - 1
with torch.inference_mode():
    page = R.det_input(r._levels(img))
    det = r._detect(page).clone()
    rec = r._recognise(xr).clone()
    rec2 = type(r).__mro__[1]._recognise(r, xr[:4, :, :, :1200].contiguous()).clone()
torch.save({"det": det.cpu(), "rec": rec.cpu(), "rec2": rec2.cpu()}, sys.argv[1])
print("saved", det.shape, rec.shape, rec2.shape)
