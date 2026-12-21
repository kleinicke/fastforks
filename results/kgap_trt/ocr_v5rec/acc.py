"""Recogniser argmax positions and detector map vs float32 portable, 1080x1920 text_page (OLD_MODEL as ab.py).
usage: acc.py REF"""
import importlib.util
import os
import sys
import warnings

import torch

if os.environ.get("OLD_MODEL"):
    name = "fastforks.ocr.models.ppocrv5.model"
    spec = importlib.util.spec_from_file_location(name, os.environ["OLD_MODEL"])
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
import fastforks
from fastforks.ocr import _runner as R
from fastforks.ocr._api import text_page

warnings.filterwarnings("ignore")
ref = sys.argv[1]
img = torch.from_numpy(text_page(1080, 1920)).permute(2, 0, 1).cuda()[None].contiguous()
m = fastforks.load(ref, mode="kernels", device="cuda")
f32 = fastforks.load(ref, mode="portable", device="cuda", dtype="float32")
r, r32 = m._runner, f32._runner
with torch.inference_mode():
    bgr = r._levels(img)
    page = R.det_input(bgr)
    pred = r._detect(page).float()
    pred32 = r32._detect(page.float()).float()
    p = r.ctx.params
    quads = R.text_boxes(pred, tuple(bgr.shape[-2:]), box_threshold=p.box_threshold, unclip_ratio=p.unclip_ratio,
                         max_candidates=r.max_candidates, labels=r._labels)
    batches = [x for _, x in R.rec_batches(R.line_crops(bgr, quads, r._crop_quads), 6, r._rec_lines)]
    a = [r._page_recogniser(page)(x).float() for x in batches]
    b = [r32._recognise(x.float()).float() for x in batches]
    diff = sum((x.argmax(-1) != y.argmax(-1)).sum().item() for x, y in zip(a, b))
    tot = sum(x.shape[0] * x.shape[1] for x in a)
    print(f"{ref} {'before' if os.environ.get('OLD_MODEL') else 'after'}: rec argmax diffs vs fp32 {diff}/{tot}, "
          f"rec max|dprob| {max((x - y).abs().max().item() for x, y in zip(a, b)):.4f}, det max|d| "
          f"{(pred - pred32).abs().max().item():.4f} mean|d| {(pred - pred32).abs().mean().item():.2e}, "
          f"texts == fp32 {m(img)[0].texts == f32(img)[0].texts}")
