"""SAM 3.1 image: parity of fastforks `sam3.1@1` vs the native upstream (facebookresearch/sam3 0570b3a,
`build_sam3_image_model` + `Sam3Processor`, bf16 autocast as its README) and a quick COCO val2017 check vs SAM 3.

Cases as exp 007 `bench/quality_sam3.py` (seed 0): n_text images prompted with the name of their most frequent
category, n_box images with one GT box of it as a positive exemplar ("visual"). Every run stores packed masks + scores.
  cases   (007 venv):    python coco_eval.py cases [n_text=40] [n_box=16]
  up CKPT TAG (007 venv): python coco_eval.py up /path/sam3.pt up-sam3
  ff REF MODE TAG (017):  python coco_eval.py ff sam3.1@1 kernels ff-sam3.1-kernels
  compare (007 venv):     python coco_eval.py compare   -> coco_eval.json
"""

import datetime
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

HERE = Path(__file__).resolve().parent
RAW = HERE / "raw"
D = "/home/florian/projects/data/coco"
CASES = RAW / "cases.json"


def save(tag, rows, extra):
    arrs = {}
    for i, (masks, scores) in enumerate(rows):
        masks = np.asarray(masks, bool)
        arrs[f"m{i}"] = np.packbits(masks.reshape(len(masks), -1), axis=1) if len(masks) else np.zeros((0, 0), np.uint8)
        arrs[f"s{i}"] = np.asarray(scores, np.float32)
    np.savez_compressed(RAW / f"{tag}.npz", **arrs)
    (RAW / f"{tag}.json").write_text(json.dumps(extra, indent=1))


def load(tag, cases):
    z = np.load(RAW / f"{tag}.npz")
    out = []
    for i, c in enumerate(cases):
        h, w = c["hw"]
        p = z[f"m{i}"]
        m = np.unpackbits(p, axis=1)[:, : h * w].reshape(-1, h, w).astype(bool) if p.size else np.zeros((0, h, w), bool)
        out.append((m, z[f"s{i}"]))
    return out


def cases_cmd(n_text=40, n_box=16):
    from pycocotools.coco import COCO

    coco = COCO(f"{D}/annotations/instances_val2017.json")
    rng = np.random.RandomState(0)
    ids = sorted(coco.getImgIds())
    rng.shuffle(ids)
    out = []
    for i in ids:
        anns = [a for a in coco.loadAnns(coco.getAnnIds(imgIds=i, iscrowd=False)) if a["area"] > 1500]
        if not anns:
            continue
        cats = [a["category_id"] for a in anns]
        c = max(set(cats), key=cats.count)
        info = coco.loadImgs(i)[0]
        sel = [a["id"] for a in anns if a["category_id"] == c]
        out.append(dict(id=i, file=f"{D}/val2017/{info['file_name']}", hw=[info["height"], info["width"]],
                        prompt=coco.loadCats(c)[0]["name"], anns=sel, kind="text" if len(out) < n_text else "box",
                        box=coco.loadAnns(sel[0])[0]["bbox"]))
        if len(out) >= n_text + n_box:
            break
    RAW.mkdir(parents=True, exist_ok=True)
    CASES.write_text(json.dumps(out))


def run_up(ckpt, tag):
    sys.path.insert(0, "/home/florian/projects/experiments/007-meta-vision/repos/sam3")
    import sam3.model_builder as mb
    from sam3.model.sam3_image_processor import Sam3Processor

    cases = json.loads(CASES.read_text())
    m = mb.build_sam3_image_model(checkpoint_path=ckpt, load_from_HF=False)
    proc = Sam3Processor(m)
    rows = []
    for c in cases:
        im = Image.open(c["file"]).convert("RGB")
        with torch.autocast("cuda", dtype=torch.bfloat16):
            st = proc.set_image(im)
            if c["kind"] == "box":
                x, y, w, h = c["box"]
                W, H = im.size
                o = proc.add_geometric_prompt([(x + w / 2) / W, (y + h / 2) / H, w / W, h / H], True, st)
            else:
                o = proc.set_text_prompt(state=st, prompt=c["prompt"])
        rows.append((o["masks"][:, 0].cpu().numpy(), o["scores"].float().cpu().numpy()))
    save(tag, rows, dict(ckpt=ckpt, repo="facebookresearch/sam3@0570b3a", dtype="bf16 autocast", torch=torch.__version__))


def run_ff(ref, mode, tag):
    from fastforks import promptable_segmentation as ps

    cases = json.loads(CASES.read_text())
    model = ps.load(ref, mode=mode, device="cuda")
    rows = []
    for c in cases:
        im = np.array(Image.open(c["file"]).convert("RGB"))
        if c["kind"] == "box":
            x, y, w, h = c["box"]
            r = model(im, input_boxes=[x, y, x + w, y + h], input_boxes_labels=[1])
        else:
            r = model(im, text=c["prompt"])
        rows.append((r.masks.cpu().numpy(), r.scores.float().cpu().numpy()))
    torch.cuda.synchronize()
    save(tag, rows, dict(ref=ref, mode=mode, backend=str(model.backend), torch=torch.__version__))


def iou(a, b):
    u = (a | b).sum()
    return float((a & b).sum() / u) if u else 1.0


def compare_pair(ra, rb):
    (ma, _), (mb, _) = ra, rb
    if len(ma) == 0 and len(mb) == 0:
        return dict(sym=1.0, same_n=1, union=1.0)
    best = [max([iou(a, b) for b in mb], default=0.0) for a in ma] + [max([iou(a, b) for a in ma], default=0.0) for b in mb]
    h, w = (ma if len(ma) else mb).shape[1:]
    ua = ma.any(0) if len(ma) else np.zeros((h, w), bool)
    ub = mb.any(0) if len(mb) else np.zeros((h, w), bool)
    return dict(sym=float(np.mean(best)), same_n=int(len(ma) == len(mb)), union=iou(ua, ub))


def compare_cmd():
    from pycocotools.coco import COCO

    coco = COCO(f"{D}/annotations/instances_val2017.json")
    cases = json.loads(CASES.read_text())
    gt = []
    for c in cases:
        m = np.zeros(c["hw"], bool)
        for a in coco.loadAnns(c["anns"]):
            m |= coco.annToMask(a).astype(bool)
        gt.append(m)
    tags = sorted(p.stem for p in RAW.glob("*.npz"))
    runs = {t: load(t, cases) for t in tags}

    def agg(rows):
        return {k: round(float(np.mean([r[k] for r in rows])), 4) for k in rows[0]}

    rec = dict(date=datetime.datetime.now().isoformat(timespec="seconds"), gpu=torch.cuda.get_device_name(),
               n_text=sum(c["kind"] == "text" for c in cases), n_box=sum(c["kind"] == "box" for c in cases),
               runs={t: json.loads((RAW / f"{t}.json").read_text()) for t in tags}, vs_gt={}, parity={})
    for t, rs in runs.items():
        for kind in ("text", "box"):
            rows = []
            for c, r, g in zip(cases, rs, gt):
                if c["kind"] == kind:
                    u = r[0].any(0) if len(r[0]) else np.zeros(g.shape, bool)
                    rows.append(dict(union_iou=iou(u, g), n=len(r[0])))
            rec["vs_gt"][f"{t}/{kind}"] = agg(rows)
    pairs = [("up-sam3.1", "ff-sam3.1-kernels"), ("up-sam3.1", "ff-sam3.1-portable"), ("up-sam3", "ff-sam3-kernels"),
             ("up-sam3", "up-sam3.1"), ("ff-sam3-kernels", "ff-sam3.1-kernels")]
    for a, b in pairs:
        if a in runs and b in runs:
            for kind in ("text", "box"):
                rows = [compare_pair(x, y) for c, x, y in zip(cases, runs[a], runs[b]) if c["kind"] == kind]
                rec["parity"][f"{a} vs {b}/{kind}"] = agg(rows)
    (HERE / "coco_eval.json").write_text(json.dumps(rec, indent=1))
    print(json.dumps(rec["vs_gt"], indent=0))
    print(json.dumps(rec["parity"], indent=0))


if __name__ == "__main__":
    cmd, *a = sys.argv[1:]
    t0 = time.time()
    {"cases": lambda: cases_cmd(*map(int, a)), "up": lambda: run_up(*a), "ff": lambda: run_ff(*a), "compare": compare_cmd}[cmd]()
    print(cmd, a, f"{time.time() - t0:.0f} s", flush=True)
