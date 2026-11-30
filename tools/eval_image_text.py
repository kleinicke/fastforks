"""Zero-shot image-text retrieval of the CLIP / SigLIP 2 towers on COCO captions (Recall@1 / @5, both directions).

    python tools/eval_image_text.py clip-b32-openai-text siglip2-b16-256-text --tiers upstream,portable32,portable \
        --every 5 --out out/it

Images: `FASTFORKS_DATA/coco/val2017` sorted by file name, every `--every`-th one that has captions (`--every 5`: 1000
images, dataset `coco-val2017-every5-captions`), with the first five captions of `annotations/captions_val2017.json`
each (5000 texts; the Karpathy 5k test protocol on a subset). Image tower: the decoded uint8 image, one call each
(fastforks `m(x)`; the original: transformers `AutoImageProcessor` + `get_image_features`); text tower: batches of 64
(fastforks `m.encode_text`; the original: `AutoTokenizer` padded to 77 / 64 tokens, lower-cased for SigLIP 2 +
`get_text_features`). Cosine similarity of the unit embeddings; `i2t_r1` / `i2t_r5`: the image's top-k texts contain one
of its five captions; `t2i_r1` / `t2i_r5`: the text's top-k images contain its image. `ms_per_img` = the image tower
median per call.

Tiers: `upstream` (transformers fp32), `upstream16` (`.half()`), `portable32`, `portable` (card dtype); the card has no
kernels backend.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools" / "golden"))
TIERS = {
    "upstream": ("upstream", "float32", "fp32"),
    "upstream16": ("upstream-fp16", "float16", "half"),
    "portable32": ("portable", "float32", None),
    "portable": ("portable", "float16", None),
}


def _emb(
    o: object,
) -> torch.Tensor:  # transformers 5: ModelOutput, pooler_output = embedding
    return (o if torch.is_tensor(o) else o.pooler_output).float()


def data(every: int) -> tuple[list[Path], list[list[str]]]:
    coco = Path(os.environ["FASTFORKS_DATA"]) / "coco"
    caps: dict[int, list[str]] = {}
    for a in json.loads((coco / "annotations" / "captions_val2017.json").read_text())["annotations"]:
        caps.setdefault(a["image_id"], []).append(a["caption"].strip())
    paths = [p for p in sorted((coco / "val2017").glob("*.jpg")) if int(p.stem) in caps][::every]
    return paths, [caps[int(p.stem)][:5] for p in paths]


def models(ref: str, tier: str) -> tuple[Any, Any]:
    """(image fn: uint8 HWC numpy -> unit [D], text fn: list[str] -> unit [N, D])."""
    from fastforks._core import registry  # noqa: PLC0415

    if tier.startswith("upstream"):
        from image_text import REFS, reference  # noqa: PLC0415

        repo, revision, kind = REFS[ref]
        card, variant = registry.resolve("retrieval", ref)
        wdir = Path(tempfile.mkdtemp(prefix="ff-w-"))
        for w, f in zip(variant.weights, registry.weights(card, variant), strict=True):
            name = w.name.split(".", 1)[1]
            if name not in ("config.json", "vocab.json", "merges.txt", "tokenizer.json"):
                (wdir / name).symlink_to(Path(f).resolve())
        net, proc, tok = reference(repo, revision, wdir)
        net = net.cuda().to(torch.float16 if tier == "upstream16" else torch.float32)
        n = 64 if kind == "siglip" else 77

        def img(x: np.ndarray) -> torch.Tensor:
            with torch.inference_mode():
                p = proc(images=x, return_tensors="pt")["pixel_values"].cuda().to(net.dtype)
                return torch.nn.functional.normalize(_emb(net.get_image_features(pixel_values=p)), dim=-1)[0]

        def txt(texts: list[str]) -> torch.Tensor:
            if kind == "siglip":
                texts = [t.lower() for t in texts]
            b = tok(texts, padding="max_length", max_length=n, truncation=True, return_tensors="pt").to("cuda")
            kw = {"input_ids": b["input_ids"]} if kind == "siglip" else dict(b)
            with torch.inference_mode():
                return torch.nn.functional.normalize(_emb(net.get_text_features(**kw)), dim=-1)

        return img, txt
    from fastforks import retrieval  # noqa: PLC0415

    m = retrieval.load(ref, mode="portable", device="cuda", dtype="float32" if tier == "portable32" else None)

    def fimg(x: np.ndarray) -> torch.Tensor:
        d = m(torch.from_numpy(x).cuda().permute(2, 0, 1)).descriptor.float()
        return torch.nn.functional.normalize(d, dim=-1)

    return fimg, lambda t: torch.nn.functional.normalize(m.encode_text(t).float(), dim=-1)


def recalls(im: torch.Tensor, tx: torch.Tensor) -> dict[str, float]:
    """`im` [N, D], `tx` [5N, D] (caption j belongs to image j // 5)."""
    s = im @ tx.T  # [N, 5N]
    n = im.shape[0]
    owner = torch.arange(5 * n, device=s.device) // 5
    out = {}
    top = s.topk(5, dim=1).indices  # texts per image
    hit = owner[top] == torch.arange(n, device=s.device)[:, None]
    out["i2t_r1"], out["i2t_r5"] = (round(float(hit[:, :k].any(1).float().mean()) * 100, 2) for k in (1, 5))
    top = s.T.topk(5, dim=1).indices  # images per text
    hit = top == owner[:, None]
    out["t2i_r1"], out["t2i_r5"] = (round(float(hit[:, :k].any(1).float().mean()) * 100, 2) for k in (1, 5))
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("refs", nargs="+")
    ap.add_argument("--tiers", default="portable32,portable")
    ap.add_argument("--every", type=int, default=5)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    paths, caps = data(a.every)
    imgs = [np.asarray(Image.open(p).convert("RGB")) for p in paths]
    texts = [c for cs in caps for c in cs]
    commit = subprocess.run(
        ["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"], capture_output=True, text=True, check=True
    )
    for ref in a.refs:
        for tier in a.tiers.split(","):
            mode, dtype, how = TIERS[tier]
            fi, ft = models(ref, tier)
            for x in imgs[:3]:
                fi(x)
            ft(texts[:64])
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            times, em = [], []
            for x in imgs:
                torch.cuda.synchronize()
                t = time.perf_counter()
                em.append(fi(x))
                torch.cuda.synchronize()
                times.append(time.perf_counter() - t)
            tm = torch.cat([ft(texts[i : i + 64]) for i in range(0, len(texts), 64)])
            metrics = recalls(torch.stack(em), tm)
            row = {
                "ref": ref, "task": "retrieval", "tier": tier, "mode": mode, "dtype": dtype, "how": how,
                "dataset": f"coco-val2017-every{a.every}-captions", "n": len(paths), "metrics": metrics,
                "ms_per_img": round(float(np.median(times)) * 1e3, 2),
                "peak_alloc_mb": round(torch.cuda.max_memory_allocated() / 2**20),
                "peak_reserved_mb": round(torch.cuda.max_memory_reserved() / 2**20),
                "commit": commit.stdout.strip(), "gpu": torch.cuda.get_device_name(), "torch": torch.__version__,
                "date": dt.datetime.now().astimezone().isoformat(timespec="seconds"),
                "command": "python tools/eval_image_text.py " + " ".join(sys.argv[1:]),
            }  # fmt: skip
            print(json.dumps(row), flush=True)
            with (a.out / "rows.jsonl").open("a", encoding="utf-8") as f:
                f.write(json.dumps(row) + "\n")
            del fi, ft
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
