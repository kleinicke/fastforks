"""The caps of SPAN's `stable` option (`src/fastforks/restoration/models/span/caps.npz`), measured on photos.

Every photo is shrunk by the model's scale (bicubic, as the training images) and cut into at most four crops. Kept are
the smallest and largest value of each channel of each block's last convolution in the photo. The caps are the range
95 % of the photos stay in, a quarter wider: the plain maximum over many photos includes some that are already unstable,
and such caps hold back nothing.

    python tools/span_caps.py PHOTO_OR_FOLDER... [--device mps]

The shipped file: 239 different photos of at least 480 x 480 (2027-01-01).
"""

from __future__ import annotations

import argparse
import functools
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from fastforks import restoration
from fastforks.restoration.models.span.params import CAPS

QUANTILE, WIDEN = 0.95, 1.25
SIDE = 480  # of a crop, before shrinking


def crops(path: Path, scale: int) -> np.ndarray:
    """`[N, H, W, 3]` uint8: the middle of each quarter of the shrunken photo, or its middle if it is small."""
    im = Image.open(path).convert("RGB")
    w, h, n = im.width // scale, im.height // scale, SIDE // scale
    a = np.asarray(im.crop((0, 0, w * scale, h * scale)).resize((w, h), Image.Resampling.BICUBIC))
    if min(w, h) < 2 * n:
        at = [((h - n) // 2, (w - n) // 2)]
    else:
        at = [((h // 2 - n) // 2 + i * (h // 2), (w // 2 - n) // 2 + j * (w // 2)) for i in (0, 1) for j in (0, 1)]
    return np.stack([a[y : y + n, x : x + n] for y, x in at])


def measure(ref: str, photos: list[Path], device: str) -> np.ndarray:
    """`[2, blocks, channels]`: the lower and the upper caps of `ref`."""
    model = restoration.load(ref, mode="portable", device=device, dtype="float32", stable=False)
    net, seen = model._runner.net, {}  # noqa: SLF001

    def keep(i: int, _m: object, _x: object, out: torch.Tensor) -> None:
        seen[i] = torch.stack([out.amin((0, 2, 3)), out.amax((0, 2, 3))])

    blocks = [getattr(net, f"block_{i}") for i in range(1, 7)]
    hooks = [b.c3_r.register_forward_hook(functools.partial(keep, i)) for i, b in enumerate(blocks)]
    rows = []
    with torch.inference_mode():
        for p in photos:
            x = torch.from_numpy(crops(p, model._runner.scale)).permute(0, 3, 1, 2).to(device).float() / 255  # noqa: SLF001
            net(x)
            rows.append(torch.stack([seen[i] for i in range(len(blocks))], 1).cpu().numpy())
    for h in hooks:
        h.remove()
    ends = np.stack(rows)
    lo, hi = np.quantile(ends[:, 0], 1 - QUANTILE, axis=0), np.quantile(ends[:, 1], QUANTILE, axis=0)
    more = (hi - lo) * (WIDEN - 1) / 2
    return np.stack([lo - more, hi + more]).astype(np.float32)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("photos", nargs="+", type=Path, help="photos, folders of photos, or a .txt with a path per line")
    ap.add_argument("--device", default="cpu")
    a = ap.parse_args()
    found: list[Path] = []
    for p in a.photos:
        if p.suffix == ".txt":
            found += [Path(line) for line in p.read_text().splitlines() if line]
        else:
            found += (
                sorted(f for f in p.rglob("*") if f.suffix.lower() in {".jpg", ".jpeg", ".png"}) if p.is_dir() else [p]
            )
    photos = [p for p in found if min(Image.open(p).size) >= SIDE]
    out = {}
    for ref in ("span-x2", "span-x4"):
        out[ref] = measure(ref, photos, a.device)
        m = restoration.load(ref, mode="portable", device="cpu", dtype="float32", stable=False)
        out[f"{ref}/bias"] = m._runner.net.conv_1.eval_conv.bias.detach().numpy()  # noqa: SLF001
        print(f"{ref}: {len(photos)} photos, widest channel {np.ptp(out[ref], axis=0).max():.1f}")
    np.savez(CAPS, **out)


if __name__ == "__main__":
    main()
