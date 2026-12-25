"""Photos of different sizes in one scene (e.g. some taken upright): one canvas for the network, maps moved back.

The networks that estimate cameras take views of one size and place the principal point near the middle. Each photo is
therefore scaled to fit the canvas (the largest height and width of the scene; the factor is 1 for a camera turned
upright) and centred on it, the rest white. The results are moved to the top left corner: pixel `(x, y)` of view `i` is
pixel `(x, y)` of photo `i`, `intrinsics` are those of the photo, and `mask` is false outside it.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
import torch.nn.functional as F

if TYPE_CHECKING:
    from collections.abc import Sequence


class Canvas:
    """The common canvas of `photos`, each `[1, 3, h, w]` (all uint8, or all float in `[0, 1]`)."""

    def __init__(self, photos: Sequence[torch.Tensor]) -> None:
        """Place every photo."""
        self.photos = photos
        self.sizes = sizes = tuple((p.shape[-2], p.shape[-1]) for p in photos)
        self.hw = h, w = max(s[0] for s in sizes), max(s[1] for s in sizes)
        self.boxes = []  # top, left, height, width of each photo on the network's canvas
        for a, b in sizes:
            s = min(h / a, w / b)
            bh, bw = min(h, round(a * s)), min(w, round(b * s))
            self.boxes.append(((h - bh) // 2, (w - bw) // 2, bh, bw))

    def centred(self) -> torch.Tensor:
        """The network's views `[N, 3, H, W]`."""
        x = self.photos[0]
        out = x.new_full((len(self.photos), 3, *self.hw), 255 if x.dtype == torch.uint8 else 1)
        for view, photo, (top, left, h, w) in zip(out, self.photos, self.boxes, strict=True):
            view[:, top : top + h, left : left + w] = _resize(photo, (h, w))[0]
        return out

    def corner(self) -> torch.Tensor:
        """The photos as they are at the top left of `[N, 3, H, W]`, as the results are."""
        out = self.photos[0].new_zeros((len(self.photos), 3, *self.hw))
        for view, photo in zip(out, self.photos, strict=True):
            view[:, : photo.shape[-2], : photo.shape[-1]] = photo[0]
        return out

    def restore(self, maps: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        """The network's maps, intrinsics and mask in the photos' own pixels (0 outside the photo)."""
        out = {name: self._map(v) if v.shape[1:3] == self.hw else v for name, v in maps.items()}
        valid = torch.zeros((len(self.sizes), *self.hw), dtype=torch.bool, device=next(iter(maps.values())).device)
        for view, (h, w) in zip(valid, self.sizes, strict=True):
            view[:h, :w] = True
        out["mask"] = out["mask"] & valid if "mask" in out else valid
        if "intrinsics" in out:
            k = out["intrinsics"] = out["intrinsics"].clone()
            for m, (h, w), (top, left, bh, bw) in zip(k, self.sizes, self.boxes, strict=True):
                for row, start, s in ((m[0], left, w / bw), (m[1], top, h / bh)):
                    row[:2] *= s
                    row[2] = (row[2] + 0.5 - start) * s - 0.5  # pixel centres at integers
        return out

    def _map(self, v: torch.Tensor) -> torch.Tensor:
        out = torch.zeros_like(v)
        for view, x, size, (top, left, h, w) in zip(out, v, self.sizes, self.boxes, strict=True):
            photo = x[top : top + h, left : left + w]
            if size != (h, w):  # [h, w] or [h, w, C]
                planes = photo.reshape(h, w, -1).permute(2, 0, 1)[None]
                photo = _resize(planes, size)[0].permute(1, 2, 0).reshape(*size, *v.shape[3:])
            view[: size[0], : size[1]] = photo
        return out


def _resize(x: torch.Tensor, size: tuple[int, int]) -> torch.Tensor:
    """`[1, C, h, w]` at `size`: photos (uint8 or 3 channels in `[0, 1]`) and maps bilinearly, masks by nearest."""
    if x.shape[-2:] == size:
        return x
    if x.dtype == torch.bool:
        return F.interpolate(x.float(), size, mode="nearest").bool()
    y = F.interpolate(x.float(), size, mode="bilinear", align_corners=False, antialias=True)
    return y.round().to(x.dtype) if x.dtype == torch.uint8 else y
