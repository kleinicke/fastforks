"""GNM Prediction's landmark networks (GLR): 729 points of the GNM head per face box, each with its uncertainty."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from fastforks.pose._runner import Forward, TopDown, in_buckets

from .crop import crop, iou, next_box, regions
from .params import Params
from .runner import Network

if TYPE_CHECKING:
    from fastforks.pose._runner import Context

_PASSES, _SETTLED = 3, 0.95  # Google's detector: passes at most, box overlap that ends them early
_SIGMA = 0.5  # fixed: architecture (the variance head's unit: half the crop)


def _inside(x: torch.Tensor) -> torch.Tensor:
    """Landmark positions: the network's value inside the crop (-1..1), `1 / (2 - |x|)` beyond it."""
    a = x.abs()
    return torch.where(a <= 1, x, x.sign() / (2 - a.clamp(max=2 - 1e-7)))


class Portable(Network, TopDown):
    """GLR in plain PyTorch, float32 or float16."""

    dtypes = ("float32", "float16")
    Params = Params
    locates = True

    def __init__(self, ctx: Context) -> None:
        """Build the network."""
        super().__init__(ctx)
        self._build()

    def _network(self, crops: torch.Tensor, *extra: torch.Tensor) -> torch.Tensor:  # noqa: ARG002 - no camera
        """`[P, 729, 3]`: x, y in crop pixels and the standard deviation as a fraction of the crop."""
        position, log_variance = self.decoder(self._tokens(crops))
        pixels = (_inside(position) + 1) * (0.5 * (self.ctx.params.size - 1))
        return torch.cat((pixels, (0.5 * log_variance).exp()[..., None] * _SIGMA), -1)

    def module(self) -> torch.nn.Module:
        """Face crops `[B, 3, 448, 448]` RGB in 0..1 -> `[B, 729, 3]` (crop x, y; standard deviation / crop side)."""
        return Forward(torch.nn.ModuleList(self.networks()), lambda _net, x: self._network(x), output_names=("points",))

    def regions(self, boxes: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Square crops, 1.2 times the longer side of the box."""
        return regions(boxes)

    def crops(self, image: torch.Tensor, centre: torch.Tensor, size: torch.Tensor) -> torch.Tensor:
        """`[P, 3, 448, 448]` in 0..1, black outside the image."""
        return crop(image, centre, size, self.ctx.params.size, replicate=False)

    def people(self, crops: torch.Tensor, centre: torch.Tensor, size: torch.Tensor) -> dict[str, torch.Tensor]:
        """Landmarks in input pixels; scores `1 / (1 + standard deviation)` as upstream's box confidence."""
        out = in_buckets(self._run, crops)
        sigma = out[..., 2]
        return {
            "keypoints": out[..., :2] * (size / self.ctx.params.size)[:, None] + (centre - size / 2)[:, None],
            "keypoint_scores": 1 / (1 + sigma),
            "scores": 1 / (1 + sigma.mean(1)),
        }

    def locate(self, image: torch.Tensor) -> torch.Tensor:
        """The box `[1, 4]` of the face in an image `[1, 3, H, W]`, or `[0, 4]`: Google's `IterativeDetector`.

        The network looks at the whole image, then at the box around the points it saw there, up to three times.
        """
        height, width = image.shape[-2:]
        centre = torch.tensor([[width / 2, height / 2]], device=image.device)
        size = torch.full((1, 2), float(max(height, width)), device=image.device)
        last = None
        for _ in range(_PASSES):
            box = next_box(self.people(self.crops(image, centre, size), centre, size)["keypoints"][0], height, width)
            if box is None:
                return image.new_zeros((0, 4), dtype=torch.float32)
            settled = last is not None and iou(last, box) >= _SETTLED
            last = box
            boxes = torch.tensor([box], device=image.device)
            if settled:
                break
            centre, size = regions(boxes)
        return boxes


class Kernels(Portable):
    """GLR in float16 with our attention and matrix-product kernels, replayed from a CUDA graph."""

    def __init__(self, ctx: Context) -> None:
        """The portable network, then the kernels."""
        super().__init__(ctx)
        self._accelerate()


RUNNERS = {"portable": Portable, "kernels": Kernels}
