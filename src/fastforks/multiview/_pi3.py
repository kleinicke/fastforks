"""Geometry conversion shared by Pi3 and Pi3X."""

import torch
import torch.nn.functional as F

from fastforks.multiview._runner import invert


def outputs(  # noqa: PLR0913 - network and original image sizes
    pred: dict[str, torch.Tensor], hn: int, wn: int, h0: int, w0: int, *, world_points: bool = True
) -> dict[str, torch.Tensor]:
    """Upstream predictions `[1, S, hn, wn, C]` -> the runner's maps at `h0 x w0`, in the frame of view 0."""

    def up(x: torch.Tensor) -> torch.Tensor:  # [S, hn, wn, C] -> [S, C, h0, w0]
        x = x.float().permute(0, 3, 1, 2)
        return x if (hn, wn) == (h0, w0) else F.interpolate(x, (h0, w0), mode="bilinear", align_corners=False)

    c2w = pred["camera_poses"][0].float()
    to0 = invert(c2w[:1])  # world -> camera 0
    maps = {
        "depth": up(pred["local_points"][0][..., 2:])[:, 0],
        "confidence": torch.sigmoid(up(pred["conf"][0])[:, 0]),
    }
    if world_points:
        pts = pred["points"][0].float()
        pts = torch.einsum("ij,shwj->shwi", to0[0, :3, :3], pts) + to0[0, :3, 3]
        maps["world_points"] = up(pts).permute(0, 2, 3, 1).contiguous()
    maps["cam_to_world"] = to0 @ c2w
    return maps
