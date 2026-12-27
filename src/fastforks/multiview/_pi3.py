"""The transformer and the geometry conversion shared by Pi3 and Pi3X."""

from collections.abc import Callable
from typing import Any

import torch
import torch.nn.functional as F

from fastforks._core.tracing import in_onnx_export
from fastforks.multiview._runner import invert
from fastforks.shared.host_blocks import StreamedModuleList
from fastforks.shared.pi3.net.camera_head import CameraHead
from fastforks.shared.qk_affine import RotaryViT, Tables


class Pi3ViT(RotaryViT):
    """The 36 alternating blocks and the output decoders in the run dtype."""

    dinov2 = "encoder"

    def trunk(
        self,
        patches: torch.Tensor,
        positions: torch.Tensor,
        b: int,
        after: Callable[[int, torch.Tensor], torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, Tables]:
        """Patch tokens `[B*S, P, C]` -> the last two blocks' tokens `[B*S, N, 2 C]`, the RoPE tables of the frames.

        `positions`: `token_positions`. `after(i, x)`: what follows block `i`; it owns `x`.
        """
        net: Any = self.net
        n, _, c = patches.shape
        s = n // b
        reg = net.register_token.expand(b, s, -1, -1).reshape(n, -1, c)
        hidden = torch.cat([reg, patches.to(self.dt)], 1)
        del patches, reg
        p = hidden.shape[1]
        tf, tg = self.rope_tables(net.rope, positions, b)
        last: list[torch.Tensor] = []
        nd = len(net.decoder)
        streamed = isinstance(net.decoder, StreamedModuleList)
        for i, blk in enumerate(net.decoder):
            features, tab = (hidden.view(n, p, c), tf) if i % 2 == 0 else (hidden.view(b, s * p, c), tg)
            hidden = blk(features, tab, self) if streamed else self.block(blk, features, tab)
            del features
            if after is not None:
                hidden = after(i, hidden)
            if i + 1 in (nd - 1, nd):
                last.append(hidden.view(n, p, c))  # blocks never write their input in place
        return torch.cat(last, -1), tf

    def head(self, dec: Any, h: torch.Tensor, tab: Tables) -> torch.Tensor:  # noqa: ANN401 - vendored TransformerDecoder
        """Upstream `TransformerDecoder.forward` (5 RoPE blocks, per view)."""
        h = dec.projects(h)
        for blk in dec.blocks:
            h = self.block(blk, h, tab)
        return dec.linear_out(h)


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
    maps["intrinsics"] = camera_intrinsics(pred["local_points"][0], h0, w0)
    maps["cam_to_world"] = to0 @ c2w
    return maps


def camera_intrinsics(points: torch.Tensor, height: int, width: int) -> torch.Tensor:
    """Fit each focal length to the predicted rays with a centred principal point, as in upstream example_mm."""
    rays = F.normalize(points.float(), dim=-1)
    hn, wn = rays.shape[1:3]
    z = rays[..., 2].abs() + 1e-10
    x, y = rays[..., 0] / z, rays[..., 1] / z
    col = torch.arange(wn, device=points.device, dtype=rays.dtype) - (wn - 1) / 2
    row = torch.arange(hn, device=points.device, dtype=rays.dtype)[:, None] - (hn - 1) / 2
    fx = (x * col).sum((-2, -1)) / x.square().sum((-2, -1))
    fy = (y * row).sum((-2, -1)) / y.square().sum((-2, -1))
    k = rays.new_zeros((len(rays), 3, 3))
    k[:, 0, 0], k[:, 1, 1] = fx * (width / wn), fy * (height / hn)
    k[:, 0, 2], k[:, 1, 2], k[:, 2, 2] = (width - 1) / 2, (height - 1) / 2, 1
    return k


def camera_rotation(head: CameraHead, m: torch.Tensor) -> torch.Tensor:
    """Project the camera head's 9D representation to SO(3), including during ONNX export."""
    if not in_onnx_export():
        return CameraHead.svd_orthogonalize(head, m)
    return _rotation_without_svd(m)


def _rotation_without_svd(m: torch.Tensor) -> torch.Tensor:
    """Nearest proper rotation for each row-normalized matrix, without SVD or determinant.

    For unit quaternion q, the camera alignment objective is q.T @ K @ q.
    The symmetric 4x4 K below has spectrum in [-3, 3] because each input row has
    norm at most one. Repeated squaring of K + 3I isolates its largest eigenvector.
    Use the strongest row so half-turns work too. A tied optimum need not choose
    the same rotation as SVD, but the result is still a proper rotation.
    """
    a, b, c, d, e, f, g, h, i = F.normalize(m.reshape(-1, 3, 3), dim=-1).flatten(1).unbind(1)
    k = torch.stack([
        3 + a + e + i, h - f, c - g, d - b,
        h - f, 3 + a - e - i, b + d, c + g,
        c - g, b + d, 3 - a + e - i, f + h,
        d - b, c + g, f + h, 3 - a - e + i,
    ], dim=1).reshape(-1, 4, 4)  # fmt: skip
    for _ in range(20):
        # Small FP32 reductions avoid TF32 matmuls on engines that enable them.
        k = (k.unsqueeze(1) * k.unsqueeze(2)).sum(-1)
        k = k / k.amax((1, 2), keepdim=True)
    index = (k * k).sum(-1).argmax(1)
    q = k.gather(1, index[:, None, None].expand(-1, 1, 4)).squeeze(1)
    w, x, y, z = F.normalize(q, dim=1).unbind(1)
    return torch.stack([
        1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
        2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
        2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y),
    ], dim=1).reshape(-1, 3, 3)  # fmt: skip
