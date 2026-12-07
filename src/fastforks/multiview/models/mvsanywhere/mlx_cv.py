"""MVSAnywhere's MLP cost volume as one Apple Metal kernel (the MLX port; the Metal twin of `mvsa_cv_fused`).

One thread per (pixel, depth plane): per source view, project the plane point, bilinear-sample the source features
(`grid_sample` bilinear, zeros padding, align_corners=False), build the 46 MLP inputs implicitly, run the 46-32-32-2
MLP in float32 and reduce over the views with an online softmax of output 1 weighting output 0. Layer 1 is split as in
the CUDA kernel: the per-pixel terms (current features, current ray, bias) and the per-view terms (pose distances)
are two small GEMMs before the kernel. The plain-PyTorch graph of `cost_volume` ran 64 planes x 7 views of
48-channel matmuls and elementwise ops (270 ms per volume at 448 x 672 on an M1 Pro); the kernel keeps everything in
registers.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from fastforks._core.mlx import mx, to_mx, to_torch

if TYPE_CHECKING:
    from torch import nn

    from .model import Geometry

from .mlx_net import _CV, _DEPTH_COL, _DYN, _PIXEL_COLS, _POSE_COLS, _RAY_COLS, MLP_FLOATS, NDYN, NH, TG, _source_slots


class CostVolume:
    """The MLP of `Net.mlp` packed for the kernel; `__call__` builds the `[1, 64, h, w]` float32 cost volume."""

    def __init__(self, mlp: nn.Module) -> None:
        """Pack the three linear layers (float32)."""
        l1, l2, l3 = (m for m in mlp.modules() if isinstance(m, torch.nn.Linear))
        w1 = l1.weight.detach().float()
        packed = torch.cat(
            [w1[:, _DYN].flatten(), w1[:, _DEPTH_COL], l2.weight.flatten(), l2.bias, l3.weight.flatten(), l3.bias]
        ).float()
        if packed.numel() != MLP_FLOATS:
            msg = f"MVSAnywhere cost-volume MLP: {packed.numel()} weights, the kernel takes {MLP_FLOATS}"
            raise ValueError(msg)
        self.wt = to_mx(packed.detach())
        self.w_pix = to_mx(w1[:, _PIXEL_COLS].contiguous())
        self.w_ray = to_mx(w1[:, _RAY_COLS].contiguous())
        self.w_pose = to_mx(w1[:, _POSE_COLS].t().contiguous())
        self.b1 = to_mx(l1.bias.detach().float())[:, None]

    def __call__(
        self, cur: torch.Tensor, src: torch.Tensor, g: Geometry, rng: torch.Tensor, planes: torch.Tensor
    ) -> torch.Tensor:
        """`cur` `[1, 16, h, w]`, `src` `[K, 16, h, w]` matching features, geometry, depth range and planes."""
        k, c, h, w = src.shape
        hw = h * w

        def f32(t: torch.Tensor) -> mx.array:
            return to_mx(t.float())

        curf = f32(cur[0].reshape(c, hw))
        a = self.w_pix @ curf + self.w_ray @ f32(g.cray) + self.b1  # [32, hw] per-pixel layer-1 terms
        bk = f32(g.pose) @ self.w_pose  # [K, 32] per-view terms
        geo = f32(torch.cat([g.proj.reshape(-1, 12), g.cams, torch.zeros_like(g.cams[:, :1])], 1))
        srcl = mx.transpose(f32(src), (0, 2, 3, 1))  # [K, h, w, 16]
        out = _CV(
            inputs=[f32(g.ray), a, curf, mx.contiguous(srcl), geo, bk, f32(planes), f32(rng), self.wt],
            template=[("T", mx.float32), ("KMAX", _source_slots(k)), ("NH", NH), ("NDYN", NDYN),
                      ("MLPF", MLP_FLOATS), ("TGS", TG)],
            grid=(-(-hw // TG) * TG, planes.shape[0], 1), threadgroup=(TG, 1, 1),
            output_shapes=[(planes.shape[0], hw)], output_dtypes=[mx.float32],
        )[0]  # fmt: skip
        return to_torch(out).view(1, planes.shape[0], h, w)
