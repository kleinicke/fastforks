# Ported from GSeanCDAT/GIMM-VFI src/models/generalizable_INR/modules/fi_utils.py (S-Lab License 1.0, see ../../LICENSE).
# fastforks patches: grids on the input's device (no module-level device, no host-to-device copy), not cached.
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.

# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
# --------------------------------------------------------
# References:
# raft: https://github.com/princeton-vl/RAFT
# ema-vfi: https://github.com/MCG-NJU/EMA-VFI
# --------------------------------------------------------

import torch
import torch.nn.functional as F


def warp(tenInput, tenFlow):
    # fastforks: the two axes added to the flow by broadcasting (no grid kept for every size seen), on the flow's device
    x = torch.linspace(-1.0, 1.0, tenFlow.shape[3], device=tenFlow.device).view(1, 1, 1, -1)
    y = torch.linspace(-1.0, 1.0, tenFlow.shape[2], device=tenFlow.device).view(1, 1, -1, 1)
    g = torch.cat(
        [
            x + tenFlow[:, 0:1, :, :] / ((tenInput.shape[3] - 1.0) / 2.0),
            y + tenFlow[:, 1:2, :, :] / ((tenInput.shape[2] - 1.0) / 2.0),
        ],
        1,
    ).permute(0, 2, 3, 1)
    return torch.nn.functional.grid_sample(
        input=tenInput,
        grid=g,
        mode="bilinear",
        padding_mode="border",
        align_corners=True,
    )


def normalize_flow(flows):
    # FIXME: MULTI-DIMENSION
    flow_scaler = torch.max(torch.abs(flows).flatten(1), dim=-1)[0].reshape(
        -1, 1, 1, 1, 1
    )
    flows = flows / flow_scaler  # [-1,1]
    # # Adapt to [0,1]
    flows = (flows + 1.0) / 2.0
    return flows, flow_scaler


def unnormalize_flow(flows, flow_scaler):
    return (flows * 2.0 - 1.0) * flow_scaler


def resize(x, scale_factor):
    return F.interpolate(
        x, scale_factor=scale_factor, mode="bilinear", align_corners=False
    )


def coords_grid(batch, ht, wd, device=None):  # fastforks: device argument
    coords = torch.meshgrid(torch.arange(ht, device=device), torch.arange(wd, device=device), indexing="ij")  # fastforks: device, explicit indexing
    coords = torch.stack(coords[::-1], dim=0).float()
    return coords[None].repeat(batch, 1, 1, 1)


def build_coord(img):
    N, C, H, W = img.shape
    coords = coords_grid(N, H // 8, W // 8, img.device)  # fastforks: on img's device
    return coords
