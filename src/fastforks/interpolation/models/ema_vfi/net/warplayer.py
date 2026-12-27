# Ported from MCG-NJU/EMA-VFI model/warplayer.py (Apache-2.0, see ../LICENSE).
# fastforks patches: the grid on the flow's device (no global device), not cached.
import torch

def warp(tenInput, tenFlow):
    # fastforks: the two axes added to the flow by broadcasting (no grid kept for every size seen), on the flow's device
    x = torch.linspace(-1.0, 1.0, tenFlow.shape[3], device=tenFlow.device).view(1, 1, 1, -1)
    y = torch.linspace(-1.0, 1.0, tenFlow.shape[2], device=tenFlow.device).view(1, 1, -1, 1)
    g = torch.cat([x + tenFlow[:, 0:1, :, :] / ((tenInput.shape[3] - 1.0) / 2.0),
                   y + tenFlow[:, 1:2, :, :] / ((tenInput.shape[2] - 1.0) / 2.0)], 1).permute(0, 2, 3, 1)
    return torch.nn.functional.grid_sample(input=tenInput, grid=g, mode='bilinear', padding_mode='border', align_corners=True)
