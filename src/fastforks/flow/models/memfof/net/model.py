from typing import Literal
import torch
import math
import torch.nn as nn
import torch.nn.functional as F

# fastforks: relative imports; no huggingface_hub / torchvision (hub mixin and ImageNet init are training-time)
from .corr import CorrBlock
from .extractor import ResNetFPN16x, WeightsEnum
from .gma import Attention
from .update import GMAUpdateBlock
from .utils import InputPadder, coords_grid

from fastforks._core.mlx_cast import to_float32  # fastforks: float32 islands that survive a float16 MLX replay


AVAILABLE_MODELS = [
    "MEMFOF-Tartan",
    "MEMFOF-Tartan-T",
    "MEMFOF-Tartan-T-TSKH",
    "MEMFOF-Tartan-T-TSKH-kitti",
    "MEMFOF-Tartan-T-TSKH-sintel",
    "MEMFOF-Tartan-T-TSKH-spring",
]


class MEMFOF(nn.Module):  # fastforks: no PyTorchModelHubMixin
    def __init__(
        self,
        backbone: Literal["resnet18", "resnet34", "resnet50"] = "resnet34",
        backbone_weights: WeightsEnum = None,  # fastforks: no ImageNet init (was ResNet34_Weights.IMAGENET1K_V1)
        dim: int = 512,
        corr_levels: int = 4,
        corr_radius: int = 4,
        num_blocks: int = 2,
        use_var: bool = True,
        var_min: float = 0.0,
        var_max: float = 10.0,
    ):
        super().__init__()
        self.dim = dim
        self.corr_levels = corr_levels
        self.corr_radius = corr_radius
        self.use_var = use_var
        self.var_min = var_min
        self.var_max = var_max

        self.cnet = ResNetFPN16x(9, dim * 2, backbone, backbone_weights)

        self.init_conv = nn.Conv2d(2 * dim, 2 * dim, kernel_size=3, padding=1)

        self.upsample_weight = nn.Sequential(
            nn.Conv2d(dim, dim * 2, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(dim * 2, 2 * 16 * 16 * 9, 1, padding=0),
        )

        self.flow_head = nn.Sequential(
            # flow(2) + weight(2) + log_b(2)
            nn.Conv2d(dim, 2 * dim, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(2 * dim, 2 * 6, 3, padding=1),
        )

        self.fnet = ResNetFPN16x(3, dim * 2, backbone, backbone_weights)

        corr_channel = corr_levels * (corr_radius * 2 + 1) ** 2
        self.update_block = GMAUpdateBlock(num_blocks, corr_channel, hdim=dim, cdim=dim)

        self.att = Attention(dim=dim, heads=1, dim_head=dim)

    def forward(
        self,
        images: torch.Tensor,
        iters: int = 8,
        flow_gts: torch.Tensor | None = None,
        fmap_cache: list[torch.Tensor | None] = [None, None, None],
    ) -> dict[str, torch.Tensor | list[torch.Tensor] | None]:
        """Forward pass of the MEMFOF model.

        Parameters
        ----------
        images : torch.Tensor
            Tensor of shape [B, 3, 3, H, W].
            Images should be in range [0, 255].
        iters : int, optional
            Number of iterations for flow refinement, by default 8
        flow_gts : torch.Tensor | None, optional
            Ground truth flow fields of shape [B, 2, 2, H, W], by default None
            First dimension of size 2 represents backward and forward flows
            Second dimension of size 2 represents x and y components
        fmap_cache : list[torch.Tensor | None], optional
            Cache for feature maps to be used in current forward pass, by default [None, None, None]

        Returns
        -------
        dict[str, torch.Tensor | list[torch.Tensor] | None]
            Dictionary containing:
            - "flow": List of flow predictions of shape [B, 2, 2, H, W] at each iteration
            - "info": List of additional information of shape [B, 2, 4, H, W] at each iteration
            - "nf": List of negative free energy losses of shape [B, 2, 2, H, W] at each iteration (only during training)
            - "fmap_cache": Feature map cache of this forward pass
        """
        B, _, _, H, W = images.shape
        if flow_gts is None:
            flow_gts = torch.zeros(B, 2, 2, H, W, device=images.device)

        images = 2 * (images / 255.0) - 1.0
        images = images.contiguous()

        flow_predictions = []
        info_predictions = []

        # padding
        padder = InputPadder(images.shape)
        images = padder.pad(images)
        B, _, _, H, W = images.shape
        dilation = torch.ones(B, 1, H // 16, W // 16, device=images.device)

        # run the context network
        cnet = self.cnet(torch.cat([images[:, 0], images[:, 1], images[:, 2]], dim=1))
        cnet = self.init_conv(cnet)
        net, context = torch.split(cnet, [self.dim, self.dim], dim=1)
        attention = self.att(context)

        # init flow
        flow_update = self.flow_head(net)
        weight_update = 0.25 * self.upsample_weight(net)

        flow_16x_21 = flow_update[:, 0:2]
        info_16x_21 = flow_update[:, 2:6]

        flow_16x_23 = flow_update[:, 6:8]
        info_16x_23 = flow_update[:, 8:12]

        if self.training or iters == 0:
            flow_up_21, info_up_21 = self._upsample_data(
                flow_16x_21, info_16x_21, weight_update[:, : 16 * 16 * 9]
            )
            flow_up_23, info_up_23 = self._upsample_data(
                flow_16x_23, info_16x_23, weight_update[:, 16 * 16 * 9 :]
            )
            flow_predictions.append(torch.stack([flow_up_21, flow_up_23], dim=1))
            info_predictions.append(torch.stack([info_up_21, info_up_23], dim=1))

        if iters > 0:
            # run the feature network
            fmap1_16x = (
                self.fnet(images[:, 0])
                if fmap_cache[0] is None
                else fmap_cache[0].clone().to(cnet)
            )
            fmap2_16x = (
                self.fnet(images[:, 1])
                if fmap_cache[1] is None
                else fmap_cache[1].clone().to(cnet)
            )
            fmap3_16x = (
                self.fnet(images[:, 2])
                if fmap_cache[2] is None
                else fmap_cache[2].clone().to(cnet)
            )
            corr_fn_21 = CorrBlock(
                fmap2_16x, fmap1_16x, self.corr_levels, self.corr_radius
            )
            corr_fn_23 = CorrBlock(
                fmap2_16x, fmap3_16x, self.corr_levels, self.corr_radius
            )

        for itr in range(iters):
            B, _, H, W = flow_16x_21.shape
            flow_16x_21 = flow_16x_21.detach()
            flow_16x_23 = flow_16x_23.detach()

            coords21 = (
                coords_grid(B, H, W, device=images.device) + flow_16x_21
            ).detach()
            coords23 = (
                coords_grid(B, H, W, device=images.device) + flow_16x_23
            ).detach()

            corr_21 = corr_fn_21(coords21, dilation=dilation)
            corr_23 = corr_fn_23(coords23, dilation=dilation)

            corr = torch.cat([corr_21, corr_23], dim=1)
            flow_16x = torch.cat([flow_16x_21, flow_16x_23], dim=1)

            net = self.update_block(net, context, corr, flow_16x, attention)

            flow_update = self.flow_head(net)
            weight_update = 0.25 * self.upsample_weight(net)

            flow_16x_21 = flow_16x_21 + flow_update[:, 0:2]
            info_16x_21 = flow_update[:, 2:6]

            flow_16x_23 = flow_16x_23 + flow_update[:, 6:8]
            info_16x_23 = flow_update[:, 8:12]

            if self.training or itr == iters - 1:
                flow_up_21, info_up_21 = self._upsample_data(
                    flow_16x_21, info_16x_21, weight_update[:, : 16 * 16 * 9]
                )
                flow_up_23, info_up_23 = self._upsample_data(
                    flow_16x_23, info_16x_23, weight_update[:, 16 * 16 * 9 :]
                )
                flow_predictions.append(torch.stack([flow_up_21, flow_up_23], dim=1))
                info_predictions.append(torch.stack([info_up_21, info_up_23], dim=1))

        for i in range(len(info_predictions)):
            flow_predictions[i] = padder.unpad(flow_predictions[i])
            info_predictions[i] = padder.unpad(info_predictions[i])

        new_fmap_cache = [None, None, None]
        if iters > 0:
            new_fmap_cache[0] = fmap1_16x.clone().cpu()
            new_fmap_cache[1] = fmap2_16x.clone().cpu()
            new_fmap_cache[2] = fmap3_16x.clone().cpu()

        if not self.training:
            return {
                "flow": flow_predictions,
                "info": info_predictions,
                "nf": None,
                "fmap_cache": new_fmap_cache,
            }
        else:
            # exlude invalid pixels and extremely large diplacements
            nf_predictions = []
            for i in range(len(info_predictions)):
                if not self.use_var:
                    var_max = var_min = 0
                else:
                    var_max = self.var_max
                    var_min = self.var_min

                nf_losses = []
                for k in range(2):
                    raw_b = info_predictions[i][:, k, 2:]
                    log_b = torch.zeros_like(raw_b)
                    weight = info_predictions[i][:, k, :2]
                    # Large b Component
                    log_b[:, 0] = torch.clamp(raw_b[:, 0], min=0, max=var_max)
                    # Small b Component
                    log_b[:, 1] = torch.clamp(raw_b[:, 1], min=var_min, max=0)
                    # term2: [N, 2, m, H, W]
                    term2 = (
                        (flow_gts[:, k] - flow_predictions[i][:, k]).abs().unsqueeze(2)
                    ) * (torch.exp(-log_b).unsqueeze(1))
                    # term1: [N, m, H, W]
                    term1 = weight - math.log(2) - log_b
                    nf_loss = torch.logsumexp(
                        weight, dim=1, keepdim=True
                    ) - torch.logsumexp(term1.unsqueeze(1) - term2, dim=2)
                    nf_losses.append(nf_loss)

                nf_predictions.append(torch.stack(nf_losses, dim=1))

            return {
                "flow": flow_predictions,
                "info": info_predictions,
                "nf": nf_predictions,
                "fmap_cache": new_fmap_cache,
            }

    def _upsample_data(self, flow, info, mask):
        """Upsample [H/16, W/16, C] -> [H, W, C] using convex combination"""
        """Forward pass of the MEMFOF model.

        Parameters
        ----------
        flow : torch.Tensor
            Tensor of shape [B, 2, H / 16, W / 16].
        info : torch.Tensor
            Tensor of shape [B, 4, H / 16, W / 16].
        mask : torch.Tensor
            Tensor of shape [B, 9 * 16 * 16, H / 16, W / 16]
        Returns
        -------
        flow : torch.Tensor
            Tensor of shape [B, 2, H, W]
        info : torch.Tensor
            Tensor of shape [B, 4, H, W]
        """
        B, C, H, W = info.shape
        mask = mask.view(B, 1, 9, 16, 16, H, W)
        mask = torch.softmax(mask, dim=2)

        up_flow = F.unfold(16 * flow, [3, 3], padding=1)
        up_flow = up_flow.view(B, 2, 9, 1, 1, H, W)
        up_info = F.unfold(info, [3, 3], padding=1)
        up_info = up_info.view(B, C, 9, 1, 1, H, W)

        up_flow = torch.sum(mask * up_flow, dim=2)
        up_flow = up_flow.permute(0, 1, 4, 2, 5, 3)
        up_info = torch.sum(mask * up_info, dim=2)
        up_info = up_info.permute(0, 1, 4, 2, 5, 3)

        return up_flow.reshape(B, 2, 16 * H, 16 * W), up_info.reshape(
            B, C, 16 * H, 16 * W
        )

    # fastforks: the inference path the runners use. Same computation as `forward` in eval mode for the frames
    # (image1, image1, image2) (upstream's first-frame input, its demo / evaluation), returning only the final forward
    # flow `flow[-1][:, 1]`: the input is already scaled to [-1, 1] and padded (the core does both, as the card's
    # [io] says); fnet runs once per distinct image (frames 0 and 1 are the same); only the forward (2 -> 3) flow is
    # upsampled, after the last iteration. `corr_fn(fmap1, fmap2)` builds the lookup (default: CorrBlock; it must
    # return float32 [B, levels * (2r + 1)^2, h, w] for the coordinates); `before`: the frame before image1 and its
    # fnet features, used in place of the repeated image1; `fp16` runs the encoders and the update
    # block under float16 autocast with the correlation in float32.
    def forward_pair(self, image1, image2, iters=8, corr_fn=None, fp16=False, upsample_flow=None, before=None):
        image0, fmap0_16x = before or (image1, None)
        with torch.autocast("cuda", torch.float16, enabled=fp16):
            cnet = self.cnet(torch.cat([image0, image1, image2], dim=1))
            cnet = self.init_conv(cnet)
            net, context = torch.split(cnet, [self.dim, self.dim], dim=1)
            flow_update = self.flow_head(net)
            fmap1_16x = self.fnet(image1)
            fmap3_16x = self.fnet(image2)
            # Keep the quadratic attention matrix out of the feature encoders' peak.
            attention = self.att(context)
        flow_16x_21 = to_float32(flow_update[:, 0:2])
        flow_16x_23 = to_float32(flow_update[:, 6:8])
        if corr_fn is None:
            def corr_fn(f1, f2):
                return CorrBlock(f1.float(), f2.float(), self.corr_levels, self.corr_radius)
        corr_fn_21 = corr_fn(fmap1_16x, fmap1_16x if fmap0_16x is None else fmap0_16x)
        corr_fn_23 = corr_fn(fmap1_16x, fmap3_16x)
        del cnet, fmap0_16x, fmap1_16x, fmap3_16x
        B, _, H, W = flow_16x_21.shape
        grid = coords_grid(B, H, W, device=image1.device)
        for _ in range(iters):
            corr = torch.cat([corr_fn_21(grid + flow_16x_21), corr_fn_23(grid + flow_16x_23)], dim=1)
            flow_16x = torch.cat([flow_16x_21, flow_16x_23], dim=1)
            with torch.autocast("cuda", torch.float16, enabled=fp16):
                motion_features = self.update_block.encoder(flow_16x, corr)
                del corr, flow_16x
                net = self.update_block.refine_motion(net, context, motion_features, attention)
                del motion_features
                flow_update = self.flow_head(net)
            flow_16x_21 = flow_16x_21 + to_float32(flow_update[:, 0:2])
            flow_16x_23 = flow_16x_23 + to_float32(flow_update[:, 6:8])
        del corr_fn_21, corr_fn_23, attention, context, grid
        with torch.autocast("cuda", torch.float16, enabled=fp16):
            weight_update = 0.25 * self.upsample_weight(net)
        if upsample_flow is not None:
            # FastForks: the pair API returns only forward flow. Its head holds only that mask.
            return upsample_flow(flow_16x_23, weight_update, 16)
        info = to_float32(flow_update[:, 8:12])
        flow, _ = self._upsample_data(flow_16x_23, info, to_float32(weight_update[:, 16 * 16 * 9 :]))
        return flow
