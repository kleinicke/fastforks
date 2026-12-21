import torch
import torch.nn as nn
import torch.nn.functional as F

# fastforks: relative imports; laplacian (training only), PyTorchModelHubMixin, dataset class labels (auxiliary
# classification, off) and build_backbone's pretrained loading removed
from fastforks.shared.swin_v1 import swin_v1_l, swin_v1_t

from .config import Config
import contextvars
from collections.abc import Callable

# fastforks: every resize goes through `interpolate`, F.interpolate unless the kernels backend sets `INTERPOLATE` for
# its forward (fastforks.kernels.bilinear_cl, same bits)
INTERPOLATE = contextvars.ContextVar('INTERPOLATE', default=F.interpolate)


def interpolate(*args, **kwargs):
    return INTERPOLATE.get()(*args, **kwargs)


# fastforks: the multi-scale input's `cat([x, resize(x_)])`; the kernels backend sets `CAT_RESIZED`
# (bilinear_cl.cat_resized: the resize written straight into the cat's channels, same bits)
CAT_RESIZED = contextvars.ContextVar('CAT_RESIZED', default=None)


def _cat_resized(x, x_):
    cat_resized = CAT_RESIZED.get()
    if cat_resized is not None:
        return cat_resized(x, x_, align_corners=True)
    return torch.cat([x, interpolate(x_, size=x.shape[2:], mode='bilinear', align_corners=True)], dim=1)


# fastforks: the decoder's `cat((a + b, detail), 1)` with the sum written straight into the concatenation's first
# channels, the kernels backend's choice (`SUM_CAT`, fp16 channels-last; same values, one read and write of the sum
# less). `_sum` defers the sum to `_cat_tail`, which allocates the result where the cat did.
SUM_CAT = contextvars.ContextVar('SUM_CAT', default=False)


class _Sum:
    def __init__(self, a, b):
        self.a, self.b, self.shape = a, b, a.shape  # `shape`: image2patches' patch_ref


def _sum(a, b, tail_channels):
    return _Sum(a, b) if tail_channels and SUM_CAT.get() else a + b


def _cat_tail(x, tail):
    if not isinstance(x, _Sum):
        return torch.cat((x, tail), 1)
    a, c = x.a, x.a.shape[1]
    out = torch.empty((a.shape[0], c + tail.shape[1], *a.shape[2:]), device=a.device, dtype=a.dtype,
                      memory_format=torch.channels_last)
    torch.add(a, x.b, out=out[:, :c])
    out[:, c:].copy_(tail)
    return out

from .modules.decoder_blocks import BasicDecBlk, ResBlk
from .modules.lateral_blocks import BasicLatBlk
from .modules.aspp import ASPP, ASPPDeformable


def image2patches(image, grid_h=2, grid_w=2, patch_ref=None, transformation='b c (hg h) (wg w) -> (b hg wg) c h w'):
    if patch_ref is not None:
        grid_h, grid_w = image.shape[-2] // patch_ref.shape[-2], image.shape[-1] // patch_ref.shape[-1]
    # fastforks: einops rearrange -> view / permute of the one pattern the decoder uses
    assert transformation == 'b c (hg h) (wg w) -> b (c hg wg) h w'
    b, c, h, w = image.shape
    patches = image.view(b, c, grid_h, h // grid_h, grid_w, w // grid_w).permute(0, 1, 2, 4, 3, 5).reshape(b, c * grid_h * grid_w, h // grid_h, w // grid_w)
    return patches

# fastforks: patches2image (unused at inference) removed

class BiRefNet(nn.Module):  # fastforks: no PyTorchModelHubMixin
    def __init__(self, bb='swin_v1_l'):  # fastforks: the backbone as an argument (upstream: config.py), not pretrained
        super(BiRefNet, self).__init__()
        self.config = Config(bb)
        self.epoch = 1
        self.bb = {'swin_v1_l': swin_v1_l, 'swin_v1_t': swin_v1_t}[bb]()  # fastforks: build_backbone

        channels = self.config.lateral_channels_in_collection

        # fastforks: auxiliary classification head removed (config.auxiliary_classification is False)

        if self.config.squeeze_block:
            self.squeeze_module = nn.Sequential(*[
                {'BasicDecBlk': BasicDecBlk, 'ResBlk': ResBlk}[self.config.squeeze_block.split('_x')[0]](channels[0]+sum(self.config.cxt), channels[0])  # fastforks: no eval
                for _ in range(int(self.config.squeeze_block.split('_x')[1]))
            ])

        self.decoder = Decoder(channels)

        if self.config.freeze_bb:
            # Freeze the backbone...
            for key, value in self.named_parameters():
                if 'bb.' in key and 'refiner.' not in key:
                    value.requires_grad = False

    def forward_enc(self, x):
        if self.config.bb in ['vgg16', 'vgg16bn', 'resnet50']:
            x1 = self.bb.conv1(x); x2 = self.bb.conv2(x1); x3 = self.bb.conv3(x2); x4 = self.bb.conv4(x3)
        else:
            x1, x2, x3, x4 = self.bb(x)
        if self.config.mul_scl_ipt:
            B, C, H, W = x.shape
            x_pyramid = interpolate(x, size=(H//2, W//2), mode='bilinear', align_corners=True)
            if self.config.mul_scl_ipt == 'cat':
                if self.config.bb in ['vgg16', 'vgg16bn', 'resnet50']:
                    x1_ = self.bb.conv1(x_pyramid); x2_ = self.bb.conv2(x1_); x3_ = self.bb.conv3(x2_); x4_ = self.bb.conv4(x3_)
                else:
                    x1_, x2_, x3_, x4_ = self.bb(x_pyramid)
                x1, x2, x3, x4 = (_cat_resized(a, b) for a, b in ((x1, x1_), (x2, x2_), (x3, x3_), (x4, x4_)))
            elif self.config.mul_scl_ipt == 'add':
                x1_, x2_, x3_, x4_ = self.bb(x_pyramid)
                x1 = x1 + interpolate(x1_, size=x1.shape[2:], mode='bilinear', align_corners=True)
                x2 = x2 + interpolate(x2_, size=x2.shape[2:], mode='bilinear', align_corners=True)
                x3 = x3 + interpolate(x3_, size=x3.shape[2:], mode='bilinear', align_corners=True)
                x4 = x4 + interpolate(x4_, size=x4.shape[2:], mode='bilinear', align_corners=True)
        class_preds = self.cls_head(self.avgpool(x4).view(x4.shape[0], -1)) if self.training and self.config.auxiliary_classification else None
        if self.config.cxt:
            x4 = torch.cat(
                (
                    *[
                        interpolate(x1, size=x4.shape[2:], mode='bilinear', align_corners=True),
                        interpolate(x2, size=x4.shape[2:], mode='bilinear', align_corners=True),
                        interpolate(x3, size=x4.shape[2:], mode='bilinear', align_corners=True),
                    ][-len(self.config.cxt):],
                    x4
                ),
                dim=1
            )
        return (x1, x2, x3, x4), class_preds

    def forward_ori(self, x):
        ########## Encoder ##########
        (x1, x2, x3, x4), class_preds = self.forward_enc(x)
        if self.config.squeeze_block:
            x4 = self.squeeze_module(x4)
        ########## Decoder ##########
        features = [x, x1, x2, x3, x4]
        # fastforks: training-only gradient labels (kornia laplacian) removed
        scaled_preds = self.decoder(features)
        return scaled_preds, class_preds

    def forward(self, x):
        scaled_preds, class_preds = self.forward_ori(x)
        class_preds_lst = [class_preds]
        return [scaled_preds, class_preds_lst] if self.training else scaled_preds


class Decoder(nn.Module):
    # fastforks kernels: the runner sets the fp16 detail branch as one kernel (birefnet_ops.detail_head)
    detail_head: Callable[[torch.Tensor, torch.Tensor], torch.Tensor] | None = None

    def __init__(self, channels):
        super(Decoder, self).__init__()
        self.config = Config()
        DecoderBlock = {'BasicDecBlk': BasicDecBlk, 'ResBlk': ResBlk}[self.config.dec_blk]  # fastforks: no eval
        LateralBlock = {'BasicLatBlk': BasicLatBlk}[self.config.lat_blk]

        self.bbs_without_pyramid = ['vit', 'dino']
        self.use_pyramid_neck = any(bb_without_pyramid in self.config.bb for bb_without_pyramid in self.bbs_without_pyramid)
        if self.use_pyramid_neck:
            self.manually_controlled_decoder_in_channels = [c * (1 + int(self.config.mul_scl_ipt == 'cat')) for c in (1536, 768, 384, 192)]     # Use the channels of swin_v1_l as default.
            self.pyramid_neck_x4 = LateralBlock(channels[0], self.manually_controlled_decoder_in_channels[0])
            self.pyramid_neck_x3 = LateralBlock(channels[1], self.manually_controlled_decoder_in_channels[1])
            self.pyramid_neck_x2 = LateralBlock(channels[2], self.manually_controlled_decoder_in_channels[2])
            self.pyramid_neck_x1 = LateralBlock(channels[3], self.manually_controlled_decoder_in_channels[3])

        if self.config.dec_ipt:
            self.split = self.config.dec_ipt_split
            N_dec_ipt = 64
            DBlock = SimpleConvs
            ic = 64
            ipt_cha_opt = 1
            ipt_blk_in_channels = [2**i*3 for i in (10, 8, 6, 4, 0)] if self.split else [3] * 5
            ipt_blk_out_channels = [[N_dec_ipt, channels[i]//8][ipt_cha_opt] for i in range(4)]
            self.ipt_blk5 = DBlock(ipt_blk_in_channels[0], ipt_blk_out_channels[0], inter_channels=ic)
            self.ipt_blk4 = DBlock(ipt_blk_in_channels[1], ipt_blk_out_channels[0], inter_channels=ic)
            self.ipt_blk3 = DBlock(ipt_blk_in_channels[2], ipt_blk_out_channels[1], inter_channels=ic)
            self.ipt_blk2 = DBlock(ipt_blk_in_channels[3], ipt_blk_out_channels[2], inter_channels=ic)
            self.ipt_blk1 = DBlock(ipt_blk_in_channels[4], ipt_blk_out_channels[3], inter_channels=ic)
        else:
            self.split = None

        if self.use_pyramid_neck:
            bb_neck_out_channels = [c for c in self.manually_controlled_decoder_in_channels]
        else:
            bb_neck_out_channels = channels.copy()
        dec_blk_out_channels = [c for c in bb_neck_out_channels[1:]] + [bb_neck_out_channels[-1] // 2]
        if self.config.dec_ipt:
            dec_blk_in_channels = [bb_neck_out_channels[i] + ipt_blk_out_channels[max(0, i - 1)] for i in range(len(bb_neck_out_channels))]

        self.decoder_block4 = DecoderBlock(dec_blk_in_channels[0], dec_blk_out_channels[0])
        self.decoder_block3 = DecoderBlock(dec_blk_in_channels[1], dec_blk_out_channels[1])
        self.decoder_block2 = DecoderBlock(dec_blk_in_channels[2], dec_blk_out_channels[2])
        self.decoder_block1 = DecoderBlock(dec_blk_in_channels[3], dec_blk_out_channels[3])
        self.conv_out1 = nn.Sequential(nn.Conv2d(dec_blk_out_channels[3] + (ipt_blk_out_channels[3] if self.config.dec_ipt else 0), 1, 1, 1, 0))

        # Backbone+PyramidNeck --> lateral block --> DecoderBlock
        self.lateral_block4 = LateralBlock(bb_neck_out_channels[1], dec_blk_out_channels[0])
        self.lateral_block3 = LateralBlock(bb_neck_out_channels[2], dec_blk_out_channels[1])
        self.lateral_block2 = LateralBlock(bb_neck_out_channels[3], dec_blk_out_channels[2])

        if self.config.ms_supervision:
            self.conv_ms_spvn_4 = nn.Conv2d(dec_blk_out_channels[0], 1, 1, 1, 0)
            self.conv_ms_spvn_3 = nn.Conv2d(dec_blk_out_channels[1], 1, 1, 1, 0)
            self.conv_ms_spvn_2 = nn.Conv2d(dec_blk_out_channels[2], 1, 1, 1, 0)

            if self.config.out_ref:
                _N = 16
                self.gdt_convs_4 = nn.Sequential(nn.Conv2d(dec_blk_out_channels[0], _N, 3, 1, 1), nn.BatchNorm2d(_N) if self.config.batch_size > 1 else nn.Identity(), nn.ReLU(inplace=True))
                self.gdt_convs_3 = nn.Sequential(nn.Conv2d(dec_blk_out_channels[1], _N, 3, 1, 1), nn.BatchNorm2d(_N) if self.config.batch_size > 1 else nn.Identity(), nn.ReLU(inplace=True))
                self.gdt_convs_2 = nn.Sequential(nn.Conv2d(dec_blk_out_channels[2], _N, 3, 1, 1), nn.BatchNorm2d(_N) if self.config.batch_size > 1 else nn.Identity(), nn.ReLU(inplace=True))

                self.gdt_convs_pred_4 = nn.Sequential(nn.Conv2d(_N, 1, 1, 1, 0))
                self.gdt_convs_pred_3 = nn.Sequential(nn.Conv2d(_N, 1, 1, 1, 0))
                self.gdt_convs_pred_2 = nn.Sequential(nn.Conv2d(_N, 1, 1, 1, 0))
                
                self.gdt_convs_attn_4 = nn.Sequential(nn.Conv2d(_N, 1, 1, 1, 0))
                self.gdt_convs_attn_3 = nn.Sequential(nn.Conv2d(_N, 1, 1, 1, 0))
                self.gdt_convs_attn_2 = nn.Sequential(nn.Conv2d(_N, 1, 1, 1, 0))

    def forward(self, features):
        if self.training and self.config.out_ref:
            outs_gdt_pred = []
            outs_gdt_label = []
            x, x1, x2, x3, x4, gdt_gt = features
        else:
            x, x1, x2, x3, x4 = features
        size_x1_to_x4_template = [(x.shape[2] // (2 ** i), x.shape[3] // (2 ** i)) for i in (2, 3, 4, 5)]
        if self.use_pyramid_neck:
            x1 = interpolate(x1, size=size_x1_to_x4_template[0], mode='bilinear', align_corners=True)
            x1 = self.pyramid_neck_x1(x1)

            x2 = interpolate(x2, size=size_x1_to_x4_template[1], mode='bilinear', align_corners=True)
            x2 = self.pyramid_neck_x2(x2)

            x3 = interpolate(x3, size=size_x1_to_x4_template[2], mode='bilinear', align_corners=True)
            x3 = self.pyramid_neck_x3(x3)

            x4 = interpolate(x4, size=size_x1_to_x4_template[3], mode='bilinear', align_corners=True)
            x4 = self.pyramid_neck_x4(x4)
        outs = []

        if self.config.dec_ipt:
            patches_batch = image2patches(x, patch_ref=x4, transformation='b c (hg h) (wg w) -> b (c hg wg) h w') if self.split else x
            x4 = torch.cat((x4, self.ipt_blk5(interpolate(patches_batch, size=x4.shape[2:], mode='bilinear', align_corners=True))), 1)
        p4 = self.decoder_block4(x4)
        m4 = self.conv_ms_spvn_4(p4) if self.config.ms_supervision and self.training else None
        if self.config.out_ref:
            p4_gdt = self.gdt_convs_4(p4)
            if self.training:
                # >> GT:
                m4_dia = m4
                gdt_label_main_4 = gdt_gt * interpolate(m4_dia, size=gdt_gt.shape[2:], mode='bilinear', align_corners=True)
                outs_gdt_label.append(gdt_label_main_4)
                # >> Pred:
                gdt_pred_4 = self.gdt_convs_pred_4(p4_gdt)
                outs_gdt_pred.append(gdt_pred_4)
            gdt_attn_4 = self.gdt_convs_attn_4(p4_gdt).sigmoid()
            # >> Finally:
            p4 = p4 * gdt_attn_4
        _p4 = interpolate(p4, size=x3.shape[2:], mode='bilinear', align_corners=True)
        _p3 = _sum(_p4, self.lateral_block4(x3), self.ipt_blk4.conv_out.out_channels if self.config.dec_ipt else 0)  # fastforks: SUM_CAT
        # fastforks: free the consumed decoder workspaces before the larger stages.
        del p4, _p4

        if self.config.dec_ipt:
            patches_batch = image2patches(x, patch_ref=_p3, transformation='b c (hg h) (wg w) -> b (c hg wg) h w') if self.split else x
            _p3 = _cat_tail(_p3, self.ipt_blk4(interpolate(patches_batch, size=x3.shape[2:], mode='bilinear', align_corners=True)))
        p3 = self.decoder_block3(_p3)
        m3 = self.conv_ms_spvn_3(p3) if self.config.ms_supervision and self.training else None
        if self.config.out_ref:
            p3_gdt = self.gdt_convs_3(p3)
            if self.training:
                # >> GT:
                # m3 --dilation--> m3_dia
                # G_3^gt * m3_dia --> G_3^m, which is the label of gradient
                m3_dia = m3
                gdt_label_main_3 = gdt_gt * interpolate(m3_dia, size=gdt_gt.shape[2:], mode='bilinear', align_corners=True)
                outs_gdt_label.append(gdt_label_main_3)
                # >> Pred:
                # p3 --conv--BN--> F_3^G, where F_3^G predicts the \hat{G_3} with xx
                # F_3^G --sigmoid--> A_3^G
                gdt_pred_3 = self.gdt_convs_pred_3(p3_gdt)
                outs_gdt_pred.append(gdt_pred_3)
            gdt_attn_3 = self.gdt_convs_attn_3(p3_gdt).sigmoid()
            # >> Finally:
            # p3 = p3 * A_3^G
            p3 = p3 * gdt_attn_3
        _p3 = interpolate(p3, size=x2.shape[2:], mode='bilinear', align_corners=True)
        _p2 = _sum(_p3, self.lateral_block3(x2), self.ipt_blk3.conv_out.out_channels if self.config.dec_ipt else 0)  # fastforks: SUM_CAT
        del p3, _p3

        if self.config.dec_ipt:
            patches_batch = image2patches(x, patch_ref=_p2, transformation='b c (hg h) (wg w) -> b (c hg wg) h w') if self.split else x
            _p2 = _cat_tail(_p2, self.ipt_blk3(interpolate(patches_batch, size=x2.shape[2:], mode='bilinear', align_corners=True)))
        p2 = self.decoder_block2(_p2)
        m2 = self.conv_ms_spvn_2(p2) if self.config.ms_supervision and self.training else None
        if self.config.out_ref:
            p2_gdt = self.gdt_convs_2(p2)
            if self.training:
                # >> GT:
                m2_dia = m2
                gdt_label_main_2 = gdt_gt * interpolate(m2_dia, size=gdt_gt.shape[2:], mode='bilinear', align_corners=True)
                outs_gdt_label.append(gdt_label_main_2)
                # >> Pred:
                gdt_pred_2 = self.gdt_convs_pred_2(p2_gdt)
                outs_gdt_pred.append(gdt_pred_2)
            gdt_attn_2 = self.gdt_convs_attn_2(p2_gdt).sigmoid()
            # >> Finally:
            p2 = p2 * gdt_attn_2
        _p2 = interpolate(p2, size=x1.shape[2:], mode='bilinear', align_corners=True)
        _p1 = _sum(_p2, self.lateral_block2(x1), self.ipt_blk2.conv_out.out_channels if self.config.dec_ipt else 0)  # fastforks: SUM_CAT
        del p2, _p2

        if self.config.dec_ipt:
            patches_batch = image2patches(x, patch_ref=_p1, transformation='b c (hg h) (wg w) -> b (c hg wg) h w') if self.split else x
            _p1 = _cat_tail(_p1, self.ipt_blk2(interpolate(patches_batch, size=x1.shape[2:], mode='bilinear', align_corners=True)))
        _p1 = self.decoder_block1(_p1)
        # fastforks: fp16 CUDA inference projects _p1 before the resize (below)
        strips = self.config.dec_ipt and _p1.is_cuda and _p1.dtype == torch.float16 and not self.training and not torch.compiler.is_compiling()
        if not strips:
            _p1 = interpolate(_p1, size=x.shape[2:], mode='bilinear', align_corners=True)

        if self.config.dec_ipt:
            patches_batch = image2patches(x, patch_ref=x if strips else _p1, transformation='b c (hg h) (wg w) -> b (c hg wg) h w') if self.split else x  # fastforks: _p1 at x's size
            reference = interpolate(patches_batch, size=x.shape[2:], mode='bilinear', align_corners=True)
            if strips:
                # fastforks: the final projection is pointwise and the resize linear, so _p1's part of it runs first, in
                # fp32: one channel resized instead of 192, no 1024 x 1024 x 192 map (1080p kernels 114 -> 105 ms, 134 MB
                # less peak, RTX 5060 Ti). Two 3x3 convolutions have a two-row halo: the detail branch runs in row strips.
                w = self.conv_out1[0].weight
                c = _p1.shape[1]
                head = F.conv2d(_p1.float(), w[:, :c].float())
                p1_out = interpolate(head, size=x.shape[2:], mode='bilinear', align_corners=True)
                if self.detail_head is not None:  # fastforks kernels: the branch as one kernel
                    p1_out = self.detail_head(reference, p1_out.contiguous())
                else:
                    parts = []
                    height = reference.shape[-2]
                    for start in range(0, height, 256):
                        end = min(start + 256, height)
                        top = max(0, start - 2)
                        bottom = min(height, end + 2)
                        detail = self.ipt_blk1(reference[..., top:bottom, :])[..., start - top:end - top, :]
                        parts.append(F.conv2d(detail, w[:, c:], self.conv_out1[0].bias))
                    p1_out = p1_out + torch.cat(parts, dim=-2)
            else:
                # fastforks: FP32 keeps the original cuDNN convolution shape and rounding.
                p1_out = self.conv_out1(torch.cat((_p1, self.ipt_blk1(reference)), dim=1))
        else:
            p1_out = self.conv_out1(_p1)

        if self.config.ms_supervision and self.training:
            outs.append(m4)
            outs.append(m3)
            outs.append(m2)
        outs.append(p1_out)
        return outs if not (self.config.out_ref and self.training) else ([outs_gdt_pred, outs_gdt_label], outs)


class SimpleConvs(nn.Module):
    def __init__(
        self, in_channels: int, out_channels: int, inter_channels=64
    ) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, inter_channels, 3, 1, 1)
        self.conv_out = nn.Conv2d(inter_channels, out_channels, 3, 1, 1)

    def forward(self, x):
        return self.conv_out(self.conv1(x))
