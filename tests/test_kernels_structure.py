"""The max fusion passes convert as many modules as before `_core.patch.override`: an exact `type(m) is X` check on a
module that an earlier pass already overrode is False (`type(m)` is a per-instance subclass, see `base_type`), so a
later pass silently skips it and kernels runs slower with the same output (the goldens cannot see it). `EXPECTED` was
recorded on main f5927bc and eaac007 (bound-method overrides, no class swap; AANet, FS-S and LAS2-S re-recorded on
main e7cf4f8, where the 10-29..10-31 kernel rounds only added overrides; AANet, BridgeDepth, FS-S, HITNet and NMRF on
main 8f373685, likewise only added overrides; BridgeDepth, CAS-GWCNet, DEFOM, GWCNet, Metric3D, NMRF and PSMNet re-
recorded on v0.3.1 2026-11-29: every count only grew; CFNet, Metric3D, RT-MONSTER++, WAFT-Stereo and ZoeDepth on
2026-12-08, likewise only added overrides; on 2026-12-23 the IGEV types, DEFOM, FS-S and Metric3D lost the z and r convs
of their GRUs, which one merged conv replaces, and AANet, DLNR, LAS2 and MonSter fused more activations; then DEFOM,
FS-S and ZoeDepth routed the convs left on cuDNN; the LayerNorms of the ViTs, GREAT-IGEV, BridgeDepth and NMRF are not
overridden any more: `_core.torch_ops` swaps the function they call; the Linears came with `conv_ops.fuse_linears`, the
BEiT blocks with their fused feed-forward; on 2026-12-24 30 models gained the transposed convs (`_deconv`) and Linears
(`fused`) that left cuDNN and cuBLAS, S2M2 and LAS2 merged convs, MiDaS and ZoeDepth resize through `_core.torch_ops`;
on 2026-12-25 the BatchNormAct2d of the IGEV types, Fast-ACVNet and MoCha joined their convs, MoCha lost the 12 gate
convs that merged ones replace, and CFNet, GwcNet, CAS-GWCNet and PSMNet gained `BasicBlock`):
the smallest variant of each family with a kernels backend plus `_VARIANTS`,
loaded on CUDA and called once at its minimum input size (some passes run on the first call)."""

from __future__ import annotations

import collections
from typing import Any

import pytest
import torch
from torch import nn

from fastforks._core.errors import KernelUnavailableError, WeightsDownloadError
from synth import clip, image, pair, size, track_queries
from test_golden import API, GOLDEN, SMALLEST, TASK

# ref -> (modules, nn.Identity modules, overridden methods as "BaseClass.method": count); recorded on main f5927bc, the
# D1 depth refs (Depth Anything 3, Depth Pro, MoGe, UniK3D) on main eaac007. RAFT-Stereo kernels builds its engine from
# the state dict (no nn.Module), so it has no entry; neither have DA3 metric and mono, whose kernels engine
# (`_FastBackbone`, `_FusedHead`) holds its modules deeper than `held_modules` looks (the other DA3 entries count only
# the camera decoder).
EXPECTED: dict[str, tuple[int, int, dict[str, int]]] = {
    "aanet-sceneflow@1": (  # deform overrides: fused deform_conv kernels; the blocks' epilogues
        668,
        77,
        {
            "AdaptiveAggregationModule.forward": 6,
            "BasicBlock._c1": 12,
            "BasicBlock._c2": 12,
            "BasicBlock.forward": 12,
            "BatchNorm2d.forward": 117,
            "Bottleneck.forward": 7,
            "Conv2d.forward": 171,
            "DeformBottleneck.forward": 6,
            "DeformConv2d.forward": 15,
            "DeformSimpleBottleneck.forward": 9,
            "DisparityEstimation.forward": 1,
            "FeaturePyramidNetwork.forward": 1,
            "ModulatedDeformConv.modulated_deform_conv": 15,
            "SimpleBottleneck.forward": 9,
            "StereoDRNetRefinement.forward": 2,
        },
    ),
    "bridgedepth-sf@1": (
        1229,
        106,
        {
            "Backbone.forward": 1,
            "BridgeDPTHead.forward": 1,
            "Conv2d.forward": 66,
            "ConvTranspose2d._deconv": 2,
            "ConvTranspose2d.forward": 2,
            "DinoVisionTransformer.get_intermediate_layers": 1,
            "InstanceNorm2d.forward": 2,
            "KernelsWindowAttention.attn": 10,
            "Linear.forward": 305,
            "Linear.fused": 305,
            "MemEffAttention.forward": 24,
            "Mlp.forward": 36,
            "NMRF.construct_hypothesis_embedding": 1,
            "ResidualBlock.forward": 6,
            "ResidualConvUnit.forward": 8,
            "Sequential.forward": 2,
        },
    ),
    "c-fast-foundationstereo@1": (
        594,
        79,
        {
            "Conv.forward": 32,
            "Conv2d.forward": 76,
            "Conv3d.forward": 40,
            "ConvTranspose2d.forward": 5,
            "ConvTranspose3d.forward": 5,
            "CostVolumeDisparityAttention.forward": 2,
            "ResnetBasicBlock.forward": 3,
            "ResnetBasicBlock3D.forward": 1,
        },
    ),
    "cas-gwcnet-c-sceneflow@1": (
        692,
        195,
        {
            "BasicBlock.forward": 25,
            "Conv2d.forward": 64,
            "Conv3d.forward": 60,
            "ConvTranspose3d._deconv": 12,
            "ConvTranspose3d.forward": 12,
        },
    ),
    "cfnet-sceneflow@1": (  # hourglass overrides now cover 4 Conv2d (50 -> 46), 2026-12-08
        666,
        188,
        {
            "BasicBlock.forward": 5,
            "Conv2d.forward": 46,
            "Conv3d.forward": 70,
            "ConvTranspose2d._deconv": 4,
            "ConvTranspose2d.forward": 4,
            "ConvTranspose3d._deconv": 12,
            "ConvTranspose3d.forward": 12,
            "Sequential.forward": 3,
            "hourglass.forward": 5,
            "hourglassup.forward": 1,
        },
    ),
    "crestereo-eth3d@1": (
        126,
        0,
        {
            "Conv2d.forward": 38,
            "Linear.forward": 12,
            "Linear.fused": 12,
            "LinearAttention.feature_map": 2,
        },
    ),
    "da3-giant-1.1@1": (11, 0, {}),
    "da3-large-1.1@1": (11, 0, {}),
    "da3nested-giant-large-1.1@1": (11, 0, {}),
    "defom-stereo-vitl-sceneflow@1": (
        826,
        113,
        {
            "BasicEncoder.forward": 1,
            "Conv2d.forward": 154,
            "ConvBlock.forward": 3,
            "ConvTranspose2d._deconv": 4,
            "ConvTranspose2d.forward": 4,
            "DPTFeat.forward": 1,
            "DinoVisionTransformer.get_intermediate_layers": 1,
            "InstanceNorm2d.forward": 18,
            "Linear.forward": 96,
            "Linear.fused": 96,
            "MultiBasicEncoder.forward": 1,
            "ResidualBlock.forward": 20,
            "ResidualConvUnit.forward": 16,
            "Sequential.forward": 1,
        },
    ),
    "depth-anything-v2-s@1": (209, 26, {}),
    "depth-pro@1": (1249, 150, {}),
    "distill-any-depth-s@1": (209, 26, {}),
    "dinov2-vits14@1": (211, 26, {}),
    "dinov3-convnext-tiny@1": (
        0,
        0,
        {},
    ),  # fvm_conv / fvm_seg kernels: tensors only, no nn.Module (recorded 2026-11-01)
    "dinov3-vits16@1": (125, 0, {}),
    "dlnr-middlebury@1": (
        237,
        2,
        {
            "BasicConv.forward": 29,
            "Conv2d.forward": 53,
            "ConvTranspose2d._deconv": 8,
            "ConvTranspose2d.forward": 8,
        },
    ),
    "fast-acvnet-generalization@1": (
        448,
        105,
        {
            "BasicConv.forward": 40,
            "BatchNorm2d.forward": 22,
            "BatchNorm3d.forward": 19,
            "Conv2d.forward": 79,
            "Conv3d.forward": 17,
            "ConvTranspose2d._deconv": 5,
            "ConvTranspose2d.forward": 5,
            "ConvTranspose3d._deconv": 4,
            "ConvTranspose3d.forward": 4,
            "InvertedResidual.forward": 10,
        },
    ),
    "foundationstereo-vit-s@1": (
        993,
        125,
        {
            "BasicConv.forward": 20,
            "Conv2d.forward": 170,
            "Conv3d.forward": 34,
            "Conv3dNormActReduced.forward": 9,
            "ConvTranspose2d._deconv": 7,
            "ConvTranspose2d.forward": 7,
            "ConvTranspose3d._deconv": 3,
            "ConvTranspose3d.forward": 3,
            "DinoVisionTransformer.get_intermediate_layers": 1,
            "FeatureAtt.forward": 5,
            "InstanceNorm2d.forward": 18,
            "Linear.forward": 118,
            "Linear.fused": 118,
            "ResidualBlock.forward": 14,
            "ResidualConvUnit.forward": 8,
            "ResnetBasicBlock3D.forward": 3,
            "Sequential.forward": 1,
        },
    ),
    "gwcnet-g-sceneflow@1": (
        477,
        134,
        {
            "BasicBlock.forward": 25,
            "Conv2d.forward": 55,
            "Conv3d.forward": 30,
            "ConvTranspose3d._deconv": 6,
            "ConvTranspose3d.forward": 6,
        },
    ),
    "great-igev-eth3d@1": (  # recorded on attempt/igevpp-max (new family overrides)
        901,
        97,
        {
            "BasicConv.forward": 27,
            "BasicConv_IN.forward": 15,
            "BatchNorm2d.forward": 40,
            "BatchNorm3d.forward": 20,
            "Conv2d.forward": 280,
            "Conv3d.forward": 17,
            "ConvTranspose2d._deconv": 7,
            "ConvTranspose2d.forward": 7,
            "ConvTranspose3d._deconv": 3,
            "ConvTranspose3d.forward": 3,
            "ExcitiveAttentionHourglassEncoder.disparity": 1,
            "ExcitiveAttentionVolume.cost_volume": 1,
            "FeedForwardLayer.forward": 16,
            "InstanceNorm2d.forward": 19,
            "InvertedResidual.forward": 10,
            "Linear.forward": 30,
            "Linear.fused": 30,
            "MultiBasicEncoder.forward": 1,
            "OutlookAttentionLayer.forward": 4,
            "ResidualBlock.forward": 14,
            "VolumeTransformerBlock.forward": 6,
        },
    ),
    "hitnet-eth3d@1": (166, 0, {"LevelInit.init_cost": 5, "LevelProp.tile_sad": 5, "Refinement.refine_sad": 3}),
    "igev-plusplus-eth3d@1": (  # recorded on attempt/igevpp-max
        734,
        97,
        {
            "BasicConv.forward": 78,
            "BasicConv_IN.forward": 7,
            "BatchNorm2d.forward": 33,
            "Conv2d.forward": 165,
            "Conv3d.forward": 42,
            "ConvTranspose2d._deconv": 7,
            "ConvTranspose2d.forward": 7,
            "ConvTranspose3d._deconv": 9,
            "ConvTranspose3d.forward": 9,
            "FeatureAtt.forward": 18,
            "InstanceNorm2d.forward": 40,
            "InvertedResidual.forward": 10,
            "MultiBasicEncoder.forward": 1,
            "ResidualBlock.forward": 14,
        },
    ),
    "igev-stereo-kitti12@1": (
        525,
        97,
        {
            "BasicConv.forward": 24,
            "BasicConv_IN.forward": 13,
            "BatchNorm2d.forward": 41,
            "BatchNorm3d.forward": 16,
            "Conv2d.forward": 130,
            "Conv3d.forward": 14,
            "ConvTranspose2d._deconv": 7,
            "ConvTranspose2d.forward": 7,
            "ConvTranspose3d._deconv": 3,
            "ConvTranspose3d.forward": 3,
            "InstanceNorm2d.forward": 16,
            "InvertedResidual.forward": 10,
            "MultiBasicEncoder.forward": 1,
            "ResidualBlock.forward": 14,
        },
    ),
    "las2-s@1": (  # AttentionModule + Conv2d overrides of the kernel round (10-29)
        370,
        78,
        {
            "AttentionModule.forward": 3,
            "BatchNorm2d.forward": 4,
            "Conv2d.forward": 105,
            "ConvTranspose2d._deconv": 7,
            "ConvTranspose2d.forward": 7,
            "InstanceNorm2d.forward": 3,
        },
    ),
    # SD2 kernels networks drop their prompt and timestep projections once the constants are computed (5caeed3ad).
    "lotus-normal-d-v1-1@1": (
        795,
        48,
        {
            "Linear.forward": 168,
            "Linear.fused": 168,
        },
    ),
    "marigold-depth-v1-1@1": (
        795,
        48,
        {
            "Linear.forward": 168,
            "Linear.fused": 168,
        },
    ),
    "marigold-normals-lcm-v0-1@1": (
        795,
        48,
        {
            "Linear.forward": 168,
            "Linear.fused": 168,
        },
    ),
    "metric3d-vit-large@1": (
        578,
        52,
        {
            "Conv2d.forward": 59,
            "Conv2d.lora_dropout": 56,
            "ConvGRU.forward": 3,
            "ConvTranspose2d._deconv": 1,
            "ConvTranspose2d.forward": 1,
            "ConvTranspose2d.lora_dropout": 1,
            "LayerNorm2d.forward": 18,
            "Linear.forward": 96,
            "Linear.fused": 96,
            "LoRALinear.fused": 8,
            "LoRALinear.lora_dropout": 8,
            "RAFTDepthNormalDPT5.upsample_flow": 1,
            "Readout.forward": 4,
            "Sequential.forward": 3,
            "Token2Feature.forward": 4,
        },
    ),
    "midas-dpt-beit-large-512@1": (
        330,
        1,
        {
            "Block._ff_fused": 24,
            "Block.forward": 24,
            "ConvTranspose2d._deconv": 2,
            "DPTDepthModel.forward_transformer": 1,
            "Linear.forward": 100,
            "Linear.fused": 100,
        },
    ),
    "mocha-v1-sceneflow@1": (  # BasicConv 24 -> 53: feature.BasicConv (2-D) fused too (attempt/stereo-depth-speed)
        1330,
        190,
        {
            "BasicConv.forward": 53,
            "BasicConv_IN.forward": 16,
            "BatchNorm2d.forward": 72,
            "BatchNorm3d.forward": 16,
            "BatchNormAct2d.forward": 5,
            "Conv2d.forward": 415,
            "Conv3d.forward": 17,
            "ConvTranspose2d._deconv": 15,
            "ConvTranspose2d.forward": 15,
            "ConvTranspose3d._deconv": 3,
            "ConvTranspose3d.forward": 3,
            "EdgeResidual.forward": 12,
            "InstanceNorm2d.forward": 16,
            "InvertedResidual.forward": 51,
            "MultiBasicEncoder.forward": 1,
            "ResidualBlock.forward": 14,
        },
    ),
    "moge-2-vitl-normal@1": (419, 50, {}),
    "moge-2-vits-normal@1": (215, 26, {}),
    "moge-3-vitl@1": (497, 50, {}),
    "monster-mix-all@1": (
        967,
        89,
        {
            "BasicConv.forward": 24,
            "BasicConv_IN.forward": 8,
            "BasicConv_now.forward": 29,
            "BatchNorm2d.forward": 37,
            "BatchNorm3d.forward": 16,
            "Conv2d.forward": 184,
            "Conv3d.forward": 14,
            "ConvTranspose2d._deconv": 19,
            "ConvTranspose2d.forward": 19,
            "ConvTranspose3d._deconv": 3,
            "ConvTranspose3d.forward": 3,
            "DinoVisionTransformer.get_intermediate_layers": 1,
            "InstanceNorm2d.forward": 17,
            "Linear.forward": 96,
            "Linear.fused": 96,
        },
    ),
    "monster-plusplus-mix-all@1": (
        967,
        89,
        {
            "BasicConv.forward": 24,
            "BasicConv_IN.forward": 8,
            "BasicConv_now.forward": 29,
            "BatchNorm2d.forward": 37,
            "BatchNorm3d.forward": 16,
            "Conv2d.forward": 184,
            "Conv3d.forward": 14,
            "ConvTranspose2d._deconv": 19,
            "ConvTranspose2d.forward": 19,
            "ConvTranspose3d._deconv": 3,
            "ConvTranspose3d.forward": 3,
            "DinoVisionTransformer.get_intermediate_layers": 1,
            "InstanceNorm2d.forward": 17,
            "Linear.forward": 96,
            "Linear.fused": 96,
        },
    ),
    "nmrf-sceneflow@1": (
        388,
        2,
        {
            "Backbone.forward": 1,
            "InstanceNorm2d.forward": 2,
            "KernelsWindowAttention.attn": 10,
            "Linear.forward": 107,
            "Linear.fused": 107,
            "ResidualBlock.forward": 6,
        },
    ),
    "psmnet-sceneflow@1": (
        475,
        133,
        {
            "BasicBlock.forward": 25,
            "Conv2d.forward": 61,
            "Conv3d.forward": 22,
            "ConvTranspose3d._deconv": 6,
            "ConvTranspose3d.forward": 6,
        },
    ),
    "rt-monster-plusplus-mix-all@1": (  # + GRU / motion-encoder / disp-head overrides (re-recorded 2026-12-08)
        744,
        74,
        {
            "BasicConv.forward": 13,
            "BasicConv_IN.forward": 11,
            "BasicMultiUpdateBlock.forward": 3,
            "BasicMultiUpdateBlock_mix2.forward": 2,
            "BatchNorm2d.forward": 9,
            "BatchNorm3d.forward": 4,
            "Conv2d.forward": 248,
            "Conv3d.forward": 5,
            "ConvTranspose2d._deconv": 12,
            "ConvTranspose2d.forward": 12,
            "DinoVisionTransformer.get_intermediate_layers": 1,
            "InstanceNorm2d.forward": 20,
            "Linear.forward": 48,
            "Linear.fused": 48,
            "MemEffAttention.forward": 12,
            "Monster.normalize": 1,
        },
    ),
    "s2m2-s@1": (
        875,
        0,
        {
            "AvgPool2d.forward": 12,
            "BasicAttnBlock.forward": 6,
            "CNNEncoder.forward": 1,
            "Conv2d.forward": 196,
            "ConvBlock2D.forward": 18,
            "ConvGRU.forward": 1,
            "ConvTranspose2d._deconv": 3,
            "ConvTranspose2d.forward": 3,
            "DispInit.forward": 1,
            "FeatureFusion.forward": 16,
            "GlobalAttnBlock.forward": 12,
            "GlobalRefiner.forward": 1,
            "Linear.forward": 170,
            "Linear.fused": 170,
            "LocalRefiner.forward": 1,
            "MRT.forward": 1,
            "S2M2.forward_fast": 1,
            "StackedMRT.forward": 1,
            "Unet.forward": 3,
            "UpsampleMask1x.forward": 1,
            "UpsampleMask4x.forward": 1,
        },
    ),
    "selective-igev-eth3d-finetune@1": (
        550,
        97,
        {
            "BasicConv.forward": 24,
            "BasicConv_IN.forward": 13,
            "BatchNorm2d.forward": 41,
            "BatchNorm3d.forward": 16,
            "Conv2d.forward": 142,
            "Conv3d.forward": 14,
            "ConvTranspose2d._deconv": 7,
            "ConvTranspose2d.forward": 7,
            "ConvTranspose3d._deconv": 3,
            "ConvTranspose3d.forward": 3,
            "InstanceNorm2d.forward": 16,
            "InvertedResidual.forward": 10,
            "MultiBasicEncoder.forward": 1,
            "ResidualBlock.forward": 14,
        },
    ),
    "stablenormal-turbo@1": (
        1062,
        69,
        {
            "Linear.forward": 238,
            "Linear.fused": 238,
        },
    ),
    "unidepth-v2-vitl14@1": (
        614,
        80,
        {
            "Conv2d.forward": 1,
            "Linear.forward": 141,
            "Linear.fused": 141,
            "UniDepthV2.stacking_fn": 1,
        },
    ),
    "unik3d-vitl@1": (482, 50, {}),
    "waft-stereo-s@1": (
        1376,
        285,
        {
            "Attention.flash": 24,
            "Attention.forward": 24,
            "Block.forward": 24,
            "Conv2d.forward": 173,
            "ConvTranspose2d._deconv": 12,
            "ConvTranspose2d.forward": 12,
            "DAv2Encoder.forward": 1,
            "DinoVisionTransformer.get_intermediate_layers": 1,
            "InstanceNorm2d.forward": 92,
            "Linear.forward": 144,
            "Linear.fused": 144,
            "Mlp.forward": 11,
            "resconv.forward": 46,
        },
    ),
    "zoedepth-nk@1": (
        486,
        1,
        {
            "AttractorLayerUnnormed.forward": 8,
            "Block._ff_fused": 24,
            "Block.forward": 24,
            "Conv2d.forward": 36,
            "ConvTranspose2d._deconv": 2,
            "DPTDepthModel.forward_transformer": 1,
            "Linear.forward": 110,
            "Linear.fused": 110,
            "LogBinomial.act": 2,
            "MidasCore.prep": 1,
            "NonDynamicallyQuantizableLinear.forward": 4,
            "NonDynamicallyQuantizableLinear.fused": 4,
            "Sequential.forward": 17,
            "TransformerEncoderLayer.activation": 4,
        },
    ),
}


def held_modules(obj: Any, depth: int = 3, seen: set[int] | None = None) -> list[nn.Module]:
    """The modules an object holds, through attributes, lists, tuples and dicts."""
    seen = set() if seen is None else seen
    if id(obj) in seen or depth < 0:
        return []
    seen.add(id(obj))
    if isinstance(obj, nn.Module):
        return [obj]
    if isinstance(obj, dict):
        items = list(obj.values())
    elif isinstance(obj, (list, tuple)):
        items = list(obj)
    elif hasattr(obj, "__dict__") and not isinstance(obj, (type, torch.Tensor)):
        items = list(vars(obj).values())
    else:
        return []
    return [m for v in items for m in held_modules(v, depth - 1, seen)]


def _methods(m: nn.Module) -> list[str]:
    """Methods set on this instance: `__dict__` callables (bound methods, closures) and `override` methods."""
    own = [k for k, v in vars(m).items() if callable(v) and not isinstance(v, (nn.Module, torch.Tensor, type))]
    return sorted({*own, *(k for k, _ in getattr(type(m), "_fastforks_methods", ()))})


def structure(model: Any) -> tuple[int, int, dict[str, int]]:
    """(modules, nn.Identity modules, overridden methods) of everything the loaded model's runner holds."""
    mods = {id(s): s for r in held_modules(model._runner) for s in r.modules()}
    base = {k: getattr(type(m), "_fastforks_base", type(m)) for k, m in mods.items()}
    over = collections.Counter(f"{base[k].__name__}.{n}" for k, m in mods.items() for n in _methods(m))
    return len(mods), sum(b is nn.Identity for b in base.values()), dict(sorted(over.items()))


def load_and_call(ref: str) -> Any:
    task = TASK[ref]
    m = API[task].load(ref, mode="kernels", device="cuda")
    hw = size(m.variant.io.min_size)
    if task == "tracking":
        m(clip(4, *hw), track_queries())
    else:
        m(*pair(*hw)) if task in {"stereo", "flow", "matching", "interpolation"} else m(image(*hw))
    return m


# Variants whose kernels passes see other modules than their family's smallest (other backbone, head or nesting).
_VARIANTS = {
    "da3-giant-1.1@1",
    "da3-large-1.1@1",
    "da3mono-large@1",
    "da3nested-giant-large-1.1@1",
    "moge-2-vitl-normal@1",
    "moge-3-vitl@1",
}
MAX_REFS = sorted(r for r in {*SMALLEST, *_VARIANTS} if r in GOLDEN and "kernels" in API[TASK[r]].model_card(r).modes)


@pytest.mark.model
@pytest.mark.gpu
@pytest.mark.filterwarnings("ignore:.*was called without intrinsics:UserWarning")
@pytest.mark.parametrize("ref", MAX_REFS)
def test_kernels_passes_convert_as_before(ref):
    if not torch.cuda.is_available():
        pytest.skip("no CUDA")
    if ref not in EXPECTED:
        pytest.skip(f"{ref}: no recorded structure")
    try:
        model = load_and_call(ref)
    except (WeightsDownloadError, KernelUnavailableError) as e:  # weights or kernel binaries not local (offline)
        pytest.skip(f"{ref}: not available locally: {e}")
    assert structure(model) == EXPECTED[ref]
