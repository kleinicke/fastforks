"""Measured Linux CUDA graph eligibility for selected workloads."""

from typing import TypeAlias

TensorSignature: TypeAlias = tuple[str, tuple[int, ...]]
MeasuredKey: TypeAlias = tuple[str, str, str, str, tuple[int, int] | tuple[TensorSignature, ...]]

_HostRuntime: TypeAlias = tuple[str, str, str, str | None, str | None, str | None, str | None, int]
_Resources: TypeAlias = tuple[tuple[str, ...], tuple[str, ...]]
_Profile: TypeAlias = tuple[
    str, str, str, str | None, str | None, str | None, str | None, int, tuple[str, ...], tuple[str, ...]
]

_RTX_5060_TI = "NVIDIA GeForce RTX 5060 Ti"

# Torch version, GPU, allocator, allocator env aliases, Triton fusion, OMP threads, Torch threads.
_TORCH_214_NATIVE: _HostRuntime = ("2.14.1+cu130", _RTX_5060_TI, "native", None, None, None, "4", 1)
_TORCH_214_ASYNC: _HostRuntime = ("2.14.1+cu130", _RTX_5060_TI, "cudaMallocAsync", None, None, None, "4", 1)
_TORCH_214_ASYNC_FOUR_THREADS: _HostRuntime = (
    "2.14.1+cu130",
    _RTX_5060_TI,
    "cudaMallocAsync",
    None,
    None,
    None,
    "4",
    4,
)
_TORCH_214_ASYNC_TRITON_FUSION: _HostRuntime = (
    "2.14.1+cu130",
    _RTX_5060_TI,
    "cudaMallocAsync",
    None,
    None,
    "1",
    "4",
    1,
)
_TORCH_215_ASYNC: _HostRuntime = ("2.15.0+cu132", _RTX_5060_TI, "cudaMallocAsync", None, None, None, "4", 1)

# Resources retain ordered official checkpoint digests and sorted binary tags.
_FVM_BINARIES = (
    "fvm_conv@6d85b96c7969:sm_120",
    "fvm_extra@3208ce525a91:sm_120",
    "fvm_mb@720dd3f29bf7:sm_120",
    "fvm_r3@f54eb890e23c:sm_120",
)
_FVM_KERNELS = ("cudnn_hacc@cudnn92400", *_FVM_BINARIES)
_DETR_OPS = "detr_ops@7cfd6c121e8f:sm_120"  # RT-DETR / D-FINE / DEIM / RT-DETRv4 (with cudnn_hacc and fvm_conv)
_YUNET_KERNELS = ("box_nms@daa010d75e1a:sm_120", *_FVM_KERNELS)
_TAPNEXT_KERNELS = ("fvm_conv@6d85b96c7969:sm_120", "tapnext_state@be3777b468c9:sm_120")
_RAFT_CUDA_KERNELS = ("cutlass_conv@988138e042cb:sm_120", "raft_flow@6e1c8530f1b3:sm_120")
_RAFT_KERNELS = ("cudnn_hacc@cudnn92400", *_RAFT_CUDA_KERNELS)
_CRESTEREO_KERNELS = (
    "crestereo@4e3c00b2d395:sm_120",
    "cudnn_hacc@cudnn92400",
    "cutlass_conv@988138e042cb:sm_120",
    "fastbb@7d058322634d:sm_120",
    "igev@9e0975f1e04d:sm_120",
)
# Every profile with fvm_seg 41af7fb27ec2 (fused stem_ln_h) was re-measured 2026-12-21 with
# `_graph_tuning.tune_request`: exact, steady 1.22-2.85x on 1080 profiles. Receipt SHA-256
# 889259b68c8abf5aa6cbdf0092ed04046665724d11b030780dcae42f5f1c20e2; the one noisy reject (convnext_tiny 384 Pillow
# 1080x1920, one thread) passed 6/6 reruns, receipt 15ae13f5d4d856bb3031508e44b0ec385fe24fb079598f8a46b3d599bd82f1ac.
_CONVNEXT_KERNELS = ("fs@f6f8de2cca1e:sm_120", "fvm_conv@6d85b96c7969:sm_120", "fvm_seg@41af7fb27ec2:sm_120")
_IGEV_KERNELS = ("cudnn_hacc@cudnn92400", "cutlass_conv@988138e042cb:sm_120", "igev@9e0975f1e04d:sm_120")
# u2net-class nets launch igev's affine/act kernels (shipped build 9e0975f1e04d) and fvm_conv max pools.

_BIOCLIP_2_TEXT: _Resources = (
    ("fvm_conv@6d85b96c7969:sm_120",),
    (
        "1bf947e96e943fe50efd5c3e26c37f843a2fa3c358967719a68c8a6d17ce68c8",
        "b7b2bf6fbc95799e42630e394cf95803892ab447c1a8ab629dbc82fbeaf7dfef",
        "5047b556ce86ccaf6aa22b3ffccfc52d391ea4accdab9c2f2407da5b742d4363",
        "f526393189112391ce6f9795d4695f704121ce452c3aad1f5335cc41337eba85",
    ),
)
_BIOCLIP_TEXT: _Resources = (
    ("fvm_conv@6d85b96c7969:sm_120",),
    (
        "86d418d7046fa9212ab70eb7cb3deeef02be46f39d7948bad5dc7649f8277208",
        "e380384f0c30d425d8c6c40f24471f9dd497fbdfa734a89c461a94aee95f0ef4",
        "5047b556ce86ccaf6aa22b3ffccfc52d391ea4accdab9c2f2407da5b742d4363",
        "f526393189112391ce6f9795d4695f704121ce452c3aad1f5335cc41337eba85",
    ),
)
_YUNET_N: _Resources = (_YUNET_KERNELS, ("9c7c9e14a4d60e57491d77e4d8b0d451bd834f300e05c0dea7fd1f6533817b06",))
_YUNET_S: _Resources = (_YUNET_KERNELS, ("f2688fecd5aef7d204d04ca12ff377b724978abbe5955740bc67280d99ffe4d6",))
_RETINAFACE_MOBILENET: _Resources = (
    ("box_nms@daa010d75e1a:sm_120", *_FVM_KERNELS),
    ("2979b33ffafda5d74b6948cd7a5b9a7a62f62b949cef24e95fd15d2883a65220",),
)
_TAPNEXT: _Resources = (_TAPNEXT_KERNELS, ("19de6b1495555c2afb4b56e823a3f3c2fd7236eea05c53d98feab3cccd1b4a28",))
_TAPNEXT_PP: _Resources = (_TAPNEXT_KERNELS, ("cb96a43444ccb4fbdb25d800b88c7ba196179a526e78f01b021a16b1c1eff6da",))
_RAFT_SMALL_WEIGHTS = ("01064c6dba73b0fc9fc8edf772248560a00a3acfd62ac6677e9eeebad9680e27",)
_RAFT_SMALL: _Resources = (_RAFT_KERNELS, _RAFT_SMALL_WEIGHTS)
_RAFT_LARGE: _Resources = (_RAFT_KERNELS, ("ff5fadd56d26b40647388883af1547351ea17868b765c05b27231e72dd16a322",))
_CRESTEREO_ETH3D: _Resources = (
    _CRESTEREO_KERNELS,
    ("6a11b16a121d36077231ee65a793c7e60ba91d8fe7fe9475688fb5145c44596e",),
)
_RAFT_SMALL_ALTERNATE: _Resources = (
    ("cudnn_hacc@cudnn92600", *_RAFT_CUDA_KERNELS),
    _RAFT_SMALL_WEIGHTS,
)
_DINOV3_CONVNEXT_BASE: _Resources = (
    _CONVNEXT_KERNELS,
    ("ec90bd798b5fc5b8e30443796a6c24a7a73e28ad85c6c0ceda78b1d249a694cc",),
)
_DINOV3_CONVNEXT_SMALL: _Resources = (
    _CONVNEXT_KERNELS,
    ("8182492b73345ceb449ed6be0de486d778a73afb273ba2684de785a71ef1da9d",),
)
_DINOV3_CONVNEXT_TINY: _Resources = (
    _CONVNEXT_KERNELS,
    ("bd30a9459d6149564ef53af6e8a1999980953b009b94cde836ac1bac4d339cb2",),
)
_SEGNEXT_S: _Resources = (
    (*_FVM_BINARIES, "seg_conv@92d550ed3c7e:sm_120", "seg_up@28c57b50bfb8:sm_120"),
    ("ae9f7baa30817e62e36c9058ea3eeab0952baa3ce7ce52afef01423f68cbe1d8",),
)
# cudnn_hacc re-measured 2026-12-20 (_graph_tuning, 384x640): steady 10.22 -> 4.58 ms, peak 128/166 MiB.
_NEUFLOW_V2_SINTEL: _Resources = (
    ("cudnn_hacc@cudnn92400", "raft_flow@6e1c8530f1b3:sm_120"),
    ("9bc12c9ef8298e3cca08a33a04bf99b63dc989e16808daca0c10ac5be4291eb1",),
)
_NEUFLOW_V2_THINGS: _Resources = (
    _NEUFLOW_V2_SINTEL[0],
    ("733d13b1b2202adefcc99bd1f0fceb89fc90da5479f9826fa3f17ff42c4bdbe0",),
)
_LAS2_S: _Resources = (
    (*_IGEV_KERNELS, "stereo_ops@7ebc7fe3c176:sm_120"),
    ("dda5ad5495710466f7e5c5a2dff395223893ef68a17d57d88e7ea7dfbb9d08e1",),
)
_LAS2_M: _Resources = (_LAS2_S[0], ("c41b61efce9b36e6b8b38b580421cd20cc9e84a47f0f45361767281938f69696",))
_GWCNET_GC: _Resources = (
    ("cfnet_volume@705cd0d85dc1:sm_120", *_IGEV_KERNELS, "stereo_regress@bbb6c0b528b5:sm_120"),
    ("95c9647f4896af1c9a3f2bb2e9989a569dde57c31b5a1b7830379b1d3434d13a",),
)
_BISENET_FACE_PARSING: _Resources = (
    _IGEV_KERNELS,
    ("468e13ca13a9b43cc0881a9f99083a430e9c0a38abd935431d1c28ee94b26567",),
)
_PSMNET: _Resources = (
    (*_IGEV_KERNELS, "stereo_regress@bbb6c0b528b5:sm_120"),
    ("eb3029f7ed5e62eae26dff42e3e5a44d47f014292ff680c7d76adca4749a9113",),
)
_S2M2_S: _Resources = (
    ("cudnn_hacc@cudnn92400", "s2m2@73d0d3fa70d2:sm_120", "s2m2_cutlass@11329d0c5f1a:sm_120"),
    ("93f7177d8159d6666506df3abb0cdd75473614fab0e39f25e397acade0f9e241",),
)
# window_norm@728c7cfd1e3d (shifted-window kernels) re-qualified on every pinned host runtime, 2026-12-21
# (results/2026-12-21_swin_norm.md).
_INSPYRENET_FAST: _Resources = (
    (
        "bilinear_cl@3306a46992a1:sm_120",
        "fvm_conv@6d85b96c7969:sm_120",
        "image_normalize@592f5511307a:sm_120",
        "sr_conv@dd0c4e65928d:sm_120",
        "swin_attn@b555019b2ea8:sm_120",
        "vit_gemm@1ace44bff523:sm_120",
        "window_norm@728c7cfd1e3d:sm_120",
    ),
    ("e61ed7e85763dd83a796e1d650ea78604fff524121750858c54a6b560ac58c82",),
)
_NAFNET_GOPRO: _Resources = (
    ("cudnn_hacc@cudnn92400", "dpt_fused@2dd983796ead:sm_120", "nafnet_gate@95f8dd127200:sm_120"),
    ("329d3ab4077b8d6b7ff61de376e483714667960bf85be027bf4335cda701196f",),
)
_HITNET_MIDDLEBURY: _Resources = (
    ("hitnet@b6939c7df8dc:sm_120", "hitnet_conv@2f47e916a370:sm_120"),
    ("cc386fbb3181932e9ca9ac77f4a7bafc16f605ee490d5a0466b22f3df5e77fb0",),
)
_EFFICIENTFORMERV2_L: _Resources = (_FVM_KERNELS, ("a92de90055b116562f85322e596494829e54d86c56471652e3c07ed39957c92a",))


_ANYCALIB_KERNELS = ("cudnn_hacc@cudnn92400", "dpt_fused@2dd983796ead:sm_120", "fastbb@7d058322634d:sm_120")
_GEOCALIB_KERNELS = ("cudnn_hacc@cudnn92400",)
_FVM_CONV_ONLY = (_FVM_BINARIES[0],)
_ZIPDEPTH_BASE: _Resources = (
    ("fvm_conv@6d85b96c7969:sm_120",),
    ("a55910bb0b99c8c5e641cb9206e810b269690ad94e8a2ef08c827c4679391a65",),
)


_HRNET_W32_KERNELS = (
    "cudnn_hacc@cudnn92400",
    "fvm_conv@6d85b96c7969:sm_120",
    "fvm_extra@3208ce525a91:sm_120",
    "fvm_mb@720dd3f29bf7:sm_120",
    "fvm_r3@f54eb890e23c:sm_120",
    "halo_conv@3d82be92645c:sm_120",
    "pose_warp@1589e39c4cb2:sm_120",
)
# window_norm@728c7cfd1e3d (shifted-window kernels) re-qualified on every pinned host runtime, 2026-12-21
# (results/2026-12-21_swin_norm.md).
_SEGFORMER_B5_ADE20K_KERNELS = (
    "cudnn_hacc@cudnn92400",
    "fvm_conv@6d85b96c7969:sm_120",
    "fvm_extra@3208ce525a91:sm_120",
    "fvm_mb@720dd3f29bf7:sm_120",
    "fvm_r3@f54eb890e23c:sm_120",
    "seg_up@28c57b50bfb8:sm_120",
    "torch_ln@14774effda82:sm_120",
    "window_norm@728c7cfd1e3d:sm_120",
)
_GFPGAN_V1_4_KERNELS = (
    "cudnn_hacc@cudnn92400",
    "dpt_fused@2dd983796ead:sm_120",
    "seg_up@28c57b50bfb8:sm_120",
    "style_weights@bfae2c2ef906:sm_120",
)
_RF_DETR_KEYPOINT_PREVIEW_KERNELS = (
    "fastbb@7d058322634d:sm_120",
    "rfdetr_input@fc544cee4666:sm_120",
    "torch_ln@14774effda82:sm_120",
)
_CODEFORMER_KERNELS = (
    "cudnn_hacc@cudnn92400",
    "cutlass_conv@988138e042cb:sm_120",
    "fvm_conv@6d85b96c7969:sm_120",
    "group_silu@235de3003a5f:sm_120",
    "igev@9e0975f1e04d:sm_120",
    "norm_act@85c1ca5313fb:sm_120",
    "sr_ops@bdc1ebcdeb83:sm_120",
)
_LW_DETR_XLARGE_COCO_KERNELS = ("cudnn_hacc@cudnn92400", "torch_ln@14774effda82:sm_120")
_RF_DETR_SEG_XL_COCO_KERNELS = (
    "fastbb@7d058322634d:sm_120",
    "fvm_conv@6d85b96c7969:sm_120",
    "rfdetr_input@fc544cee4666:sm_120",
    "torch_ln@14774effda82:sm_120",
)
_U2NET_MEASURED_KERNELS = (
    "cudnn_hacc@cudnn92400",
    "cutlass_conv@988138e042cb:sm_120",
    "fvm_conv@6d85b96c7969:sm_120",
    "igev@9e0975f1e04d:sm_120",
    "resize_cat@60f9273249a3:sm_120",
    "resize_cat_px@68b5e0762d81:sm_120",
)
_DFINE_KERNELS = (
    "cudnn_hacc@cudnn92400",
    "detr_ops@7cfd6c121e8f:sm_120",
    "dw_conv@fbaaf88d6894:sm_120",
    "fvm_conv@6d85b96c7969:sm_120",
)
_RIFE_4_26_KERNELS = ("cudnn_hacc@cudnn92400", "hitnet_conv@2f47e916a370:sm_120")


_RTMPOSE_KERNELS = (*_FVM_KERNELS, "pose_warp@1589e39c4cb2:sm_120")
_VITPOSE_KERNELS = ("fvm_conv@6d85b96c7969:sm_120", "torch_ln@14774effda82:sm_120")
_DWPOSE_L_384_CROPS: _Resources = (
    _RTMPOSE_KERNELS,
    ("2438fd992e6561cb559defa6448c7464457c3a3ef20e372a524f34a15af40706",),
)
_TORCH_214_NATIVE_OMP_UNSET_THREADS_8: _HostRuntime = (
    "2.14.1+cu130",
    _RTX_5060_TI,
    "native",
    None,
    None,
    None,
    None,
    8,
)
_TORCH_214_NATIVE_OMP_UNSET_THREADS_1: _HostRuntime = (
    "2.14.1+cu130",
    _RTX_5060_TI,
    "native",
    None,
    None,
    None,
    None,
    1,
)
_TORCH_214_NATIVE_OMP_2_THREADS_2: _HostRuntime = ("2.14.1+cu130", _RTX_5060_TI, "native", None, None, None, "2", 2)
_DWPOSE_S_CROPS: _Resources = (
    _RTMPOSE_KERNELS,
    ("3fd922c87ac2fb1f3b5045d73c6c697843922ecae6088002752e1cd48779a5fc",),
)
_DWPOSE_T_CROPS: _Resources = (
    _RTMPOSE_KERNELS,
    ("dcf277bf6ba4563d5ce7b1bede0f78fd5fcd518128b8f38cdf3d74e100addc51",),
)
_HRNET_W32_CROPS: _Resources = (
    _HRNET_W32_KERNELS,
    ("81c58e403a1ba13a741eb02ba790b5b78bff2a45a9390feebf875f43b8502c8f",),
)
_RTMPOSE_M_HALPE26_CROPS: _Resources = (
    _RTMPOSE_KERNELS,
    ("4d3e73ddd31222b7b0db36caeda396af1d7630c3b5a60451bdfa99a79e8dbb90",),
)
_RTMPOSE_M_CROPS: _Resources = (
    _RTMPOSE_KERNELS,
    ("e48f03d0cfe1285ee8b6d3457ac3ce33a4594a92b080053ab1ec4a7e300975f2",),
)
_RTMPOSE_S_FACE6_CROPS: _Resources = (
    _RTMPOSE_KERNELS,
    ("d779fdefe9e74ce87aa0bccbc57954067cb789ef591c956a15d630a7887774c8",),
)
_RTMPOSE_S_HALPE26_CROPS: _Resources = (
    _RTMPOSE_KERNELS,
    ("7f1341650e9360d737dc7cb29193296625f2e93f9fba40850b13407b0d1e817c",),
)
_RTMPOSE_S_CROPS: _Resources = (
    _RTMPOSE_KERNELS,
    ("acd4a1efd8f01669cadd699ce0cceeebfc0f57a008074858e0d3063110c73c94",),
)
_RTMPOSE_T_FACE6_CROPS: _Resources = (
    _RTMPOSE_KERNELS,
    ("df79d9a59eeec3583350bea89d4b59667ed4445d9eb6586344b143ab26f02147",),
)
_RTMPOSE_T_HALPE26_CROPS: _Resources = (
    _RTMPOSE_KERNELS,
    ("6020f8a6746639c0144eb979df0be0baa707af428d0e20a2db8991cf7452e5d6",),
)
_RTMPOSE_T_CROPS: _Resources = (
    _RTMPOSE_KERNELS,
    ("026a1439c5695f74f2e6e744427fc8190b57d630923eb772c1e9b4409a036f2f",),
)
_RTMW_M_CROPS: _Resources = (
    _RTMPOSE_KERNELS,
    ("6c481e4f9d3bed228984cf274289378151332ac7932812ad16de77749ae2cfaf",),
)
_VITPOSE_BASE_SIMPLE_CROPS: _Resources = (
    _VITPOSE_KERNELS,
    ("85375373893ddd3641f3912821073e53f5435f9e966e1dca59d004454bfe4fdf",),
)
_VITPOSE_BASE_CROPS: _Resources = (
    _VITPOSE_KERNELS,
    ("cd9a4e6cefc33c51ddcc32dd509fc4114b5845256463a69a10ea2dfde402b2f8",),
)
_VITPOSE_PLUS_SMALL_CROPS: _Resources = (
    _VITPOSE_KERNELS,
    ("f7bad8ed09eeeb2a7de6b38faaa8a88d07838e23e9c06a2a782099bca7467cb9",),
)


_PE_CORE_L14_336_MEASURED_KERNELS = (
    "cudnn_hacc@cudnn92400",
    "flash_hacc@2d398ef664a9:sm_120",
    "fvm_conv@6d85b96c7969:sm_120",
    "fvm_extra@3208ce525a91:sm_120",
    "fvm_mb@720dd3f29bf7:sm_120",
    "fvm_r3@f54eb890e23c:sm_120",
    "torch_resize@2f05612ec626:sm_120",
)
# Every profile with flash_hacc 2d398ef664a9 (rebuilt in e18ec1200: varlen kernels) was re-measured 2026-12-21 with
# `_graph_tuning.tune_request`: 513 of 519 qualify, steady 1.18-5.75x. The five CLIP-L/14 rejects (native, 4 OMP, 1
# thread) passed 28/30 reruns (old build 24/30); BioCLIP-2's image profile is dropped. Receipt SHA-256
# 6e99c9448484bd79f232ae328e033b3f04fbd74fc93bf8716aa6e321eb4b97ac (raw/2026-12-21_flash_pins/pins.jsonl).
_CLIP_L14_LAION2B_KERNELS = (
    "cudnn_hacc@cudnn92400",
    "flash_hacc@2d398ef664a9:sm_120",
    "fvm_conv@6d85b96c7969:sm_120",
    "fvm_extra@3208ce525a91:sm_120",
    "fvm_mb@720dd3f29bf7:sm_120",
    "fvm_r3@f54eb890e23c:sm_120",
    "torch_ln@14774effda82:sm_120",
    "torch_resize@2f05612ec626:sm_120",
)
_DINO_VIT_KERNELS = (
    "dpt_fused@2dd983796ead:sm_120",
    "fastbb@7d058322634d:sm_120",
    "torch_ln@14774effda82:sm_120",
    "torch_resize@2f05612ec626:sm_120",
    "vit_gemm@1ace44bff523:sm_120",
)
_FVM_RESIZE_KERNELS = (*_FVM_KERNELS, "torch_resize@2f05612ec626:sm_120")


_BIOCLIP: _Resources = (
    _CLIP_L14_LAION2B_KERNELS,
    ("e380384f0c30d425d8c6c40f24471f9dd497fbdfa734a89c461a94aee95f0ef4",),
)
_CLIP_B16_LAION2B: _Resources = (
    _CLIP_L14_LAION2B_KERNELS,
    ("35fcf20089626ce1534aa3d4d8d97a02ca79e171a1735d0c8d58e150eded9ad5",),
)
_CLIP_B16_OPENAI: _Resources = (
    _CLIP_L14_LAION2B_KERNELS,
    ("4b8699299b1e8997753c64b052ba32031449d5d853f55a039148560ee02b820f",),
)
_C_RADIO_V3_B: _Resources = (
    (
        "cudnn_hacc@cudnn92400",
        "fastbb@7d058322634d:sm_120",
        "flash80@d925274bb7ea:sm_120",
        "fvm_conv@6d85b96c7969:sm_120",
        "fvm_extra@3208ce525a91:sm_120",
        "fvm_mb@720dd3f29bf7:sm_120",
        "fvm_r3@f54eb890e23c:sm_120",
    ),
    ("27881c65f10ab2a16d4b2bda2d6f52ddc8410b0980837fc96914e72a7d190b9b",),
)
_DINOV2_VITB14: _Resources = (_DINO_VIT_KERNELS, ("0b8b82f85de91b424aded121c7e1dcc2b7bc6d0adeea651bf73a13307fad8c73",))
_DINOV2_VITB14_REG: _Resources = (
    _DINO_VIT_KERNELS,
    ("73182a088cf94833c94b1666d1c99e02fe87e2007bff57b564fb6206e25dba71",),
)
_DINOV2_VITS14: _Resources = (_DINO_VIT_KERNELS, ("b938bf1bc15cd2ec0feacfe3a1bb553fe8ea9ca46a7e1d8d00217f29aef60cd9",))
_DINOV2_VITS14_REG: _Resources = (
    _DINO_VIT_KERNELS,
    ("f433177089a681826f849f194ece3bb48f4d63fb38d32fc837e3dc7a4e5641fb",),
)
_DINOV3_VITB16: _Resources = (_DINO_VIT_KERNELS, ("9a21ac3df0c63839d62612dda6f454d816c25611cc7a52966ed5a5a94921dc8b",))
_DINOV3_VITL16: _Resources = (_DINO_VIT_KERNELS, ("dcb2e45127cccbf1601e5f42fef165eea275c8e5213197e8dcf3f48822718179",))
_DINOV3_VITS16: _Resources = (_DINO_VIT_KERNELS, ("4610ad75edef83e75afdebf162d148dc628045ea6cbb83d67d4708c709c4f91d",))
_PE_CORE_B16_224: _Resources = (
    _PE_CORE_L14_336_MEASURED_KERNELS,
    ("802a8c86fed61c32573767f5b64c2476151fdb5c36f1ec0f2c9d0540c075530c",),
)
_PE_CORE_S16_384: _Resources = (
    _PE_CORE_L14_336_MEASURED_KERNELS,
    ("b07ccd4489dcef7e1d2f3878a8232eb2457ba5b2d2086bd1512def4644cbfdda",),
)
_PE_CORE_T16_384: _Resources = (
    _PE_CORE_L14_336_MEASURED_KERNELS,
    ("d97f3436c9bf0cf067d92954d868012df87b74d438d153e386a4d2295166c253",),
)
_PE_SPATIAL_S16_512: _Resources = (
    _PE_CORE_L14_336_MEASURED_KERNELS,
    ("ed334e352f8490867ca875ce13f8db766497f32a30f88b3a6c87da89a2649229",),
)
_PE_SPATIAL_T16_512: _Resources = (
    _PE_CORE_L14_336_MEASURED_KERNELS,
    ("7242055f36d8973c569cfdd1c26ebdef0f4c00e8e4acdad1a7ffc6e94fa8043a",),
)
_SIGLIP2_B16_256: _Resources = (
    _CLIP_L14_LAION2B_KERNELS,
    ("13ab9d238865f89b14005c5e92a099add04cbfab331a64245acab813509cb2b0",),
)
_SIGLIP2_B16_512: _Resources = (
    _CLIP_L14_LAION2B_KERNELS,
    ("dc3df9f40f64583d3f037fd8f08bf55768f520f3ee7db954d965f55f8b2ac7a2",),
)
_SIGLIP2_L16_256: _Resources = (
    _CLIP_L14_LAION2B_KERNELS,
    ("ffe422ca7824ec263dc6bac74806f3bb458a18ff6258eb7d01b918a4dc11907b",),
)
_SIGLIP2_L16_512: _Resources = (
    _CLIP_L14_LAION2B_KERNELS,
    ("d4176258770229ff56e6ec4235111b3238a470bc6f73e0b4d5d9a05857f0d192",),
)
_TIPSV2_B14: _Resources = (
    (
        "dpt_fused@2dd983796ead:sm_120",
        "fastbb@7d058322634d:sm_120",
    ),
    ("c19aec1a777c381cc3d351b4882c56fc3041505c8f5b97535816a92dce3d20c5",),
)


def _profiles(resources: _Resources, *runtimes: _HostRuntime) -> tuple[_Profile, ...]:
    """Expand measured host and model data into the existing lookup tuple."""
    return tuple((*runtime, *resources) for runtime in runtimes)


# These providers supply the forward definition used to construct the measured graph.
# The measured graph route uses the loaded provider version from the paired replay checks.
BUILDER_VERSIONS: dict[str, tuple[str, str]] = {
    "florence-2-base@1": ("transformers", "5.19.0"),
    "bioclip-2-text@1": ("transformers", "5.19.0"),
    "bioclip-text@1": ("transformers", "5.19.0"),
    "bioclip@1": ("timm", "1.0.30"),
    "coatnet_0_rw_224.sw_in1k@1": ("timm", "1.0.30"),
    "coatnet_rmlp_2_rw_384.sw_in12k_ft_in1k@1": ("timm", "1.0.30"),
    "focalnet_base_srf.ms_in1k@1": ("timm", "1.0.30"),
    "focalnet_base_lrf.ms_in1k@1": ("timm", "1.0.30"),
    "focalnet_small_lrf.ms_in1k@1": ("timm", "1.0.30"),
    "focalnet_small_srf.ms_in1k@1": ("timm", "1.0.30"),
    "coatnet_2_rw_224.sw_in12k_ft_in1k@1": ("timm", "1.0.30"),
    "coatnet_rmlp_2_rw_224.sw_in12k_ft_in1k@1": ("timm", "1.0.30"),
    "coatnet_rmlp_2_rw_224.sw_in1k@1": ("timm", "1.0.30"),
    "shvit_s4.in1k@1": ("timm", "1.0.30"),
    "focalnet_tiny_lrf.ms_in1k@1": ("timm", "1.0.30"),
    "focalnet_tiny_srf.ms_in1k@1": ("timm", "1.0.30"),
    "efficientformerv2_s2.snap_dist_in1k@1": ("timm", "1.0.30"),
    "coatnet_1_rw_224.sw_in1k@1": ("timm", "1.0.30"),
    "coatnet_rmlp_1_rw_224.sw_in1k@1": ("timm", "1.0.30"),
    "coatnet_rmlp_1_rw2_224.sw_in12k_ft_in1k@1": ("timm", "1.0.30"),
    "coatnet_nano_rw_224.sw_in1k@1": ("timm", "1.0.30"),
    "efficientformerv2_s1.snap_dist_in1k@1": ("timm", "1.0.30"),
    "coatnet_rmlp_nano_rw_224.sw_in1k@1": ("timm", "1.0.30"),
    "resnet152.tv2_in1k@1": ("torchvision", "0.29.1+cu130"),
    "mobilenet_v2.tv2_in1k@1": ("torchvision", "0.29.1+cu130"),
    "efficientformerv2_l.snap_dist_in1k@1": ("timm", "1.0.30"),
}


# MobileNetV2 1080p observed margins: -24.133, -7.468 ms.
# Receipt SHA-256 9e8a62ea5eb3f8c831011dedbad5ee94a820768b8fbc9a5f0c61c24fec022f85.
# yunet-n@1 f32-bchw-contiguous 720x1280, native, 1 CPU threads. Request-15 deltas: -1.088, -2.276 ms.
# Receipt SHA-256 e66f20f98e1f21e843775c4869bad2646621b6de20b253dc6f48533293fe8958. NVIDIA driver 595.99.02.
# yunet-n@1 u8-chw-rgb-interleaved 720x1280, native, 1 CPU threads. Request-15 deltas: -1.790, -4.368 ms.
# Receipt SHA-256 d6dad7e8d15d0aa86483a652cf03caad82aa435b41176b2765f80e6188d61842. NVIDIA driver 595.99.02.
# yunet-n@1 f32-bchw-contiguous 480x640, native, 1 CPU threads. Request-15 deltas: -6.263, -6.719 ms.
# Receipt SHA-256 fe48c53ab136c90edf62a5fb765ca8420ce1e975bcd93c0130d07ca6227841d6. NVIDIA driver 595.99.02.
# yunet-n@1 u8-chw-rgb-interleaved 480x640, native, 1 CPU threads. Request-15 deltas: -6.401, -7.014 ms.
# Receipt SHA-256 56fec9655513fb4eb3f9b25f5211c220bef2248df41eabd4e0fa3d8a122cba7d. NVIDIA driver 595.99.02.
# yunet-s@1 f32-bchw-contiguous 720x1280, native, 1 CPU threads. Request-15 deltas: -2.077, -1.159 ms.
# Receipt SHA-256 cf3373eaabb1dbe7232f89cbd0f9f97c66697e077866f3bb2d919fdb9d3c7f16. NVIDIA driver 595.99.02.
# yunet-s@1 f32-bchw-contiguous 480x640, native, 1 CPU threads. Request-15 deltas: -7.272, -8.492 ms.
# Receipt SHA-256 f9df516c284f0bdafca0a121139a738f66a987c6f89e083e6e88e339fb98cf38. NVIDIA driver 595.99.02.
# yunet-s@1 u8-chw-rgb-interleaved 480x640, native, 1 CPU threads. Request-15 deltas: -15.523, -7.813 ms.
# Receipt SHA-256 1b6f7c47e38e70eabf19c64d4f42a73f42a2e5f7db2ef8af2b442f555719ec5a. NVIDIA driver 595.99.02.
# yunet-n@1 f32-bchw-contiguous 480x640, cudaMallocAsync, 1 CPU threads. Request-15 deltas: -6.952, -9.328 ms.
# Receipt SHA-256 8215671c70d6c5ba856ba57ce4bd9d10b186ccf80d33f6fcfe253e232bee0300. NVIDIA driver 595.99.02.
# yunet-n@1 u8-chw-rgb-interleaved 480x640, cudaMallocAsync, 1 CPU threads. Request-15 deltas: -9.117, -6.515 ms.
# Receipt SHA-256 cd34f7c5fe7e7d4dd88cb83ec6796b629883c68256e11f8a382643437a5cc186. NVIDIA driver 595.99.02.
# yunet-n@1 f32-bchw-contiguous 480x640, cudaMallocAsync, 4 CPU threads. Request-15 deltas: -6.323, -7.486 ms.
# Receipt SHA-256 8b0be0566be0dc6e33e42635b34ed7e692085ff24e9cec46d4c9c24a48819e25. NVIDIA driver 595.99.02.
# yunet-n@1 u8-chw-rgb-interleaved 480x640, cudaMallocAsync, 4 CPU threads. Request-15 deltas: -43.711, -0.576 ms.
# Receipt SHA-256 2c6ed5fda8ac0a337ca8e5c651f61a8eaa83f67a0e397a861c236d9c88df8b7f. NVIDIA driver 595.99.02.
# yunet-s@1 f32-bchw-contiguous 480x640, cudaMallocAsync, 4 CPU threads. Request-15 deltas: -14.376, -8.743 ms.
# Receipt SHA-256 d979397d5056b431158fadd0bfc6efaa39ff82e6e8574484de64e5b1ea14d374. NVIDIA driver 595.99.02.
# yunet-s@1 u8-chw-rgb-interleaved 480x640, cudaMallocAsync, 4 CPU threads. Request-15 deltas: -7.934, -3.811 ms.
# Receipt SHA-256 cdd6af5d1fe8cff45e850a83ae2b4850152031965e8a113cce71cd58b1447490. NVIDIA driver 595.99.02.
# Rechecked changed SM120 library sets in both run orders and over 15 public requests.
# Only exact replays with lower steady and cumulative latency are retained.
# Receipt SHA-256 bfad8183944e6a2fa2650b83505ef6bf8bf9b00394cb9eb80e0034a2785c92b3.
# Rechecked changed SM120 library sets in both run orders and over 15 public requests.
# Only exact replays with lower steady and cumulative latency are retained.
# Receipt SHA-256 c9409a235949166198eb498acf9e90243d6855d2de397aa8ade0852872300ad4.
# Rechecked changed SM120 library sets in both run orders and over 15 public requests.
# Only exact replays with lower steady and cumulative latency are retained.
# Receipt SHA-256 0818f5aec996617c8a1abdf62d8e89fafed5fcec39d7b79782872128937c3545.
# Rechecked changed SM120 library sets in both run orders and over 15 public requests.
# Only exact replays with lower steady and cumulative latency are retained.
# Receipt SHA-256 c96abfde9b737f7423fd8f7534c4c9609d6a513a3b1b1f6c1ec11da08da82538.
_TORCH_214_NATIVE_OMP_2_THREADS_1: _HostRuntime = ("2.14.1+cu130", _RTX_5060_TI, "native", None, None, None, "2", 1)

# Additional Linux desktop workloads. Compare both 15-call orders, including capture and uploads.
# The benchmark tool sets expandable_segments:True under PYTORCH_CUDA_ALLOC_CONF. Keep that runtime separate.
# SHA-256 52d841caf5d60dcbcc6424cf4f291388a29d9ffa0fef006f80be23198d1e906b.
_TORCH_214_EXPANDABLE_THREADS_8: _HostRuntime = (
    "2.14.1+cu130",
    _RTX_5060_TI,
    "native",
    None,
    "expandable_segments:True",
    None,
    None,
    8,
)


_DESKTOP_HOSTS = (
    _TORCH_214_NATIVE_OMP_UNSET_THREADS_8,
    _TORCH_214_NATIVE_OMP_UNSET_THREADS_1,
    _TORCH_214_NATIVE_OMP_2_THREADS_2,
    _TORCH_214_EXPANDABLE_THREADS_8,
    _TORCH_214_NATIVE_OMP_2_THREADS_1,
)

APPROVED: dict[MeasuredKey, tuple[_Profile, ...]] = {
    ("inspyrenet-fast@1", "kernels", "float16", "f32-bchw-contiguous", (1080, 1920)): _profiles(
        _INSPYRENET_FAST,
        *_DESKTOP_HOSTS,
    ),
    # BioCLIP, RTX 5060 Ti. Lower warm and cumulative latency over 15 changing requests in both run orders.
    # Text batches also clear 5% at all three padded widths. Both image sizes use the same retrieval graph.
    # Receipt SHA-256 a85795fc466aad28a22616215777c9f0cd2bdf69f477d7df21b2c36e444d3912.
    ("bioclip@1", "kernels", "float16", "f32-bchw-contiguous", (224, 224)): _profiles(
        _BIOCLIP,
        _TORCH_214_NATIVE,
    ),
    # BioCLIP-2 images have no profile: re-measured 2026-12-21 with `_graph_tuning.tune_request` after the flash_hacc
    # rebuild, replay is 4-7 % slower in total and 4 % faster steady over 15 requests (0/6 trials, old build also 0/6).
    # Rows in the maintainers' log: raw/2026-12-21_flash_pins/recheck.jsonl
    ("bioclip-2-text@1", "kernels", "float16", "text-batch", (("text-count", (1,)),)): _profiles(
        _BIOCLIP_2_TEXT, _TORCH_214_NATIVE
    ),
    ("bioclip-2-text@1", "kernels", "float16", "f32-bchw-contiguous", (480, 640)): _profiles(
        _BIOCLIP_2_TEXT, _TORCH_214_NATIVE
    ),
    ("bioclip-2-text@1", "kernels", "float16", "text-batch", (("text-count", (4,)),)): _profiles(
        _BIOCLIP_2_TEXT, _TORCH_214_NATIVE
    ),
    ("bioclip-text@1", "kernels", "float16", "text-batch", (("text-count", (16,)),)): _profiles(
        _BIOCLIP_TEXT, _TORCH_214_NATIVE
    ),
    ("bioclip-text@1", "kernels", "float16", "text-batch", (("text-count", (1,)),)): _profiles(
        _BIOCLIP_TEXT, _TORCH_214_NATIVE
    ),
    ("bioclip-text@1", "kernels", "float16", "text-batch", (("text-count", (4,)),)): _profiles(
        _BIOCLIP_TEXT, _TORCH_214_NATIVE
    ),
    # Retrieval image towers, eight CPU threads. Bitwise agreement on changing inputs and a second stream.
    # Both orders saved time including capture over 15 calls. BioCLIP 2 at 480x640 float missed this target.
    # Receipt SHA-256 e40615a0d8bf6b171f9f962fa7c65fa40a48f532421067c6d3e4ca860c778087.
    ("bioclip-2-text@1", "kernels", "float16", "f32-bchw-contiguous", (224, 224)): _profiles(
        _BIOCLIP_2_TEXT, _TORCH_214_NATIVE, _TORCH_214_NATIVE_OMP_UNSET_THREADS_8
    ),
    ("bioclip-2-text@1", "kernels", "float16", "u8-chw-rgb-interleaved", (224, 224)): _profiles(
        _BIOCLIP_2_TEXT, _TORCH_214_NATIVE_OMP_UNSET_THREADS_8
    ),
    ("bioclip-2-text@1", "kernels", "float16", "u8-chw-rgb-interleaved", (480, 640)): _profiles(
        _BIOCLIP_2_TEXT, _TORCH_214_NATIVE_OMP_UNSET_THREADS_8
    ),
    ("bioclip-text@1", "kernels", "float16", "f32-bchw-contiguous", (224, 224)): _profiles(
        _BIOCLIP_TEXT, _TORCH_214_NATIVE, _TORCH_214_NATIVE_OMP_UNSET_THREADS_8
    ),
    ("bioclip-text@1", "kernels", "float16", "f32-bchw-contiguous", (480, 640)): _profiles(
        _BIOCLIP_TEXT, _TORCH_214_NATIVE, _TORCH_214_NATIVE_OMP_UNSET_THREADS_8
    ),
    ("bioclip-text@1", "kernels", "float16", "u8-chw-rgb-interleaved", (224, 224)): _profiles(
        _BIOCLIP_TEXT, _TORCH_214_NATIVE_OMP_UNSET_THREADS_8
    ),
    ("bioclip-text@1", "kernels", "float16", "u8-chw-rgb-interleaved", (480, 640)): _profiles(
        _BIOCLIP_TEXT, _TORCH_214_NATIVE_OMP_UNSET_THREADS_8
    ),
    # CoAtNet-0, cudaMallocAsync and timm 1.0.30. Request-15 deltas: -131.281, -54.484, -52.479, -52.651 ms.
    # Receipt SHA-256 c0e13510b384d70f2522f4033fab75d96fc7f1a58c42a0fb342a6735362bd446.
    # Receipt SHA-256 6f244a835b203a3063bc6790f09de10eea09fa7d05df3e5ca8f41401e8bd6812.
    ("coatnet_0_rw_224.sw_in1k@1", "kernels", "float16", "f32-bchw-contiguous", (224, 224)): _profiles(
        (_FVM_KERNELS, ("efe01c8c139a4b0c360f508d10ae1217f7e3f3431fd85824438ed1110773366c",)),
        _TORCH_214_ASYNC,
        # Native allocator (the default). Deltas: -4.738 ms (6.592 -> 1.854; res 116 -> 136 MB), bit-identical.
        _TORCH_214_NATIVE,
    ),
    ("mobilenet_v2.tv2_in1k@1", "kernels", "float16", "f32-bchw-contiguous", (1080, 1920)): _profiles(
        (
            _FVM_RESIZE_KERNELS,
            ("7ebf99e03e254b273379b23edca7ec0da9f48273b23a332b93c1c99d49e86e8f",),
        ),
        _TORCH_214_NATIVE,
        _TORCH_214_ASYNC,
    ),
    ("yunet-n@1", "kernels", "float16", "f32-bchw-contiguous", (480, 640)): _profiles(
        _YUNET_N,
        _TORCH_214_NATIVE,
        _TORCH_214_ASYNC,
        _TORCH_214_ASYNC_FOUR_THREADS,
    ),
    ("yunet-n@1", "kernels", "float16", "f32-bchw-contiguous", (720, 1280)): _profiles(_YUNET_N, _TORCH_214_NATIVE),
    ("yunet-n@1", "kernels", "float16", "u8-chw-rgb-interleaved", (480, 640)): _profiles(
        _YUNET_N,
        _TORCH_214_NATIVE,
        _TORCH_214_ASYNC,
        _TORCH_214_ASYNC_FOUR_THREADS,
    ),
    ("yunet-n@1", "kernels", "float16", "u8-chw-rgb-interleaved", (720, 1280)): _profiles(_YUNET_N, _TORCH_214_NATIVE),
    ("yunet-s@1", "kernels", "float16", "f32-bchw-contiguous", (480, 640)): _profiles(
        _YUNET_S,
        _TORCH_214_NATIVE,
        _TORCH_214_ASYNC_FOUR_THREADS,
    ),
    ("yunet-s@1", "kernels", "float16", "f32-bchw-contiguous", (720, 1280)): _profiles(_YUNET_S, _TORCH_214_NATIVE),
    ("yunet-s@1", "kernels", "float16", "u8-chw-rgb-interleaved", (480, 640)): _profiles(
        _YUNET_S,
        _TORCH_214_NATIVE,
        _TORCH_214_ASYNC_FOUR_THREADS,
    ),
    # RetinaFace MobileNet0.25, 480x640 interleaved RGB. Request-15 deltas below.
    ("retinaface-mobilenet0.25@1", "kernels", "float16", "u8-chw-rgb-interleaved", (480, 640)): _profiles(
        _RETINAFACE_MOBILENET,
        # Request-15 deltas: -24.433, -17.322 ms.
        # Receipt SHA-256 550f6d58cea4a694127f65be794165576172e08624755f70f80ce1908f9d6a60.
        _TORCH_214_NATIVE,
        # Request-15 deltas: -10.855, -18.194 ms.
        # Receipt SHA-256 81ba47811b133a0fb8371de9241cb14be2a4453fa6b8a68d25fa4f88a7f32f9b.
        _TORCH_214_ASYNC,
    ),
    # tapnext@1 48-frame 1080p, 256 queries. Request-15 deltas: -576.038, -544.690 ms.
    # Receipt SHA-256 6b90e52baeb980ec1cae8753b3bb28f050c4b2b28b2a4a37e99b8a534c33c1ae.
    (
        "tapnext@1",
        "kernels",
        "float16",
        "tracking-video-queries",
        (("f32-tchw-cuda-contiguous", (48, 3, 1080, 1920)), ("f32-q3-cuda-contiguous", (256, 3))),
    ): _profiles(_TAPNEXT, _TORCH_214_ASYNC_TRITON_FUSION, _TORCH_214_ASYNC),
    # tapnext-pp@1 48-frame 1080p, 256 queries. Request-15 deltas: -387.323, -658.914 ms.
    # Receipt SHA-256 fa7461ab8702aab6dd9b48c060540e56460434d15c06132927505f456a3fa93e.
    (
        "tapnext-pp@1",
        "kernels",
        "float16",
        "tracking-video-queries",
        (("f32-tchw-cuda-contiguous", (48, 3, 1080, 1920)), ("f32-q3-cuda-contiguous", (256, 3))),
    ): _profiles(_TAPNEXT_PP, _TORCH_214_ASYNC_TRITON_FUSION, _TORCH_214_ASYNC),
    (
        "rife-4.25-lite@1",
        "kernels",
        "float16",
        "interpolation-midpoint-pair",
        (("f32-bchw-contiguous", (1, 3, 384, 512)), ("f32-bchw-contiguous", (1, 3, 384, 512))),
    ): _profiles(
        (_RIFE_4_26_KERNELS, ("81cdba223fe72a120130cc8552e5d2ecac824259d406f0c15323b3decf96b8b1",)),
        _TORCH_214_NATIVE,
        _TORCH_214_ASYNC,
    ),
    (
        "rife-4.25@1",
        "kernels",
        "float16",
        "interpolation-midpoint-pair",
        (("f32-bchw-contiguous", (1, 3, 384, 512)), ("f32-bchw-contiguous", (1, 3, 384, 512))),
    ): _profiles(
        (_RIFE_4_26_KERNELS, ("6615790efd627772917205db291f51cd392528a157ecbb2ecaeec3bff8eb6de2",)),
        _TORCH_214_NATIVE,
        _TORCH_214_ASYNC,
    ),
    (
        "rife-4.26@1",
        "kernels",
        "float16",
        "interpolation-midpoint-pair",
        (("f32-bchw-contiguous", (1, 3, 384, 512)), ("f32-bchw-contiguous", (1, 3, 384, 512))),
    ): _profiles(
        (_RIFE_4_26_KERNELS, ("45c7f74156704769dc9f85cfcaf8552e1e926f9399dcfa3a553dee88fac6f53f",)),
        _TORCH_214_NATIVE,
        _TORCH_214_ASYNC,
    ),
    (
        "rife-4.26@1",
        "kernels",
        "float16",
        "interpolation-midpoint-pair",
        (("f32-bchw-adjacent-rgb-pair", (1, 3, 384, 512)), ("f32-bchw-adjacent-rgb-pair", (1, 3, 384, 512))),
    ): _profiles(
        (_RIFE_4_26_KERNELS, ("45c7f74156704769dc9f85cfcaf8552e1e926f9399dcfa3a553dee88fac6f53f",)),
        _TORCH_214_ASYNC_FOUR_THREADS,
    ),
    # raft-small@1 default policy. Verified comparison receipts follow.
    # SHA-256 7313aa80840ac7fc447c3e031271d68f446e1ba3ec3df116e4861f4b7d80b474.
    # SHA-256 2c490f272a41aae54a01ef8e907f6ba4baeb93a25da3a41d4a6a64faeff62d23.
    (
        "raft-small@1",
        "kernels",
        "float16",
        "flow-pair",
        (("f32-bchw-contiguous", (1, 3, 384, 640)), ("f32-bchw-contiguous", (1, 3, 384, 640))),
    ): (
        *_profiles(_RAFT_SMALL_ALTERNATE, _TORCH_215_ASYNC),
        *_profiles(
            _RAFT_SMALL,
            _TORCH_214_NATIVE,
            # Primary cudaMallocAsync. Request-15 deltas: -39.235, -37.282 ms.
            # Receipt SHA-256 163a2a5d80df7ddebdd635d6e13c9439227673072a854afc52613cb45a9ba193.
            _TORCH_214_ASYNC,
        ),
    ),
    # raft-large@1 default policy. Verified comparison receipts follow.
    # SHA-256 c438b03bea927fe42736897fad11f28307297b330df0fcea4bf0b956f9e71595.
    # SHA-256 601b1c1c5f5d5e5c8e907cf4aa53552d3a9229e9dc7fcb8450eaeda129f2ab97.
    (
        "raft-large@1",
        "kernels",
        "float16",
        "flow-pair",
        (("f32-bchw-contiguous", (1, 3, 384, 640)), ("f32-bchw-contiguous", (1, 3, 384, 640))),
    ): _profiles(_RAFT_LARGE, _TORCH_214_NATIVE),
    # crestereo-eth3d@1 default policy. Verified comparison receipts follow.
    # SHA-256 25ae4396d53dc5d9c59db06f280470c6b8b36f05ce255e9b48197e41b5aa7cd5.
    (
        "crestereo-eth3d@1",
        "kernels",
        "float16",
        "stereo-pair",
        (("f32-bchw-contiguous", (1, 3, 384, 640)), ("f32-bchw-contiguous", (1, 3, 384, 640))),
    ): _profiles(_CRESTEREO_ETH3D, _TORCH_214_NATIVE),
    # Remeasured with torch_ln on 2026-12-17. All six 224-square profiles matched eager outputs.
    ("dinov3-vits16@1", "kernels", "float16", "f32-bchw-contiguous", (224, 224)): _profiles(
        _DINOV3_VITS16,
        _TORCH_214_NATIVE,
        _TORCH_214_ASYNC,
    ),
    ("dinov3-vitb16@1", "kernels", "float16", "f32-bchw-contiguous", (224, 224)): _profiles(
        _DINOV3_VITB16,
        _TORCH_214_NATIVE,
        _TORCH_214_ASYNC,
    ),
    ("dinov3-vitl16@1", "kernels", "float16", "f32-bchw-contiguous", (224, 224)): _profiles(
        _DINOV3_VITL16,
        _TORCH_214_NATIVE,
        _TORCH_214_ASYNC,
    ),
    # DINOv3 ConvNeXt Large has no profile: re-measured 2026-12-21 with `_graph_tuning.tune_request`, replay saves
    # 8-18 % steady but not total time over 15 requests (0/6 trials per host, old fvm_seg build also 0/6).
    # Rows in the maintainers' log: raw/2026-12-21_stem_pins/recheck.jsonl
    # DINOv3 ConvNeXt Base. Request-15 deltas: -17.271, -15.698 ms.
    # Receipt SHA-256 3f03004acd403c87509e50ed50e0e0959d115dbfa4958bd046c7ea31b72cfb2b.
    # cudaMallocAsync (2026-12-03): 4.972 -> 2.327 ms, outputs identical (raw/2026-12-03_vitfam/graph_admit.jsonl).
    ("dinov3-convnext-base@1", "kernels", "float16", "f32-bchw-contiguous", (224, 224)): _profiles(
        _DINOV3_CONVNEXT_BASE, _TORCH_214_NATIVE, _TORCH_214_ASYNC
    ),
    # DINOv3 ConvNeXt Small. Request-15 deltas: -17.824, -19.294 ms.
    # Receipt SHA-256 a70293a99b21e39f6cd78f304241fe6bdeafedeb16160a18b4c8d1a0390df78e.
    # cudaMallocAsync (2026-12-03): 5.005 -> 2.117 ms, outputs identical (raw/2026-12-03_vitfam/graph_admit.jsonl).
    ("dinov3-convnext-small@1", "kernels", "float16", "f32-bchw-contiguous", (224, 224)): _profiles(
        _DINOV3_CONVNEXT_SMALL, _TORCH_214_NATIVE, _TORCH_214_ASYNC
    ),
    # DINOv3 ConvNeXt Tiny. Request-15 deltas: -11.659, -9.118 ms.
    # Receipt SHA-256 66a02143d0fe1ac677d78293842545d1ffeb529c78a837f2cc93771344e280f0.
    # cudaMallocAsync (2026-12-03): 2.897 -> 1.330 ms, outputs identical (raw/2026-12-03_vitfam/graph_admit.jsonl).
    ("dinov3-convnext-tiny@1", "kernels", "float16", "f32-bchw-contiguous", (224, 224)): _profiles(
        _DINOV3_CONVNEXT_TINY, _TORCH_214_NATIVE, _TORCH_214_ASYNC
    ),
    # SegNeXt MSCAN-S. Request-15 deltas: -13.554, -23.325 ms.
    # Receipt SHA-256 37b289ec759650893d852131ed7744afae6ae9c7b562ce96c0051468df611922.
    ("segnext-mscan-s-ade20k@1", "kernels", "float16", "f32-bchw-contiguous", (512, 768)): _profiles(
        _SEGNEXT_S, _TORCH_214_NATIVE
    ),
    # NeuFlow v2 Sintel. Request-15 deltas: -110.079, -38.360 ms.
    # Receipt SHA-256 75b3bb15a5ee36eb4a7932c0b6ee4f6864d1e056e5ec01b4af608761f953c2ff.
    (
        "neuflow-v2-sintel@1",
        "kernels",
        "float16",
        "flow-pair",
        (("f32-bchw-contiguous", (1, 3, 384, 640)), ("f32-bchw-contiguous", (1, 3, 384, 640))),
    ): _profiles(_NEUFLOW_V2_SINTEL, _TORCH_214_NATIVE),
    # LAS2 Small. Request-15 deltas: -101.184, -99.125 ms.
    # Receipt SHA-256 e190c59c24a9781f469d058efa77187bc9ab78303092b800a5427bf8acb2ae81.
    (
        "las2-s@1",
        "kernels",
        "float16",
        "stereo-pair",
        (("f32-bchw-contiguous", (1, 3, 384, 640)), ("f32-bchw-contiguous", (1, 3, 384, 640))),
    ): _profiles(_LAS2_S, _TORCH_214_NATIVE),
    (
        "las2-s@1",
        "kernels",
        "float16",
        "stereo-pair",
        (("f32-bchw-contiguous", (1, 3, 994, 1482)), ("f32-bchw-contiguous", (1, 3, 994, 1482))),
    ): _profiles(_LAS2_S, *_DESKTOP_HOSTS),
    # PSMNet Scene Flow. Request-15 deltas: -44.002, -63.959 ms.
    # Receipt SHA-256 b2ca5bf8d7b355002e9adade682a7edd195b71aa742890b5511b1d4b7516216e.
    (
        "psmnet-sceneflow@1",
        "kernels",
        "float16",
        "stereo-pair",
        (("f32-bchw-contiguous", (1, 3, 256, 384)), ("f32-bchw-contiguous", (1, 3, 256, 384))),
    ): _profiles(_PSMNET, _TORCH_214_NATIVE),
    # cas-gwcnet-c-sceneflow@1 native 256x384. Request-15 deltas: -55.955, -50.881 ms.
    # Receipt SHA-256 18877052eff0fe6ae0a5246b8959e22ff8f159ed45371c603f55dce3f2f16c6b.
    (
        "cas-gwcnet-c-sceneflow@1",
        "kernels",
        "float16",
        "stereo-pair",
        (("f32-bchw-contiguous", (1, 3, 256, 384)), ("f32-bchw-contiguous", (1, 3, 256, 384))),
    ): _profiles(
        (
            (
                "cascade_volume@505aba65adf2:sm_120",
                "cfnet_volume@705cd0d85dc1:sm_120",
                *_IGEV_KERNELS,
                "stereo_regress@bbb6c0b528b5:sm_120",
            ),
            ("9d30ee767111718e87728e09587263d0edecca76319e8cdbdd789946014ce85f",),
        ),
        _TORCH_214_NATIVE,
    ),
    # cas-gwcnet-gc-sceneflow@1 native 256x384. Request-15 deltas: -15.404, -21.287 ms.
    # Receipt SHA-256 9eba385d9549904bac308acc604c5f56d83188c91f95a11ead23b76ef2989ce8.
    (
        "cas-gwcnet-gc-sceneflow@1",
        "kernels",
        "float16",
        "stereo-pair",
        (("f32-bchw-contiguous", (1, 3, 256, 384)), ("f32-bchw-contiguous", (1, 3, 256, 384))),
    ): _profiles(
        (
            (
                "cascade_volume@505aba65adf2:sm_120",
                "cfnet_volume@705cd0d85dc1:sm_120",
                *_IGEV_KERNELS,
                "stereo_regress@bbb6c0b528b5:sm_120",
            ),
            ("8a3638501cd5d4cb31d6ec523757134db967db8139715443d83f08913bffa8ab",),
        ),
        _TORCH_214_NATIVE,
    ),
    # las2-l@1 native 384x640. Request-15 deltas: -193.768, -188.643 ms.
    # Receipt SHA-256 49f095e9ce5dd2eba07018dbdd8567683079ba06bb4524225073b38b99a0e152.
    (
        "las2-l@1",
        "kernels",
        "float16",
        "stereo-pair",
        (("f32-bchw-contiguous", (1, 3, 384, 640)), ("f32-bchw-contiguous", (1, 3, 384, 640))),
    ): _profiles(
        (
            (*_IGEV_KERNELS, "stereo_ops@7ebc7fe3c176:sm_120"),
            ("12f86f758b0aa6cd59c11d40f41e7d954121d7626e4719eff71d9dd22da36539",),
        ),
        _TORCH_214_NATIVE,
    ),
    # S2M2 Small. Request-15 deltas: -84.104, -94.813 ms.
    # Receipt SHA-256 b0e51da0f31a1d795de87ab926c9585999731b302f2673d3a32f72f1a201346f.
    (
        "s2m2-s@1",
        "kernels",
        "float16",
        "stereo-pair",
        (("f32-bchw-contiguous", (1, 3, 384, 640)), ("f32-bchw-contiguous", (1, 3, 384, 640))),
    ): _profiles(_S2M2_S, _TORCH_214_NATIVE),
    ("u2netp@1", "kernels", "float16", "f32-bchw-contiguous", (512, 768)): _profiles(
        (_U2NET_MEASURED_KERNELS, ("e7567cde013fb64813973ce6e1ecc25a80c05c3ca7adbc5a54f3c3d90991b854",)),
        _TORCH_214_NATIVE,
    ),
    ("u2netp@1", "kernels", "float16", "f32-bchw-contiguous", (1080, 1920)): _profiles(
        (_U2NET_MEASURED_KERNELS, ("e7567cde013fb64813973ce6e1ecc25a80c05c3ca7adbc5a54f3c3d90991b854",)),
        _TORCH_214_NATIVE,
        *_DESKTOP_HOSTS,
    ),
    ("u2net@1", "kernels", "float16", "f32-bchw-contiguous", (512, 768)): _profiles(
        (_U2NET_MEASURED_KERNELS, ("10025a17f49cd3208afc342b589890e402ee63123d6f2d289a4a0903695cce58",)),
        _TORCH_214_NATIVE,
    ),
    # docling-figure-classifier-v2.5@1 224x224. Deltas: -2.467 ms (3.335 -> 0.868; res 68 -> 90 MB).
    # Rows in the maintainers' log: kgap/ga_batch.jsonl
    ("docling-figure-classifier-v2.5@1", "kernels", "float16", "f32-bchw-contiguous", (224, 224)): _profiles(
        (_FVM_KERNELS, ("6bf1e44d6bce316dcade6eb9929d8f8d23b6e8d9d29062b3b4011cff87c7c3cd",)), _TORCH_214_NATIVE
    ),
    # focalnet_base_srf.ms_in1k@1 224x224. Deltas: -6.368 ms (11.467 -> 5.099; res 298 -> 460 MB).
    # Rows in the maintainers' log: kgap/ga_batch.jsonl
    ("focalnet_base_srf.ms_in1k@1", "kernels", "float16", "f32-bchw-contiguous", (224, 224)): _profiles(
        (_FVM_KERNELS, ("05a7ff7cda7eeb0e9d37f4949fea9dbda64f754ed55bb7465b929c49b32fb155",)), _TORCH_214_NATIVE
    ),
    # zipdepth-base-npu@1 994x1482. Deltas: -1.131 ms (2.340 -> 1.209; res 118 -> 146 MB).
    # Rows in the maintainers' log: kgap/ga_batch.jsonl
    ("zipdepth-base-npu@1", "kernels", "float16", "f32-bchw-contiguous", (994, 1482)): _profiles(
        (("fvm_conv@6d85b96c7969:sm_120",), ("627c04fda584133ead4310074884a4a037061b4c01ba86e73e492ea30fab570d",)),
        _TORCH_214_NATIVE,
        *_DESKTOP_HOSTS,
    ),
    # focalnet_base_lrf.ms_in1k@1 224x224. Deltas: -6.740 ms (12.290 -> 5.550; res 300 -> 464 MB).
    # Rows in the maintainers' log: kgap/ga_batch.jsonl
    ("focalnet_base_lrf.ms_in1k@1", "kernels", "float16", "f32-bchw-contiguous", (224, 224)): _profiles(
        (_FVM_KERNELS, ("e1c36016eaef14dc7e4eca4bdb1b23720c56278e593cbdb4e2a34a1b23915962",)), _TORCH_214_NATIVE
    ),
    # pplcnet-doc-ori@1 224x224. Deltas: -0.846 ms (1.330 -> 0.484; res 58 -> 64 MB).
    # Rows in the maintainers' log: kgap/ga_batch.jsonl
    ("pplcnet-doc-ori@1", "kernels", "float16", "f32-bchw-contiguous", (224, 224)): _profiles(
        (
            _FVM_KERNELS,
            (
                "3580978602f309c3554508dd85d4fe09b73a7e0d80d7f9e63258f5b72c390c69",
                "e8d6e7c5d264507e40e58a655779059d616b20d7441ea22047d829eb3931989c",
            ),
        ),
        _TORCH_214_NATIVE,
    ),
    # focalnet_small_lrf.ms_in1k@1 224x224. Deltas: -8.062 ms (12.351 -> 4.289; res 184 -> 312 MB).
    # Rows in the maintainers' log: kgap/ga_batch.jsonl
    ("focalnet_small_lrf.ms_in1k@1", "kernels", "float16", "f32-bchw-contiguous", (224, 224)): _profiles(
        (_FVM_KERNELS, ("c7d963802b47606d77fd3bc197e15192d98329c838d3ec967ad455baa56e7058",)), _TORCH_214_NATIVE
    ),
    # focalnet_small_srf.ms_in1k@1 224x224. Deltas: -7.609 ms (11.469 -> 3.860; res 184 -> 310 MB).
    # Rows in the maintainers' log: kgap/ga_batch.jsonl
    ("focalnet_small_srf.ms_in1k@1", "kernels", "float16", "f32-bchw-contiguous", (224, 224)): _profiles(
        (_FVM_KERNELS, ("2590faabe2cd764757c514e1624ec0db271e2faec3f07f5210a07e696032ad6b",)), _TORCH_214_NATIVE
    ),
    # yolox-tiny@1 800x1344. Deltas: -2.049 ms (3.822 -> 1.773; res 74 -> 100 MB).
    # Rows in the maintainers' log: kgap/ga_batch.jsonl
    ("yolox-tiny@1", "kernels", "float16", "u8-chw-rgb-planar", (800, 1344)): _profiles(
        (_FVM_KERNELS, ("9de513de589ac98bb92d3bca53b5af7b9acfa9b0bacb831f7999d0f7afaee8f0",)), _TORCH_214_NATIVE
    ),
    ("rf-detr-seg-n-coco@1", "kernels", "float16", "u8-chw-rgb-planar", (800, 1344)): _profiles(
        (_RF_DETR_SEG_XL_COCO_KERNELS, ("a44613a4ecd6b5ba61a62002c600b0b6cb7a9da2936a45317ec4b62c635fb99b",)),
        _TORCH_214_NATIVE,
    ),
    # coatnet_2_rw_224.sw_in12k_ft_in1k@1 224x224. Deltas: -6.223 ms (10.347 -> 4.124; res 232 -> 436 MB).
    # Rows in the maintainers' log: kgap/ga_batch.jsonl
    ("coatnet_2_rw_224.sw_in12k_ft_in1k@1", "kernels", "float16", "f32-bchw-contiguous", (224, 224)): _profiles(
        (_FVM_KERNELS, ("0a7274e508fc2f2a778ca7abfeadc31544b61424dd1c02624406747ce6caca15",)), _TORCH_214_NATIVE
    ),
    # coatnet_rmlp_2_rw_224.sw_in12k_ft_in1k@1 warm 9.478 -> 3.433 ms with wider MBConv operations.
    # With capture over 15 calls: 142.71 -> 69.07 ms (coatonefinalmix23.jsonl, both orders).
    ("coatnet_rmlp_2_rw_224.sw_in12k_ft_in1k@1", "kernels", "float16", "f32-bchw-contiguous", (224, 224)): _profiles(
        (_FVM_KERNELS, ("8558fd38c0c67be0425f3ca19752a7baa4356314940fa4954633a6395a97d973",)), _TORCH_214_NATIVE
    ),
    ("rf-detr-seg-m-coco@1", "kernels", "float16", "u8-chw-rgb-planar", (800, 1344)): _profiles(
        (_RF_DETR_SEG_XL_COCO_KERNELS, ("3ad325094735f431aee9962a8d204d68eb5bfc393d53e7e836e70998fef5ea58",)),
        _TORCH_214_NATIVE,
    ),
    ("rf-detr-seg-l-coco@1", "kernels", "float16", "u8-chw-rgb-planar", (800, 1344)): _profiles(
        (_RF_DETR_SEG_XL_COCO_KERNELS, ("ca7b7c630ba22496067cc4f034c4e70c8e47fd7adcea04c3a49aa8c1755cbe6b",)),
        _TORCH_214_NATIVE,
    ),
    # coatnet_rmlp_2_rw_224.sw_in1k@1 224x224. Deltas: -6.905 ms (10.423 -> 3.518; res 264 -> 494 MB).
    # Rows in the maintainers' log: kgap/ga_batch.jsonl
    ("coatnet_rmlp_2_rw_224.sw_in1k@1", "kernels", "float16", "f32-bchw-contiguous", (224, 224)): _profiles(
        (_FVM_KERNELS, ("8509ce832ab69f94347fcf5ae641313d153ea3bd3ff039f51aaee9cb55c95941",)), _TORCH_214_NATIVE
    ),
    # shvit_s4.in1k@1 256x256. Deltas: -6.952 ms (8.835 -> 1.883; res 90 -> 126 MB).
    # Rows in the maintainers' log: kgap/ga_batch.jsonl
    ("shvit_s4.in1k@1", "kernels", "float16", "f32-bchw-contiguous", (256, 256)): _profiles(
        (_FVM_KERNELS, ("5be4002f0bb6bde3bd57774b91357d5687f43b4dd780c71fd59c1523938f1b47",)), _TORCH_214_NATIVE
    ),
    # focalnet_tiny_lrf.ms_in1k@1 224x224. Deltas: -3.999 ms (6.510 -> 2.511; res 130 -> 204 MB).
    # Rows in the maintainers' log: kgap/ga_batch.jsonl
    ("focalnet_tiny_lrf.ms_in1k@1", "kernels", "float16", "f32-bchw-contiguous", (224, 224)): _profiles(
        (_FVM_KERNELS, ("f5f73a0b0430482a825f5b035925eef88df92f3ffe6ae4a0e81e71cf504c0a53",)), _TORCH_214_NATIVE
    ),
    ("rf-detr-seg-s-coco@1", "kernels", "float16", "u8-chw-rgb-planar", (800, 1344)): _profiles(
        (_RF_DETR_SEG_XL_COCO_KERNELS, ("6de3da31b2572cac214a1c76cce4a92a13966d56390ac2b3a3de9a8dc2b2bca3",)),
        _TORCH_214_NATIVE,
    ),
    # focalnet_tiny_srf.ms_in1k@1 224x224. Deltas: -3.839 ms (6.133 -> 2.294; res 130 -> 202 MB).
    # Rows in the maintainers' log: kgap/ga_batch.jsonl
    ("focalnet_tiny_srf.ms_in1k@1", "kernels", "float16", "f32-bchw-contiguous", (224, 224)): _profiles(
        (_FVM_KERNELS, ("fc5ae22ca9759f171412c54b6a866c0ca704946c5a92a011638fa6d2a052ce62",)), _TORCH_214_NATIVE
    ),
    # yolox-s@1 800x1344. Deltas: -1.440 ms (3.857 -> 2.417; res 118 -> 158 MB).
    # Rows in the maintainers' log: kgap/ga_batch.jsonl
    ("yolox-s@1", "kernels", "float16", "u8-chw-rgb-planar", (800, 1344)): _profiles(
        (_FVM_KERNELS, ("f55ded7181e1b0c13285c56e7790b8f0e8f8db590fe4edb37f0b7f345c913a30",)), _TORCH_214_NATIVE
    ),
    # efficientformerv2_s2.snap_dist_in1k@1 224x224. Deltas: -8.753 ms (11.039 -> 2.286; res 104 -> 128 MB).
    # Rows in the maintainers' log: kgap/ga_batch.jsonl
    ("efficientformerv2_s2.snap_dist_in1k@1", "kernels", "float16", "f32-bchw-contiguous", (224, 224)): _profiles(
        (_FVM_KERNELS, ("c46c28768173ee0e518b7cd94af1e832cb88d2115068a81386c08650cc22a24f",)), _TORCH_214_NATIVE
    ),
    ("rf-detr-l-coco@1", "kernels", "float16", "u8-chw-rgb-planar", (800, 1344)): _profiles(
        (_RF_DETR_SEG_XL_COCO_KERNELS, ("0f4e20e19a99c0f8a62b5685f57f6c8b5c371c59081feda6752a0561a79ccf38",)),
        _TORCH_214_NATIVE,
    ),
    # coatnet_1_rw_224.sw_in1k@1 224x224. Deltas: -7.511 ms (10.507 -> 2.996; res 198 -> 324 MB).
    # Rows in the maintainers' log: kgap/ga_batch.jsonl
    ("coatnet_1_rw_224.sw_in1k@1", "kernels", "float16", "f32-bchw-contiguous", (224, 224)): _profiles(
        (_FVM_KERNELS, ("ef617b9c8bfdb3e054e42f9681ccb4023b7be33fb76e69e6388a4ae22b135fbc",)), _TORCH_214_NATIVE
    ),
    # coatnet_rmlp_1_rw_224.sw_in1k@1 224x224. Deltas: -7.174 ms (10.022 -> 2.848; res 204 -> 348 MB).
    # Rows in the maintainers' log: kgap/ga_batch.jsonl
    ("coatnet_rmlp_1_rw_224.sw_in1k@1", "kernels", "float16", "f32-bchw-contiguous", (224, 224)): _profiles(
        (_FVM_KERNELS, ("22cca9389ecf8b34b9200ef924eb9d69aa3056b67b29d7aaa565da2f8fe94456",)), _TORCH_214_NATIVE
    ),
    ("lw-detr-small-coco@1", "kernels", "float16", "u8-chw-rgb-planar", (800, 1344)): _profiles(
        (
            _LW_DETR_XLARGE_COCO_KERNELS,
            (
                "0fda7252545d44e6b4f0ab10a8388f1565e3411e6c70cd38a137dcb866a0bbf2",
                "152597c899b33e07f929e501d2f3d9c87825b17170031632e33dceed172673b0",
            ),
        ),
        _TORCH_214_NATIVE,
    ),
    ("lw-detr-tiny-coco@1", "kernels", "float16", "u8-chw-rgb-planar", (800, 1344)): _profiles(
        (
            _LW_DETR_XLARGE_COCO_KERNELS,
            (
                "71b79e99f9bf606fc4085ae9df856aa81d452ddce4266942256f98106b4e3552",
                "42dece9592febf9a340a660014710507cbfa50d04b5dd9b67c5514a9978813e6",
            ),
        ),
        _TORCH_214_NATIVE,
    ),
    ("rf-detr-n-coco@1", "kernels", "float16", "u8-chw-rgb-planar", (800, 1344)): _profiles(
        (_RF_DETR_SEG_XL_COCO_KERNELS, ("d8d6b9ee57d4d0ed2b1f305163624712a0532cb7bce0c747317984fc5457440d",)),
        _TORCH_214_NATIVE,
    ),
    # coatnet_rmlp_1_rw2_224.sw_in12k_ft_in1k@1 224x224. Deltas: -7.017 ms (9.842 -> 2.825; res 230 -> 338 MB).
    # Rows in the maintainers' log: kgap/ga_batch.jsonl
    ("coatnet_rmlp_1_rw2_224.sw_in12k_ft_in1k@1", "kernels", "float16", "f32-bchw-contiguous", (224, 224)): _profiles(
        (_FVM_KERNELS, ("12e9f7a9707028b2125f03c389f80d8d3202dd830b381f309a9f28c7a3eeb59f",)), _TORCH_214_NATIVE
    ),
    ("rf-detr-m-coco@1", "kernels", "float16", "u8-chw-rgb-planar", (800, 1344)): _profiles(
        (_RF_DETR_SEG_XL_COCO_KERNELS, ("749ff6071828aaffac63e204c4f4135ed3d6cdae4d702e086c360edc3b5768c8",)),
        _TORCH_214_NATIVE,
    ),
    # coatnet_nano_rw_224.sw_in1k@1 224x224. Deltas: -5.371 ms (7.119 -> 1.748; res 94 -> 154 MB).
    # Rows in the maintainers' log: kgap/ga_batch.jsonl
    ("coatnet_nano_rw_224.sw_in1k@1", "kernels", "float16", "f32-bchw-contiguous", (224, 224)): _profiles(
        (_FVM_KERNELS, ("555f9ea6286c8c2aed425a96fd6f2b00308e3974e318b6daf3918e81c1838a6e",)), _TORCH_214_NATIVE
    ),
    # rtmdet-m-coco@1 800x1344. Deltas: -0.746 ms (4.943 -> 4.197; res 158 -> 328 MB).
    # Rows in the maintainers' log: kgap/ga_batch.jsonl
    ("rtmdet-m-coco@1", "kernels", "float16", "u8-chw-rgb-planar", (800, 1344)): _profiles(
        (_FVM_KERNELS, ("229f527ca88498e8894a778a62a878a322b4a3ea2cae09ea537d34b7e907792b",)), _TORCH_214_NATIVE
    ),
    ("rf-detr-s-coco@1", "kernels", "float16", "u8-chw-rgb-planar", (800, 1344)): _profiles(
        (_RF_DETR_SEG_XL_COCO_KERNELS, ("d81979a9213a2109345158ce9232668df4c1ae52e9b8db3f2ec0a8cbad959b33",)),
        _TORCH_214_NATIVE,
    ),
    # efficientformerv2_s1.snap_dist_in1k@1 224x224. Deltas: -6.146 ms (7.661 -> 1.515; res 82 -> 110 MB).
    # Rows in the maintainers' log: kgap/ga_batch.jsonl
    ("efficientformerv2_s1.snap_dist_in1k@1", "kernels", "float16", "f32-bchw-contiguous", (224, 224)): _profiles(
        (_FVM_KERNELS, ("3ef67aa25321c2a3d145e12ef4823e5f7da4356ed1656f9f1bd6b9af339e5655",)), _TORCH_214_NATIVE
    ),
    # coatnet_rmlp_nano_rw_224.sw_in1k@1 224x224. Deltas: -5.296 ms (6.846 -> 1.550; res 114 -> 156 MB).
    # Rows in the maintainers' log: kgap/ga_batch.jsonl
    ("coatnet_rmlp_nano_rw_224.sw_in1k@1", "kernels", "float16", "f32-bchw-contiguous", (224, 224)): _profiles(
        (_FVM_KERNELS, ("2cabe244f5200a5149d0b486bdd44ea7a512d874f0bec9c73c01e2866e156cac",)), _TORCH_214_NATIVE
    ),
    # yolox-m@1 800x1344. Deltas: -0.749 ms (4.187 -> 3.438; res 160 -> 332 MB).
    # Rows in the maintainers' log: kgap/ga_batch.jsonl
    ("yolox-m@1", "kernels", "float16", "u8-chw-rgb-planar", (800, 1344)): _profiles(
        (_FVM_KERNELS, ("60076992b32da82951c90cfa7bd6ab70eba9eda243e08b940a396f60ac2d19b6",)), _TORCH_214_NATIVE
    ),
    ("resnet152.tv2_in1k@1", "kernels", "float16", "f32-bchw-contiguous", (224, 224)): _profiles(
        (
            _FVM_RESIZE_KERNELS,
            ("f82ba2614b9f35a7e1b8a26c229c30845634c5921dbc66621c5a1a524f926e44",),
        ),
        _TORCH_214_NATIVE,
    ),
    # EfficientFormerV2-L. Request-15 deltas: -124.620, -127.783 ms.
    # Receipt SHA-256 c378bf2ebe5d41ea90ec7c2210cf7ac90bbf4d7c89e6737c450a2cb040e37241.
    ("efficientformerv2_l.snap_dist_in1k@1", "kernels", "float16", "f32-bchw-contiguous", (1080, 1920)): _profiles(
        _EFFICIENTFORMERV2_L, _TORCH_214_NATIVE
    ),
    ("segformer-b5-face-parsing@1", "kernels", "float16", "f32-bchw-contiguous", (1080, 1920)): _profiles(
        (
            _SEGFORMER_B5_ADE20K_KERNELS,
            (
                "01d82e818569beda6aec804642e34ce187bed43326337d52ce370ff015964d68",
                "c2bec795a8c243db71bd95be538fd62559003566466c71237e45c99b920f4b62",
            ),
        ),
        _TORCH_214_NATIVE,
    ),
    # mlsd@1 native 384x576. Request-15 deltas: -33.515, -25.224 ms.
    # Receipt SHA-256 749ca6efa34639ab891d508d4eaf92eab100b615562dfcc5798be5c747c00425.
    # cv_resample (the detect-size resize, before the captured `_detect_lines`) added after the measurement
    ("mlsd@1", "kernels", "float16", "f32-bchw-contiguous", (384, 576)): _profiles(
        (
            (
                "cudnn_hacc@cudnn92400",
                "cutlass_conv@988138e042cb:sm_120",
                "cv_resample@ce86cc373684:sm_120",
                "igev@9e0975f1e04d:sm_120",
            ),
            ("5696f168eb2c30d4374bbfd45436f7415bb4d88da29bea97eea0101520fba082",),
        ),
        _TORCH_214_NATIVE,
    ),
    ("u2net-human-seg@1", "kernels", "float16", "f32-bchw-contiguous", (1080, 1920)): _profiles(
        (_U2NET_MEASURED_KERNELS, ("13f0396e3f6fbc1d7ab55a8558640bef306a59b9110a5c595eb949ff69cf2414",)),
        _TORCH_214_NATIVE,
        *_DESKTOP_HOSTS,
    ),
    ("u2net@1", "kernels", "float16", "f32-bchw-contiguous", (1080, 1920)): _profiles(
        (_U2NET_MEASURED_KERNELS, ("10025a17f49cd3208afc342b589890e402ee63123d6f2d289a4a0903695cce58",)),
        _TORCH_214_NATIVE,
        *_DESKTOP_HOSTS,
    ),
    # SegNeXt MSCAN-S 1080p. Request-15 deltas: -108.928, -14.113 ms.
    # Receipt SHA-256 d9da8dcc671d775f3c42c9ca03a8e9935e59d41981b25d13034b7b8318309a2e.
    ("segnext-mscan-s-ade20k@1", "kernels", "float16", "f32-bchw-contiguous", (1080, 1920)): _profiles(
        _SEGNEXT_S, _TORCH_214_NATIVE
    ),
    # NAFNet GoPro. Request-15 deltas: -113.185, -106.786 ms.
    # Receipt SHA-256 f36b5f7d04d8037a136e062a473fa0e01c4efada8ed10f642202c41fd5171108.
    ("nafnet-gopro@1", "kernels", "float16", "f32-bchw-contiguous", (192, 256)): _profiles(
        _NAFNET_GOPRO, _TORCH_214_NATIVE
    ),
    # HitNet Middlebury with cudaMallocAsync. Request-15 deltas: -56.471, -26.822 ms.
    # Receipt SHA-256 3d90e0be4f6c89105dc84daf3e38c7ac632f2498aa6b597616a2ad40c2890978.
    (
        "hitnet-middlebury-d400@1",
        "kernels",
        "float16",
        "stereo-pair",
        (("f32-bchw-contiguous", (1, 3, 384, 640)), ("f32-bchw-contiguous", (1, 3, 384, 640))),
    ): _profiles(_HITNET_MIDDLEBURY, _TORCH_214_ASYNC),
    # NeuFlow v2 Things. Request-15 deltas: -95.982, -79.328 ms.
    # Receipt SHA-256 a4895ec1f3b4361f427dcef3a1f73103870c0b4ad44691690aa8026c03d7b3dc.
    (
        "neuflow-v2-things@1",
        "kernels",
        "float16",
        "flow-pair",
        (("f32-bchw-contiguous", (1, 3, 384, 640)), ("f32-bchw-contiguous", (1, 3, 384, 640))),
    ): _profiles(_NEUFLOW_V2_THINGS, _TORCH_214_NATIVE),
    # GwcNet-gc Scene Flow. Request-15 deltas: -51.541, -45.335 ms.
    # Receipt SHA-256 b5587a77286a23c3272088b6d6e4053df82657b737609d671ef664b36c311078.
    (
        "gwcnet-gc-sceneflow@1",
        "kernels",
        "float16",
        "stereo-pair",
        (("f32-bchw-contiguous", (1, 3, 256, 384)), ("f32-bchw-contiguous", (1, 3, 256, 384))),
    ): _profiles(_GWCNET_GC, _TORCH_214_NATIVE),
    # LAS2 Medium. Request-15 deltas: -112.657, -147.702 ms.
    # Receipt SHA-256 ce2b928f8d4fefc9c58b832f67627f082d768c3df9e2ca9e220fcbd899d97465.
    (
        "las2-m@1",
        "kernels",
        "float16",
        "stereo-pair",
        (("f32-bchw-contiguous", (1, 3, 384, 640)), ("f32-bchw-contiguous", (1, 3, 384, 640))),
    ): _profiles(_LAS2_M, _TORCH_214_NATIVE),
    # BiSeNet face parsing. Request-15 deltas: -12.000, -8.378 ms.
    # Receipt SHA-256 2e86865e0be77f1950e0354ae42b2834d83a658de7d3846637db94c0ec993819.
    ("bisenet-face-parsing@1", "kernels", "float16", "f32-bchw-contiguous", (512, 768)): _profiles(
        _BISENET_FACE_PARSING, _TORCH_214_NATIVE
    ),
    # coatnet_rmlp_2_rw_384.sw_in12k_ft_in1k@1 warm 6.721 -> 5.347 ms with wider MBConv operations.
    # With capture over 15 calls: 102.25 -> 89.86 ms (coatonefinalmix23.jsonl, both orders).
    ("coatnet_rmlp_2_rw_384.sw_in12k_ft_in1k@1", "kernels", "float16", "f32-bchw-contiguous", (384, 384)): _profiles(
        (_FVM_KERNELS, ("91570c7af10fea0af03c1b0a49be3e4775596239890eb4193c75129b3045623e",)), _TORCH_214_NATIVE
    ),
    # uvdoc@1 native 512x512. Deltas: -1.511 ms (3.418 -> 1.907; res 42 -> 66 MB).
    # Rows in the maintainers' log: kgap/graph_admit.jsonl
    ("uvdoc@1", "kernels", "float16", "f32-bchw-contiguous", (512, 512)): _profiles(
        (_IGEV_KERNELS, ("7e90861b8a516eb4bc51f84bd889cb77275743d2d1d3ca8091951ec9f2b7da23",)),
        _TORCH_214_NATIVE,
        *_DESKTOP_HOSTS,
    ),
    # lvface-t@1 native. Measured deltas: 480x640 -2.680 ms (3.433 -> 0.753; reserved 92 -> 92 MB);
    # 112x112 -2.663 ms (3.412 -> 0.749; reserved 72 -> 72 MB).
    # Rows in the maintainers' log: kgap2/lvface_graph_admit.jsonl
    ("lvface-t@1", "kernels", "float16", "f32-bchw-contiguous", (480, 640)): _profiles(
        (_FVM_CONV_ONLY, ("1f5b73d6f7a18e431d95d2ccabb4d00dca2a6f2004eb74de2c5788d386cb59ec",)), _TORCH_214_NATIVE
    ),
    ("lvface-t@1", "kernels", "float16", "f32-bchw-contiguous", (112, 112)): _profiles(
        (_FVM_CONV_ONLY, ("1f5b73d6f7a18e431d95d2ccabb4d00dca2a6f2004eb74de2c5788d386cb59ec",)), _TORCH_214_NATIVE
    ),
    # lvface-s@1 native. Measured deltas: 480x640 -2.255 ms (3.425 -> 1.170; reserved 194 -> 198 MB);
    # 112x112 -2.233 ms (3.403 -> 1.170; reserved 196 -> 198 MB).
    # Rows in the maintainers' log: kgap2/lvface_graph_admit.jsonl
    ("lvface-s@1", "kernels", "float16", "f32-bchw-contiguous", (480, 640)): _profiles(
        (_FVM_CONV_ONLY, ("6c62c43bde1ac646a90134105c562607ac8d6ab57e00414f5a5defa1558310a8",)), _TORCH_214_NATIVE
    ),
    ("lvface-s@1", "kernels", "float16", "f32-bchw-contiguous", (112, 112)): _profiles(
        (_FVM_CONV_ONLY, ("6c62c43bde1ac646a90134105c562607ac8d6ab57e00414f5a5defa1558310a8",)), _TORCH_214_NATIVE
    ),
    # lvface-b@1 native. Measured deltas: 480x640 -4.274 ms (6.059 -> 1.785; reserved 282 -> 284 MB);
    # 112x112 -4.395 ms (6.173 -> 1.778; reserved 262 -> 264 MB).
    # Rows in the maintainers' log: kgap2/lvface_graph_admit.jsonl
    ("lvface-b@1", "kernels", "float16", "f32-bchw-contiguous", (480, 640)): _profiles(
        (_FVM_CONV_ONLY, ("143ded01bf5794aafff91fcd1e3f3408bfbf6b890fc8482274f1c97a82fa7542",)), _TORCH_214_NATIVE
    ),
    ("lvface-b@1", "kernels", "float16", "f32-bchw-contiguous", (112, 112)): _profiles(
        (_FVM_CONV_ONLY, ("143ded01bf5794aafff91fcd1e3f3408bfbf6b890fc8482274f1c97a82fa7542",)), _TORCH_214_NATIVE
    ),
    # lvface-l@1 native. Measured deltas: 480x640 -4.066 ms (6.661 -> 2.595; reserved 562 -> 582 MB);
    # 112x112 -4.715 ms (7.308 -> 2.593; reserved 542 -> 562 MB).
    # Rows in the maintainers' log: kgap2/lvface_graph_admit.jsonl
    ("lvface-l@1", "kernels", "float16", "f32-bchw-contiguous", (480, 640)): _profiles(
        (_FVM_CONV_ONLY, ("00bb4e6a5314065b736ebb4f82293064d3dbcc4253f178a54c2b09b9c1ec6905",)), _TORCH_214_NATIVE
    ),
    ("lvface-l@1", "kernels", "float16", "f32-bchw-contiguous", (112, 112)): _profiles(
        (_FVM_CONV_ONLY, ("00bb4e6a5314065b736ebb4f82293064d3dbcc4253f178a54c2b09b9c1ec6905",)), _TORCH_214_NATIVE
    ),
    # zipdepth-base@1 native. Measured deltas: 518x770 -1.167 ms (2.302 -> 1.135; reserved 104 -> 124 MB);
    # 994x1482 -1.076 ms (2.339 -> 1.263; reserved 118 -> 158 MB).
    # Rows in the maintainers' log: kgap3/zipdepth_graph_admit.jsonl
    ("zipdepth-base@1", "kernels", "float16", "f32-bchw-contiguous", (518, 770)): _profiles(
        _ZIPDEPTH_BASE, _TORCH_214_NATIVE
    ),
    ("zipdepth-base@1", "kernels", "float16", "f32-bchw-contiguous", (994, 1482)): _profiles(
        _ZIPDEPTH_BASE, _TORCH_214_NATIVE, *_DESKTOP_HOSTS
    ),
    # 1080x1920 (2 MP). Deltas: zipdepth-base -0.938 ms (2.376 -> 1.438), zipdepth-base-npu -0.973 ms
    # (2.348 -> 1.375); bit-identical. Rows in the maintainers' log: kgap/ga_batch5.jsonl
    ("zipdepth-base@1", "kernels", "float16", "f32-bchw-contiguous", (1080, 1920)): _profiles(
        _ZIPDEPTH_BASE, _TORCH_214_NATIVE
    ),
    ("zipdepth-base-npu@1", "kernels", "float16", "f32-bchw-contiguous", (1080, 1920)): _profiles(
        (("fvm_conv@6d85b96c7969:sm_120",), ("627c04fda584133ead4310074884a4a037061b4c01ba86e73e492ea30fab570d",)),
        _TORCH_214_NATIVE,
    ),
    ("rf-detr-seg-n-coco@1", "kernels", "float16", "u8-chw-rgb-planar", (1080, 1920)): _profiles(
        (_RF_DETR_SEG_XL_COCO_KERNELS, ("a44613a4ecd6b5ba61a62002c600b0b6cb7a9da2936a45317ec4b62c635fb99b",)),
        _TORCH_214_NATIVE,
    ),
    ("rf-detr-seg-s-coco@1", "kernels", "float16", "u8-chw-rgb-planar", (1080, 1920)): _profiles(
        (_RF_DETR_SEG_XL_COCO_KERNELS, ("6de3da31b2572cac214a1c76cce4a92a13966d56390ac2b3a3de9a8dc2b2bca3",)),
        _TORCH_214_NATIVE,
    ),
    ("rf-detr-seg-m-coco@1", "kernels", "float16", "u8-chw-rgb-planar", (1080, 1920)): _profiles(
        (_RF_DETR_SEG_XL_COCO_KERNELS, ("3ad325094735f431aee9962a8d204d68eb5bfc393d53e7e836e70998fef5ea58",)),
        _TORCH_214_NATIVE,
    ),
    ("rf-detr-seg-l-coco@1", "kernels", "float16", "u8-chw-rgb-planar", (1080, 1920)): _profiles(
        (_RF_DETR_SEG_XL_COCO_KERNELS, ("ca7b7c630ba22496067cc4f034c4e70c8e47fd7adcea04c3a49aa8c1755cbe6b",)),
        _TORCH_214_NATIVE,
    ),
    ("rf-detr-seg-xl-coco@1", "kernels", "float16", "u8-chw-rgb-planar", (1080, 1920)): _profiles(
        (_RF_DETR_SEG_XL_COCO_KERNELS, ("77d67f2b8033fbb25e23f29c22c02a8f677b3939687e9a1a5fdde3765f33f423",)),
        _TORCH_214_NATIVE,
    ),
    ("rf-detr-seg-xl-coco@1", "kernels", "float16", "u8-chw-rgb-planar", (800, 1344)): _profiles(
        (_RF_DETR_SEG_XL_COCO_KERNELS, ("77d67f2b8033fbb25e23f29c22c02a8f677b3939687e9a1a5fdde3765f33f423",)),
        _TORCH_214_NATIVE,
    ),
    # 1080x1920, bit-identical. Rows in the maintainers' log: kgap/ga_batch8.jsonl
    # yolox-tiny@1 1080x1920: 3.820 -> 1.592 ms.
    ("yolox-tiny@1", "kernels", "float16", "u8-chw-rgb-planar", (1080, 1920)): _profiles(
        (_FVM_KERNELS, ("9de513de589ac98bb92d3bca53b5af7b9acfa9b0bacb831f7999d0f7afaee8f0",)), _TORCH_214_NATIVE
    ),
    # yolox-s@1 1080x1920: 3.826 -> 2.120 ms.
    ("yolox-s@1", "kernels", "float16", "u8-chw-rgb-planar", (1080, 1920)): _profiles(
        (_FVM_KERNELS, ("f55ded7181e1b0c13285c56e7790b8f0e8f8db590fe4edb37f0b7f345c913a30",)), _TORCH_214_NATIVE
    ),
    # shvit_s4.in1k@1 1080x1920. Delta: -6.857 ms (8.879 -> 2.020; res 162 -> 150 MB); bit-identical.
    # Rows in the maintainers' log: kgap/ga_batch5.jsonl
    ("shvit_s4.in1k@1", "kernels", "float16", "f32-bchw-contiguous", (1080, 1920)): _profiles(
        (_FVM_KERNELS, ("5be4002f0bb6bde3bd57774b91357d5687f43b4dd780c71fd59c1523938f1b47",)), _TORCH_214_NATIVE
    ),
    ("mobilenet_v2.tv2_in1k@1", "kernels", "float16", "f32-bchw-contiguous", (224, 224)): _profiles(
        (
            _FVM_RESIZE_KERNELS,
            ("7ebf99e03e254b273379b23edca7ec0da9f48273b23a332b93c1c99d49e86e8f",),
        ),
        _TORCH_214_NATIVE,
    ),
    # efficientformerv2_l.snap_dist_in1k@1 224x224. Deltas: -11.245 ms (14.416 -> 3.171; res 166 -> 266 MB).
    # Rows in the maintainers' log: kgap/ga_batch2.jsonl
    ("efficientformerv2_l.snap_dist_in1k@1", "kernels", "float16", "f32-bchw-contiguous", (224, 224)): _profiles(
        (_FVM_KERNELS, ("a92de90055b116562f85322e596494829e54d86c56471652e3c07ed39957c92a",)), _TORCH_214_NATIVE
    ),
    ("segformer-b5-face-parsing@1", "kernels", "float16", "f32-bchw-contiguous", (1024, 2048)): _profiles(
        (
            _SEGFORMER_B5_ADE20K_KERNELS,
            (
                "01d82e818569beda6aec804642e34ce187bed43326337d52ce370ff015964d68",
                "c2bec795a8c243db71bd95be538fd62559003566466c71237e45c99b920f4b62",
            ),
        ),
        _TORCH_214_NATIVE,
    ),
    ("segformer-b5-face-parsing@1", "kernels", "float16", "f32-bchw-contiguous", (512, 512)): _profiles(
        (
            _SEGFORMER_B5_ADE20K_KERNELS,
            (
                "01d82e818569beda6aec804642e34ce187bed43326337d52ce370ff015964d68",
                "c2bec795a8c243db71bd95be538fd62559003566466c71237e45c99b920f4b62",
            ),
        ),
        _TORCH_214_NATIVE,
    ),
    # efficientformerv2_s0.snap_dist_in1k@1 224x224. Deltas: -4.822 ms (6.118 -> 1.296; res 66 -> 78 MB).
    # Rows in the maintainers' log: kgap/ga_batch3.jsonl
    ("efficientformerv2_s0.snap_dist_in1k@1", "kernels", "float16", "f32-bchw-contiguous", (224, 224)): _profiles(
        (_FVM_KERNELS, ("ad4ce93472a2589572d46370ea214937a10bd522e35da9ccb7b10fd7eeb68f0c",)), _TORCH_214_NATIVE
    ),
    # rtmdet-m-person@1 800x1344. Deltas: -1.021 ms (4.844 -> 3.823; res 158 -> 328 MB).
    # Rows in the maintainers' log: kgap/ga_batch3.jsonl
    ("rtmdet-m-person@1", "kernels", "float16", "u8-chw-rgb-planar", (800, 1344)): _profiles(
        (_FVM_KERNELS, ("235e820939cb2ff33c505441e71f7e9532958c281636a963c6829d100867aed9",)), _TORCH_214_NATIVE
    ),
    # bisenet-face-parsing@1 1024x2048. Deltas: -0.905 ms (3.282 -> 2.377; res 202 -> 236 MB).
    # Rows in the maintainers' log: kgap/ga_batch3.jsonl
    ("bisenet-face-parsing@1", "kernels", "float16", "f32-bchw-contiguous", (1024, 2048)): _profiles(
        (
            ("cudnn_hacc@cudnn92400", "cutlass_conv@988138e042cb:sm_120", "igev@9e0975f1e04d:sm_120"),
            ("468e13ca13a9b43cc0881a9f99083a430e9c0a38abd935431d1c28ee94b26567",),
        ),
        _TORCH_214_NATIVE,
    ),
    # inception_v3.tv_in1k@1 224x224. Deltas: -1.856 ms (3.283 -> 1.427; res 226 -> 332 MB).
    # Rows in the maintainers' log: kgap/ga_batch3.jsonl
    ("inception_v3.tv_in1k@1", "kernels", "float16", "f32-bchw-contiguous", (224, 224)): _profiles(
        (_FVM_KERNELS, ("0cc3c7bd75056d25e46cba549dc184522069b81e9787eff6df84f397bd52a5ef",)), _TORCH_214_NATIVE
    ),
    # hgnetv2_b3.ssld_stage2_ft_in1k@1 224x224. Deltas: -3.094 ms (4.119 -> 1.025; res 86 -> 172 MB).
    # Rows in the maintainers' log: kgap/ga_batch3.jsonl
    ("hgnetv2_b3.ssld_stage2_ft_in1k@1", "kernels", "float16", "f32-bchw-contiguous", (224, 224)): _profiles(
        (_FVM_KERNELS, ("f9769b32ab1f6a4f127821f5776f6a19b736149af4f3ec22bab339748bf2dac7",)), _TORCH_214_NATIVE
    ),
    # densenet121.tv_in1k@1 224x224. Deltas: -3.809 ms (5.211 -> 1.402; res 90 -> 154 MB).
    # Rows in the maintainers' log: kgap/ga_batch3.jsonl
    ("densenet121.tv_in1k@1", "kernels", "float16", "f32-bchw-contiguous", (224, 224)): _profiles(
        (_FVM_KERNELS, ("a639ec97d7c33b07ae66f0b5fb7d0192f95a3b11b7576c66c0126c2a727c4395",)), _TORCH_214_NATIVE
    ),
    # fastvit_sa24.apple_dist_in1k@1 256x256. Deltas: -2.230 ms (3.755 -> 1.525; res 118 -> 178 MB).
    # Rows in the maintainers' log: kgap/ga_batch3.jsonl
    ("fastvit_sa24.apple_dist_in1k@1", "kernels", "float16", "f32-bchw-contiguous", (256, 256)): _profiles(
        (_FVM_KERNELS, ("c38594c380a5542da9e6ac3c36af95ab180d54e8982c822c677e452e03217a10",)), _TORCH_214_NATIVE
    ),
    # wd-convnext-tagger-v3@1 warm 5.106 -> 4.564 ms.
    # With capture over 15 calls: 77.00 -> 74.94 ms (clcold21.jsonl, both orders).
    ("wd-convnext-tagger-v3@1", "kernels", "float16", "f32-bchw-contiguous", (448, 448)): _profiles(
        (_FVM_KERNELS, ("77ad172eb1f7a697dc629bef7da7d50402e93ef0b1c86d7f69a865d31be64022",)), _TORCH_214_NATIVE
    ),
    # fastvit_t12.apple_dist_in1k@1 256x256. Deltas: -1.079 ms (1.979 -> 0.900; res 66 -> 98 MB).
    # Rows in the maintainers' log: kgap/ga_batch3.jsonl
    ("fastvit_t12.apple_dist_in1k@1", "kernels", "float16", "f32-bchw-contiguous", (256, 256)): _profiles(
        (_FVM_KERNELS, ("eadebc66215173c3892da3bcb09b504c488aa242208cec16083d8d2b2c344fb0",)), _TORCH_214_NATIVE
    ),
    # fastvit_t8.apple_dist_in1k@1 256x256. Deltas: -0.972 ms (1.791 -> 0.819; res 118 -> 94 MB).
    # Rows in the maintainers' log: kgap/ga_batch3.jsonl
    ("fastvit_t8.apple_dist_in1k@1", "kernels", "float16", "f32-bchw-contiguous", (256, 256)): _profiles(
        (_FVM_KERNELS, ("9e31da81a225d20bc9e326baf1cc88ccc0e68fe2c43ea0154a870c409747f6aa",)), _TORCH_214_NATIVE
    ),
    # efficientformer_l1.snap_dist_in1k@1 224x224. Deltas: -2.191 ms (3.011 -> 0.820; res 158 -> 210 MB).
    # Rows in the maintainers' log: kgap/ga_batch3.jsonl
    ("efficientformer_l1.snap_dist_in1k@1", "kernels", "float16", "f32-bchw-contiguous", (224, 224)): _profiles(
        (_FVM_KERNELS, ("dab9ad0e328fe94a9c155497dc3f46cb456ae0223e19184d377e03adc3e3e08e",)), _TORCH_214_NATIVE
    ),
    # repvit_m2_3.dist_450e_in1k@1 224x224. Deltas: -5.255 ms (7.034 -> 1.779; res 110 -> 166 MB).
    # Rows in the maintainers' log: kgap/ga_batch3.jsonl
    ("repvit_m2_3.dist_450e_in1k@1", "kernels", "float16", "f32-bchw-contiguous", (224, 224)): _profiles(
        (_FVM_KERNELS, ("14ae2ea276682bb33dfa8313abdca16ac8f8ee7cb76e95f938c431f39afd8d6f",)), _TORCH_214_NATIVE
    ),
    # hgnetv2_b2.ssld_stage2_ft_in1k@1 224x224. Deltas: -2.737 ms (3.631 -> 0.894; res 78 -> 126 MB).
    # Rows in the maintainers' log: kgap/ga_batch3.jsonl
    ("hgnetv2_b2.ssld_stage2_ft_in1k@1", "kernels", "float16", "f32-bchw-contiguous", (224, 224)): _profiles(
        (_FVM_KERNELS, ("184700043cfb108f74b88537344f37ab97060d2e47afe1485c823e551b85655a",)), _TORCH_214_NATIVE
    ),
    # convnext_small.fb_in22k_ft_in1k_384@1 224x224. Deltas: -2.850 ms (5.495 -> 2.645; res 164 -> 188 MB).
    # Rows in the maintainers' log: kgap/ga_batch3.jsonl
    ("convnext_small.fb_in22k_ft_in1k_384@1", "kernels", "float16", "f32-bchw-contiguous", (224, 224)): _profiles(
        (
            ("fs@f6f8de2cca1e:sm_120", "fvm_conv@6d85b96c7969:sm_120", "fvm_seg@41af7fb27ec2:sm_120"),
            ("17e4aa3c6ba437a7ba160dc2792c86ec35a22d4a9d51443f0422e97e14f49097",),
        ),
        _TORCH_214_NATIVE,
    ),
    # convnext_small.fb_in1k@1 224x224. Deltas: -4.065 ms (6.017 -> 1.952; res 142 -> 186 MB).
    # Rows in the maintainers' log: kgap/ga_batch3.jsonl
    ("convnext_small.fb_in1k@1", "kernels", "float16", "f32-bchw-contiguous", (224, 224)): _profiles(
        (
            ("fs@f6f8de2cca1e:sm_120", "fvm_conv@6d85b96c7969:sm_120", "fvm_seg@41af7fb27ec2:sm_120"),
            ("5ec5ed9e97fb835093aaf3e6c3fce406b160b367117b6a2b8c7b703386218d1b",),
        ),
        _TORCH_214_NATIVE,
    ),
    # hgnetv2_b5.ssld_stage2_ft_in1k@1 224x224. Deltas: -2.793 ms (4.183 -> 1.390; res 150 -> 254 MB).
    # Rows in the maintainers' log: kgap/ga_batch3.jsonl
    ("hgnetv2_b5.ssld_stage2_ft_in1k@1", "kernels", "float16", "f32-bchw-contiguous", (224, 224)): _profiles(
        (_FVM_KERNELS, ("839782a6a43c68f93821ebed03795fb3d38989a208acd1011e7e61dceb9d2693",)), _TORCH_214_NATIVE
    ),
    # hgnetv2_b4.ssld_stage2_ft_in1k@1 224x224. Deltas: -1.803 ms (2.770 -> 0.967; res 102 -> 172 MB).
    # Rows in the maintainers' log: kgap/ga_batch3.jsonl
    ("hgnetv2_b4.ssld_stage2_ft_in1k@1", "kernels", "float16", "f32-bchw-contiguous", (224, 224)): _profiles(
        (_FVM_KERNELS, ("8d05f750c5301cd5c7d5139ae2417d13711da2c6ab067653579848bf31dcbeba",)), _TORCH_214_NATIVE
    ),
    # repvit_m2_3.dist_300e_in1k@1 224x224. Deltas: -5.263 ms (7.042 -> 1.779; res 110 -> 166 MB).
    # Rows in the maintainers' log: kgap/ga_batch3.jsonl
    ("repvit_m2_3.dist_300e_in1k@1", "kernels", "float16", "f32-bchw-contiguous", (224, 224)): _profiles(
        (_FVM_KERNELS, ("6fb7b94f16070547b1c6941873530093858edeef72cde0ce91f26e523501eff0",)), _TORCH_214_NATIVE
    ),
    # tiny_vit_11m_224.dist_in22k_ft_in1k@1 224x224. Deltas: -2.770 ms (3.828 -> 1.058; res 72 -> 122 MB).
    # Rows in the maintainers' log: kgap/ga_batch3.jsonl
    ("tiny_vit_11m_224.dist_in22k_ft_in1k@1", "kernels", "float16", "f32-bchw-contiguous", (224, 224)): _profiles(
        (("fvm_conv@6d85b96c7969:sm_120",), ("b08354fdef9d217fc07df517162c1ae6f473e091c48b9575dc339e0bd538b1b6",)),
        _TORCH_214_NATIVE,
    ),
    # convnext_small.fb_in22k_ft_in1k@1 224x224. Deltas: -4.054 ms (5.999 -> 1.945; res 142 -> 186 MB).
    # Rows in the maintainers' log: kgap/ga_batch3.jsonl
    ("convnext_small.fb_in22k_ft_in1k@1", "kernels", "float16", "f32-bchw-contiguous", (224, 224)): _profiles(
        (
            ("fs@f6f8de2cca1e:sm_120", "fvm_conv@6d85b96c7969:sm_120", "fvm_seg@41af7fb27ec2:sm_120"),
            ("2457488bec2ffcb2061b9e3fdd63360114549615e3e35ef6dc5c5efe549cbbc9",),
        ),
        _TORCH_214_NATIVE,
    ),
    # convnext_tiny.fb_in22k_ft_in1k_384@1 224x224. Deltas: -1.412 ms (3.090 -> 1.678; res 122 -> 146 MB).
    # Rows in the maintainers' log: kgap/ga_batch3.jsonl
    ("convnext_tiny.fb_in22k_ft_in1k_384@1", "kernels", "float16", "f32-bchw-contiguous", (224, 224)): _profiles(
        (
            ("fs@f6f8de2cca1e:sm_120", "fvm_conv@6d85b96c7969:sm_120", "fvm_seg@41af7fb27ec2:sm_120"),
            ("a5cbe10cfa2e90ec787a082253033ac0a61de0264b68210815a988e53a1a5d7c",),
        ),
        _TORCH_214_NATIVE,
    ),
    # shvit_s3.in1k@1 224x224. Deltas: -6.348 ms (7.476 -> 1.128; res 84 -> 112 MB).
    # Rows in the maintainers' log: kgap/ga_batch3.jsonl
    ("shvit_s3.in1k@1", "kernels", "float16", "f32-bchw-contiguous", (224, 224)): _profiles(
        (_FVM_KERNELS, ("1d34510f19259c4ea7840e63fa4ed69d0160478c310eeb8bbd092c4e38ca41f1",)), _TORCH_214_NATIVE
    ),
    # shvit_s2.in1k@1 224x224. Deltas: -5.596 ms (6.685 -> 1.089; res 80 -> 104 MB).
    # Rows in the maintainers' log: kgap/ga_batch3.jsonl
    ("shvit_s2.in1k@1", "kernels", "float16", "f32-bchw-contiguous", (224, 224)): _profiles(
        (_FVM_KERNELS, ("7a8861fe040a552ce75cf8d2dd7c443a69d51c56e8e5cc5d1219aa50677d0cee",)), _TORCH_214_NATIVE
    ),
    # convnext_small.fb_in22k@1 224x224. Deltas: -4.114 ms (6.010 -> 1.896; res 142 -> 186 MB).
    # Rows in the maintainers' log: kgap/ga_batch3.jsonl
    ("convnext_small.fb_in22k@1", "kernels", "float16", "f32-bchw-contiguous", (224, 224)): _profiles(
        (
            ("fs@f6f8de2cca1e:sm_120", "fvm_conv@6d85b96c7969:sm_120", "fvm_seg@41af7fb27ec2:sm_120"),
            ("73a192db2a11f1afd86556fcbcdf589dab94af7d4e5a0fe3d57f492bca5159e1",),
        ),
        _TORCH_214_NATIVE,
    ),
    # convnext_tiny.fb_in1k@1 224x224. Deltas: -2.012 ms (3.278 -> 1.266; res 100 -> 144 MB).
    # Rows in the maintainers' log: kgap/ga_batch3.jsonl
    ("convnext_tiny.fb_in1k@1", "kernels", "float16", "f32-bchw-contiguous", (224, 224)): _profiles(
        (
            ("fs@f6f8de2cca1e:sm_120", "fvm_conv@6d85b96c7969:sm_120", "fvm_seg@41af7fb27ec2:sm_120"),
            ("08b9dc9c3a3a29421de7996761e176501896d1ae7fc3085cf56a643772329276",),
        ),
        _TORCH_214_NATIVE,
    ),
    # tiny_vit_21m_224.dist_in22k_ft_in1k@1 224x224. Deltas: -2.517 ms (3.848 -> 1.331; res 96 -> 136 MB).
    # Rows in the maintainers' log: kgap/ga_batch3.jsonl
    ("tiny_vit_21m_224.dist_in22k_ft_in1k@1", "kernels", "float16", "f32-bchw-contiguous", (224, 224)): _profiles(
        (("fvm_conv@6d85b96c7969:sm_120",), ("e223acf2362cd6fc07f796cb54b103334626f3f6c8fe3765f242448b4d4d9301",)),
        _TORCH_214_NATIVE,
    ),
    ("resnet18.tv_in1k@1", "kernels", "float16", "f32-bchw-contiguous", (224, 224)): _profiles(
        (
            _FVM_RESIZE_KERNELS,
            ("f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec",),
        ),
        _TORCH_214_NATIVE,
    ),
    # convnext_tiny.fb_in22k_ft_in1k@1 224x224. Deltas: -1.998 ms (3.262 -> 1.264; res 100 -> 144 MB).
    # Rows in the maintainers' log: kgap/ga_batch3.jsonl
    ("convnext_tiny.fb_in22k_ft_in1k@1", "kernels", "float16", "f32-bchw-contiguous", (224, 224)): _profiles(
        (
            ("fs@f6f8de2cca1e:sm_120", "fvm_conv@6d85b96c7969:sm_120", "fvm_seg@41af7fb27ec2:sm_120"),
            ("77b619e187de71bce58721689da0c009e84cc20677293d7d43105307e34d868a",),
        ),
        _TORCH_214_NATIVE,
    ),
    # hgnetv2_b6.ssld_stage2_ft_in1k@1 224x224. Deltas: -3.202 ms (5.407 -> 2.205; res 214 -> 392 MB).
    # Rows in the maintainers' log: kgap/ga_batch3.jsonl
    ("hgnetv2_b6.ssld_stage2_ft_in1k@1", "kernels", "float16", "f32-bchw-contiguous", (224, 224)): _profiles(
        (_FVM_KERNELS, ("4febffb69be0dfa0773d15f1c800bdb51d220b9b6d1271ffe7567f815e68a745",)), _TORCH_214_NATIVE
    ),
    # hgnetv2_b1.ssld_stage2_ft_in1k@1 224x224. Deltas: -2.046 ms (2.749 -> 0.703; res 62 -> 106 MB).
    # Rows in the maintainers' log: kgap/ga_batch3.jsonl
    ("hgnetv2_b1.ssld_stage2_ft_in1k@1", "kernels", "float16", "f32-bchw-contiguous", (224, 224)): _profiles(
        (_FVM_KERNELS, ("4a9d49b24bcab4d76136c5468ba9c982962cad85dda3efae4484446592331957",)), _TORCH_214_NATIVE
    ),
    # swin_base_patch4_window7_224.ms_in22k_ft_in1k@1 warm 6.982 -> 2.235 ms.
    # With capture over 15 calls: 105.33 -> 46.72 ms (clcold21.jsonl, both orders).
    (
        "swin_base_patch4_window7_224.ms_in22k_ft_in1k@1",
        "kernels",
        "float16",
        "f32-bchw-contiguous",
        (224, 224),
    ): _profiles(
        (_FVM_KERNELS, ("c5d8c5ec47726ea2f4fd2b60954972ffe9d765f2c166812ffc2b1d61eef02cb8",)), _TORCH_214_NATIVE
    ),
    ("resnet50.tv2_in1k@1", "kernels", "float16", "f32-bchw-contiguous", (224, 224)): _profiles(
        (
            _FVM_RESIZE_KERNELS,
            ("11ad3fa62ca79e40addfd354a8ec4b7c75143b3038b8d2a807fbc68deab379ca",),
        ),
        _TORCH_214_NATIVE,
    ),
    # convnextv2_base.fcmae_ft_in22k_in1k@1 warm 8.748 -> 3.024 ms.
    # With capture over 15 calls: 131.98 -> 60.14 ms (clcold21.jsonl, both orders).
    ("convnextv2_base.fcmae_ft_in22k_in1k@1", "kernels", "float16", "f32-bchw-contiguous", (224, 224)): _profiles(
        (_FVM_KERNELS, ("3b04d2fd7f5268b706210542bd6b6833ad75d6a5e4612a1ae34e8414dbd50b81",)), _TORCH_214_NATIVE
    ),
    # efficientformer_l3.snap_dist_in1k@1 224x224. Deltas: -4.015 ms (5.332 -> 1.317; res 232 -> 306 MB).
    # Rows in the maintainers' log: kgap/ga_batch3.jsonl
    ("efficientformer_l3.snap_dist_in1k@1", "kernels", "float16", "f32-bchw-contiguous", (224, 224)): _profiles(
        (_FVM_KERNELS, ("ab0c5bfd7c1863e6b7625a08615d0ea88b6acb978d30fdd0fbb24e2e12da3e2a",)), _TORCH_214_NATIVE
    ),
    # efficientformer_l7.snap_dist_in1k@1 224x224. Deltas: -5.784 ms (7.939 -> 2.155; res 352 -> 666 MB).
    # Rows in the maintainers' log: kgap/ga_batch3.jsonl
    ("efficientformer_l7.snap_dist_in1k@1", "kernels", "float16", "f32-bchw-contiguous", (224, 224)): _profiles(
        (_FVM_KERNELS, ("c497103536ff7d140713aea3d5122100f791e74c3f4fa132e471848b160b3d68",)), _TORCH_214_NATIVE
    ),
    # mobilenetv4_conv_medium.e500_r256_in1k@1 224x224. Deltas: -1.599 ms (2.367 -> 0.768; res 74 -> 90 MB).
    # Rows in the maintainers' log: kgap/ga_batch3.jsonl
    ("mobilenetv4_conv_medium.e500_r256_in1k@1", "kernels", "float16", "f32-bchw-contiguous", (224, 224)): _profiles(
        (_FVM_KERNELS, ("35ca23dc46c0075d9acdcab06d30e5395c4d97e422d8cb5e5e627823aeb7c1fa",)), _TORCH_214_NATIVE
    ),
    # mobilenetv1_100.ra4_e3600_r224_in1k@1 224x224. Deltas: -0.520 ms (1.017 -> 0.497; res 62 -> 68 MB).
    # Rows in the maintainers' log: kgap/ga_batch3.jsonl
    ("mobilenetv1_100.ra4_e3600_r224_in1k@1", "kernels", "float16", "f32-bchw-contiguous", (224, 224)): _profiles(
        (_FVM_KERNELS, ("15c2f1411deb8e0533acbb41fe9523062f80d444d0393e7ad2b429f41378efc3",)), _TORCH_214_NATIVE
    ),
    ("pe-core-s16-384@1", "kernels", "float16", "f32-bchw-contiguous", (224, 224)): _profiles(
        _PE_CORE_S16_384,
        _TORCH_214_NATIVE,
    ),
    # deit_base_patch16_224.fb_in1k@1 warm 2.603 -> 1.723 ms.
    # With capture over 15 calls: 39.31 -> 30.29 ms (clcold21.jsonl, both orders).
    ("deit_base_patch16_224.fb_in1k@1", "kernels", "float16", "f32-bchw-contiguous", (224, 224)): _profiles(
        (_FVM_KERNELS, ("cd2da27b74ed7f68b599f16c77af3e1e80f01c75f9ad96029d22ce747a247e8e",)), _TORCH_214_NATIVE
    ),
    # repvit_m1_5.dist_450e_in1k@1 224x224. Deltas: -4.172 ms (5.491 -> 1.319; res 66 -> 96 MB).
    # Rows in the maintainers' log: kgap/ga_batch3.jsonl
    ("repvit_m1_5.dist_450e_in1k@1", "kernels", "float16", "f32-bchw-contiguous", (224, 224)): _profiles(
        (_FVM_KERNELS, ("222d8399b87bc23e6b57557284d9660e09ca9ec950b840a3147f865b6175838f",)), _TORCH_214_NATIVE
    ),
    # tiny_vit_5m_224.dist_in22k_ft_in1k@1 224x224. Deltas: -2.830 ms (3.799 -> 0.969; res 70 -> 98 MB).
    # Rows in the maintainers' log: kgap/ga_batch3.jsonl
    ("tiny_vit_5m_224.dist_in22k_ft_in1k@1", "kernels", "float16", "f32-bchw-contiguous", (224, 224)): _profiles(
        (("fvm_conv@6d85b96c7969:sm_120",), ("6887cbcb87b340515b477b1582bdada6a7cafff15720dd1a9c102b3aaa579c82",)),
        _TORCH_214_NATIVE,
    ),
    # repvit_m1_5.dist_300e_in1k@1 224x224. Deltas: -4.223 ms (5.539 -> 1.316; res 66 -> 96 MB).
    # Rows in the maintainers' log: kgap/ga_batch3.jsonl
    ("repvit_m1_5.dist_300e_in1k@1", "kernels", "float16", "f32-bchw-contiguous", (224, 224)): _profiles(
        (_FVM_KERNELS, ("1df0cc52b089c5e3c2d6566eadcba0f508328a683f54b9170a55560f5ebe8ff0",)), _TORCH_214_NATIVE
    ),
    (
        "vit_base_patch16_224.augreg2_in21k_ft_in1k@1",
        "kernels",
        "float16",
        "f32-bchw-contiguous",
        (224, 224),
    ): _profiles(
        (
            _FVM_RESIZE_KERNELS,
            ("32aa17d6e17b43500f531d5f6dc9bc93e56ed8841b8a75682e1bb295d722405b",),
        ),
        _TORCH_214_NATIVE,
    ),
    # efficientnet_v2_s.tv_in1k@1 224x224. Deltas: -5.133 ms (7.156 -> 2.023; res 132 -> 186 MB).
    # Rows in the maintainers' log: kgap/ga_batch3.jsonl
    ("efficientnet_v2_s.tv_in1k@1", "kernels", "float16", "f32-bchw-contiguous", (224, 224)): _profiles(
        (_FVM_KERNELS, ("dd5fe13b1d60ec15317ccc8ca158186e134d3366c3dde9cb9a4e301f2dc66c74",)), _TORCH_214_NATIVE
    ),
    # tiny_vit_21m_384.dist_in22k_ft_in1k@1 384x384. Deltas: -1.599 ms (3.508 -> 1.909; res 152 -> 182 MB).
    # Rows in the maintainers' log: kgap/ga_batch3.jsonl
    ("tiny_vit_21m_384.dist_in22k_ft_in1k@1", "kernels", "float16", "f32-bchw-contiguous", (384, 384)): _profiles(
        (("fvm_conv@6d85b96c7969:sm_120",), ("db553e0da53f9d97d1415b0d541cee1057954d4e17f279357d5e695ef55c2ed9",)),
        _TORCH_214_NATIVE,
    ),
    # convnext_large.fb_in1k@1 224x224. Deltas: -2.467 ms (5.946 -> 3.479; res 452 -> 620 MB).
    # Rows in the maintainers' log: kgap/ga_batch3.jsonl
    ("convnext_large.fb_in1k@1", "kernels", "float16", "f32-bchw-contiguous", (224, 224)): _profiles(
        (
            ("fs@f6f8de2cca1e:sm_120", "fvm_conv@6d85b96c7969:sm_120", "fvm_seg@41af7fb27ec2:sm_120"),
            ("657d0be988c24d14138f74805c34c69b5e493596a92dadbd3a63e7079ddbe28e",),
        ),
        _TORCH_214_NATIVE,
    ),
    # falconsai-nsfw-vit@1 warm 2.535 -> 1.687 ms.
    # With capture over 15 calls: 38.35 -> 29.71 ms (clcold21.jsonl, both orders).
    ("falconsai-nsfw-vit@1", "kernels", "float16", "f32-bchw-contiguous", (224, 224)): _profiles(
        (_FVM_KERNELS, ("97b2ce64ec146884b37f98ee7944ca4891aa72f6827dc0cb10684a1cbecd5830",)), _TORCH_214_NATIVE
    ),
    # convnext_large.fb_in22k_ft_in1k@1 224x224. Deltas: -2.489 ms (5.900 -> 3.411; res 452 -> 620 MB).
    # Rows in the maintainers' log: kgap/ga_batch3.jsonl
    ("convnext_large.fb_in22k_ft_in1k@1", "kernels", "float16", "f32-bchw-contiguous", (224, 224)): _profiles(
        (
            ("fs@f6f8de2cca1e:sm_120", "fvm_conv@6d85b96c7969:sm_120", "fvm_seg@41af7fb27ec2:sm_120"),
            ("e70c6c68fbd2bc7a4151f6004553116f0787dd9c08162fcfced6064f9fe77cee",),
        ),
        _TORCH_214_NATIVE,
    ),
    # convnext_base.fb_in22k_ft_in1k_384@1 224x224. Deltas: -2.299 ms (5.415 -> 3.116; res 244 -> 266 MB).
    # Rows in the maintainers' log: kgap/ga_batch3.jsonl
    ("convnext_base.fb_in22k_ft_in1k_384@1", "kernels", "float16", "f32-bchw-contiguous", (224, 224)): _profiles(
        (
            ("fs@f6f8de2cca1e:sm_120", "fvm_conv@6d85b96c7969:sm_120", "fvm_seg@41af7fb27ec2:sm_120"),
            ("bc0cfafc7d7755e8271f51343c4374725bf6409c0434e64028a863c4aca7d9fe",),
        ),
        _TORCH_214_NATIVE,
    ),
    ("pe-spatial-s16-512@1", "kernels", "float16", "f32-bchw-contiguous", (224, 224)): _profiles(
        _PE_SPATIAL_S16_512,
        _TORCH_214_NATIVE,
    ),
    # repvit_m1_0.dist_450e_in1k@1 224x224. Deltas: -2.521 ms (3.426 -> 0.905; res 52 -> 66 MB).
    # Rows in the maintainers' log: kgap/ga_batch3.jsonl
    ("repvit_m1_0.dist_450e_in1k@1", "kernels", "float16", "f32-bchw-contiguous", (224, 224)): _profiles(
        (_FVM_KERNELS, ("9350ed15b205ec9d4ebcde95333e8a9ad2ddda26510a358b57b81fd8a8fde055",)), _TORCH_214_NATIVE
    ),
    # convnext_base.fb_in22k_ft_in1k@1 224x224. Deltas: -3.795 ms (5.920 -> 2.125; res 226 -> 270 MB).
    # Rows in the maintainers' log: kgap/ga_batch3.jsonl
    ("convnext_base.fb_in22k_ft_in1k@1", "kernels", "float16", "f32-bchw-contiguous", (224, 224)): _profiles(
        (
            ("fs@f6f8de2cca1e:sm_120", "fvm_conv@6d85b96c7969:sm_120", "fvm_seg@41af7fb27ec2:sm_120"),
            ("4853efc8d5dd3ed9b0f888a9c601d7556373599f944f9ac79af8b8ec81aa7381",),
        ),
        _TORCH_214_NATIVE,
    ),
    # convnext_base.fb_in1k@1 224x224. Deltas: -3.730 ms (5.858 -> 2.128; res 226 -> 270 MB).
    # Rows in the maintainers' log: kgap/ga_batch3.jsonl
    ("convnext_base.fb_in1k@1", "kernels", "float16", "f32-bchw-contiguous", (224, 224)): _profiles(
        (
            ("fs@f6f8de2cca1e:sm_120", "fvm_conv@6d85b96c7969:sm_120", "fvm_seg@41af7fb27ec2:sm_120"),
            ("0d397521d5943d55f8fda5d98560b70e9d8e6a4b68c26bdaf806669961123487",),
        ),
        _TORCH_214_NATIVE,
    ),
    # convnext_tiny.fb_in22k@1 224x224. Deltas: -2.066 ms (3.274 -> 1.208; res 100 -> 166 MB).
    # Rows in the maintainers' log: kgap/ga_batch3.jsonl
    ("convnext_tiny.fb_in22k@1", "kernels", "float16", "f32-bchw-contiguous", (224, 224)): _profiles(
        (
            ("fs@f6f8de2cca1e:sm_120", "fvm_conv@6d85b96c7969:sm_120", "fvm_seg@41af7fb27ec2:sm_120"),
            ("2b40f8d53b566a8c08c0c75f93ff5ac6fa33bd213afb27ee40766af7ffe5943b",),
        ),
        _TORCH_214_NATIVE,
    ),
    # repvit_m1_1.dist_300e_in1k@1 224x224. Deltas: -2.412 ms (3.290 -> 0.878; res 54 -> 72 MB).
    # Rows in the maintainers' log: kgap/ga_batch3.jsonl
    ("repvit_m1_1.dist_300e_in1k@1", "kernels", "float16", "f32-bchw-contiguous", (224, 224)): _profiles(
        (_FVM_KERNELS, ("0c1a155cef8febda765b17e27a6a8d5c201281bf8247700f9aa311cbaa5f47fb",)), _TORCH_214_NATIVE
    ),
    # shvit_s1.in1k@1 224x224. Deltas: -5.738 ms (6.656 -> 0.918; res 54 -> 70 MB).
    # Rows in the maintainers' log: kgap/ga_batch3.jsonl
    ("shvit_s1.in1k@1", "kernels", "float16", "f32-bchw-contiguous", (224, 224)): _profiles(
        (_FVM_KERNELS, ("ba604812c7952d9b9c90fc0790651bfc669df573ca3d3bfdbdaec619a3986fad",)), _TORCH_214_NATIVE
    ),
    # hgnetv2_b0.ssld_stage2_ft_in1k@1 224x224. Deltas: -1.821 ms (2.487 -> 0.666; res 80 -> 88 MB).
    # Rows in the maintainers' log: kgap/ga_batch3.jsonl
    ("hgnetv2_b0.ssld_stage2_ft_in1k@1", "kernels", "float16", "f32-bchw-contiguous", (224, 224)): _profiles(
        (_FVM_KERNELS, ("a84094d2a9edc77106d797ee48ed41a806123f5ca786b32388f344577da0d150",)), _TORCH_214_NATIVE
    ),
    # repvit_m1_1.dist_450e_in1k@1 224x224. Deltas: -2.396 ms (3.272 -> 0.876; res 54 -> 72 MB).
    # Rows in the maintainers' log: kgap/ga_batch3.jsonl
    ("repvit_m1_1.dist_450e_in1k@1", "kernels", "float16", "f32-bchw-contiguous", (224, 224)): _profiles(
        (_FVM_KERNELS, ("071d227f69657c02d1bee8ae3317772ce7f9540af6f7865bf27e3f051e2cd160",)), _TORCH_214_NATIVE
    ),
    # repvit_m1_0.dist_300e_in1k@1 224x224. Deltas: -2.625 ms (3.534 -> 0.909; res 52 -> 66 MB).
    # Rows in the maintainers' log: kgap/ga_batch3.jsonl
    ("repvit_m1_0.dist_300e_in1k@1", "kernels", "float16", "f32-bchw-contiguous", (224, 224)): _profiles(
        (_FVM_KERNELS, ("792cf8a2e2651a1584bb5f23b9e38c3bfdf38da0dd2ecc6f0bdffa858356daa0",)), _TORCH_214_NATIVE
    ),
    # repvit_m0_9.dist_450e_in1k@1 224x224. Deltas: -2.646 ms (3.527 -> 0.881; res 46 -> 60 MB).
    # Rows in the maintainers' log: kgap/ga_batch3.jsonl
    ("repvit_m0_9.dist_450e_in1k@1", "kernels", "float16", "f32-bchw-contiguous", (224, 224)): _profiles(
        (_FVM_KERNELS, ("c2dd32622df856ea7a68d6b241c1623f0e6fbec8acde381a3519cb5a5463e9cf",)), _TORCH_214_NATIVE
    ),
    ("pe-core-t16-384@1", "kernels", "float16", "f32-bchw-contiguous", (224, 224)): _profiles(
        _PE_CORE_T16_384,
        _TORCH_214_NATIVE,
    ),
    # repvit_m0_9.dist_300e_in1k@1 224x224. Deltas: -2.626 ms (3.515 -> 0.889; res 46 -> 60 MB).
    # Rows in the maintainers' log: kgap/ga_batch3.jsonl
    ("repvit_m0_9.dist_300e_in1k@1", "kernels", "float16", "f32-bchw-contiguous", (224, 224)): _profiles(
        (_FVM_KERNELS, ("89440fd4da9cadffbf80c36b7aef1c3e4aefa133348e3d93f348112f8eff75f9",)), _TORCH_214_NATIVE
    ),
    ("pe-spatial-t16-512@1", "kernels", "float16", "f32-bchw-contiguous", (224, 224)): _profiles(
        _PE_SPATIAL_T16_512,
        _TORCH_214_NATIVE,
    ),
    # efficientvit_b2.r288_in1k@1 224x224. Deltas: -1.814 ms (3.059 -> 1.245; res 118 -> 184 MB).
    # Rows in the maintainers' log: kgap/ga_batch3.jsonl
    ("efficientvit_b2.r288_in1k@1", "kernels", "float16", "f32-bchw-contiguous", (224, 224)): _profiles(
        (_FVM_KERNELS, ("f5726851b5c55fab49f8302a79c3a898814e11bc20df76cc23cab28ae15c7328",)), _TORCH_214_NATIVE
    ),
    # squeezenet1_1.tv_in1k@1 224x224. Deltas: -0.441 ms (0.933 -> 0.492; res 10 -> 16 MB).
    # Rows in the maintainers' log: kgap/ga_batch3.jsonl
    ("squeezenet1_1.tv_in1k@1", "kernels", "float16", "f32-bchw-contiguous", (224, 224)): _profiles(
        (_FVM_KERNELS, ("b8a52dc049b60e4b6ab68ad0df457362afab8b6304b2febdc1650a5dab4d7e7b",)), _TORCH_214_NATIVE
    ),
    # alexnet.tv_in1k@1 224x224. Deltas: -0.143 ms (0.877 -> 0.734; res 240 -> 492 MB).
    # Rows in the maintainers' log: kgap/ga_batch3.jsonl
    ("alexnet.tv_in1k@1", "kernels", "float16", "f32-bchw-contiguous", (224, 224)): _profiles(
        (_FVM_KERNELS, ("7be5be791159472b1fbf3c69796f7cb30dca7ad8466c2df70058c37116cdee02",)), _TORCH_214_NATIVE
    ),
    # efficientnet_b0.tv_in1k@1 224x224. Deltas: -2.691 ms (3.587 -> 0.896; res 84 -> 146 MB).
    # Rows in the maintainers' log: kgap/ga_batch3.jsonl
    ("efficientnet_b0.tv_in1k@1", "kernels", "float16", "f32-bchw-contiguous", (224, 224)): _profiles(
        (_FVM_KERNELS, ("7f5810bc96def8f7552d5b7e68d53c4786f81167d28291b21c0d90e1fca14934",)), _TORCH_214_NATIVE
    ),
    ("dinov2-vits14@1", "kernels", "float16", "f32-bchw-contiguous", (224, 224)): _profiles(
        _DINOV2_VITS14,
        _TORCH_214_NATIVE,
        _TORCH_214_ASYNC,
    ),
    ("dinov2-vits14-reg@1", "kernels", "float16", "f32-bchw-contiguous", (224, 224)): _profiles(
        _DINOV2_VITS14_REG,
        _TORCH_214_NATIVE,
        _TORCH_214_ASYNC,
    ),
    ("dinov2-vitb14@1", "kernels", "float16", "f32-bchw-contiguous", (224, 224)): _profiles(
        _DINOV2_VITB14,
        _TORCH_214_NATIVE,
        _TORCH_214_ASYNC,
    ),
    ("dinov2-vitb14-reg@1", "kernels", "float16", "f32-bchw-contiguous", (224, 224)): _profiles(
        _DINOV2_VITB14_REG,
        _TORCH_214_NATIVE,
        _TORCH_214_ASYNC,
    ),
    ("dinov2-vitl14@1", "kernels", "float16", "f32-bchw-contiguous", (224, 224)): _profiles(
        (_DINO_VIT_KERNELS, ("d5383ea8f4877b2472eb973e0fd72d557c7da5d3611bd527ceeb1d7162cbf428",)),
        _TORCH_214_NATIVE,
        _TORCH_214_ASYNC,
    ),
    ("dinov2-vitl14-reg@1", "kernels", "float16", "f32-bchw-contiguous", (224, 224)): _profiles(
        (_DINO_VIT_KERNELS, ("36e4deffbaef061a2576705b0c36f93621e2ae20bf6274694821b0b492551b51",)),
        _TORCH_214_NATIVE,
        _TORCH_214_ASYNC,
    ),
    # mobilenet_v3_large.tv2_in1k@1 224x224. Deltas: -1.747 ms (2.419 -> 0.672; res 66 -> 78 MB).
    # Rows in the maintainers' log: kgap/ga_batch3.jsonl
    ("mobilenet_v3_large.tv2_in1k@1", "kernels", "float16", "f32-bchw-contiguous", (224, 224)): _profiles(
        (_FVM_KERNELS, ("5c1a416349c4cf298f2a6a5e2600ed0ee55e604713578f5e74e6bc8bcaef7997",)), _TORCH_214_NATIVE
    ),
    # parseq@1 32x128. Deltas: -8.194 ms (12.802 -> 4.608; res 90 -> 156 MB).
    # Rows in the maintainers' log: kgap/ga_batch4.jsonl; window_norm@728c7cfd1e3d re-qualified 2026-12-21.
    ("parseq@1", "kernels", "float16", "u8-chw-rgb-interleaved", (32, 128)): _profiles(
        (
            ("pil_resample@a432ef0451fe:sm_120", "window_norm@728c7cfd1e3d:sm_120"),
            ("bb5792a68e367476abca029cbf8699abc805f3d3dc7e57aae45c8ec4f7b7cd00",),
        ),
        _TORCH_214_NATIVE,
    ),
    # parseq-tiny@1 32x128. Deltas: -8.647 ms (11.692 -> 3.045; res 46 -> 88 MB).
    # Rows in the maintainers' log: kgap/ga_batch4.jsonl; window_norm@728c7cfd1e3d re-qualified 2026-12-21.
    ("parseq-tiny@1", "kernels", "float16", "u8-chw-rgb-interleaved", (32, 128)): _profiles(
        (
            ("pil_resample@a432ef0451fe:sm_120", "window_norm@728c7cfd1e3d:sm_120"),
            ("e7a21b543c98e67414a584c93b1dbb71c26e9463ae4aaa391d54e833660a4711",),
        ),
        _TORCH_214_NATIVE,
    ),
    # megaloc@1 480x640. Deltas: -1.536 ms (4.928 -> 3.392; res 512 -> 846 MB).
    # Rows in the maintainers' log: kgap/ga_batch4.jsonl
    ("megaloc@1", "kernels", "float16", "f32-bchw-contiguous", (480, 640)): _profiles(
        (
            ("dpt_fused@2dd983796ead:sm_120", "fastbb@7d058322634d:sm_120"),
            ("d4f9f2bcb60018f91eb6a8e061ed054fd55654e10c2569cf13841ea986ffb4f8",),
        ),
        _TORCH_214_NATIVE,
    ),
    ("lw-detr-large-coco@1", "kernels", "float16", "u8-chw-rgb-planar", (800, 1344)): _profiles(
        (
            _LW_DETR_XLARGE_COCO_KERNELS,
            (
                "4ce0d981459da716bc4b883a5d5d7dab437396c40f2d57722af20fa1edc09351",
                "c9d4a1066e29df42e9bbe81cdaf0cd877c0d500e90c50d5cfbbf606f23f4ac5c",
            ),
        ),
        _TORCH_214_NATIVE,
    ),
    ("lw-detr-medium-coco@1", "kernels", "float16", "u8-chw-rgb-planar", (800, 1344)): _profiles(
        (
            _LW_DETR_XLARGE_COCO_KERNELS,
            (
                "d04681b8a578091d2e6a0087e5aa5dd6ec3e08b39927c1bc4515df2c00b502f3",
                "1707a8b1112d469f8edea743604f9ee4c6c8a3d13be1f54e5853e07cce61e16c",
            ),
        ),
        _TORCH_214_NATIVE,
    ),
    ("lw-detr-xlarge-coco@1", "kernels", "float16", "u8-chw-rgb-planar", (800, 1344)): _profiles(
        (
            _LW_DETR_XLARGE_COCO_KERNELS,
            (
                "a2d2679802faab8c918eed6f6b333516fd2db45491c3fb9664d53510bc0206f3",
                "2918313e50816fe9a9593e7f90a945b645c96492cdd2214002b15217b43979db",
            ),
        ),
        _TORCH_214_NATIVE,
    ),
    # sam-3d-body-dinov3-h@1 512x512, 1 box (the decoder passes). Deltas: -26.426 ms (163.238 -> 136.812; res 2874 ->
    # 3032 MB); async -34.661 ms (172.250 -> 137.589; res 2880 -> 3072 MB).
    # Rows in the maintainers' log: raw/2026-12-03_vitfam/s3d_graph.jsonl
    (
        "sam-3d-body-dinov3-h@1",
        "kernels",
        "float16",
        "pose-boxes",
        (("f32-chw-contiguous", (3, 512, 512)), ("f32-p4-cuda-contiguous", (1, 4))),
    ): _profiles(
        (
            (
                "dpt_fused@2dd983796ead:sm_120",
                "fastbb@7d058322634d:sm_120",
                "mhr_rig@a66141ba5dd3:sm_120",
                "vit_gemm@1ace44bff523:sm_120",
            ),
            (
                "b5a2f9d305dd02626b967aa2e86021fba07065df66ce7a7e00ffb9664f150abf",
                "352e271a6c42729c68554ceaea0c955e866970160c31e35506d782dc0f7377bc",
            ),
        ),
        _TORCH_214_NATIVE,
        _TORCH_214_ASYNC,
    ),
    ("codeformer@1", "kernels", "float16", "f32-bchw-contiguous", (512, 512)): _profiles(
        (_CODEFORMER_KERNELS, ("1009e537e0c2a07d4cabce6355f53cb66767cd4b4297ec7a4a64ca4b8a5684b7",)),
        _TORCH_214_NATIVE,
        *_DESKTOP_HOSTS,
    ),
    # rtmo-t@1 1080x1920. Deltas: -3.482 ms (5.794 -> 2.312; res 138 -> 122 MB).
    # Rows in the maintainers' log: kgap/ga_rtmo.jsonl
    ("rtmo-t@1", "kernels", "float16", "pose-image", (("f32-chw-contiguous", (3, 1080, 1920)),)): _profiles(
        (
            (
                "box_nms@daa010d75e1a:sm_120",
                "cudnn_hacc@cudnn92400",
                "fvm_conv@6d85b96c7969:sm_120",
                "fvm_extra@3208ce525a91:sm_120",
                "fvm_mb@720dd3f29bf7:sm_120",
                "fvm_r3@f54eb890e23c:sm_120",
                "pose_warp@1589e39c4cb2:sm_120",
            ),
            ("f48f75cbd59d7026b1d18378ef3e408c80f25b50144ba07deeebc4dc5e54714c",),
        ),
        _TORCH_214_NATIVE,
    ),
    # rtmo-s@1 1080x1920. Deltas: -2.705 ms (5.717 -> 3.012; res 144 -> 178 MB).
    # Rows in the maintainers' log: kgap/ga_rtmo.jsonl
    ("rtmo-s@1", "kernels", "float16", "pose-image", (("f32-chw-contiguous", (3, 1080, 1920)),)): _profiles(
        (
            (
                "box_nms@daa010d75e1a:sm_120",
                "cudnn_hacc@cudnn92400",
                "fvm_conv@6d85b96c7969:sm_120",
                "fvm_extra@3208ce525a91:sm_120",
                "fvm_mb@720dd3f29bf7:sm_120",
                "fvm_r3@f54eb890e23c:sm_120",
                "pose_warp@1589e39c4cb2:sm_120",
            ),
            ("dac2bf749bbfb51e69ca577ca0327dff4433e3be9a56b782f0b7ef94fb45247e",),
        ),
        _TORCH_214_NATIVE,
    ),
    # rtmo-m@1 1080x1920. Deltas: -2.003 ms (6.448 -> 4.445; res 200 -> 236 MB).
    # Rows in the maintainers' log: kgap/ga_rtmo.jsonl
    ("rtmo-m@1", "kernels", "float16", "pose-image", (("f32-chw-contiguous", (3, 1080, 1920)),)): _profiles(
        (
            (
                "box_nms@daa010d75e1a:sm_120",
                "cudnn_hacc@cudnn92400",
                "fvm_conv@6d85b96c7969:sm_120",
                "fvm_extra@3208ce525a91:sm_120",
                "fvm_mb@720dd3f29bf7:sm_120",
                "fvm_r3@f54eb890e23c:sm_120",
                "pose_warp@1589e39c4cb2:sm_120",
            ),
            ("39e78cc4afed7d1dd31ea73ee04842f7d8f8e695d900d41b90746e94728a01c3",),
        ),
        _TORCH_214_NATIVE,
    ),
    # rtmo-l@1 1080x1920. Deltas: -1.993 ms (8.106 -> 6.113; res 232 -> 330 MB).
    # Rows in the maintainers' log: kgap/ga_rtmo.jsonl
    ("rtmo-l@1", "kernels", "float16", "pose-image", (("f32-chw-contiguous", (3, 1080, 1920)),)): _profiles(
        (
            (
                "box_nms@daa010d75e1a:sm_120",
                "cudnn_hacc@cudnn92400",
                "fvm_conv@6d85b96c7969:sm_120",
                "fvm_extra@3208ce525a91:sm_120",
                "fvm_mb@720dd3f29bf7:sm_120",
                "fvm_r3@f54eb890e23c:sm_120",
                "pose_warp@1589e39c4cb2:sm_120",
            ),
            ("b37118cee39b43531c23d9e443fbb4f0b8987f590d9c6ed61978d12ecfce84df",),
        ),
        _TORCH_214_NATIVE,
    ),
    (
        "rf-detr-keypoint-preview@1",
        "kernels",
        "float16",
        "pose-image",
        (("f32-chw-contiguous", (3, 1080, 1920)),),
    ): _profiles(
        (_RF_DETR_KEYPOINT_PREVIEW_KERNELS, ("2b70ddf51d2b9e026b340030c7d9bd2cdca2532d081ec16fce8d1695b0ce6d98",)),
        _TORCH_214_NATIVE,
    ),
    # mobile-sam@1 1024x1024. Deltas: -2.099 ms (9.201 -> 7.102).
    # Rows in the maintainers' log: kgap/ga_batch13.jsonl
    (
        "mobile-sam@1",
        "kernels",
        "float16",
        "prompt-decode",
        (("f32-pn2-cuda-contiguous", (1, 1, 2)), ("torch.int64-pn-cuda-contiguous", (1, 1))),
    ): _profiles(
        (_FVM_BINARIES, ("6dbb90523a35330fedd7f1d3dfc66f995213d81b29a5ca8108dbcdd4e37d6c2f",)), _TORCH_214_NATIVE
    ),
    # zipdepth-base-npu@1 518x770. Deltas: -1.198 ms (2.286 -> 1.088).
    # Rows in the maintainers' log: kgap/ga_batch13.jsonl
    ("zipdepth-base-npu@1", "kernels", "float16", "f32-bchw-contiguous", (518, 770)): _profiles(
        (("fvm_conv@6d85b96c7969:sm_120",), ("627c04fda584133ead4310074884a4a037061b4c01ba86e73e492ea30fab570d",)),
        _TORCH_214_NATIVE,
    ),
    # docling-figure-classifier-v2.5@1 1543x679. Deltas: -2.400 ms (3.317 -> 0.917), bit-identical.
    # Rows in the maintainers' log: kgap/ga_batch14.jsonl
    ("docling-figure-classifier-v2.5@1", "kernels", "float16", "f32-bchw-contiguous", (1543, 679)): _profiles(
        (_FVM_KERNELS, ("6bf1e44d6bce316dcade6eb9929d8f8d23b6e8d9d29062b3b4011cff87c7c3cd",)), _TORCH_214_NATIVE
    ),
    ("pe-core-t16-384@1", "kernels", "float16", "f32-bchw-contiguous", (384, 384)): _profiles(
        _PE_CORE_T16_384,
        _TORCH_214_NATIVE,
    ),
    ("pe-core-s16-384@1", "kernels", "float16", "f32-bchw-contiguous", (384, 384)): _profiles(
        _PE_CORE_S16_384,
        _TORCH_214_NATIVE,
    ),
    ("pe-spatial-t16-512@1", "kernels", "float16", "f32-bchw-contiguous", (512, 512)): _profiles(
        _PE_SPATIAL_T16_512,
        _TORCH_214_NATIVE,
    ),
    ("pe-spatial-s16-512@1", "kernels", "float16", "f32-bchw-contiguous", (512, 512)): _profiles(
        _PE_SPATIAL_S16_512,
        _TORCH_214_NATIVE,
    ),
    # clip-b32-openai-text@1 480x640. Deltas: -1.924 ms (3.534 -> 1.610; res 372 -> 534 MB).
    # Rows in the maintainers' log: kgap/ga_image_text_image.jsonl
    ("clip-b32-openai-text@1", "kernels", "float16", "f32-bchw-contiguous", (480, 640)): _profiles(
        (
            ("fvm_conv@6d85b96c7969:sm_120",),
            (
                "b575ef3c36f2a057fa19e221650105052d61cc9c1a972ec15019c6261ec98770",
                "a63082132ba4f97a80bea76823f544493bffa8082296d62d71581a4feff1576f",
                "5047b556ce86ccaf6aa22b3ffccfc52d391ea4accdab9c2f2407da5b742d4363",
                "f526393189112391ce6f9795d4695f704121ce452c3aad1f5335cc41337eba85",
            ),
        ),
        _TORCH_214_NATIVE,
    ),
    # siglip2-b16-256-text@1 480x640. Deltas: -2.368 ms (4.269 -> 1.901; res 814 -> 998 MB).
    # Rows in the maintainers' log: kgap/ga_image_text_image.jsonl
    ("siglip2-b16-256-text@1", "kernels", "float16", "f32-bchw-contiguous", (480, 640)): _profiles(
        (
            ("fvm_conv@6d85b96c7969:sm_120",),
            (
                "7b5aedcb8893e31376e129c1ffd7a5392f1a806dbc793ce53eda220c2ec59edf",
                "6125cacc01fa93bdc98a0c5101cefcd69b2ed1f8ab4f38d86f4ad5984f5dc863",
                "cb9140fae3ac5122c972d37adf83e1248471a38147ad76f8215c8872c6fd8322",
            ),
        ),
        _TORCH_214_NATIVE,
    ),
    # clip-b16-openai-text@1 480x640. Deltas: -1.732 ms (3.590 -> 1.858; res 372 -> 538 MB).
    # Rows in the maintainers' log: kgap/ga_image_text_image.jsonl
    ("clip-b16-openai-text@1", "kernels", "float16", "f32-bchw-contiguous", (480, 640)): _profiles(
        (
            ("fvm_conv@6d85b96c7969:sm_120",),
            (
                "eaf1c9089a8553c913d27ea66407f8bfc2be9989c80c9f331ddb3d63d4c5e8ad",
                "ec89c7b09c749a60aae3c9cd910516f24b58214a7df060b48962d14c469cfbf0",
                "3f0c4f7d2086b61b38487075278ea9ed04edb53a03cbb045b86c27190fa8fb69",
                "9fd691f7c8039210e0fced15865466c65820d09b63988b0174bfe25de299051a",
            ),
        ),
        _TORCH_214_NATIVE,
    ),
    # siglip2-l16-256-text@1 480x640. Deltas: -3.422 ms (7.238 -> 3.816; res 1818 -> 2258 MB).
    # Rows in the maintainers' log: kgap/ga_image_text_image.jsonl
    ("siglip2-l16-256-text@1", "kernels", "float16", "f32-bchw-contiguous", (480, 640)): _profiles(
        (
            ("fvm_conv@6d85b96c7969:sm_120",),
            (
                "172e39dbf0143b8fe22d2f08921730eb8c397967e58cb37d133161e28aa34104",
                "fa34f822f016dbb167d8d0e3a8af99b5e199aa28573360d4295252b9ec418e2a",
                "cb9140fae3ac5122c972d37adf83e1248471a38147ad76f8215c8872c6fd8322",
            ),
        ),
        _TORCH_214_NATIVE,
    ),
    # clip-l14-openai-text@1 480x640. Deltas: -1.744 ms (6.911 -> 5.167; res 968 -> 1348 MB).
    # Rows in the maintainers' log: kgap/ga_image_text_image.jsonl
    ("clip-l14-openai-text@1", "kernels", "float16", "f32-bchw-contiguous", (480, 640)): _profiles(
        (
            ("fvm_conv@6d85b96c7969:sm_120",),
            (
                "8a09b467700c58138c29d53c605b34ebc69beaadd13274a8a2af8ad2c2f4032a",
                "a2bf730a0c7debf160f7a6b50b3aaf3703e7e88ac73de7a314903141db026dcb",
                "3f0c4f7d2086b61b38487075278ea9ed04edb53a03cbb045b86c27190fa8fb69",
                "9fd691f7c8039210e0fced15865466c65820d09b63988b0174bfe25de299051a",
            ),
        ),
        _TORCH_214_NATIVE,
    ),
    # clip-b32-openai-text@1 16x1. Deltas: -2.782 ms (4.271 -> 1.489; res 374 -> 516 MB).
    # Rows in the maintainers' log: kgap/ga_image_text_text.jsonl
    ("clip-b32-openai-text@1", "kernels", "float16", "text-batch", (("text-count", (16,)),)): _profiles(
        (
            ("fvm_conv@6d85b96c7969:sm_120",),
            (
                "b575ef3c36f2a057fa19e221650105052d61cc9c1a972ec15019c6261ec98770",
                "a63082132ba4f97a80bea76823f544493bffa8082296d62d71581a4feff1576f",
                "5047b556ce86ccaf6aa22b3ffccfc52d391ea4accdab9c2f2407da5b742d4363",
                "f526393189112391ce6f9795d4695f704121ce452c3aad1f5335cc41337eba85",
            ),
        ),
        _TORCH_214_NATIVE,
    ),
    # clip-b32-openai-text@1 1x1. Deltas: -3.207 ms (3.953 -> 0.746; res 370 -> 514 MB).
    # Rows in the maintainers' log: kgap/ga_image_text_text.jsonl
    ("clip-b32-openai-text@1", "kernels", "float16", "text-batch", (("text-count", (1,)),)): _profiles(
        (
            ("fvm_conv@6d85b96c7969:sm_120",),
            (
                "b575ef3c36f2a057fa19e221650105052d61cc9c1a972ec15019c6261ec98770",
                "a63082132ba4f97a80bea76823f544493bffa8082296d62d71581a4feff1576f",
                "5047b556ce86ccaf6aa22b3ffccfc52d391ea4accdab9c2f2407da5b742d4363",
                "f526393189112391ce6f9795d4695f704121ce452c3aad1f5335cc41337eba85",
            ),
        ),
        _TORCH_214_NATIVE,
    ),
    # clip-b16-openai-text@1 16x1. Deltas: -2.807 ms (4.294 -> 1.487; res 374 -> 520 MB).
    # Rows in the maintainers' log: kgap/ga_image_text_text.jsonl
    ("clip-b16-openai-text@1", "kernels", "float16", "text-batch", (("text-count", (16,)),)): _profiles(
        (
            ("fvm_conv@6d85b96c7969:sm_120",),
            (
                "eaf1c9089a8553c913d27ea66407f8bfc2be9989c80c9f331ddb3d63d4c5e8ad",
                "ec89c7b09c749a60aae3c9cd910516f24b58214a7df060b48962d14c469cfbf0",
                "3f0c4f7d2086b61b38487075278ea9ed04edb53a03cbb045b86c27190fa8fb69",
                "9fd691f7c8039210e0fced15865466c65820d09b63988b0174bfe25de299051a",
            ),
        ),
        _TORCH_214_NATIVE,
    ),
    # clip-b16-openai-text@1 1x1. Deltas: -3.284 ms (4.034 -> 0.750; res 370 -> 516 MB).
    # Rows in the maintainers' log: kgap/ga_image_text_text.jsonl
    ("clip-b16-openai-text@1", "kernels", "float16", "text-batch", (("text-count", (1,)),)): _profiles(
        (
            ("fvm_conv@6d85b96c7969:sm_120",),
            (
                "eaf1c9089a8553c913d27ea66407f8bfc2be9989c80c9f331ddb3d63d4c5e8ad",
                "ec89c7b09c749a60aae3c9cd910516f24b58214a7df060b48962d14c469cfbf0",
                "3f0c4f7d2086b61b38487075278ea9ed04edb53a03cbb045b86c27190fa8fb69",
                "9fd691f7c8039210e0fced15865466c65820d09b63988b0174bfe25de299051a",
            ),
        ),
        _TORCH_214_NATIVE,
    ),
    # clip-l14-openai-text@1 16x1. Deltas: -1.289 ms (4.455 -> 3.166; res 968 -> 1326 MB).
    # Rows in the maintainers' log: kgap/ga_image_text_text.jsonl
    ("clip-l14-openai-text@1", "kernels", "float16", "text-batch", (("text-count", (16,)),)): _profiles(
        (
            ("fvm_conv@6d85b96c7969:sm_120",),
            (
                "8a09b467700c58138c29d53c605b34ebc69beaadd13274a8a2af8ad2c2f4032a",
                "a2bf730a0c7debf160f7a6b50b3aaf3703e7e88ac73de7a314903141db026dcb",
                "3f0c4f7d2086b61b38487075278ea9ed04edb53a03cbb045b86c27190fa8fb69",
                "9fd691f7c8039210e0fced15865466c65820d09b63988b0174bfe25de299051a",
            ),
        ),
        _TORCH_214_NATIVE,
    ),
    # clip-l14-openai-text@1 1x1. Deltas: -2.927 ms (3.933 -> 1.006; res 964 -> 1304 MB).
    # Rows in the maintainers' log: kgap/ga_image_text_text.jsonl
    ("clip-l14-openai-text@1", "kernels", "float16", "text-batch", (("text-count", (1,)),)): _profiles(
        (
            ("fvm_conv@6d85b96c7969:sm_120",),
            (
                "8a09b467700c58138c29d53c605b34ebc69beaadd13274a8a2af8ad2c2f4032a",
                "a2bf730a0c7debf160f7a6b50b3aaf3703e7e88ac73de7a314903141db026dcb",
                "3f0c4f7d2086b61b38487075278ea9ed04edb53a03cbb045b86c27190fa8fb69",
                "9fd691f7c8039210e0fced15865466c65820d09b63988b0174bfe25de299051a",
            ),
        ),
        _TORCH_214_NATIVE,
    ),
    # siglip2-b16-256-text@1 1x1. Deltas: -1.338 ms (4.081 -> 2.743; res 812 -> 972 MB).
    # Rows in the maintainers' log: kgap/ga_image_text_text.jsonl
    ("siglip2-b16-256-text@1", "kernels", "float16", "text-batch", (("text-count", (1,)),)): _profiles(
        (
            ("fvm_conv@6d85b96c7969:sm_120",),
            (
                "7b5aedcb8893e31376e129c1ffd7a5392f1a806dbc793ce53eda220c2ec59edf",
                "6125cacc01fa93bdc98a0c5101cefcd69b2ed1f8ab4f38d86f4ad5984f5dc863",
                "cb9140fae3ac5122c972d37adf83e1248471a38147ad76f8215c8872c6fd8322",
            ),
        ),
        _TORCH_214_NATIVE,
    ),
    # siglip2-l16-256-text@1 1x1. Deltas: -2.519 ms (7.513 -> 4.994; res 1816 -> 2238 MB).
    # Rows in the maintainers' log: kgap/ga_image_text_text.jsonl
    ("siglip2-l16-256-text@1", "kernels", "float16", "text-batch", (("text-count", (1,)),)): _profiles(
        (
            ("fvm_conv@6d85b96c7969:sm_120",),
            (
                "172e39dbf0143b8fe22d2f08921730eb8c397967e58cb37d133161e28aa34104",
                "fa34f822f016dbb167d8d0e3a8af99b5e199aa28573360d4295252b9ec418e2a",
                "cb9140fae3ac5122c972d37adf83e1248471a38147ad76f8215c8872c6fd8322",
            ),
        ),
        _TORCH_214_NATIVE,
    ),
    # rtmdet-l-coco@1 800x1344. Deltas: -0.962 ms (6.100 -> 5.138; res 308 -> 374 MB), bit-identical.
    # Rows in the maintainers' log: kgap_trt/graph_admit_2026-12-03.jsonl
    ("rtmdet-l-coco@1", "kernels", "float16", "u8-chw-rgb-planar", (800, 1344)): _profiles(
        (_FVM_KERNELS, ("5a0be7c4a8123d1e634ce09b08682af373f503de2040e1532d254791f9332cec",)), _TORCH_214_NATIVE
    ),
    # yolox-l@1 800x1344. Deltas: -0.540 ms (5.240 -> 4.700; res 260 -> 322 MB), bit-identical.
    # Rows in the maintainers' log: kgap_trt/graph_admit_2026-12-03.jsonl
    ("yolox-l@1", "kernels", "float16", "u8-chw-rgb-planar", (800, 1344)): _profiles(
        (_FVM_KERNELS, ("1e6b7fa6240375370b2a8a8eab9066b3cdd43fd1d0bfa8d2027fd3a51def2917",)), _TORCH_214_NATIVE
    ),
    # retinaface-mobilenet0.25@1 1080x1920. Deltas: -0.910 ms (3.080 -> 2.170; res 130 -> 176 MB), bit-identical.
    # Rows in the maintainers' log: kgap_trt/graph_admit_2026-12-03.jsonl
    (
        "retinaface-mobilenet0.25@1",
        "kernels",
        "float16",
        "pose-image",
        (("f32-chw-contiguous", (3, 1080, 1920)),),
    ): _profiles(_RETINAFACE_MOBILENET, _TORCH_214_NATIVE),
    # anycalib-pinhole@1 1080x1920. Deltas: 28.46 -> 13.24 ms (the Gauss-Newton fit's launches replayed), bit-identical.
    # Rows in the maintainers' log: kgap_trt/graph_admit_2026-12-03.jsonl
    ("anycalib-pinhole@1", "kernels", "float16", "f32-bchw-contiguous", (1080, 1920)): _profiles(
        (_ANYCALIB_KERNELS, ("e73b174563bcb90dc9a0e348ee64fbb898901d2a1786623e62fc0e3b176a1a38",)),
        _TORCH_214_NATIVE,
        *_DESKTOP_HOSTS,
    ),
    # anycalib-pinhole@1 480x640. Deltas: 28.29 -> 13.79 ms (the Gauss-Newton fit's launches replayed), bit-identical.
    # Rows in the maintainers' log: kgap_trt/graph_admit_2026-12-03.jsonl
    ("anycalib-pinhole@1", "kernels", "float16", "f32-bchw-contiguous", (480, 640)): _profiles(
        (_ANYCALIB_KERNELS, ("e73b174563bcb90dc9a0e348ee64fbb898901d2a1786623e62fc0e3b176a1a38",)), _TORCH_214_NATIVE
    ),
    # geocalib-pinhole@1 1080x1920. Deltas: 54.34 -> 30.49 ms (the Gauss-Newton fit's launches replayed), bit-identical.
    # Rows in the maintainers' log: kgap_trt/graph_admit_2026-12-03.jsonl
    ("geocalib-pinhole@1", "kernels", "float16", "f32-bchw-contiguous", (1080, 1920)): _profiles(
        (_GEOCALIB_KERNELS, ("86d6aeacd8bbd974c59ce39f61854e00d36911c732ad89be471476fd708722ac",)), _TORCH_214_NATIVE
    ),
    # geocalib-pinhole@1 480x640. Deltas: 51.02 -> 24.09 ms (the Gauss-Newton fit's launches replayed), bit-identical.
    # Rows in the maintainers' log: kgap_trt/graph_admit_2026-12-03.jsonl
    ("geocalib-pinhole@1", "kernels", "float16", "f32-bchw-contiguous", (480, 640)): _profiles(
        (_GEOCALIB_KERNELS, ("86d6aeacd8bbd974c59ce39f61854e00d36911c732ad89be471476fd708722ac",)), _TORCH_214_NATIVE
    ),
    # efficientnet_b4.tv_in1k@1 224x224. Deltas: 6.896 -> 2.121 ms (graphs 3.25x, bit-identical).
    # Rows in the maintainers' log: kgap_trt/LOG.md (Item 9)
    ("efficientnet_b4.tv_in1k@1", "kernels", "float16", "f32-bchw-contiguous", (224, 224)): _profiles(
        (
            (
                "cudnn_hacc@cudnn92400",
                "fvm_conv@6d85b96c7969:sm_120",
                "fvm_extra@3208ce525a91:sm_120",
                "fvm_mb@720dd3f29bf7:sm_120",
                "fvm_r3@f54eb890e23c:sm_120",
            ),
            ("23ab8bcd5bdbef61a7a43b91adcad81f622fd7f36fb4935a569828d77888c44e",),
        ),
        _TORCH_214_NATIVE,
    ),
    # regnety_160.tv2_in1k@1 224x224. Deltas: 3.948 -> 1.983 ms (graphs 1.99x, bit-identical).
    # Rows in the maintainers' log: kgap_trt/LOG.md (Item 9)
    ("regnety_160.tv2_in1k@1", "kernels", "float16", "f32-bchw-contiguous", (224, 224)): _profiles(
        (
            (
                "cudnn_hacc@cudnn92400",
                "fvm_conv@6d85b96c7969:sm_120",
                "fvm_extra@3208ce525a91:sm_120",
                "fvm_mb@720dd3f29bf7:sm_120",
                "fvm_r3@f54eb890e23c:sm_120",
            ),
            ("3e4a00f98762869a435ac7ad78bdb65a43e6b1e7724e7204565c05154e940e52",),
        ),
        _TORCH_214_NATIVE,
    ),
    # starnet_s1.in1k@1 224x224. Deltas: 2.817 -> 0.778 ms (graphs 3.62x, bit-identical).
    # Rows in the maintainers' log: kgap_trt/LOG.md (Item 9)
    ("starnet_s1.in1k@1", "kernels", "float16", "f32-bchw-contiguous", (224, 224)): _profiles(
        (
            (
                "cudnn_hacc@cudnn92400",
                "fvm_conv@6d85b96c7969:sm_120",
                "fvm_extra@3208ce525a91:sm_120",
                "fvm_mb@720dd3f29bf7:sm_120",
                "fvm_r3@f54eb890e23c:sm_120",
            ),
            ("314e10df155cf83fc10ba60a936139c99dd21398a3ac44ab9d80933c402aaccd",),
        ),
        _TORCH_214_NATIVE,
    ),
    # starnet_s2.in1k@1 224x224. Deltas: 2.207 -> 0.678 ms (graphs 3.26x, bit-identical).
    # Rows in the maintainers' log: kgap_trt/LOG.md (Item 9)
    ("starnet_s2.in1k@1", "kernels", "float16", "f32-bchw-contiguous", (224, 224)): _profiles(
        (
            (
                "cudnn_hacc@cudnn92400",
                "fvm_conv@6d85b96c7969:sm_120",
                "fvm_extra@3208ce525a91:sm_120",
                "fvm_mb@720dd3f29bf7:sm_120",
                "fvm_r3@f54eb890e23c:sm_120",
            ),
            ("dc73c27d1b714e2642fa78343a31f1d98e2013bd26d598b916394bfc0ea15999",),
        ),
        _TORCH_214_NATIVE,
    ),
    # starnet_s3.in1k@1 224x224. Deltas: 2.991 -> 0.826 ms (graphs 3.62x, bit-identical).
    # Rows in the maintainers' log: kgap_trt/LOG.md (Item 9)
    ("starnet_s3.in1k@1", "kernels", "float16", "f32-bchw-contiguous", (224, 224)): _profiles(
        (
            (
                "cudnn_hacc@cudnn92400",
                "fvm_conv@6d85b96c7969:sm_120",
                "fvm_extra@3208ce525a91:sm_120",
                "fvm_mb@720dd3f29bf7:sm_120",
                "fvm_r3@f54eb890e23c:sm_120",
            ),
            ("7fbdee07ac6b324626b0998361fc194b565529beec8fe61bc0b1039954af0cec",),
        ),
        _TORCH_214_NATIVE,
    ),
    # starnet_s4.in1k@1 224x224. Deltas: 4.049 -> 1.015 ms (graphs 3.99x, bit-identical).
    # Rows in the maintainers' log: kgap_trt/LOG.md (Item 9)
    ("starnet_s4.in1k@1", "kernels", "float16", "f32-bchw-contiguous", (224, 224)): _profiles(
        (
            (
                "cudnn_hacc@cudnn92400",
                "fvm_conv@6d85b96c7969:sm_120",
                "fvm_extra@3208ce525a91:sm_120",
                "fvm_mb@720dd3f29bf7:sm_120",
                "fvm_r3@f54eb890e23c:sm_120",
            ),
            ("6d75002d5e77457c6a2fb5cbfe6d32f3504fbe8085792e8b701448a246b65911",),
        ),
        _TORCH_214_NATIVE,
    ),
    # davit_tiny.msft_in1k@1 224x224. Deltas: 5.960 -> 1.266 ms (graphs 4.71x, bit-identical).
    # Rows in the maintainers' log: kgap_trt/LOG.md (Item 9)
    ("davit_tiny.msft_in1k@1", "kernels", "float16", "f32-bchw-contiguous", (224, 224)): _profiles(
        (
            (
                "cudnn_hacc@cudnn92400",
                "fvm_conv@6d85b96c7969:sm_120",
                "fvm_extra@3208ce525a91:sm_120",
                "fvm_mb@720dd3f29bf7:sm_120",
                "fvm_r3@f54eb890e23c:sm_120",
            ),
            ("085937207d2e51c1d1e0a3ee5f3156994cce718dc02aef7fa8cec502784adda8",),
        ),
        _TORCH_214_NATIVE,
    ),
    # davit_small.msft_in1k@1 224x224. Deltas: 11.003 -> 1.983 ms (graphs 5.55x, bit-identical).
    # Rows in the maintainers' log: kgap_trt/LOG.md (Item 9)
    ("davit_small.msft_in1k@1", "kernels", "float16", "f32-bchw-contiguous", (224, 224)): _profiles(
        (
            (
                "cudnn_hacc@cudnn92400",
                "fvm_conv@6d85b96c7969:sm_120",
                "fvm_extra@3208ce525a91:sm_120",
                "fvm_mb@720dd3f29bf7:sm_120",
                "fvm_r3@f54eb890e23c:sm_120",
            ),
            ("cef0f04c734989efdb4a76aef07a4cea8a968cdf74059d8bc15f38b74df25e8f",),
        ),
        _TORCH_214_NATIVE,
    ),
    # davit_base.msft_in1k@1 224x224. Deltas: 10.927 -> 2.194 ms (graphs 4.98x, bit-identical).
    # Rows in the maintainers' log: kgap_trt/LOG.md (Item 9)
    ("davit_base.msft_in1k@1", "kernels", "float16", "f32-bchw-contiguous", (224, 224)): _profiles(
        (
            (
                "cudnn_hacc@cudnn92400",
                "fvm_conv@6d85b96c7969:sm_120",
                "fvm_extra@3208ce525a91:sm_120",
                "fvm_mb@720dd3f29bf7:sm_120",
                "fvm_r3@f54eb890e23c:sm_120",
            ),
            ("cd12f8bd194e17d9e7faa4d34a7634a185b2f2d20f8cdf543a2b83831a43ed84",),
        ),
        _TORCH_214_NATIVE,
    ),
    # dinov2_vitl14_lc@1 warm 5.507 -> 5.037 ms.
    # With capture over 15 calls: 82.70 -> 83.16 ms (clcold21.jsonl, both orders).
    ("dinov2_vitl14_lc@1", "kernels", "float16", "f32-bchw-contiguous", (224, 224)): _profiles(
        (
            (
                "cudnn_hacc@cudnn92400",
                "fvm_conv@6d85b96c7969:sm_120",
                "fvm_extra@3208ce525a91:sm_120",
                "fvm_mb@720dd3f29bf7:sm_120",
                "fvm_r3@f54eb890e23c:sm_120",
            ),
            (
                "0424a5d1b515278cba3c6640ccbeaacc41de59d3a93df0dd5e494285eea2b355",
                "5b499079fe2c85b6b5d72cc01fe31f192e30302ef8e9c6d999a9513425abd5f1",
            ),
        ),
        _TORCH_214_NATIVE,
    ),
    ("clip-b16-openai@1", "kernels", "float16", "f32-bchw-contiguous", (224, 224)): _profiles(
        _CLIP_B16_OPENAI,
        _TORCH_214_NATIVE,
    ),
    ("clip-b16-laion2b@1", "kernels", "float16", "f32-bchw-contiguous", (224, 224)): _profiles(
        _CLIP_B16_LAION2B,
        _TORCH_214_NATIVE,
    ),
    # c-radio-v3-b@1 224x224. Deltas: 3.189 -> 1.462 ms (graphs 2.18x, bit-identical).
    # Rows in the maintainers' log: kgap_trt/LOG.md (Item 11)
    ("c-radio-v3-b@1", "kernels", "float16", "f32-bchw-contiguous", (224, 224)): _profiles(
        _C_RADIO_V3_B,
        _TORCH_214_NATIVE,
    ),
    ("pe-spatial-b16-512@1", "kernels", "float16", "f32-bchw-contiguous", (224, 224)): _profiles(
        (_PE_CORE_L14_336_MEASURED_KERNELS, ("aa56bd9f500f5c5dc3ae1daf9c600c3cd1c347baaf92047ba5ed9db2d53778ab",)),
        _TORCH_214_NATIVE,
    ),
    ("siglip2-b16-256@1", "kernels", "float16", "f32-bchw-contiguous", (224, 224)): _profiles(
        _SIGLIP2_B16_256,
        _TORCH_214_NATIVE,
    ),
    ("siglip2-b16-512@1", "kernels", "float16", "f32-bchw-contiguous", (224, 224)): _profiles(
        _SIGLIP2_B16_512,
        _TORCH_214_NATIVE,
    ),
    ("pe-core-b16-224@1", "kernels", "float16", "f32-bchw-contiguous", (224, 224)): _profiles(
        _PE_CORE_B16_224,
        _TORCH_214_NATIVE,
    ),
    # tipsv2-b14@1 224x224. Deltas: 2.909 -> 1.584 ms (graphs 1.84x, bit-identical).
    # Rows in the maintainers' log: kgap_trt/LOG.md (Item 11)
    ("tipsv2-b14@1", "kernels", "float16", "f32-bchw-contiguous", (224, 224)): _profiles(
        _TIPSV2_B14,
        _TORCH_214_NATIVE,
    ),
    # convnext_base.fb_in22k@1 224x224. Deltas: 4.565 -> 1.733 ms (graphs 2.63x, bit-identical).
    # Rows in the maintainers' log: kgap_trt/LOG.md (Item 11)
    ("convnext_base.fb_in22k@1", "kernels", "float16", "f32-bchw-contiguous", (224, 224)): _profiles(
        (
            (
                "fs@f6f8de2cca1e:sm_120",
                "fvm_conv@6d85b96c7969:sm_120",
                "fvm_seg@41af7fb27ec2:sm_120",
            ),
            ("0f09df05894c7fd1e78569daaae9e839a7b3bc5666587a08ba1d8e8cea63a8a4",),
        ),
        _TORCH_214_NATIVE,
    ),
    # boq-dinov2@1 480x640. Deltas: 3.740 -> 2.968 ms (graphs 1.26x, bit-identical).
    # Rows in the maintainers' log: kgap_trt/LOG.md (Item 11)
    ("boq-dinov2@1", "kernels", "float16", "f32-bchw-contiguous", (480, 640)): _profiles(
        (
            (
                "dpt_fused@2dd983796ead:sm_120",
                "fastbb@7d058322634d:sm_120",
            ),
            ("d72ee0ce899e2790be6cf6d1d57f75dfad0c76475bd2198e6dc0c3f0221b3583",),
        ),
        _TORCH_214_NATIVE,
    ),
    # convnext_large.fb_in22k@1 224x224. Deltas: 4.933 -> 3.017 ms (graphs 1.64x, bit-identical).
    # Rows in the maintainers' log: kgap_trt/LOG.md (Item 11)
    ("convnext_large.fb_in22k@1", "kernels", "float16", "f32-bchw-contiguous", (224, 224)): _profiles(
        (
            (
                "fs@f6f8de2cca1e:sm_120",
                "fvm_conv@6d85b96c7969:sm_120",
                "fvm_seg@41af7fb27ec2:sm_120",
            ),
            ("7e02ea57d6024d94f5523e9b58cdddd81a1fb4f2e5128b4a879b76f9847058bf",),
        ),
        _TORCH_214_NATIVE,
    ),
    # c-radio-v3-l@1 224x224. Deltas: 5.796 -> 3.379 ms (graphs 1.72x, bit-identical).
    # Rows in the maintainers' log: kgap_trt/LOG.md (Item 11)
    ("c-radio-v3-l@1", "kernels", "float16", "f32-bchw-contiguous", (224, 224)): _profiles(
        (
            (
                "cudnn_hacc@cudnn92400",
                "fastbb@7d058322634d:sm_120",
                "flash80@d925274bb7ea:sm_120",
                "fvm_conv@6d85b96c7969:sm_120",
                "fvm_extra@3208ce525a91:sm_120",
                "fvm_mb@720dd3f29bf7:sm_120",
                "fvm_r3@f54eb890e23c:sm_120",
            ),
            ("2aedceebd3f8bd04a55bb23977dccf9d539724d715461f74db10c2a9b800e1a1",),
        ),
        _TORCH_214_NATIVE,
    ),
    ("siglip2-l16-512@1", "kernels", "float16", "f32-bchw-contiguous", (224, 224)): _profiles(
        _SIGLIP2_L16_512,
        _TORCH_214_NATIVE,
    ),
    ("siglip2-l16-256@1", "kernels", "float16", "f32-bchw-contiguous", (224, 224)): _profiles(
        _SIGLIP2_L16_256,
        _TORCH_214_NATIVE,
    ),
    ("segformer-b2-clothes@1", "kernels", "float16", "f32-bchw-contiguous", (1024, 2048)): _profiles(
        (
            _SEGFORMER_B5_ADE20K_KERNELS,
            (
                "4b5127ca00fe61187b6cc6c232c9e19326ed228683f8f5c221790be9cc196a6e",
                "8f86fd90c567afd4370b3cc3a7e81ed767a632b2832a738331af660acc0c4c68",
            ),
        ),
        _TORCH_214_NATIVE,
    ),
    ("segformer-b2-clothes@1", "kernels", "float16", "f32-bchw-contiguous", (512, 512)): _profiles(
        (
            _SEGFORMER_B5_ADE20K_KERNELS,
            (
                "4b5127ca00fe61187b6cc6c232c9e19326ed228683f8f5c221790be9cc196a6e",
                "8f86fd90c567afd4370b3cc3a7e81ed767a632b2832a738331af660acc0c4c68",
            ),
        ),
        _TORCH_214_NATIVE,
    ),
    # c-radio-v4-so400m@1 224x224. Deltas: 6.541 -> 4.245 ms (graphs 1.54x, bit-identical).
    # Rows in the maintainers' log: kgap_trt/LOG.md (Item 11)
    ("c-radio-v4-so400m@1", "kernels", "float16", "f32-bchw-contiguous", (224, 224)): _profiles(
        (
            (
                "cudnn_hacc@cudnn92400",
                "fastbb@7d058322634d:sm_120",
                "flash80@d925274bb7ea:sm_120",
                "fvm_conv@6d85b96c7969:sm_120",
                "fvm_extra@3208ce525a91:sm_120",
                "fvm_mb@720dd3f29bf7:sm_120",
                "fvm_r3@f54eb890e23c:sm_120",
            ),
            ("23e0c117de49d4ce909150fe6658d470829e6639647c7a5b035ce82e0d5b763c",),
        ),
        _TORCH_214_NATIVE,
    ),
    ("siglip2-so400m16-256@1", "kernels", "float16", "f32-bchw-contiguous", (224, 224)): _profiles(
        (_CLIP_L14_LAION2B_KERNELS, ("68c976f5691fd6a20187da6b3c6132601dba52242c349acf8534c64b99ab2b96",)),
        _TORCH_214_NATIVE,
    ),
    ("siglip2-so400m16-512@1", "kernels", "float16", "f32-bchw-contiguous", (224, 224)): _profiles(
        (_CLIP_L14_LAION2B_KERNELS, ("8e937c5c827ae7a5b79cadf66524f7eaa9ffeb8562364f5dd9a7db6874d643bc",)),
        _TORCH_214_NATIVE,
    ),
    ("siglip2-so400m14-224@1", "kernels", "float16", "f32-bchw-contiguous", (224, 224)): _profiles(
        (_CLIP_L14_LAION2B_KERNELS, ("1c079ddc4d7fc5875c3e0dcc8f7f33bdd00453d7e1c6362a3787e5c24121b454",)),
        _TORCH_214_NATIVE,
    ),
    ("siglip2-so400m14-378@1", "kernels", "float16", "f32-bchw-contiguous", (224, 224)): _profiles(
        (_CLIP_L14_LAION2B_KERNELS, ("03e8de52efb04d9c570d697df5ff38e5d5a9d811c655a03b61012bf2a62ea83f",)),
        _TORCH_214_NATIVE,
    ),
    ("clip-l14-336-openai@1", "kernels", "float16", "f32-bchw-contiguous", (224, 224)): _profiles(
        (_CLIP_L14_LAION2B_KERNELS, ("18012c7809644a2614981b737de7a550d2bd244751678dad1eaaaffad0c4930a",)),
        _TORCH_214_NATIVE,
    ),
    ("clip-l14-openai@1", "kernels", "float16", "f32-bchw-contiguous", (224, 224)): _profiles(
        (_CLIP_L14_LAION2B_KERNELS, ("9ce2e8a8ebfff3793d7d375ad6d3c35cb9aebf3de7ace0fc7308accab7cd207e",)),
        _TORCH_214_NATIVE,
    ),
    ("clip-l14-datacompxl@1", "kernels", "float16", "f32-bchw-contiguous", (224, 224)): _profiles(
        (_CLIP_L14_LAION2B_KERNELS, ("b63e3d1bc90abdd14bcc3e4b7eef772dd9972fa3619e9be2f83b06d6cda0f8c6",)),
        _TORCH_214_NATIVE,
    ),
    ("clip-l14-dfn2b@1", "kernels", "float16", "f32-bchw-contiguous", (224, 224)): _profiles(
        (_CLIP_L14_LAION2B_KERNELS, ("7a20e7340404cb03ae1e21cae8afaf3f8db6407cf37b85b589a5c9d06272413e",)),
        _TORCH_214_NATIVE,
    ),
    ("clip-l14-laion2b@1", "kernels", "float16", "f32-bchw-contiguous", (224, 224)): _profiles(
        (_CLIP_L14_LAION2B_KERNELS, ("e7204b9868d12f1bd6a515e1af86480f6ff48b8162a7c0a4f67b871719d95dcc",)),
        _TORCH_214_NATIVE,
    ),
    ("pe-spatial-l14-448@1", "kernels", "float16", "f32-bchw-contiguous", (224, 224)): _profiles(
        (_PE_CORE_L14_336_MEASURED_KERNELS, ("c21925194deea04a30e1e7c40f84f4ce9649bc379463fa81617a6cfa295f3927",)),
        _TORCH_214_NATIVE,
    ),
    ("pe-core-l14-336@1", "kernels", "float16", "f32-bchw-contiguous", (224, 224)): _profiles(
        (_PE_CORE_L14_336_MEASURED_KERNELS, ("35edcdb68eb43329192fc1530c246191e8a72f9a3dae01e2c7cccf05338d4cac",)),
        _TORCH_214_NATIVE,
    ),
    # c-radio-v4-h@1 224x224. Deltas: 8.733 -> 7.517 ms (graphs 1.16x, bit-identical).
    # Rows in the maintainers' log: kgap_trt/LOG.md (Item 11)
    ("c-radio-v4-h@1", "kernels", "float16", "f32-bchw-contiguous", (224, 224)): _profiles(
        (
            (
                "cudnn_hacc@cudnn92400",
                "fastbb@7d058322634d:sm_120",
                "flash80@d925274bb7ea:sm_120",
                "fvm_conv@6d85b96c7969:sm_120",
                "fvm_extra@3208ce525a91:sm_120",
                "fvm_mb@720dd3f29bf7:sm_120",
                "fvm_r3@f54eb890e23c:sm_120",
            ),
            ("851f283468118830a08e70173f1ab9a30f613c704958fc0b3c8e638aef738f81",),
        ),
        _TORCH_214_NATIVE,
    ),
    # c-radio-v3-h@1 224x224. Deltas: 8.792 -> 7.546 ms (graphs 1.17x, bit-identical).
    # Rows in the maintainers' log: kgap_trt/LOG.md (Item 11)
    ("c-radio-v3-h@1", "kernels", "float16", "f32-bchw-contiguous", (224, 224)): _profiles(
        (
            (
                "cudnn_hacc@cudnn92400",
                "fastbb@7d058322634d:sm_120",
                "flash80@d925274bb7ea:sm_120",
                "fvm_conv@6d85b96c7969:sm_120",
                "fvm_extra@3208ce525a91:sm_120",
                "fvm_mb@720dd3f29bf7:sm_120",
                "fvm_r3@f54eb890e23c:sm_120",
            ),
            ("58d6b8cc69071ac1435346b0ca85607b854b590b2f628eedd421f573b6327cb2",),
        ),
        _TORCH_214_NATIVE,
    ),
    ("gfpgan-v1.4@1", "kernels", "float16", "f32-bchw-contiguous", (512, 512)): _profiles(
        (_GFPGAN_V1_4_KERNELS, ("e2cd4703ab14f4d01fd1383a8a8b266f9a5833dacee8e6a79d3bf21a1b6be5ad",)), _TORCH_214_NATIVE
    ),
    # clipseg 1024x1024 (image encoder). Deltas: 4.907 -> 2.825 ms for both graphs (1.6-1.75x, bit-identical).
    # Rows in the maintainers' log: kgap_trt/LOG.md (Item 13)
    ("clipseg@1", "kernels", "float16", "f32-bchw-contiguous", (1024, 1024)): _profiles(
        (
            ("fvm_conv@6d85b96c7969:sm_120",),
            (
                "c023375966d31b3b1392764f7bd91df47098ce19f62f11b0263d8eedcf708bcd",
                "d00ca85d6b859f9d07b7cfb8ef26fe9771cb275b34c9368f2ecf603139307f55",
                "e089ad92ba36837a0d31433e555c8f45fe601ab5c221d4f607ded32d9f7a4349",
                "9fd691f7c8039210e0fced15865466c65820d09b63988b0174bfe25de299051a",
            ),
        ),
        _TORCH_214_NATIVE,
    ),
    # clipseg 1024x1024 (text-concept decode). Deltas: 4.907 -> 2.825 ms for both graphs (1.6-1.75x, bit-identical).
    # Rows in the maintainers' log: kgap_trt/LOG.md (Item 13)
    ("clipseg@1", "kernels", "float16", "concept-text", (("image-size", (1024, 1024)),)): _profiles(
        (
            ("fvm_conv@6d85b96c7969:sm_120",),
            (
                "c023375966d31b3b1392764f7bd91df47098ce19f62f11b0263d8eedcf708bcd",
                "d00ca85d6b859f9d07b7cfb8ef26fe9771cb275b34c9368f2ecf603139307f55",
                "e089ad92ba36837a0d31433e555c8f45fe601ab5c221d4f607ded32d9f7a4349",
                "9fd691f7c8039210e0fced15865466c65820d09b63988b0174bfe25de299051a",
            ),
        ),
        _TORCH_214_NATIVE,
    ),
    # clipseg 512x512 (image encoder). Deltas: 4.915 -> 2.820 ms for both graphs (1.6-1.75x, bit-identical).
    # Rows in the maintainers' log: kgap_trt/LOG.md (Item 13)
    ("clipseg@1", "kernels", "float16", "f32-bchw-contiguous", (512, 512)): _profiles(
        (
            ("fvm_conv@6d85b96c7969:sm_120",),
            (
                "c023375966d31b3b1392764f7bd91df47098ce19f62f11b0263d8eedcf708bcd",
                "d00ca85d6b859f9d07b7cfb8ef26fe9771cb275b34c9368f2ecf603139307f55",
                "e089ad92ba36837a0d31433e555c8f45fe601ab5c221d4f607ded32d9f7a4349",
                "9fd691f7c8039210e0fced15865466c65820d09b63988b0174bfe25de299051a",
            ),
        ),
        _TORCH_214_NATIVE,
    ),
    # clipseg 512x512 (text-concept decode). Deltas: 4.915 -> 2.820 ms for both graphs (1.6-1.75x, bit-identical).
    # Rows in the maintainers' log: kgap_trt/LOG.md (Item 13)
    ("clipseg@1", "kernels", "float16", "concept-text", (("image-size", (512, 512)),)): _profiles(
        (
            ("fvm_conv@6d85b96c7969:sm_120",),
            (
                "c023375966d31b3b1392764f7bd91df47098ce19f62f11b0263d8eedcf708bcd",
                "d00ca85d6b859f9d07b7cfb8ef26fe9771cb275b34c9368f2ecf603139307f55",
                "e089ad92ba36837a0d31433e555c8f45fe601ab5c221d4f607ded32d9f7a4349",
                "9fd691f7c8039210e0fced15865466c65820d09b63988b0174bfe25de299051a",
            ),
        ),
        _TORCH_214_NATIVE,
    ),
    # clipseg 1080x1920 (image encoder). Deltas: 5.119 -> 3.220 ms for both graphs (1.6-1.75x, bit-identical).
    # Rows in the maintainers' log: kgap_trt/LOG.md (Item 13)
    ("clipseg@1", "kernels", "float16", "f32-bchw-contiguous", (1080, 1920)): _profiles(
        (
            ("fvm_conv@6d85b96c7969:sm_120",),
            (
                "c023375966d31b3b1392764f7bd91df47098ce19f62f11b0263d8eedcf708bcd",
                "d00ca85d6b859f9d07b7cfb8ef26fe9771cb275b34c9368f2ecf603139307f55",
                "e089ad92ba36837a0d31433e555c8f45fe601ab5c221d4f607ded32d9f7a4349",
                "9fd691f7c8039210e0fced15865466c65820d09b63988b0174bfe25de299051a",
            ),
        ),
        _TORCH_214_NATIVE,
    ),
    # clipseg 1080x1920 (text-concept decode). Deltas: 5.119 -> 3.220 ms for both graphs (1.6-1.75x, bit-identical).
    # Rows in the maintainers' log: kgap_trt/LOG.md (Item 13)
    ("clipseg@1", "kernels", "float16", "concept-text", (("image-size", (1080, 1920)),)): _profiles(
        (
            ("fvm_conv@6d85b96c7969:sm_120",),
            (
                "c023375966d31b3b1392764f7bd91df47098ce19f62f11b0263d8eedcf708bcd",
                "d00ca85d6b859f9d07b7cfb8ef26fe9771cb275b34c9368f2ecf603139307f55",
                "e089ad92ba36837a0d31433e555c8f45fe601ab5c221d4f607ded32d9f7a4349",
                "9fd691f7c8039210e0fced15865466c65820d09b63988b0174bfe25de299051a",
            ),
        ),
        _TORCH_214_NATIVE,
    ),
    # clipseg 840x1297 (image encoder). Deltas: 4.921 -> 2.819 ms for both graphs (1.75x, bit-identical).
    # Rows in the maintainers' log: kgap_trt/LOG.md (Item 27)
    ("clipseg@1", "kernels", "float16", "f32-bchw-contiguous", (840, 1297)): _profiles(
        (
            ("fvm_conv@6d85b96c7969:sm_120",),
            (
                "c023375966d31b3b1392764f7bd91df47098ce19f62f11b0263d8eedcf708bcd",
                "d00ca85d6b859f9d07b7cfb8ef26fe9771cb275b34c9368f2ecf603139307f55",
                "e089ad92ba36837a0d31433e555c8f45fe601ab5c221d4f607ded32d9f7a4349",
                "9fd691f7c8039210e0fced15865466c65820d09b63988b0174bfe25de299051a",
            ),
        ),
        _TORCH_214_NATIVE,
    ),
    # clipseg 840x1297 (text-concept decode). Deltas: 4.921 -> 2.819 ms for both graphs (1.75x, bit-identical).
    # Rows in the maintainers' log: kgap_trt/LOG.md (Item 27)
    ("clipseg@1", "kernels", "float16", "concept-text", (("image-size", (840, 1297)),)): _profiles(
        (
            ("fvm_conv@6d85b96c7969:sm_120",),
            (
                "c023375966d31b3b1392764f7bd91df47098ce19f62f11b0263d8eedcf708bcd",
                "d00ca85d6b859f9d07b7cfb8ef26fe9771cb275b34c9368f2ecf603139307f55",
                "e089ad92ba36837a0d31433e555c8f45fe601ab5c221d4f607ded32d9f7a4349",
                "9fd691f7c8039210e0fced15865466c65820d09b63988b0174bfe25de299051a",
            ),
        ),
        _TORCH_214_NATIVE,
    ),
    ("segformer-b0-ade20k@1", "kernels", "float16", "f32-bchw-contiguous", (1024, 2048)): _profiles(
        (
            _SEGFORMER_B5_ADE20K_KERNELS,
            (
                "209caa9091e4632f7c8883c11170cd08ad29af68b23c09590aa4a5befb1a2a7f",
                "6ae39addd01de6b1b8bde2cf677d43a5cd733424b8d186de3f95d1c51fee23f9",
            ),
        ),
        _TORCH_214_NATIVE,
    ),
    ("segformer-b0-ade20k@1", "kernels", "float16", "f32-bchw-contiguous", (512, 512)): _profiles(
        (
            _SEGFORMER_B5_ADE20K_KERNELS,
            (
                "209caa9091e4632f7c8883c11170cd08ad29af68b23c09590aa4a5befb1a2a7f",
                "6ae39addd01de6b1b8bde2cf677d43a5cd733424b8d186de3f95d1c51fee23f9",
            ),
        ),
        _TORCH_214_NATIVE,
    ),
    ("segformer-b5-ade20k@1", "kernels", "float16", "f32-bchw-contiguous", (512, 512)): _profiles(
        (
            _SEGFORMER_B5_ADE20K_KERNELS,
            (
                "083fbb6bc7ce4a2fc54bdb08686943cc5a72d14b32e81187b6ae12a58092bc13",
                "a3dbf2d7a9912203078f304d88df8cfee9fd752ca2d2413f82036bdb02c5e7df",
            ),
        ),
        _TORCH_214_NATIVE,
    ),
    # segnext-mscan-t-ade20k@1 1024x2048. Deltas: 9.496 -> 5.814 ms.
    ("segnext-mscan-t-ade20k@1", "kernels", "float16", "f32-bchw-contiguous", (1024, 2048)): _profiles(
        (
            (*_FVM_BINARIES, "seg_conv@92d550ed3c7e:sm_120", "seg_up@28c57b50bfb8:sm_120"),
            ("226138b438730509f8e1af8df54e2499f53f21cbab0ed2b0098fd1c44dbb347e",),
        ),
        _TORCH_214_NATIVE,
    ),
    # segnext-mscan-t-ade20k@1 512x512. Deltas: 8.552 -> 3.201 ms.
    ("segnext-mscan-t-ade20k@1", "kernels", "float16", "f32-bchw-contiguous", (512, 512)): _profiles(
        (
            (*_FVM_BINARIES, "seg_conv@92d550ed3c7e:sm_120", "seg_up@28c57b50bfb8:sm_120"),
            ("226138b438730509f8e1af8df54e2499f53f21cbab0ed2b0098fd1c44dbb347e",),
        ),
        _TORCH_214_NATIVE,
    ),
    # efficientvit-sam-l0@1 1024x1024. Deltas: 7.217 -> 4.521 ms (image encode + prompt decode).
    ("efficientvit-sam-l0@1", "kernels", "float16", "f32-bchw-contiguous", (1024, 1024)): _profiles(
        (_FVM_BINARIES, ("c4f994b01a16d48bcf2fbbb089448cfbf58fae5811edfa8113c953b8b8cc64b8",)), _TORCH_214_NATIVE
    ),
    (
        "efficientvit-sam-l0@1",
        "kernels",
        "float16",
        "prompt-decode",
        (("f32-pn2-cuda-contiguous", (1, 1, 2)), ("torch.int64-pn-cuda-contiguous", (1, 1))),
    ): _profiles(
        (_FVM_BINARIES, ("c4f994b01a16d48bcf2fbbb089448cfbf58fae5811edfa8113c953b8b8cc64b8",)), _TORCH_214_NATIVE
    ),
    # efficientvit-sam-l1@1 1024x1024. Deltas: 8.249 -> 5.237 ms (image encode + prompt decode).
    ("efficientvit-sam-l1@1", "kernels", "float16", "f32-bchw-contiguous", (1024, 1024)): _profiles(
        (_FVM_BINARIES, ("fa151df2b9b96896accd505470755cdd293a4c50cdabac95478f3fbd86d9152b",)), _TORCH_214_NATIVE
    ),
    (
        "efficientvit-sam-l1@1",
        "kernels",
        "float16",
        "prompt-decode",
        (("f32-pn2-cuda-contiguous", (1, 1, 2)), ("torch.int64-pn-cuda-contiguous", (1, 1))),
    ): _profiles(
        (_FVM_BINARIES, ("fa151df2b9b96896accd505470755cdd293a4c50cdabac95478f3fbd86d9152b",)), _TORCH_214_NATIVE
    ),
    # efficientvit-sam-l2@1 1024x1024. Deltas: 9.280 -> 6.083 ms (image encode + prompt decode).
    ("efficientvit-sam-l2@1", "kernels", "float16", "f32-bchw-contiguous", (1024, 1024)): _profiles(
        (_FVM_BINARIES, ("d4bfd842224cbb99de09acc3325e81ac5b7e8725c8fbdab152305e5d934bfe4a",)), _TORCH_214_NATIVE
    ),
    (
        "efficientvit-sam-l2@1",
        "kernels",
        "float16",
        "prompt-decode",
        (("f32-pn2-cuda-contiguous", (1, 1, 2)), ("torch.int64-pn-cuda-contiguous", (1, 1))),
    ): _profiles(
        (_FVM_BINARIES, ("d4bfd842224cbb99de09acc3325e81ac5b7e8725c8fbdab152305e5d934bfe4a",)), _TORCH_214_NATIVE
    ),
    # any2full-s@1 994x1482 + 1/8 depth prompt. Deltas: 9.739 -> 8.07 ms (1.21x), peak alloc 182 -> 167 MiB.
    (
        "any2full-s@1",
        "kernels",
        "float16",
        "depth-prompt",
        (("f32-bchw-contiguous", (1, 3, 994, 1482)), ("f32-hw-cuda-contiguous", (124, 185))),
    ): _profiles(
        (
            ("dpt_fused@2dd983796ead:sm_120", "fastbb@7d058322634d:sm_120"),
            ("c797e3b93a1b520033cb7d11a9d6a313326dc48c1ead0c4b417ac6570c95a03b",),
        ),
        _TORCH_214_NATIVE,
    ),
    # Floor inputs of the 2026-12-07 re-measure (graphs had run there before 1485ab052 made them opt-in).
    # Graph vs eager outputs identical. Rows in the maintainers' log: kgap_trt/remeasure3/graph_ab_2026-12-07.jsonl
    # segnext-mscan-s-ade20k@1 512x512. Deltas: 7.516 -> 3.754 ms (2.00x), peak alloc 108 -> 75 MiB.
    ("segnext-mscan-s-ade20k@1", "kernels", "float16", "f32-bchw-contiguous", (512, 512)): _profiles(
        _SEGNEXT_S,
        _TORCH_214_NATIVE,
    ),
    # segnext-mscan-b-ade20k@1 512x512. Deltas: 11.679 -> 6.209 ms (1.88x), peak alloc 136 -> 105 MiB.
    ("segnext-mscan-b-ade20k@1", "kernels", "float16", "f32-bchw-contiguous", (512, 512)): _profiles(
        (
            (*_FVM_BINARIES, "seg_conv@92d550ed3c7e:sm_120", "seg_up@28c57b50bfb8:sm_120"),
            ("647a0cda7678a35396689a4f8e9fddc33a088d8b539195d0dc97485ab8640ef1",),
        ),
        _TORCH_214_NATIVE,
    ),
    # segnext-mscan-l-ade20k@1 512x512. Deltas: 18.624 -> 10.421 ms (1.79x), peak alloc 198 -> 147 MiB.
    ("segnext-mscan-l-ade20k@1", "kernels", "float16", "f32-bchw-contiguous", (512, 512)): _profiles(
        (
            (*_FVM_BINARIES, "seg_conv@92d550ed3c7e:sm_120", "seg_up@28c57b50bfb8:sm_120"),
            ("6593bd76d60db407ad5e26633c21d41c5c68f797238c5c1d4e982d4507cd9ef8",),
        ),
        _TORCH_214_NATIVE,
    ),
    # bisenet-face-parsing@1 512x512. Deltas: 2.709 -> 1.645 ms (1.65x), peak alloc 53 -> 65 MiB.
    ("bisenet-face-parsing@1", "kernels", "float16", "f32-bchw-contiguous", (512, 512)): _profiles(
        _BISENET_FACE_PARSING,
        _TORCH_214_NATIVE,
    ),
    # hrnet-w48-fcn-ade20k@1 512x512. Deltas: 9.930 -> 5.787 ms (1.72x), peak alloc 192 -> 152 MiB.
    ("hrnet-w48-fcn-ade20k@1", "kernels", "float16", "f32-bchw-contiguous", (512, 512)): _profiles(
        (
            (*_IGEV_KERNELS, "seg_conv@92d550ed3c7e:sm_120", "seg_up@28c57b50bfb8:sm_120"),
            ("a52fc02c63283c7457e8beba0ccc6d26516f11291e16410071c770a70139dc35",),
        ),
        _TORCH_214_NATIVE,
    ),
    # efficientvit-sam-l1@1 840x1297 (+ prompt decode). Deltas: 8.344 -> 5.255 ms (1.59x), peak alloc 198 -> 211 MiB.
    ("efficientvit-sam-l1@1", "kernels", "float16", "f32-bchw-contiguous", (840, 1297)): _profiles(
        (_FVM_BINARIES, ("fa151df2b9b96896accd505470755cdd293a4c50cdabac95478f3fbd86d9152b",)),
        _TORCH_214_NATIVE,
    ),
    # efficientvit-sam-l2@1 840x1297 (+ prompt decode). Deltas: 7.198 -> 6.079 ms (1.18x), peak alloc 221 -> 235 MiB.
    # efficientvit-sam-l0@1 840x1297: 1.13x, below the 1.15x bar, not pinned.
    ("efficientvit-sam-l2@1", "kernels", "float16", "f32-bchw-contiguous", (840, 1297)): _profiles(
        (_FVM_BINARIES, ("d4bfd842224cbb99de09acc3325e81ac5b7e8725c8fbdab152305e5d934bfe4a",)),
        _TORCH_214_NATIVE,
    ),
    # hitnet-eth3d@1 375x1242. Deltas: 8.865 -> 7.449 ms (1.19x), peak alloc 200 -> 42 MiB.
    (
        "hitnet-eth3d@1",
        "kernels",
        "float16",
        "stereo-pair",
        (("f32-bchw-contiguous", (1, 3, 375, 1242)), ("f32-bchw-contiguous", (1, 3, 375, 1242))),
    ): _profiles(
        (_HITNET_MIDDLEBURY[0], ("ab34a01de126985cbdcd8c482494851f11fa7fac555f83bdc5d5b8af9f2b9797",)),
        _TORCH_214_NATIVE,
    ),
    # fast-acvnet-sceneflow@1 375x1242. Deltas: 12.791 -> 9.951 ms (1.29x), peak alloc 197 -> 82 MiB.
    (
        "fast-acvnet-sceneflow@1",
        "kernels",
        "float16",
        "stereo-pair",
        (("f32-bchw-contiguous", (1, 3, 375, 1242)), ("f32-bchw-contiguous", (1, 3, 375, 1242))),
    ): _profiles(
        (
            ("acv_volume@b964ce462f10:sm_120", *_IGEV_KERNELS),
            ("ee7ca89926f72ead248cc2eb37b05c34a9e9c1293df76ddf7ef4666000421fea",),
        ),
        _TORCH_214_NATIVE,
    ),
    # fast-acvnet-plus-sceneflow@1 375x1242. Deltas: 12.790 -> 10.697 ms (1.20x), peak alloc 196 -> 83 MiB.
    (
        "fast-acvnet-plus-sceneflow@1",
        "kernels",
        "float16",
        "stereo-pair",
        (("f32-bchw-contiguous", (1, 3, 375, 1242)), ("f32-bchw-contiguous", (1, 3, 375, 1242))),
    ): _profiles(
        (
            ("acv_volume@b964ce462f10:sm_120", *_IGEV_KERNELS),
            ("1a1328828bafea3a6bf3439ee6d6e0cbf86680534b85fb92e04dfc6615e5bf5a",),
        ),
        _TORCH_214_NATIVE,
    ),
    # fast-acvnet-generalization@1 375x1242. Deltas: 12.434 -> 9.909 ms (1.25x), peak alloc 197 -> 80 MiB.
    (
        "fast-acvnet-generalization@1",
        "kernels",
        "float16",
        "stereo-pair",
        (("f32-bchw-contiguous", (1, 3, 375, 1242)), ("f32-bchw-contiguous", (1, 3, 375, 1242))),
    ): _profiles(
        (
            ("acv_volume@b964ce462f10:sm_120", *_IGEV_KERNELS),
            ("b9d06b9d3df3063d186d9043a7ec26f11ac60948377f1b59066b3376a0524503",),
        ),
        _TORCH_214_NATIVE,
    ),
    # fast-acvnet-kitti12@1 375x1242. Deltas: 12.549 -> 9.917 ms (1.27x), peak alloc 196 -> 83 MiB.
    (
        "fast-acvnet-kitti12@1",
        "kernels",
        "float16",
        "stereo-pair",
        (("f32-bchw-contiguous", (1, 3, 375, 1242)), ("f32-bchw-contiguous", (1, 3, 375, 1242))),
    ): _profiles(
        (
            ("acv_volume@b964ce462f10:sm_120", *_IGEV_KERNELS),
            ("221b21107e602b5832bef8c16faa98d4e8eff23967409696dd62be88b44ddd2a",),
        ),
        _TORCH_214_NATIVE,
    ),
    # fast-acvnet-kitti15@1 375x1242. Deltas: 12.860 -> 9.928 ms (1.30x), peak alloc 196 -> 82 MiB.
    (
        "fast-acvnet-kitti15@1",
        "kernels",
        "float16",
        "stereo-pair",
        (("f32-bchw-contiguous", (1, 3, 375, 1242)), ("f32-bchw-contiguous", (1, 3, 375, 1242))),
    ): _profiles(
        (
            ("acv_volume@b964ce462f10:sm_120", *_IGEV_KERNELS),
            ("b7d8c609b8b2e233f03290089c80fbebfc791cc34bef6364b9b1864c4637c94f",),
        ),
        _TORCH_214_NATIVE,
    ),
    # fast-acvnet-plus-generalization@1 375x1242. Deltas: 12.688 -> 10.677 ms (1.19x), peak alloc 196 -> 80 MiB.
    (
        "fast-acvnet-plus-generalization@1",
        "kernels",
        "float16",
        "stereo-pair",
        (("f32-bchw-contiguous", (1, 3, 375, 1242)), ("f32-bchw-contiguous", (1, 3, 375, 1242))),
    ): _profiles(
        (
            ("acv_volume@b964ce462f10:sm_120", *_IGEV_KERNELS),
            ("bd2f796805195efa8606f4e5ba4862fd2a442b7615ae2aa542d9bd2992789b36",),
        ),
        _TORCH_214_NATIVE,
    ),
    # fast-acvnet-plus-kitti12@1 375x1242. Deltas: 12.426 -> 10.799 ms (1.15x), peak alloc 198 -> 83 MiB.
    (
        "fast-acvnet-plus-kitti12@1",
        "kernels",
        "float16",
        "stereo-pair",
        (("f32-bchw-contiguous", (1, 3, 375, 1242)), ("f32-bchw-contiguous", (1, 3, 375, 1242))),
    ): _profiles(
        (
            ("acv_volume@b964ce462f10:sm_120", *_IGEV_KERNELS),
            ("e3ce45f2dc6295f6547e2f089736e99df8e9efa1dea565bcc336a8636fb2ac5f",),
        ),
        _TORCH_214_NATIVE,
    ),
    # fast-acvnet-plus-kitti15@1 375x1242. Deltas: 12.894 -> 10.674 ms (1.21x), peak alloc 195 -> 83 MiB.
    (
        "fast-acvnet-plus-kitti15@1",
        "kernels",
        "float16",
        "stereo-pair",
        (("f32-bchw-contiguous", (1, 3, 375, 1242)), ("f32-bchw-contiguous", (1, 3, 375, 1242))),
    ): _profiles(
        (
            ("acv_volume@b964ce462f10:sm_120", *_IGEV_KERNELS),
            ("bf4c8ef707eb6d878c104b227f668bdcc389ddd27871869850ce1e15494a0516",),
        ),
        _TORCH_214_NATIVE,
    ),
    # Top-down crops checked in both orders, then in repeated 15-request public runs.
    # Exact replay and lower steady and cumulative latency.
    # Receipt SHA-256 f25b80afe30d35224ed2c20d08917ca16df3842b15321fecefc38d4589b29d66.
    (
        "dwpose-l-384@1",
        "kernels",
        "float16",
        "pose-boxes",
        (("f32-chw-contiguous", (3, 720, 1280)), ("f32-p4-cuda-contiguous", (1, 4))),
    ): _profiles(
        _DWPOSE_L_384_CROPS, _TORCH_214_NATIVE_OMP_UNSET_THREADS_8, _TORCH_214_NATIVE_OMP_2_THREADS_2, _TORCH_214_NATIVE
    ),
    (
        "dwpose-l-384@1",
        "kernels",
        "float16",
        "pose-boxes",
        (("f32-chw-contiguous", (3, 1080, 1920)), ("f32-p4-cuda-contiguous", (1, 4))),
    ): _profiles(
        _DWPOSE_L_384_CROPS, _TORCH_214_NATIVE_OMP_UNSET_THREADS_8, _TORCH_214_NATIVE_OMP_2_THREADS_2, _TORCH_214_NATIVE
    ),
    (
        "dwpose-s@1",
        "kernels",
        "float16",
        "pose-boxes",
        (("f32-chw-contiguous", (3, 1080, 1920)), ("f32-p4-cuda-contiguous", (15, 4))),
    ): _profiles(
        _DWPOSE_S_CROPS, _TORCH_214_NATIVE, _TORCH_214_NATIVE_OMP_UNSET_THREADS_8, _TORCH_214_NATIVE_OMP_2_THREADS_2
    ),
    (
        "dwpose-t@1",
        "kernels",
        "float16",
        "pose-boxes",
        (("f32-chw-contiguous", (3, 1080, 1920)), ("f32-p4-cuda-contiguous", (15, 4))),
    ): _profiles(
        _DWPOSE_T_CROPS, _TORCH_214_NATIVE, _TORCH_214_NATIVE_OMP_UNSET_THREADS_8, _TORCH_214_NATIVE_OMP_2_THREADS_2
    ),
    (
        "hrnet-w32@1",
        "kernels",
        "float16",
        "pose-boxes",
        (("f32-chw-contiguous", (3, 720, 1280)), ("f32-p4-cuda-contiguous", (1, 4))),
    ): _profiles(
        _HRNET_W32_CROPS, _TORCH_214_NATIVE_OMP_UNSET_THREADS_8, _TORCH_214_NATIVE_OMP_2_THREADS_2, _TORCH_214_NATIVE
    ),
    (
        "hrnet-w32@1",
        "kernels",
        "float16",
        "pose-boxes",
        (("f32-chw-contiguous", (3, 720, 1280)), ("f32-p4-cuda-contiguous", (5, 4))),
    ): _profiles(
        _HRNET_W32_CROPS, _TORCH_214_NATIVE_OMP_UNSET_THREADS_8, _TORCH_214_NATIVE_OMP_2_THREADS_2, _TORCH_214_NATIVE
    ),
    (
        "hrnet-w32@1",
        "kernels",
        "float16",
        "pose-boxes",
        (("f32-chw-contiguous", (3, 720, 1280)), ("f32-p4-cuda-contiguous", (10, 4))),
    ): _profiles(
        _HRNET_W32_CROPS, _TORCH_214_NATIVE_OMP_UNSET_THREADS_8, _TORCH_214_NATIVE_OMP_2_THREADS_2, _TORCH_214_NATIVE
    ),
    (
        "hrnet-w32@1",
        "kernels",
        "float16",
        "pose-boxes",
        (("f32-chw-contiguous", (3, 1080, 1920)), ("f32-p4-cuda-contiguous", (1, 4))),
    ): _profiles(
        _HRNET_W32_CROPS, _TORCH_214_NATIVE_OMP_UNSET_THREADS_8, _TORCH_214_NATIVE_OMP_2_THREADS_2, _TORCH_214_NATIVE
    ),
    (
        "hrnet-w32@1",
        "kernels",
        "float16",
        "pose-boxes",
        (("f32-chw-contiguous", (3, 1080, 1920)), ("f32-p4-cuda-contiguous", (3, 4))),
    ): _profiles(_HRNET_W32_CROPS, _TORCH_214_NATIVE),
    (
        "hrnet-w32@1",
        "kernels",
        "float16",
        "pose-boxes",
        (("f32-chw-contiguous", (3, 1080, 1920)), ("f32-p4-cuda-contiguous", (5, 4))),
    ): _profiles(
        _HRNET_W32_CROPS, _TORCH_214_NATIVE_OMP_UNSET_THREADS_8, _TORCH_214_NATIVE_OMP_2_THREADS_2, _TORCH_214_NATIVE
    ),
    (
        "hrnet-w32@1",
        "kernels",
        "float16",
        "pose-boxes",
        (("f32-chw-contiguous", (3, 1080, 1920)), ("f32-p4-cuda-contiguous", (10, 4))),
    ): _profiles(_HRNET_W32_CROPS, _TORCH_214_NATIVE),
    (
        "hrnet-w32@1",
        "kernels",
        "float16",
        "pose-boxes",
        (("f32-chw-contiguous", (3, 1080, 1920)), ("f32-p4-cuda-contiguous", (15, 4))),
    ): _profiles(_HRNET_W32_CROPS, _TORCH_214_NATIVE),
    (
        "rtmpose-m-halpe26@1",
        "kernels",
        "float16",
        "pose-boxes",
        (("f32-chw-contiguous", (3, 1080, 1920)), ("f32-p4-cuda-contiguous", (15, 4))),
    ): _profiles(_RTMPOSE_M_HALPE26_CROPS, _TORCH_214_NATIVE),
    (
        "rtmpose-m@1",
        "kernels",
        "float16",
        "pose-boxes",
        (("f32-chw-contiguous", (3, 720, 1280)), ("f32-p4-cuda-contiguous", (1, 4))),
    ): _profiles(
        _RTMPOSE_M_CROPS, _TORCH_214_NATIVE_OMP_UNSET_THREADS_8, _TORCH_214_NATIVE_OMP_2_THREADS_2, _TORCH_214_NATIVE
    ),
    (
        "rtmpose-m@1",
        "kernels",
        "float16",
        "pose-boxes",
        (("f32-chw-contiguous", (3, 720, 1280)), ("f32-p4-cuda-contiguous", (5, 4))),
    ): _profiles(
        _RTMPOSE_M_CROPS, _TORCH_214_NATIVE_OMP_UNSET_THREADS_8, _TORCH_214_NATIVE_OMP_2_THREADS_2, _TORCH_214_NATIVE
    ),
    (
        "rtmpose-m@1",
        "kernels",
        "float16",
        "pose-boxes",
        (("f32-chw-contiguous", (3, 720, 1280)), ("f32-p4-cuda-contiguous", (10, 4))),
    ): _profiles(_RTMPOSE_M_CROPS, _TORCH_214_NATIVE_OMP_2_THREADS_2),
    (
        "rtmpose-m@1",
        "kernels",
        "float16",
        "pose-boxes",
        (("f32-chw-contiguous", (3, 1080, 1920)), ("f32-p4-cuda-contiguous", (1, 4))),
    ): _profiles(
        _RTMPOSE_M_CROPS, _TORCH_214_NATIVE_OMP_UNSET_THREADS_8, _TORCH_214_NATIVE_OMP_2_THREADS_2, _TORCH_214_NATIVE
    ),
    (
        "rtmpose-m@1",
        "kernels",
        "float16",
        "pose-boxes",
        (("f32-chw-contiguous", (3, 1080, 1920)), ("f32-p4-cuda-contiguous", (3, 4))),
    ): _profiles(_RTMPOSE_M_CROPS, _TORCH_214_NATIVE),
    (
        "rtmpose-m@1",
        "kernels",
        "float16",
        "pose-boxes",
        (("f32-chw-contiguous", (3, 1080, 1920)), ("f32-p4-cuda-contiguous", (5, 4))),
    ): _profiles(
        _RTMPOSE_M_CROPS, _TORCH_214_NATIVE_OMP_UNSET_THREADS_8, _TORCH_214_NATIVE_OMP_2_THREADS_2, _TORCH_214_NATIVE
    ),
    (
        "rtmpose-m@1",
        "kernels",
        "float16",
        "pose-boxes",
        (("f32-chw-contiguous", (3, 1080, 1920)), ("f32-p4-cuda-contiguous", (10, 4))),
    ): _profiles(_RTMPOSE_M_CROPS, _TORCH_214_NATIVE),
    (
        "rtmpose-m@1",
        "kernels",
        "float16",
        "pose-boxes",
        (("f32-chw-contiguous", (3, 1080, 1920)), ("f32-p4-cuda-contiguous", (15, 4))),
    ): _profiles(_RTMPOSE_M_CROPS, _TORCH_214_NATIVE),
    (
        "rtmpose-s-face6@1",
        "kernels",
        "float16",
        "pose-boxes",
        (("f32-chw-contiguous", (3, 1080, 1920)), ("f32-p4-cuda-contiguous", (15, 4))),
    ): _profiles(_RTMPOSE_S_FACE6_CROPS, _TORCH_214_NATIVE),
    (
        "rtmpose-s-halpe26@1",
        "kernels",
        "float16",
        "pose-boxes",
        (("f32-chw-contiguous", (3, 1080, 1920)), ("f32-p4-cuda-contiguous", (15, 4))),
    ): _profiles(
        _RTMPOSE_S_HALPE26_CROPS,
        _TORCH_214_NATIVE,
        _TORCH_214_NATIVE_OMP_UNSET_THREADS_8,
        _TORCH_214_NATIVE_OMP_2_THREADS_2,
    ),
    (
        "rtmpose-s@1",
        "kernels",
        "float16",
        "pose-boxes",
        (("f32-chw-contiguous", (3, 1080, 1920)), ("f32-p4-cuda-contiguous", (1, 4))),
    ): _profiles(_RTMPOSE_S_CROPS, _TORCH_214_NATIVE),
    (
        "rtmpose-s@1",
        "kernels",
        "float16",
        "pose-boxes",
        (("f32-chw-contiguous", (3, 1080, 1920)), ("f32-p4-cuda-contiguous", (3, 4))),
    ): _profiles(_RTMPOSE_S_CROPS, _TORCH_214_NATIVE),
    (
        "rtmpose-s@1",
        "kernels",
        "float16",
        "pose-boxes",
        (("f32-chw-contiguous", (3, 1080, 1920)), ("f32-p4-cuda-contiguous", (5, 4))),
    ): _profiles(_RTMPOSE_S_CROPS, _TORCH_214_NATIVE),
    (
        "rtmpose-s@1",
        "kernels",
        "float16",
        "pose-boxes",
        (("f32-chw-contiguous", (3, 1080, 1920)), ("f32-p4-cuda-contiguous", (10, 4))),
    ): _profiles(_RTMPOSE_S_CROPS, _TORCH_214_NATIVE),
    (
        "rtmpose-s@1",
        "kernels",
        "float16",
        "pose-boxes",
        (("f32-chw-contiguous", (3, 1080, 1920)), ("f32-p4-cuda-contiguous", (15, 4))),
    ): _profiles(
        _RTMPOSE_S_CROPS, _TORCH_214_NATIVE, _TORCH_214_NATIVE_OMP_UNSET_THREADS_8, _TORCH_214_NATIVE_OMP_2_THREADS_2
    ),
    (
        "rtmpose-t-face6@1",
        "kernels",
        "float16",
        "pose-boxes",
        (("f32-chw-contiguous", (3, 1080, 1920)), ("f32-p4-cuda-contiguous", (15, 4))),
    ): _profiles(_RTMPOSE_T_FACE6_CROPS, _TORCH_214_NATIVE),
    (
        "rtmpose-t-halpe26@1",
        "kernels",
        "float16",
        "pose-boxes",
        (("f32-chw-contiguous", (3, 1080, 1920)), ("f32-p4-cuda-contiguous", (15, 4))),
    ): _profiles(
        _RTMPOSE_T_HALPE26_CROPS,
        _TORCH_214_NATIVE,
        _TORCH_214_NATIVE_OMP_UNSET_THREADS_8,
        _TORCH_214_NATIVE_OMP_2_THREADS_2,
    ),
    (
        "rtmpose-t@1",
        "kernels",
        "float16",
        "pose-boxes",
        (("f32-chw-contiguous", (3, 480, 640)), ("f32-p4-cuda-contiguous", (5, 4))),
    ): _profiles(
        _RTMPOSE_T_CROPS, _TORCH_214_NATIVE, _TORCH_214_NATIVE_OMP_UNSET_THREADS_8, _TORCH_214_NATIVE_OMP_2_THREADS_2
    ),
    (
        "rtmpose-t@1",
        "kernels",
        "float16",
        "pose-boxes",
        (("f32-chw-contiguous", (3, 720, 1280)), ("f32-p4-cuda-contiguous", (1, 4))),
    ): _profiles(
        _RTMPOSE_T_CROPS, _TORCH_214_NATIVE_OMP_UNSET_THREADS_8, _TORCH_214_NATIVE_OMP_2_THREADS_2, _TORCH_214_NATIVE
    ),
    (
        "rtmpose-t@1",
        "kernels",
        "float16",
        "pose-boxes",
        (("f32-chw-contiguous", (3, 720, 1280)), ("f32-p4-cuda-contiguous", (5, 4))),
    ): _profiles(
        _RTMPOSE_T_CROPS, _TORCH_214_NATIVE_OMP_UNSET_THREADS_8, _TORCH_214_NATIVE_OMP_2_THREADS_2, _TORCH_214_NATIVE
    ),
    (
        "rtmpose-t@1",
        "kernels",
        "float16",
        "pose-boxes",
        (("f32-chw-contiguous", (3, 720, 1280)), ("f32-p4-cuda-contiguous", (10, 4))),
    ): _profiles(
        _RTMPOSE_T_CROPS, _TORCH_214_NATIVE_OMP_UNSET_THREADS_8, _TORCH_214_NATIVE_OMP_2_THREADS_2, _TORCH_214_NATIVE
    ),
    (
        "rtmpose-t@1",
        "kernels",
        "float16",
        "pose-boxes",
        (("f32-chw-contiguous", (3, 1080, 1920)), ("f32-p4-cuda-contiguous", (1, 4))),
    ): _profiles(
        _RTMPOSE_T_CROPS, _TORCH_214_NATIVE_OMP_UNSET_THREADS_8, _TORCH_214_NATIVE_OMP_2_THREADS_2, _TORCH_214_NATIVE
    ),
    (
        "rtmpose-t@1",
        "kernels",
        "float16",
        "pose-boxes",
        (("f32-chw-contiguous", (3, 1080, 1920)), ("f32-p4-cuda-contiguous", (3, 4))),
    ): _profiles(_RTMPOSE_T_CROPS, _TORCH_214_NATIVE),
    (
        "rtmpose-t@1",
        "kernels",
        "float16",
        "pose-boxes",
        (("f32-chw-contiguous", (3, 1080, 1920)), ("f32-p4-cuda-contiguous", (5, 4))),
    ): _profiles(
        _RTMPOSE_T_CROPS, _TORCH_214_NATIVE_OMP_UNSET_THREADS_8, _TORCH_214_NATIVE_OMP_2_THREADS_2, _TORCH_214_NATIVE
    ),
    (
        "rtmpose-t@1",
        "kernels",
        "float16",
        "pose-boxes",
        (("f32-chw-contiguous", (3, 1080, 1920)), ("f32-p4-cuda-contiguous", (10, 4))),
    ): _profiles(_RTMPOSE_T_CROPS, _TORCH_214_NATIVE),
    (
        "rtmpose-t@1",
        "kernels",
        "float16",
        "pose-boxes",
        (("f32-chw-contiguous", (3, 1080, 1920)), ("f32-p4-cuda-contiguous", (15, 4))),
    ): _profiles(
        _RTMPOSE_T_CROPS, _TORCH_214_NATIVE, _TORCH_214_NATIVE_OMP_UNSET_THREADS_8, _TORCH_214_NATIVE_OMP_2_THREADS_2
    ),
    (
        "rtmw-m@1",
        "kernels",
        "float16",
        "pose-boxes",
        (("f32-chw-contiguous", (3, 720, 1280)), ("f32-p4-cuda-contiguous", (1, 4))),
    ): _profiles(
        _RTMW_M_CROPS, _TORCH_214_NATIVE_OMP_UNSET_THREADS_8, _TORCH_214_NATIVE_OMP_2_THREADS_2, _TORCH_214_NATIVE
    ),
    (
        "rtmw-m@1",
        "kernels",
        "float16",
        "pose-boxes",
        (("f32-chw-contiguous", (3, 720, 1280)), ("f32-p4-cuda-contiguous", (5, 4))),
    ): _profiles(
        _RTMW_M_CROPS, _TORCH_214_NATIVE_OMP_UNSET_THREADS_8, _TORCH_214_NATIVE_OMP_2_THREADS_2, _TORCH_214_NATIVE
    ),
    (
        "rtmw-m@1",
        "kernels",
        "float16",
        "pose-boxes",
        (("f32-chw-contiguous", (3, 1080, 1920)), ("f32-p4-cuda-contiguous", (1, 4))),
    ): _profiles(
        _RTMW_M_CROPS, _TORCH_214_NATIVE_OMP_UNSET_THREADS_8, _TORCH_214_NATIVE_OMP_2_THREADS_2, _TORCH_214_NATIVE
    ),
    (
        "rtmw-m@1",
        "kernels",
        "float16",
        "pose-boxes",
        (("f32-chw-contiguous", (3, 1080, 1920)), ("f32-p4-cuda-contiguous", (5, 4))),
    ): _profiles(
        _RTMW_M_CROPS, _TORCH_214_NATIVE_OMP_UNSET_THREADS_8, _TORCH_214_NATIVE_OMP_2_THREADS_2, _TORCH_214_NATIVE
    ),
    (
        "vitpose-base-simple@1",
        "kernels",
        "float16",
        "pose-boxes",
        (("f32-chw-contiguous", (3, 1080, 1920)), ("f32-p4-cuda-contiguous", (1, 4))),
    ): _profiles(_VITPOSE_BASE_SIMPLE_CROPS, _TORCH_214_NATIVE),
    (
        "vitpose-base-simple@1",
        "kernels",
        "float16",
        "pose-boxes",
        (("f32-chw-contiguous", (3, 1080, 1920)), ("f32-p4-cuda-contiguous", (3, 4))),
    ): _profiles(_VITPOSE_BASE_SIMPLE_CROPS, _TORCH_214_NATIVE),
    (
        "vitpose-base-simple@1",
        "kernels",
        "float16",
        "pose-boxes",
        (("f32-chw-contiguous", (3, 1080, 1920)), ("f32-p4-cuda-contiguous", (5, 4))),
    ): _profiles(_VITPOSE_BASE_SIMPLE_CROPS, _TORCH_214_NATIVE),
    (
        "vitpose-base@1",
        "kernels",
        "float16",
        "pose-boxes",
        (("f32-chw-contiguous", (3, 1080, 1920)), ("f32-p4-cuda-contiguous", (1, 4))),
    ): _profiles(_VITPOSE_BASE_CROPS, _TORCH_214_NATIVE),
    (
        "vitpose-base@1",
        "kernels",
        "float16",
        "pose-boxes",
        (("f32-chw-contiguous", (3, 1080, 1920)), ("f32-p4-cuda-contiguous", (3, 4))),
    ): _profiles(_VITPOSE_BASE_CROPS, _TORCH_214_NATIVE),
    (
        "vitpose-plus-small@1",
        "kernels",
        "float16",
        "pose-boxes",
        (("f32-chw-contiguous", (3, 1080, 1920)), ("f32-p4-cuda-contiguous", (1, 4))),
    ): _profiles(_VITPOSE_PLUS_SMALL_CROPS, _TORCH_214_NATIVE),
    (
        "vitpose-plus-small@1",
        "kernels",
        "float16",
        "pose-boxes",
        (("f32-chw-contiguous", (3, 1080, 1920)), ("f32-p4-cuda-contiguous", (3, 4))),
    ): _profiles(_VITPOSE_PLUS_SMALL_CROPS, _TORCH_214_NATIVE),
    (
        "vitpose-plus-small@1",
        "kernels",
        "float16",
        "pose-boxes",
        (("f32-chw-contiguous", (3, 1080, 1920)), ("f32-p4-cuda-contiguous", (5, 4))),
    ): _profiles(_VITPOSE_PLUS_SMALL_CROPS, _TORCH_214_NATIVE),
    (
        "vitpose-plus-small@1",
        "kernels",
        "float16",
        "pose-boxes",
        (("f32-chw-contiguous", (3, 1080, 1920)), ("f32-p4-cuda-contiguous", (10, 4))),
    ): _profiles(_VITPOSE_PLUS_SMALL_CROPS, _TORCH_214_NATIVE),
}

# Feature extraction, RTX 5060 Ti with the native allocator. Each square side was checked separately
# with all three uint8 layouts. Keep these profiles independent of float input and other allocator measurements.
# Both run orders had lower cumulative latency over 15 changing inputs, including capture.
# Receipt SHA-256 d74909846657b4b827affe66267ae6efaec6f9354b586903c41a0f5d862ffaa8.
# Eight Torch threads with OMP_NUM_THREADS unset, SHA-256
# d2ac83b0ecaeccf52ec4d1641d8a509de92986eede79897cbb9fa3f9e299b2e6.
_FEATURE_BYTES: dict[str, tuple[_Resources, tuple[int, ...]]] = {
    "bioclip@1": (_BIOCLIP, (224, 336)),
    "c-radio-v3-b@1": (_C_RADIO_V3_B, (224,)),
    "clip-b16-laion2b@1": (_CLIP_B16_LAION2B, (224,)),
    "clip-b16-openai@1": (_CLIP_B16_OPENAI, (224, 336)),
    "dinov2-vitb14-reg@1": (_DINOV2_VITB14_REG, (224,)),
    "dinov2-vitb14@1": (_DINOV2_VITB14, (224,)),
    "dinov2-vits14-reg@1": (_DINOV2_VITS14_REG, (224,)),
    "dinov2-vits14@1": (_DINOV2_VITS14, (224, 336)),
    "dinov3-convnext-base@1": (_DINOV3_CONVNEXT_BASE, (224,)),
    "dinov3-convnext-small@1": (_DINOV3_CONVNEXT_SMALL, (224,)),
    "dinov3-convnext-tiny@1": (_DINOV3_CONVNEXT_TINY, (224,)),
    "dinov3-vitb16@1": (_DINOV3_VITB16, (224,)),
    "dinov3-vitl16@1": (_DINOV3_VITL16, (224,)),
    "dinov3-vits16@1": (_DINOV3_VITS16, (224, 336)),
    "pe-core-b16-224@1": (_PE_CORE_B16_224, (224,)),
    "pe-core-s16-384@1": (_PE_CORE_S16_384, (224, 384)),
    "pe-core-t16-384@1": (_PE_CORE_T16_384, (224, 384)),
    "pe-spatial-s16-512@1": (_PE_SPATIAL_S16_512, (224, 512)),
    "pe-spatial-t16-512@1": (_PE_SPATIAL_T16_512, (224, 512)),
    "siglip2-b16-256@1": (_SIGLIP2_B16_256, (224, 256)),
    "siglip2-b16-512@1": (_SIGLIP2_B16_512, (224,)),
    "siglip2-l16-256@1": (_SIGLIP2_L16_256, (224, 256)),
    "siglip2-l16-512@1": (_SIGLIP2_L16_512, (224,)),
    "tipsv2-b14@1": (_TIPSV2_B14, (224,)),
}
# NumPy RGB HWC inputs include transfer time. Both 15-call orders beat eager by at least 5%,
# including capture, on the eight-thread Linux desktop runtime. Accepted measurement SHA-256
# ddc3792402014af9ae94f511b3afe57e83fbd96d8822265000ab16a0fdf003a1. Read-only arrays require a separate host copy.
# Pillow RGB, including conversion and upload with the same timing and accuracy checks, SHA-256
# 4339370710a3b1f580c31ca532b915aff3dab602245539e5d2a0386722cc7a75.
_HOST_RGB = ("u8-hwc-numpy", "u8-hwc-numpy-readonly", "u8-pillow-rgb")
_HOST_RGB_EXCLUDED = {
    ("efficientvit_b2.r288_in1k@1", "u8-pillow-rgb", (1080, 1920)),
    ("fastvit_t12.apple_dist_in1k@1", "u8-pillow-rgb", (1080, 1920)),
    ("fastvit_t8.apple_dist_in1k@1", "u8-pillow-rgb", (1080, 1920)),
    ("mobilenetv4_conv_medium.e500_r256_in1k@1", "u8-pillow-rgb", (1080, 1920)),
    ("resnet152.tv2_in1k@1", "u8-pillow-rgb", (1080, 1920)),
    ("resnet50.tv2_in1k@1", "u8-pillow-rgb", (1080, 1920)),
    ("fastvit_t8.apple_dist_in1k@1", "u8-hwc-numpy", (1080, 1920)),
    ("squeezenet1_1.tv_in1k@1", "u8-hwc-numpy", (1080, 1920)),
}


# All seven layouts, including capture and transfer, 15 changing inputs in both orders.
# One Torch thread, OMP unset, SHA-256 1cfb07a09e84278736f1ff05a499e1ad3118ba7aa0fcfac2926b65fb6340e928
# Two Torch threads, OMP=2, SHA-256 aa90515702f7e784afcb64ac1e744acd16d257886937d1c8f35d250801b05c47
_IMAGE_HOSTS = (
    _TORCH_214_NATIVE_OMP_UNSET_THREADS_8,
    _TORCH_214_NATIVE_OMP_UNSET_THREADS_1,
    _TORCH_214_NATIVE_OMP_2_THREADS_2,
)
_FEATURE_GPU_BYTES = ("u8-bchw-contiguous", "u8-chw-rgb-planar", "u8-chw-rgb-interleaved")


def _register_features(ref: str, resources: _Resources, sides: tuple[int, ...]) -> None:
    for side in sides:
        for layout in (*_FEATURE_GPU_BYTES, *_HOST_RGB, "f32-bchw-contiguous"):
            key: MeasuredKey = (ref, "kernels", "float16", layout, (side, side))
            profiles = APPROVED.get(key, ())
            if layout in _FEATURE_GPU_BYTES:
                profiles = (*profiles, (*_TORCH_214_NATIVE, *resources))
            for host in _IMAGE_HOSTS:
                # The single-thread BCHW trial lost its gain to the cost of capture.
                if host == _TORCH_214_NATIVE_OMP_UNSET_THREADS_1 and key == (
                    "dinov2-vitb14-reg@1",
                    "kernels",
                    "float16",
                    "u8-bchw-contiguous",
                    (224, 224),
                ):
                    continue
                profiles = (*profiles, (*host, *resources))
            APPROVED[key] = profiles


for _ref, (_resources, _sides) in _FEATURE_BYTES.items():
    _register_features(_ref, _resources, _sides)


# D-FINE, DEIM, RT-DETRv2, RT-DETRv4 and RTMDet resize these inputs to a fixed network grid.
# Every layout and size was checked separately. Both 15-call orders include capture.
# Additional profile measurements on the RTX 5060 Ti, SHA-256
# 71d9be5cd45cbba6cf3ea31d4ae1a608b4c697291985fe394cffaf8093774469.
# Eight Torch threads with OMP_NUM_THREADS unset, SHA-256
# aee6994a392e736fcf237b9036322e61d4e8b4fba12d09865ef2e5bfe49599e8.
_DETECTOR_SIZES = ((480, 640), (640, 640), (720, 1280), (800, 1344), (1080, 1920))
_DETECTOR_LAYOUTS = ("u8-chw-rgb-planar", "u8-chw-rgb-interleaved", "f32-bchw-contiguous")
_DFINE_WEIGHTS = {
    "dfine-n-coco@1": "19e06bdc873da819920a8d373b879721a5b9759d822f8213220bb09abbdab58b",
    "dfine-s-coco@1": "a144baff3a27bfd538fe37b11fa8d4fca5744b8c054b5301e7c699a1379cd18f",
    "dfine-m-coco@1": "5a53154fb87af91ad1ca3081599f21423a5681c46b613e15f2ff556837b02634",
    "dfine-l-coco@1": "4e9d77ba937ab6eb8537b183c1c05372262daaa552e7682d721417042e24a8dc",
    "dfine-x-coco@1": "3ac6ea37c6c995ed65a10beeda703249e97aac1bb40bda18cfaa1c2f6cdca4c5",
    "deim-n-coco@1": "8536a97a57bad2951cb4679e8578be225e4a19db678ab568a44e538f4f0fc917",
    "deim-s-coco@1": "a089c9eb798f8a0322e05f757fe8e8188eee34aa578788a35ec253bcec8a6b38",
    "deim-m-coco@1": "2b6cd0582a4aa711f583982057b7fb0f3daebdd98e4dc168824714014c3219bc",
    "deim-l-coco@1": "a9ac1f9bf51a41a7ec02c373c85e0109f84908dde11d80759b43248dcb638baa",
    "deim-x-coco@1": "e729436f96d95e78dbf67452bf3fb654cd5bed37de43067f5cf0aafb24d0fc7a",
    "rtdetrv4-s-coco@1": "238a3f6537bf3b75b55e73f91f9d4cec8d21259b4908b3f21896f3e038b5a3ee",
    "rtdetrv4-m-coco@1": "8f1bd54437e9a227dc41ff3f65986f15097a4aab27e6a4e944c845e441f27501",
    "rtdetrv4-l-coco@1": "935c691dbd4f282a6a4ba59a57d77f13ad6963411dbb1b29615a72af2452f6e1",
    "rtdetrv4-x-coco@1": "2925ec2e53d48e6141db8601c8656566219e696cd63bf8d6955190cae6bfd3f9",
}
# RT-DETRv2 uses the same detector operators without the depthwise convolution library.
_RTDETRV2_KERNELS = ("cudnn_hacc@cudnn92400", _DETR_OPS, _FVM_BINARIES[0])
_RTDETRV2_WEIGHTS = {
    "rtdetrv2-l-coco@1": "a1f30829515a5096702dbf2ab2e06b5b0c7c6cd96234c257d9862abe45f03641",
    "rtdetrv2-m-coco@1": "ff617569a0b78adb857b3e7aefe10186e4222cdbf9661135ee0eb864c3fdb03e",
    "rtdetrv2-ms-coco@1": "f2df6de019052b6f8fff31f6c2258c2aebc0a24663a4a4e4e957dd8deb446d80",
    "rtdetrv2-s-coco@1": "2ace52184b620204004509b72752ac7bfe64aadaf7fc1d076b18df8ab5a5c77e",
    "rtdetrv2-x-coco@1": "790b95401eca78a3167a2a044aa95a076ba3395354f8ad1caf5c8152eb629cfc",
}
_RTMDET_WEIGHTS = {
    "rtmdet-nano-person@1": "05d8511e7b3fabc62e27d2f624179e004ad14ee63a86ca9d9d22c88f3db0eee1",
    "rtmdet-s-coco@1": "387a891e157cf0ab57d76b3ffc17bf77247089d672532427930b3140f9e789d6",
    "rtmdet-tiny-coco@1": "78e30dcce0c6f594eaff0d6977b84b4103688b4aff0ad1aa16008a8cc854a7fb",
}


# Detector and Table Transformer receipts for the additional desktop runtimes, SHA-256
# One Torch thread, OMP unset, 4e020c9135374e48455cb0e4dc266f22522eee0eb196a0162aa81034beb8028a
# Two Torch threads, OMP=2, ecb80f0bc1296b18f0680a09b19facff411609cade43b045a699ac1c70fed904
# Public replay check for one and two Torch threads, respectively
# b2e8d5bc838d46b393ffcaa3ba307f4c6af110fd06bcc6bfd2401fc1f7067cc7
# 527cfb536c63c2c2e104c66edf1d9f885377ce37f41ad0803b1cfc04c0187c78
# These host uploads missed the two-thread capture threshold in one run order.
_DETECTOR_OMP_2_EXCLUDED = {
    ("rtdetrv2-ms-coco@1", "u8-pillow-rgb", (1080, 1920)),
    ("rtdetrv2-x-coco@1", "u8-hwc-numpy-readonly", (720, 1280)),
    ("rtdetrv2-x-coco@1", "u8-hwc-numpy", (800, 1344)),
    ("rtmdet-nano-person@1", "u8-pillow-rgb", (720, 1280)),
}


# Both trial orders, repeated across all three desktop host settings.
# Measurement SHA-256 ed8117def597f9403c9d7a4608cd2025ecf9a470dbe49d268da011cfe7b8a9a8.
_RESTORMER_KERNELS = ("cudnn_hacc@cudnn92400", "fastbb@7d058322634d:sm_120")
_NAFNET_SIDD: _Resources = (_NAFNET_GOPRO[0], ("cd685efaae01f7c4e9951f2deab05780079c8eb1e49ed664b72f6db04dabb445",))
_REALPLKSR_NOMOSWEBPHOTO_X4: _Resources = (
    ("cudnn_hacc@cudnn92400",),
    ("9be0228f98156a100d6636d99b373ed2785b999723f9adc4cca504329ab157f2",),
)
_RESTORMER_DEBLUR: _Resources = (
    _RESTORMER_KERNELS,
    ("194e38fb5b607c9dc5a5b3e08e65b2e79ee2bf0ef5048e0612f6b2ff2f79da31",),
)
_RESTORMER_DERAIN: _Resources = (
    _RESTORMER_KERNELS,
    ("225ed9acf80b3527d7080e5182918f642a23a78ef8593ad700b7e924bd660681",),
)
_RESTORMER_SIDD: _Resources = (
    _RESTORMER_KERNELS,
    ("4cae18bed8a291b9a5deeeab48756bbe6f61fcf7f31a4cca0969b24608601387",),
)
_PATCH_INPUTS = ("f32-bchw-contiguous", "u8-chw-rgb-interleaved")
_DETR_INPUTS = (*_DETECTOR_LAYOUTS, *_HOST_RGB)


def _register_image_trials(
    ref: str, mode: str, resources: _Resources, layouts: tuple[str, ...], sizes: tuple[tuple[int, int], ...]
) -> None:
    """Add only the tested desktop runtimes, retaining earlier profiles on other hosts."""
    profiles = _profiles(resources, *_IMAGE_HOSTS)
    for size in sizes:
        for layout in layouts:
            key: MeasuredKey = (ref, mode, "float16", layout, size)
            APPROVED[key] = APPROVED.get(key, ()) + profiles


_register_image_trials(
    "detr-r50-coco@1",
    "kernels",
    (
        ("cudnn_hacc@cudnn92400", _DETR_OPS, _FVM_BINARIES[0], "torch_resize@2f05612ec626:sm_120"),
        ("e632da11ec76ae67bac2f8579fbed3724e08dead7d200ca13e019b197784eadc",),
    ),
    _DETR_INPUTS,
    ((224, 224), (320, 320), (384, 512), (480, 640), (512, 512), (640, 640)),
)
_register_image_trials(
    "hrnet-w48-fcn-ade20k@1",
    "kernels",
    (
        (
            "cudnn_hacc@cudnn92400",
            "cutlass_conv@988138e042cb:sm_120",
            "igev@9e0975f1e04d:sm_120",
            "seg_conv@92d550ed3c7e:sm_120",
            "seg_up@28c57b50bfb8:sm_120",
        ),
        ("a52fc02c63283c7457e8beba0ccc6d26516f11291e16410071c770a70139dc35",),
    ),
    _PATCH_INPUTS,
    ((512, 512), (518, 518)),
)
_register_image_trials(
    "inspyrenet-fast@1",
    "kernels",
    _INSPYRENET_FAST,
    _PATCH_INPUTS,
    ((224, 224), (256, 320), (384, 512), (480, 640), (512, 512), (720, 1280)),
)
_register_image_trials("inspyrenet-fast@1", "kernels", _INSPYRENET_FAST, ("u8-chw-rgb-interleaved",), ((1080, 1920),))
_register_image_trials(
    "inspyrenet-fast@1",
    "portable",
    ((), _INSPYRENET_FAST[1]),
    _PATCH_INPUTS,
    ((224, 224), (256, 320), (384, 512), (480, 640), (512, 512), (720, 1280), (1080, 1920)),
)
_register_image_trials(
    "nafnet-gopro@1",
    "kernels",
    _NAFNET_GOPRO,
    _PATCH_INPUTS,
    (
        (64, 64),
        (96, 96),
        (128, 128),
        (144, 192),
        (160, 160),
        (192, 192),
        (192, 256),
        (224, 224),
        (256, 256),
        (256, 384),
    ),
)
_register_image_trials(
    "nafnet-sidd@1",
    "kernels",
    _NAFNET_SIDD,
    _PATCH_INPUTS,
    (
        (64, 64),
        (96, 96),
        (128, 128),
        (144, 192),
        (160, 160),
        (192, 192),
        (192, 256),
        (224, 224),
        (256, 256),
        (256, 384),
    ),
)
_register_image_trials(
    "realplksr-nomoswebphoto-x4@1",
    "kernels",
    _REALPLKSR_NOMOSWEBPHOTO_X4,
    ("u8-chw-rgb-interleaved",),
    ((64, 64), (128, 128), (192, 192)),
)
_register_image_trials(
    "realplksr-nomoswebphoto-x4@1",
    "kernels",
    _REALPLKSR_NOMOSWEBPHOTO_X4,
    _PATCH_INPUTS,
    ((96, 96), (144, 192), (160, 160)),
)
_register_image_trials(
    "restormer-deblur@1",
    "kernels",
    _RESTORMER_DEBLUR,
    _PATCH_INPUTS,
    ((64, 64), (96, 96), (128, 128), (144, 192), (160, 160), (192, 192), (192, 256)),
)
_register_image_trials(
    "restormer-derain@1",
    "kernels",
    _RESTORMER_DERAIN,
    _PATCH_INPUTS,
    ((64, 64), (96, 96), (128, 128), (144, 192), (160, 160), (192, 192), (192, 256)),
)
_register_image_trials(
    "restormer-sidd@1",
    "kernels",
    _RESTORMER_SIDD,
    _PATCH_INPUTS,
    ((64, 64), (96, 96), (128, 128), (144, 192), (160, 160), (192, 192), (192, 256)),
)


# Whole images with 32-pixel overlap. Capture and blending count towards the 15-call budget.
# Paired measurements SHA-256 b087bb9c76fea6a581be63ea084120a5b5cbc3a363445b9f9f31df66e915bdfe.
_TILED_RESTORATION = {
    "nafnet-gopro@1": (_NAFNET_GOPRO, (128, 192, 256)),
    "nafnet-sidd@1": (_NAFNET_SIDD, (128, 192, 256)),
    "restormer-sidd@1": (_RESTORMER_SIDD, (128, 192)),
    "restormer-derain@1": (_RESTORMER_DERAIN, (128, 192)),
    "restormer-deblur@1": (_RESTORMER_DEBLUR, (128, 192)),
    "realplksr-nomoswebphoto-x4@1": (_REALPLKSR_NOMOSWEBPHOTO_X4, (128, 192)),
}


def _register_tiled_restoration(ref: str, resources: _Resources, tiles: tuple[int, ...]) -> None:
    sizes = (
        ((480, 640), (720, 1280)) if ref == "realplksr-nomoswebphoto-x4@1" else ((480, 640), (720, 1280), (1080, 1920))
    )
    profiles = _profiles(resources, *_IMAGE_HOSTS)
    for h, w in sizes:
        for tile in tiles:
            for layout in _PATCH_INPUTS:
                shape = (1, 3, h, w) if layout == "f32-bchw-contiguous" else (3, h, w)
                request = ((layout, shape), ("tile", (tile,)))
                APPROVED[ref, "kernels", "float16", "restoration-tiles", request] = profiles


for _ref, (_resources, _tiles) in _TILED_RESTORATION.items():
    _register_tiled_restoration(_ref, _resources, _tiles)


def _register_detector(ref: str, mode: str, resources: _Resources, sizes: tuple[tuple[int, int], ...]) -> None:
    """The original OMP=4 measurements covered only CUDA tensors."""
    device_profiles = _profiles(resources, _TORCH_214_NATIVE, *_IMAGE_HOSTS)
    host_profiles = _profiles(resources, *_IMAGE_HOSTS)
    omp_unset = tuple(p for p in host_profiles if p[:-2] != _TORCH_214_NATIVE_OMP_2_THREADS_2)
    for size in sizes:
        for layout in _DETECTOR_LAYOUTS:
            if size == (2200, 1700) and layout == "f32-bchw-contiguous":
                continue
            APPROVED[ref, mode, "float16", layout, size] = device_profiles
        for layout in _HOST_RGB:
            exclude_two = (ref, layout, size) in _DETECTOR_OMP_2_EXCLUDED
            APPROVED[ref, mode, "float16", layout, size] = omp_unset if exclude_two else host_profiles


for _libs, _weights in (
    (_DFINE_KERNELS, _DFINE_WEIGHTS),
    (_RTDETRV2_KERNELS, _RTDETRV2_WEIGHTS),
    (_FVM_KERNELS, _RTMDET_WEIGHTS),
):
    for _ref, _digest in _weights.items():
        _register_detector(_ref, "kernels", (_libs, (_digest,)), _DETECTOR_SIZES)


# Table Transformer, portable FP16 on the RTX 5060 Ti. All layouts passed both 15-call orders including
# capture except the 2200 x 1700 float page. Receipt SHA-256
# 1798962a16f621eaa990eecba38447d11f197614f9c7196844e4dcf334f5b600.
# Eight Torch threads with OMP_NUM_THREADS unset, SHA-256
# ffd6e230c2bdee6ed6ebba0341974d20fdd101291d2846c60dd484a6f57f52e8.
_TATR_COMMON = ((720, 1280), (480, 640), (640, 640), (1080, 1920), (1024, 768), (800, 1344), (1280, 960))
_TATR_PAGES = (*_TATR_COMMON, (1169, 827), (1654, 1169), (1754, 1240))
_TATR_CROPS = (*_TATR_COMMON, (318, 660), (512, 1024), (320, 640), (400, 800))
_TATR_MODELS = {
    "tatr-detection@1": ("531980d15dc9dbe08a286c454e937aeb44e9d2cfec0abedc8bc64b5344e4d208", _TATR_PAGES),
    "tatr-structure@1": ("8df69515aa7a05ffde803be8066bedcc175f48bde3b91b6e98f5c91311ba39d5", _TATR_CROPS),
    "tatr-structure-v1.1@1": ("9213f2dc873e5a54beeb4ddd4b5406fc9e492830abe0c44bb97f35b2229cf787", _TATR_CROPS),
}
_TATR_KERNELS = ("cudnn_hacc@cudnn92400", "fvm_conv@6d85b96c7969:sm_120", "pil_resample@a432ef0451fe:sm_120")
for _ref, (_digest, _sizes) in _TATR_MODELS.items():
    _page_sizes = (*_sizes, (2200, 1700)) if _ref == "tatr-detection@1" else _sizes
    _register_detector(_ref, "portable", ((), (_digest,)), _page_sizes)
    _register_detector(_ref, "kernels", (_TATR_KERNELS, (_digest,)), _page_sizes)


# RTMPose, DWPose and RTMW replay the network after cropping. Input images and box counts
# are still separate measurements. Retain counts with savings across all nine input layouts and sizes.
# Paired RTX 5060 Ti trials including capture, SHA-256
# 8a8545630b7aae9d5f5c6fdea4a682fe97c06d0548f385be014e257a6907df59.
# 6eb3c216b466fe628c5b8ad25b84b0428e8f3f7249c4e7a7f306c5dc8d1a553b.
# Additional capture and replay trials, SHA-256
# 2eb4b181874643a0d83665543dc02e42ad51092751c3dd69726c4bbbd4de22de.
# Box counts follow _TORCH_214_NATIVE and then _IMAGE_HOSTS (eight, one and two Torch threads).
_Counts: TypeAlias = tuple[int, ...]
_POSE_CROPS: dict[str, tuple[_Resources, _Counts, _Counts, _Counts, _Counts]] = {
    "dwpose-l-384@1": (
        _DWPOSE_L_384_CROPS,
        (1, 2),
        (1, 2, 3),
        (1, 2, 3),
        (1, 2, 3),
    ),
    "dwpose-l@1": (
        (_RTMPOSE_KERNELS, ("4d6dfc622672ae34cb37f202b5f0ca530ec3772e2f2d992be2f82f50d10e477a",)),
        (1, 2, 5),
        (1, 2, 3, 4, 5),
        (1, 2, 3, 4, 5),
        (1, 2, 3, 4, 5),
    ),
    "dwpose-m@1": (
        (_RTMPOSE_KERNELS, ("c8b7641988ce785c987b8ad156e411f328b54766d353df19aea5b08433ef1aaf",)),
        (1, 2, 5),
        (1, 2, 3, 4, 5, 8),
        (1, 2, 3, 4, 5, 8),
        (1, 2, 3, 4, 5, 8),
    ),
    "dwpose-s@1": (
        _DWPOSE_S_CROPS,
        (1, 2, 5, 10),
        (1, 2, 3, 4, 5, 8, 10, 15),
        (1, 2, 3, 4, 5, 8, 10, 15),
        (1, 2, 3, 4, 5, 8, 10, 15),
    ),
    "dwpose-t@1": (
        _DWPOSE_T_CROPS,
        (1, 2, 5, 10),
        (1, 2, 3, 4, 5, 8, 10),
        (1, 2, 3, 4, 5, 8, 10, 15),
        (1, 2, 3, 4, 5, 8, 10, 15),
    ),
    "rtmpose-l-384@1": (
        (_RTMPOSE_KERNELS, ("3f5a14373b1937149765719f02a3033ad904782baf022e83559a077273e3c584",)),
        (1, 2),
        (1, 2, 3),
        (1, 2, 3),
        (1, 2, 3, 4),
    ),
    "rtmpose-l-halpe26-384@1": (
        (_RTMPOSE_KERNELS, ("734182ce2409ba84e96ea2a6361aedb0eb40722f7ab52bb69331c73477d6a650",)),
        (1, 2),
        (1, 2, 3),
        (1, 2, 3),
        (1, 2, 4),
    ),
    "rtmpose-l-halpe26@1": (
        (_RTMPOSE_KERNELS, ("2abb7558f5bf2e7684f8d1a44bc3a515af52bd60e3b91410aa9684947b5c2a80",)),
        (1, 2, 5),
        (1, 2, 3, 4, 5, 8),
        (1, 2, 3, 4, 5, 8),
        (1, 2, 3, 4, 5, 8),
    ),
    "rtmpose-l@1": (
        (_RTMPOSE_KERNELS, ("4dba18fc4632f9a2abe11469c31b626311b7cc266170e21008d7c5bd2933e414",)),
        (1, 2, 5),
        (1, 2, 3, 4, 5, 8),
        (1, 2, 3, 4, 5, 8),
        (1, 2, 3, 4, 5, 8),
    ),
    "rtmpose-m-384@1": (
        (_RTMPOSE_KERNELS, ("65e718c4ccb6af9b7b62168e2a63b6450a060192b3b04b5706d3c7b466245be3",)),
        (1, 2, 5),
        (1, 2, 3, 4, 5),
        (1, 2, 3, 4, 5),
        (1, 2, 3, 4, 5),
    ),
    "rtmpose-m-ap10k@1": (
        (_RTMPOSE_KERNELS, ("896e3665d849ef7eb9b6ec0995955796cc9810f024fa0aa0bdc18acb0d68bf52",)),
        (1, 2, 5),
        (1, 2, 3, 4, 5, 8),
        (1, 2, 3, 4, 5),
        (1, 2, 3, 4, 5, 8),
    ),
    "rtmpose-m-face6@1": (
        (_RTMPOSE_KERNELS, ("72a37400a40946db314ec8287e2e77cddc0b1f4a9e1bced3af633355cb72bd03",)),
        (1, 2, 5),
        (1, 2, 3, 4, 5),
        (1, 2, 3, 4, 5),
        (1, 2, 3, 4, 5),
    ),
    "rtmpose-m-halpe26-384@1": (
        (_RTMPOSE_KERNELS, ("89e6428b38901b5003d0f753619e94d269999e1f5a922349f9068430387863f2",)),
        (1, 2, 5),
        (1, 2, 3, 4, 5),
        (1, 2, 3, 4),
        (1, 2, 3),
    ),
    "rtmpose-m-halpe26@1": (
        _RTMPOSE_M_HALPE26_CROPS,
        (1, 2, 5, 10),
        (1, 2, 3, 4, 5, 8, 10),
        (1, 2, 3, 4, 5, 8, 10),
        (1, 2, 3, 4, 5, 8, 10),
    ),
    "rtmpose-m-hand5@1": (
        (_RTMPOSE_KERNELS, ("b74fb5941684fe13c337b8d4fce644293e12903fed5407f8b27921f107dc6003",)),
        (1, 2, 5),
        (1, 2, 3, 4, 5, 8),
        (1, 2, 3, 4, 5),
        (1, 2, 3, 4, 5, 8),
    ),
    "rtmpose-m@1": (
        _RTMPOSE_M_CROPS,
        (1, 2, 5, 10),
        (1, 2, 3, 4, 5, 8, 10),
        (1, 2, 3, 4, 5, 8, 10),
        (1, 2, 3, 4, 5, 8, 10),
    ),
    "rtmpose-s-face6@1": (
        _RTMPOSE_S_FACE6_CROPS,
        (1, 2, 5, 10),
        (1, 2, 3, 4, 5, 8, 10),
        (1, 2, 3, 4, 5, 8, 10),
        (1, 2, 3, 4, 5, 8, 10),
    ),
    "rtmpose-s-halpe26@1": (
        _RTMPOSE_S_HALPE26_CROPS,
        (1, 2, 5, 10),
        (1, 2, 3, 4, 5, 8, 10, 15),
        (1, 2, 3, 4, 5, 8, 10, 15),
        (1, 2, 3, 4, 5, 8, 10, 15),
    ),
    "rtmpose-s@1": (
        _RTMPOSE_S_CROPS,
        (1, 2, 5, 10),
        (1, 2, 3, 4, 5, 8, 10, 15),
        (1, 2, 3, 4, 5, 8, 10, 15),
        (1, 2, 3, 4, 5, 8, 10, 15),
    ),
    "rtmpose-t-face6@1": (
        _RTMPOSE_T_FACE6_CROPS,
        (1, 2, 5, 10),
        (1, 2, 3, 4, 5, 8, 10),
        (1, 2, 3, 4, 5, 8, 10),
        (1, 2, 3, 4, 5, 8, 10),
    ),
    "rtmpose-t-halpe26@1": (
        _RTMPOSE_T_HALPE26_CROPS,
        (1, 2, 5, 10),
        (1, 2, 3, 4, 5, 8, 10, 15),
        (1, 2, 3, 4, 5, 8, 10, 15),
        (1, 2, 3, 4, 5, 8, 10, 15),
    ),
    "rtmpose-t@1": (
        _RTMPOSE_T_CROPS,
        (1, 2, 5, 10),
        (1, 2, 3, 4, 5, 8, 10, 15),
        (1, 2, 3, 4, 5, 8, 10, 15),
        (1, 2, 3, 4, 5, 8, 10, 15),
    ),
    "rtmpose-x-halpe26-384@1": (
        (_RTMPOSE_KERNELS, ("7fb6e239601082a06ca8442feb7a9774b8d77a1c37911b2ad0f27c1e84be4d21",)),
        (1,),
        (1, 2),
        (1, 2),
        (1, 2),
    ),
    "rtmw-l-384@1": (
        (_RTMPOSE_KERNELS, ("afa589fa16bf8b9bab0807c806538a43bead39ed0151b79f41adcf551e3bcfb0",)),
        (1, 2),
        (1, 2),
        (1, 2),
        (1, 2),
    ),
    "rtmw-l@1": (
        (_RTMPOSE_KERNELS, ("ae6459e54e52e7d43d82531728165379cac4d05803944a8af3e69dec0b6af792",)),
        (1, 2, 5),
        (1, 2, 3, 4, 5),
        (1, 2, 3, 4, 5),
        (1, 2, 3, 4, 5),
    ),
    "rtmw-m@1": (
        _RTMW_M_CROPS,
        (1, 2, 5),
        (1, 2, 3, 4, 5),
        (1, 2, 3, 4, 5),
        (1, 2, 3, 4, 5),
    ),
    "rtmw-x-384@1": (
        (_RTMPOSE_KERNELS, ("f840f2044fe46cb3821b7cea86be83e1f6cba406ccd28f5475ac010412dcda95",)),
        (1, 2),
        (1, 2),
        (1, 2),
        (1, 2),
    ),
    "rtmw-x@1": (
        (_RTMPOSE_KERNELS, ("13a2546d597895f58f98c77d701af936e0f808593b8f217517faba20abcc945a",)),
        (1, 2),
        (1, 2, 3),
        (1, 2, 3),
        (1, 2, 3, 4),
    ),
}


def _register_pose(ref: str, mode: str, dtype: str, profile: _Profile, counts: _Counts) -> None:
    for layout in ("u8-chw-rgb-planar", "u8-chw-rgb-interleaved", "f32-chw-contiguous"):
        for height, width in ((480, 640), (720, 1280), (1080, 1920)):
            for count in counts:
                inputs = ((layout, (3, height, width)), ("f32-p4-cuda-contiguous", (count, 4)))
                key: MeasuredKey = (ref, mode, dtype, "pose-boxes", inputs)
                prior = APPROVED.get(key, ())
                if profile not in prior:
                    APPROVED[key] = (*prior, profile)


for _ref, (_resources, *_box_counts) in _POSE_CROPS.items():
    for _runtime, _counts in zip((_TORCH_214_NATIVE, *_IMAGE_HOSTS), _box_counts, strict=True):
        _register_pose(_ref, "kernels", "float16", (*_runtime, *_resources), _counts)

# Portable crop networks, exact person counts in FP16 and FP32 respectively. Every layout and
# resolution passed both run orders, including capture and output retention on a second stream.
# Trials SHA-256 43574f4d73f888b9eee36a59a9b7644ad89e882baaf7771b4d17f4a9760c4a3c.
_PORTABLE_POSE_CROPS: dict[str, tuple[str, _Counts, _Counts]] = {
    "dwpose-l-384@1": (
        "2438fd992e6561cb559defa6448c7464457c3a3ef20e372a524f34a15af40706",
        (1, 2, 3, 4),
        (1,),
    ),
    "dwpose-l@1": (
        "4d6dfc622672ae34cb37f202b5f0ca530ec3772e2f2d992be2f82f50d10e477a",
        (1, 2, 3, 4, 5, 8),
        (1, 2),
    ),
    "dwpose-m@1": (
        "c8b7641988ce785c987b8ad156e411f328b54766d353df19aea5b08433ef1aaf",
        (1, 2, 3, 4, 5, 8),
        (1, 2),
    ),
    "dwpose-s@1": (
        "3fd922c87ac2fb1f3b5045d73c6c697843922ecae6088002752e1cd48779a5fc",
        (1, 2, 3, 4, 5, 8, 10, 15),
        (1, 2, 3, 4, 5),
    ),
    "dwpose-t@1": (
        "dcf277bf6ba4563d5ce7b1bede0f78fd5fcd518128b8f38cdf3d74e100addc51",
        (1, 2, 3, 4, 5, 8, 10, 15),
        (1, 2, 3, 4, 5),
    ),
    "hrnet-w32-384@1": (
        "ca5956af0765b1100e810c198e7db2683892d65e6f9cdf717d707d3e52cded11",
        (1, 2, 3, 4, 5),
        (1, 2),
    ),
    "hrnet-w32@1": (
        "81c58e403a1ba13a741eb02ba790b5b78bff2a45a9390feebf875f43b8502c8f",
        (1, 2, 3, 4, 5, 8, 10, 15),
        (1, 2, 3, 4, 5),
    ),
    "hrnet-w48-384@1": (
        "c161b7defc14f702e293693b5d383dec620a30fa934e50d7e0ec67fe86e257a7",
        (1, 2),
        (1,),
    ),
    "hrnet-w48@1": (
        "0e67c6167d6a10fe8f27e3da1e9a415b57289d5820dcca2b42bd8079df4b7a3a",
        (1, 2, 3, 4, 5),
        (1, 2, 3, 4),
    ),
    "rtmpose-l-384@1": (
        "3f5a14373b1937149765719f02a3033ad904782baf022e83559a077273e3c584",
        (1, 2, 3, 4),
        (1,),
    ),
    "rtmpose-l-halpe26-384@1": (
        "734182ce2409ba84e96ea2a6361aedb0eb40722f7ab52bb69331c73477d6a650",
        (1, 2, 3, 4),
        (1,),
    ),
    "rtmpose-l-halpe26@1": (
        "2abb7558f5bf2e7684f8d1a44bc3a515af52bd60e3b91410aa9684947b5c2a80",
        (1, 2, 3, 4, 5, 8),
        (1, 2),
    ),
    "rtmpose-l@1": (
        "4dba18fc4632f9a2abe11469c31b626311b7cc266170e21008d7c5bd2933e414",
        (1, 2, 3, 4, 5, 8),
        (1, 2),
    ),
    "rtmpose-m-384@1": (
        "65e718c4ccb6af9b7b62168e2a63b6450a060192b3b04b5706d3c7b466245be3",
        (1, 2, 3, 4, 5),
        (1,),
    ),
    "rtmpose-m-ap10k@1": (
        "896e3665d849ef7eb9b6ec0995955796cc9810f024fa0aa0bdc18acb0d68bf52",
        (1, 2, 3, 4, 5, 8),
        (1, 2),
    ),
    "rtmpose-m-face6@1": (
        "72a37400a40946db314ec8287e2e77cddc0b1f4a9e1bced3af633355cb72bd03",
        (1, 2, 3, 4, 5, 8),
        (1, 2),
    ),
    "rtmpose-m-halpe26-384@1": (
        "89e6428b38901b5003d0f753619e94d269999e1f5a922349f9068430387863f2",
        (1, 2, 3, 4, 5),
        (1,),
    ),
    "rtmpose-m-halpe26@1": (
        "4d3e73ddd31222b7b0db36caeda396af1d7630c3b5a60451bdfa99a79e8dbb90",
        (1, 2, 3, 4, 5, 8),
        (1, 2, 3),
    ),
    "rtmpose-m-hand5@1": (
        "b74fb5941684fe13c337b8d4fce644293e12903fed5407f8b27921f107dc6003",
        (1, 2, 3, 4, 5, 8),
        (1, 2),
    ),
    "rtmpose-m@1": (
        "e48f03d0cfe1285ee8b6d3457ac3ce33a4594a92b080053ab1ec4a7e300975f2",
        (1, 2, 3, 4, 5, 8),
        (1, 2),
    ),
    "rtmpose-s-face6@1": (
        "d779fdefe9e74ce87aa0bccbc57954067cb789ef591c956a15d630a7887774c8",
        (1, 2, 3, 4, 5, 8, 10),
        (1, 2, 3, 4),
    ),
    "rtmpose-s-halpe26@1": (
        "7f1341650e9360d737dc7cb29193296625f2e93f9fba40850b13407b0d1e817c",
        (1, 2, 3, 4, 5, 8, 10, 15),
        (1, 2, 3, 4, 5),
    ),
    "rtmpose-s@1": (
        "acd4a1efd8f01669cadd699ce0cceeebfc0f57a008074858e0d3063110c73c94",
        (1, 2, 3, 4, 5, 8, 10, 15),
        (1, 2, 3, 4, 5),
    ),
    "rtmpose-t-face6@1": (
        "df79d9a59eeec3583350bea89d4b59667ed4445d9eb6586344b143ab26f02147",
        (1, 2, 3, 4, 5, 8, 10, 15),
        (1, 2, 3, 4, 5),
    ),
    "rtmpose-t-halpe26@1": (
        "6020f8a6746639c0144eb979df0be0baa707af428d0e20a2db8991cf7452e5d6",
        (1, 2, 3, 4, 5, 8, 10, 15),
        (1, 2, 3, 4, 5),
    ),
    "rtmpose-t@1": (
        "026a1439c5695f74f2e6e744427fc8190b57d630923eb772c1e9b4409a036f2f",
        (1, 2, 3, 4, 5, 8, 10, 15),
        (1, 2, 3, 4, 5, 8),
    ),
    "rtmpose-x-halpe26-384@1": (
        "7fb6e239601082a06ca8442feb7a9774b8d77a1c37911b2ad0f27c1e84be4d21",
        (1, 2),
        (),
    ),
    "rtmw-l-384@1": (
        "afa589fa16bf8b9bab0807c806538a43bead39ed0151b79f41adcf551e3bcfb0",
        (1, 2, 3),
        (),
    ),
    "rtmw-l@1": (
        "ae6459e54e52e7d43d82531728165379cac4d05803944a8af3e69dec0b6af792",
        (1, 2, 3, 4, 5, 8),
        (1,),
    ),
    "rtmw-m@1": (
        "6c481e4f9d3bed228984cf274289378151332ac7932812ad16de77749ae2cfaf",
        (1, 2, 3, 4, 5, 8),
        (1, 2, 3, 4),
    ),
    "rtmw-x-384@1": (
        "f840f2044fe46cb3821b7cea86be83e1f6cba406ccd28f5475ac010412dcda95",
        (1, 2),
        (),
    ),
    "rtmw-x@1": (
        "13a2546d597895f58f98c77d701af936e0f808593b8f217517faba20abcc945a",
        (1, 2, 3, 4),
        (1,),
    ),
    "vitpose-base-simple@1": (
        "85375373893ddd3641f3912821073e53f5435f9e966e1dca59d004454bfe4fdf",
        (1, 2),
        (),
    ),
    "vitpose-base@1": (
        "cd9a4e6cefc33c51ddcc32dd509fc4114b5845256463a69a10ea2dfde402b2f8",
        (1, 2),
        (),
    ),
    "vitpose-plus-base@1": (
        "640225e4a9dd544239f1da0ae36af865a6e76e21e5f33a12656aa7b77fa5a5fa",
        (1, 2),
        (),
    ),
    "vitpose-plus-large@1": (
        "8b249f74fca7c90b94adb1ebcdbb32cb424fb4fb3c8c40f54a050ccce972643f",
        (1,),
        (),
    ),
    "vitpose-plus-small@1": (
        "f7bad8ed09eeeb2a7de6b38faaa8a88d07838e23e9c06a2a782099bca7467cb9",
        (1, 2, 3, 4, 5),
        (),
    ),
}
for _ref, (_pose_digest, _half_counts, _single_counts) in _PORTABLE_POSE_CROPS.items():
    _portable_pose_profile: _Profile = (*_TORCH_214_NATIVE_OMP_UNSET_THREADS_8, (), (_pose_digest,))
    _register_pose(_ref, "portable", "float16", _portable_pose_profile, _half_counts)
    _register_pose(_ref, "portable", "float32", _portable_pose_profile, _single_counts)


# LoMa kernels, all unordered MegaDepth pairs from seven or eleven images. Both run orders include
# extraction and capture. Require 15 consecutive hits at 512/1024 keypoints, 45 at 2048.
# Retimed after paired rotary fusion. At 2048 points VGG-only models no longer recoup capture in 15 hits.
# SHA-256 1701eb8a564612dc617debb98ef04f7d6b9ed2399082b1bf10ed202b1b5be2bc.
# SHA-256 e401d65710b1ba8c20d2a909b5478832fcaa42d896d13414e2f1ea9b25e944b9.
_LOMA_VGG = (
    "cudnn_hacc@cudnn92400",
    "cutlass_conv@988138e042cb:sm_120",
    "igev@9e0975f1e04d:sm_120",
    "loma_descriptor@a249ce2993af:sm_120",
    "seg_up@28c57b50bfb8:sm_120",
)
_LOMA_DINO = (
    "cudnn_hacc@cudnn92400",
    "cutlass_conv@988138e042cb:sm_120",
    "dpt_fused@2dd983796ead:sm_120",
    "fastbb@7d058322634d:sm_120",
    "igev@9e0975f1e04d:sm_120",
    "loma_descriptor@a249ce2993af:sm_120",
    "seg_up@28c57b50bfb8:sm_120",
)
_LOMA_PAIRS: dict[str, tuple[_Resources, tuple[int, ...]]] = {
    "loma-b@1": (
        (_LOMA_DINO, ("3a38824391e22b33bb3e10377c7736243fd8a2fbf1561446e7e133e497c35758",)),
        (512, 1024, 2048),
    ),
    "loma-b128@1": (
        (_LOMA_VGG, ("b509cb295b543e6eae37dea76185e805c4e87ff7e35e0a84cad301be1b5984fc",)),
        (512, 1024),
    ),
    "loma-b64@1": (
        (_LOMA_VGG, ("bd977b672e9ae92f7acbc346acb93c6d71a0ca73dad6a29a2680f8bd28cb5cc5",)),
        (512, 1024),
    ),
    "loma-l@1": ((_LOMA_DINO, ("d0ae981176d935c5fec0dabe48334fb841c7d6348ae609560d1aae79628e12b9",)), (512,)),
    "loma-r@1": (
        (_LOMA_DINO, ("ade1379fb52143da65c36730f24b69eaa49618bb277890c6d2a0fb1630d33d67",)),
        (512, 1024, 2048),
    ),
}
for _ref, (_resources, _counts) in _LOMA_PAIRS.items():
    for _count in _counts:
        _hits = {512: 15, 1024: 15, 2048: 45}[_count]
        _match_key: MeasuredKey = (
            _ref,
            "kernels",
            "float16",
            "cached-match",
            (("keypoints", (_count,)), ("min-pairs", (_hits,))),
        )
        APPROVED[_match_key] = _profiles(
            _resources, _TORCH_214_NATIVE_OMP_UNSET_THREADS_8, _TORCH_214_NATIVE_OMP_2_THREADS_1
        )


# Stereo depth, contiguous CUDA RGB pairs. Check exact outputs across streams and require lower
# warm and 15-call latency including capture in both orders. RTX 5060 Ti, eight Torch threads.
# SHA-256 06871f06b855c28ee8750ad053d39641eaca28f1ef79a3d7ea17d477f5092061.
_STEREO_SIZES: dict[str, tuple[_Resources, tuple[tuple[int, int], ...]]] = {
    "c-fast-foundationstereo@1": (
        (
            (
                "cfs@ef8fd8e49913:sm_120",
                "cudnn_hacc@cudnn92400",
                "cutlass_conv@988138e042cb:sm_120",
                "fastbb@7d058322634d:sm_120",
                "ffs_cutlass@133d746819c2:sm_120",
                "fs@f6f8de2cca1e:sm_120",
                "fs_cutlass@de5f3c10aa1b:sm_120",
                "igev@9e0975f1e04d:sm_120",
                "stereo_ops@7ebc7fe3c176:sm_120",
            ),
            ("7aee85948373da62b0503c2542507129a3e7cab9d97d10e6790d89512a7db214",),
        ),
        ((192, 384), (256, 512), (384, 640), (375, 1242)),
    ),
    "c-foundationstereo-s@1": (
        (
            (
                "cfs@ef8fd8e49913:sm_120",
                "cudnn_hacc@cudnn92400",
                "cutlass_conv@988138e042cb:sm_120",
                "fastbb@7d058322634d:sm_120",
                "ffs_cutlass@133d746819c2:sm_120",
                "fs@f6f8de2cca1e:sm_120",
                "fs_cutlass@de5f3c10aa1b:sm_120",
                "igev@9e0975f1e04d:sm_120",
                "stereo_ops@7ebc7fe3c176:sm_120",
            ),
            ("5e578fdf1105b2b111d7da6e40a0fdd514958557ffc0066d76743ae4c0678f0c",),
        ),
        ((192, 384),),
    ),
    "defom-stereo-vitl-sceneflow@1": (
        (
            (
                "cudnn_hacc@cudnn92400",
                "cutlass_conv@988138e042cb:sm_120",
                "dpt_fused@2dd983796ead:sm_120",
                "fastbb@7d058322634d:sm_120",
                "igev@9e0975f1e04d:sm_120",
            ),
            ("0be5c5ddd25e26d6077cdeed2ffcec1cd0d664aee2159c92d98c65832e1a8f3d",),
        ),
        ((192, 384),),
    ),
    "dlnr-middlebury@1": (
        (
            (
                "cudnn_hacc@cudnn92400",
                "cutlass_conv@988138e042cb:sm_120",
                "fastbb@7d058322634d:sm_120",
                "igev@9e0975f1e04d:sm_120",
                "raft@bd049e2cccf1:sm_120",
            ),
            ("57e46b8fed66b685f732b730ebffd71998dcabea49f8443ca77e015419f6ae18",),
        ),
        ((192, 384), (256, 512), (384, 640)),
    ),
    "dlnr-sceneflow@1": (
        (
            (
                "cudnn_hacc@cudnn92400",
                "cutlass_conv@988138e042cb:sm_120",
                "fastbb@7d058322634d:sm_120",
                "igev@9e0975f1e04d:sm_120",
                "raft@bd049e2cccf1:sm_120",
            ),
            ("76e5e66694919133db9cfc8f663cde540b4edf339db37040631befc6fb046e52",),
        ),
        ((192, 384), (256, 512), (384, 640)),
    ),
    "fast-foundationstereo@1": (
        (
            (
                "cfs@ef8fd8e49913:sm_120",
                "cudnn_hacc@cudnn92400",
                "cutlass_conv@988138e042cb:sm_120",
                "fastbb@7d058322634d:sm_120",
                "ffs_cutlass@133d746819c2:sm_120",
                "fs@f6f8de2cca1e:sm_120",
                "fs_cutlass@de5f3c10aa1b:sm_120",
                "igev@9e0975f1e04d:sm_120",
                "stereo_ops@7ebc7fe3c176:sm_120",
            ),
            ("af0658f289ec840b292645f8d5538978f06e8cabaa1fd31e84acc91af268e990",),
        ),
        ((192, 384), (256, 512), (384, 640), (375, 1242)),
    ),
    "foundationstereo-vit-s@1": (
        (
            (
                "cudnn_hacc@cudnn92400",
                "fastbb@7d058322634d:sm_120",
                "fs@f6f8de2cca1e:sm_120",
                "fs_cutlass@de5f3c10aa1b:sm_120",
                "stereo_ops@7ebc7fe3c176:sm_120",
            ),
            ("8d7850b9dc68d1366722a02a39745704b1db41471211be6abd93ef463727e6be",),
        ),
        ((192, 384), (256, 512)),
    ),
    "monster-mix-all@1": (
        (
            (
                "cudnn_hacc@cudnn92400",
                "cutlass_conv@988138e042cb:sm_120",
                "dpt_fused@2dd983796ead:sm_120",
                "fastbb@7d058322634d:sm_120",
                "igev@9e0975f1e04d:sm_120",
                "stereo_ops@7ebc7fe3c176:sm_120",
                "stereo_warp@5da764f89213:sm_120",
            ),
            ("fe0f25eacc4d937da3a380366f9530904c730e646062609beedb9267898872c0",),
        ),
        ((192, 384),),
    ),
    "monster-plusplus-mix-all@1": (
        (
            (
                "cudnn_hacc@cudnn92400",
                "cutlass_conv@988138e042cb:sm_120",
                "dpt_fused@2dd983796ead:sm_120",
                "fastbb@7d058322634d:sm_120",
                "igev@9e0975f1e04d:sm_120",
                "igevpp@df1bb4dbe09a:sm_120",
                "stereo_ops@7ebc7fe3c176:sm_120",
                "stereo_warp@5da764f89213:sm_120",
            ),
            ("e86dede921dcd4a169aae0fb32d07293583ea1daff3d5536f59724eeeaa602d9",),
        ),
        ((192, 384),),
    ),
    "monster-sceneflow@1": (
        (
            (
                "cudnn_hacc@cudnn92400",
                "cutlass_conv@988138e042cb:sm_120",
                "dpt_fused@2dd983796ead:sm_120",
                "fastbb@7d058322634d:sm_120",
                "igev@9e0975f1e04d:sm_120",
                "stereo_ops@7ebc7fe3c176:sm_120",
                "stereo_warp@5da764f89213:sm_120",
            ),
            ("ece58ae6f8ffdacce1e6d4871eaab3432f86a81c78216b07bb5d258ee3e6e1ae",),
        ),
        ((192, 384),),
    ),
}
for _ref, (_resources, _stereo_sizes) in _STEREO_SIZES.items():
    for _height, _width in _stereo_sizes:
        _view = ("f32-bchw-contiguous", (1, 3, _height, _width))
        _stereo_key: MeasuredKey = (_ref, "kernels", "float16", "stereo-pair", (_view, _view))
        APPROVED[_stereo_key] = _profiles(_resources, _TORCH_214_NATIVE_OMP_UNSET_THREADS_8)


# Super-resolution, contiguous CUDA RGB patches. Check exact outputs across streams and require lower
# warm and 15-call latency including capture in both orders. RTX 5060 Ti, eight Torch threads.
# SHA-256 a83d4b75fae8a6a00732f27efefce82245c1c5fffe569d87eb8aa1d0f2c9cd41.
_UPSCALER_SIZES: dict[tuple[str, str], tuple[_Resources, tuple[tuple[int, int], ...]]] = {
    ("dat-2-x4@1", "kernels"): (
        (
            ("cudnn_hacc@cudnn92400", "dat_interaction@d1579fe912bc:sm_120", "sr_norm@3049893632b0:sm_120"),
            ("05b5c17bb5d1939ec0ec6b9368368d82d8c45b80c134e370f798efec0aeec395",),
        ),
        ((64, 64), (96, 128), (128, 128)),
    ),
    ("dat-2-x4@1", "portable"): (
        ((), ("05b5c17bb5d1939ec0ec6b9368368d82d8c45b80c134e370f798efec0aeec395",)),
        ((64, 64),),
    ),
    ("dat-light-x4@1", "kernels"): (
        (
            ("cudnn_hacc@cudnn92400", "dat_interaction@d1579fe912bc:sm_120", "sr_norm@3049893632b0:sm_120"),
            ("e18223fc41500e72e6bd576f2a576eae0818f58fa8cc8646a2233f5faf7d0f74",),
        ),
        ((64, 64), (96, 128), (128, 128), (192, 192), (192, 256)),
    ),
    ("dat-light-x4@1", "portable"): (
        ((), ("e18223fc41500e72e6bd576f2a576eae0818f58fa8cc8646a2233f5faf7d0f74",)),
        ((64, 64), (96, 128), (128, 128)),
    ),
    ("dat-x4@1", "kernels"): (
        (
            ("cudnn_hacc@cudnn92400", "dat_interaction@d1579fe912bc:sm_120", "sr_norm@3049893632b0:sm_120"),
            ("391a6ce69899dff5ea3214557e9d585608254579217169faf3d4c353caff049e",),
        ),
        ((64, 64), (96, 128)),
    ),
    ("dat-x4@1", "portable"): (
        ((), ("391a6ce69899dff5ea3214557e9d585608254579217169faf3d4c353caff049e",)),
        ((64, 64),),
    ),
    ("realesr-general-x4v3@1", "kernels"): (
        (
            ("cudnn_hacc@cudnn92400", "sr_conv@dd0c4e65928d:sm_120", "sr_ops@bdc1ebcdeb83:sm_120"),
            ("8dc7edb9ac80ccdc30c3a5dca6616509367f05fbc184ad95b731f05bece96292",),
        ),
        ((64, 64), (96, 128)),
    ),
    ("realesr-general-x4v3@1", "portable"): (
        ((), ("8dc7edb9ac80ccdc30c3a5dca6616509367f05fbc184ad95b731f05bece96292",)),
        ((64, 64), (96, 128)),
    ),
    ("realesrgan-x2plus@1", "portable"): (
        ((), ("49fafd45f8fd7aa8d31ab2a22d14d91b536c34494a5cfe31eb5d89c2fa266abb",)),
        ((64, 64), (96, 128), (128, 128), (192, 192)),
    ),
    ("realesrgan-x4plus-anime-6b@1", "portable"): (
        ((), ("f872d837d3c90ed2e05227bed711af5671a6fd1c9f7d7e91c911a61f155e99da",)),
        ((64, 64),),
    ),
    ("realesrgan-x4plus@1", "portable"): (
        ((), ("4fa0d38905f75ac06eb49a7951b426670021be3018265fd191d2125df9d682f1",)),
        ((64, 64), (96, 128)),
    ),
    ("realplksr-nomoswebphoto-x4@1", "kernels"): (
        (("cudnn_hacc@cudnn92400",), ("9be0228f98156a100d6636d99b373ed2785b999723f9adc4cca504329ab157f2",)),
        ((64, 64), (96, 128), (128, 128), (192, 192)),
    ),
    ("realplksr-nomoswebphoto-x4@1", "portable"): (
        ((), ("9be0228f98156a100d6636d99b373ed2785b999723f9adc4cca504329ab157f2",)),
        ((64, 64), (96, 128), (128, 128)),
    ),
    ("span-x2@1", "kernels"): (
        (
            ("cudnn_hacc@cudnn92400", "sr_conv@dd0c4e65928d:sm_120", "sr_ops@bdc1ebcdeb83:sm_120"),
            ("561fd5cf419a23d4de1231ce258180f61aee4aa8caa1aaaa783769c7301847bc",),
        ),
        ((64, 64), (96, 128)),
    ),
    ("span-x2@1", "portable"): (
        ((), ("561fd5cf419a23d4de1231ce258180f61aee4aa8caa1aaaa783769c7301847bc",)),
        ((64, 64), (96, 128), (128, 128)),
    ),
    ("span-x4@1", "kernels"): (
        (
            ("cudnn_hacc@cudnn92400", "sr_conv@dd0c4e65928d:sm_120", "sr_ops@bdc1ebcdeb83:sm_120"),
            ("28fef8c6c845a0169afed9f9f566679990ef4c03fef9885298655fb5e4036402",),
        ),
        ((64, 64),),
    ),
    ("span-x4@1", "portable"): (
        ((), ("28fef8c6c845a0169afed9f9f566679990ef4c03fef9885298655fb5e4036402",)),
        ((64, 64), (96, 128), (128, 128)),
    ),
}
for (_ref, _mode), (_resources, _patch_sizes) in _UPSCALER_SIZES.items():
    for _patch_size in _patch_sizes:
        _patch_key: MeasuredKey = (_ref, _mode, "float16", "f32-bchw-contiguous", _patch_size)
        APPROVED[_patch_key] = _profiles(_resources, _TORCH_214_NATIVE_OMP_UNSET_THREADS_8)


# Guided images, contiguous CUDA RGB and float guides on RTX 5060 Ti with eight Torch threads.
# Exact across streams and changes to either input. Check warm and 15-call latency including
# capture in both orders. SHA-256 87e52dd9ecd8defb87a9626dbb3961b4a17b14cb2929012d4c9c37bb3c5237b6.
_GUIDED_SIZES: dict[tuple[str, str], tuple[_Resources, tuple[tuple[int, int], ...]]] = {
    ("any2full-s@1", "depth-prompt"): (
        (
            ("dpt_fused@2dd983796ead:sm_120", "fastbb@7d058322634d:sm_120"),
            ("c797e3b93a1b520033cb7d11a9d6a313326dc48c1ead0c4b417ac6570c95a03b",),
        ),
        ((192, 256), (256, 256), (512, 512)),
    ),
    ("big-lama@1", "restoration-mask"): (
        (
            ("cudnn_hacc@cudnn92400", "fft_layout@8d0ed286fcc0:sm_120", "hitnet_conv@2f47e916a370:sm_120"),
            ("fccb7adffd53ec0974ee5503c3731c2c2f1e7e07856fd9228cdcc0b46fd5d423",),
        ),
        ((256, 256), (288, 512), (320, 480), (352, 480), (384, 640), (512, 512), (512, 768)),
    ),
    # Re-measured 2026-12-21 with head_conv (`_graph_tuning.tune`): steady 132.8 -> 25.4, 41.1, 58.8, 84.9 ms at the
    # four sizes. Receipt SHA-256 49ac32628abc0a798b7aa051ff3b350b411ccb944f090b2e5c8f50b78113c430.
    ("matanyone@1", "matting-mask"): (
        (
            (
                "fvm_conv@6d85b96c7969:sm_120",
                "head_conv@276fa9dc9cc8:sm_120",
                "image_normalize@592f5511307a:sm_120",
                "seg_up@28c57b50bfb8:sm_120",
            ),
            ("dd26b991d020ed5eb4be50996f97354c45cfdfc0f59958e8983ac6a198f4809d",),
        ),
        ((256, 256), (288, 512), (384, 640), (512, 768)),
    ),
    ("prompt-depth-anything-l@1", "depth-prompt"): (
        (
            ("dpt_fused@2dd983796ead:sm_120", "fastbb@7d058322634d:sm_120"),
            ("4b3a3e0a60ea68e719cad3b2e22da8c95ce78f9559ee04824c064a2a06b0f10f",),
        ),
        ((128, 192),),
    ),
    ("prompt-depth-anything-s@1", "depth-prompt"): (
        (
            ("dpt_fused@2dd983796ead:sm_120", "fastbb@7d058322634d:sm_120"),
            ("51b99fef5e3c467f3ccd12f2f4687220e7f1e88f6a07fe21f7a66adffca2af99",),
        ),
        ((128, 192), (192, 256), (256, 256), (288, 512), (320, 480), (352, 480)),
    ),
    ("vitmatte-b@1", "matting-trimap"): (
        (
            (
                "bilinear_cl@3306a46992a1:sm_120",
                "cudnn_hacc@cudnn92400",
                "cutlass_conv@988138e042cb:sm_120",
                "dpt_fused@2dd983796ead:sm_120",
                "flash_hacc@2d398ef664a9:sm_120",
                "igev@9e0975f1e04d:sm_120",
            ),
            ("b2521bcc4b719fb24611c39605b6642162fd7502e69b3cc846506ca921757b41",),
        ),
        ((256, 256), (288, 512), (320, 480)),
    ),
    ("vitmatte-s@1", "matting-trimap"): (
        (
            (
                "bilinear_cl@3306a46992a1:sm_120",
                "cudnn_hacc@cudnn92400",
                "cutlass_conv@988138e042cb:sm_120",
                "dpt_fused@2dd983796ead:sm_120",
                "flash_hacc@2d398ef664a9:sm_120",
                "igev@9e0975f1e04d:sm_120",
            ),
            ("bda9289db1bb6762d978b42d1c62ae3f34daf7497171a347a1d09657efd788cb",),
        ),
        ((256, 256), (288, 512), (320, 480), (352, 480), (384, 640), (512, 512), (512, 768)),
    ),
}
for (_ref, _route), (_resources, _guided_sizes) in _GUIDED_SIZES.items():
    for _h, _w in _guided_sizes:
        _guide: TensorSignature = (
            ("f32-hw-cuda-contiguous", (_h // 8, _w // 8))
            if _route == "depth-prompt"
            else ("f32-b1hw-cuda-contiguous", (1, 1, _h, _w))
        )
        _arguments = (("f32-bchw-contiguous", (1, 3, _h, _w)), _guide)
        _guided_key: MeasuredKey = (_ref, "kernels", "float16", _route, _arguments)
        APPROVED[_guided_key] = (
            *APPROVED.get(_guided_key, ()),
            *_profiles(_resources, _TORCH_214_NATIVE_OMP_UNSET_THREADS_8),
        )

# matanyone@1 video, 30 frames per request, CUDA float and uint8 NumPy frames, the three desktop thread settings.
# `_graph_tuning` protocol over public `video` calls: exact, steady 1.45-2.29x; 512x768 fails (1.04-1.05x).
# Request-15 deltas at 288x512, eight threads: -3879.052, -258.218 ms. Receipt SHA-256
# 3dd97be0955162d250c82278630bd39d957c0880961c70563a2e6b3ebc26c3cd. Re-measured 2026-12-21 with head_conv (CUDA float
# frames, three hosts): exact, steady 1.48-2.28x, 288x512 eight threads -3997.513, -266.462 ms. Receipt SHA-256
# 0b128abd8dd3e7b3bf5f493ecc42b0685377c55d9f4993558f1c52d0f0e851e4.
for _h, _w in ((256, 256), (288, 512), (384, 640)):
    APPROVED["matanyone@1", "kernels", "float16", "matting-video", (("frame-size", (_h, _w)),)] = _profiles(
        _GUIDED_SIZES["matanyone@1", "matting-mask"][0], *_IMAGE_HOSTS
    )


# Classifiers share a crop size across input layouts. Check the original image size and layout
# individually, including the cost of capture over 15 calls. Linux RTX 5060 Ti, eight Torch threads.
# SHA-256 09717017eb6f84492dc2772c8dd7f31177afeb891952be57d43ad2ac67bf3a4a.
# One and two Torch threads, same checks on all four CUDA layouts and each measured host layout.
# SHA-256 aa71d0a5dc8397fa83a02ec98966f0ceef027eba39aa935ad05c2d731b1261e4.
_CLASSIFIER_EXCLUDED = {
    (_TORCH_214_NATIVE_OMP_UNSET_THREADS_1, "densenet121.tv_in1k@1", "u8-pillow-rgb", (1080, 1920)),
    (_TORCH_214_NATIVE_OMP_UNSET_THREADS_1, "fastvit_t12.apple_dist_in1k@1", "u8-hwc-numpy-readonly", (256, 256)),
    (_TORCH_214_NATIVE_OMP_UNSET_THREADS_1, "resnet50.tv2_in1k@1", "u8-hwc-numpy", (1080, 1920)),
    (_TORCH_214_NATIVE_OMP_UNSET_THREADS_1, "squeezenet1_1.tv_in1k@1", "u8-pillow-rgb", (1080, 1920)),
    (_TORCH_214_NATIVE_OMP_2_THREADS_2, "fastvit_t12.apple_dist_in1k@1", "u8-hwc-numpy", (1080, 1920)),
    (_TORCH_214_NATIVE_OMP_2_THREADS_2, "fastvit_t12.apple_dist_in1k@1", "u8-hwc-numpy-readonly", (1080, 1920)),
    (_TORCH_214_NATIVE_OMP_2_THREADS_2, "resnet50.tv2_in1k@1", "u8-hwc-numpy-readonly", (1080, 1920)),
    (_TORCH_214_NATIVE_OMP_2_THREADS_2, "tiny_vit_11m_224.dist_in22k_ft_in1k@1", "u8-pillow-rgb", (1080, 1920)),
}
_CLASSIFIER_SIZES = ((224, 224), (480, 640), (720, 1280), (1080, 1920))
_CLASSIFIER_LAYOUTS = ("f32-bchw-contiguous", "u8-bchw-contiguous", "u8-chw-rgb-planar", "u8-chw-rgb-interleaved")
PROFILE_BUILDERS: dict[tuple[str, tuple[object, ...]], tuple[str, str]] = {}


# Portable image encoder results for all seven layouts. Sides per _IMAGE_HOSTS entry (8, 1, 2 threads).
# Paired trials SHA-256 e1a3ea397c228c2b389c1455acc5cb586254682ad2b0ab4f981fbb8f08df1671.
_PortableSides: TypeAlias = tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...]]
_PORTABLE_FEATURES: dict[str, tuple[str, tuple[str, str] | None, _PortableSides, _PortableSides]] = {
    "bioclip@1": (
        "e380384f0c30d425d8c6c40f24471f9dd497fbdfa734a89c461a94aee95f0ef4",
        ("timm", "1.0.30"),
        ((224, 256), (224, 256), (224, 256)),
        ((), (), ()),
    ),
    "c-radio-v3-b@1": (
        "27881c65f10ab2a16d4b2bda2d6f52ddc8410b0980837fc96914e72a7d190b9b",
        ("timm", "1.0.30"),
        ((224, 256), (224, 256), (224, 256)),
        ((), (), ()),
    ),
    "clip-b16-laion2b@1": (
        "35fcf20089626ce1534aa3d4d8d97a02ca79e171a1735d0c8d58e150eded9ad5",
        ("timm", "1.0.30"),
        ((224, 256), (224, 256), (224, 256)),
        ((), (), ()),
    ),
    "clip-b16-openai@1": (
        "4b8699299b1e8997753c64b052ba32031449d5d853f55a039148560ee02b820f",
        ("timm", "1.0.30"),
        ((224, 256), (224, 256), (224, 256)),
        ((), (), ()),
    ),
    "dinov2-vitb14@1": (
        "0b8b82f85de91b424aded121c7e1dcc2b7bc6d0adeea651bf73a13307fad8c73",
        None,
        ((), (224,), (224,)),
        ((), (), ()),
    ),
    "dinov2-vits14-reg@1": (
        "f433177089a681826f849f194ece3bb48f4d63fb38d32fc837e3dc7a4e5641fb",
        None,
        ((224, 256, 336, 384), (224, 256, 336, 384), (224, 256, 336, 384)),
        ((), (), ()),
    ),
    "dinov2-vits14@1": (
        "b938bf1bc15cd2ec0feacfe3a1bb553fe8ea9ca46a7e1d8d00217f29aef60cd9",
        None,
        ((224, 256, 336, 384), (224, 256, 336, 384), (224, 256, 336, 384)),
        ((), (), ()),
    ),
    "dinov3-vitb16@1": (
        "9a21ac3df0c63839d62612dda6f454d816c25611cc7a52966ed5a5a94921dc8b",
        None,
        ((224, 256), (224, 256), (224, 256)),
        ((), (), ()),
    ),
    "dinov3-vitl16@1": (
        "dcb2e45127cccbf1601e5f42fef165eea275c8e5213197e8dcf3f48822718179",
        None,
        ((), (224,), (224,)),
        ((), (), ()),
    ),
    "dinov3-vits16@1": (
        "4610ad75edef83e75afdebf162d148dc628045ea6cbb83d67d4708c709c4f91d",
        None,
        ((224, 256, 336, 384, 448), (224, 256, 336, 384, 448), (224, 256, 336, 384, 448)),
        ((), (), ()),
    ),
    "pe-core-b16-224@1": (
        "802a8c86fed61c32573767f5b64c2476151fdb5c36f1ec0f2c9d0540c075530c",
        ("timm", "1.0.30"),
        ((224, 256, 336), (224, 256, 336), (224, 256, 336)),
        ((), (), ()),
    ),
    "pe-core-l14-336@1": (
        "35edcdb68eb43329192fc1530c246191e8a72f9a3dae01e2c7cccf05338d4cac",
        ("timm", "1.0.30"),
        ((224,), (224,), (224,)),
        ((), (), ()),
    ),
    "pe-core-s16-384@1": (
        "b07ccd4489dcef7e1d2f3878a8232eb2457ba5b2d2086bd1512def4644cbfdda",
        ("timm", "1.0.30"),
        ((224, 256, 336, 384, 448, 512), (224, 256, 336, 384, 448, 512), (224, 256, 336, 384, 448, 512)),
        ((224,), (224, 256), (224, 256)),
    ),
    "pe-core-t16-384@1": (
        "d97f3436c9bf0cf067d92954d868012df87b74d438d153e386a4d2295166c253",
        ("timm", "1.0.30"),
        ((224, 256, 336, 384, 448, 512), (224, 256, 336, 384, 448, 512), (224, 256, 336, 384, 448, 512)),
        ((224, 256, 336, 384), (224, 256, 336, 384), (224, 256, 336, 384)),
    ),
    "pe-spatial-b16-512@1": (
        "aa56bd9f500f5c5dc3ae1daf9c600c3cd1c347baaf92047ba5ed9db2d53778ab",
        ("timm", "1.0.30"),
        ((224, 256, 336), (224, 256, 336), (224, 256, 336)),
        ((), (), ()),
    ),
    "pe-spatial-l14-448@1": (
        "c21925194deea04a30e1e7c40f84f4ce9649bc379463fa81617a6cfa295f3927",
        ("timm", "1.0.30"),
        ((224,), (224,), (224,)),
        ((), (), ()),
    ),
    "pe-spatial-s16-512@1": (
        "ed334e352f8490867ca875ce13f8db766497f32a30f88b3a6c87da89a2649229",
        ("timm", "1.0.30"),
        ((224, 256, 336, 384, 448), (224, 256, 336, 384, 448, 512), (224, 256, 336, 384, 448, 512)),
        ((224, 256), (224, 256), (224, 256)),
    ),
    "pe-spatial-t16-512@1": (
        "7242055f36d8973c569cfdd1c26ebdef0f4c00e8e4acdad1a7ffc6e94fa8043a",
        ("timm", "1.0.30"),
        ((224, 256, 336, 384, 448, 512), (224, 256, 336, 384, 448, 512), (224, 256, 336, 384, 448, 512)),
        ((224, 256, 336, 384), (224, 256, 336, 384), (224, 256, 336, 384)),
    ),
    "siglip2-b16-256@1": (
        "13ab9d238865f89b14005c5e92a099add04cbfab331a64245acab813509cb2b0",
        ("timm", "1.0.30"),
        ((224, 256), (224, 256), (224, 256)),
        ((), (), ()),
    ),
    "siglip2-b16-512@1": (
        "dc3df9f40f64583d3f037fd8f08bf55768f520f3ee7db954d965f55f8b2ac7a2",
        ("timm", "1.0.30"),
        ((224,), (256,), (224, 256)),
        ((), (), ()),
    ),
    "tipsv2-b14@1": (
        "c19aec1a777c381cc3d351b4882c56fc3041505c8f5b97535816a92dce3d20c5",
        None,
        ((224,), (224,), (224,)),
        ((), (), ()),
    ),
}


def _register_portable_features(
    ref: str, digest: str, provider: tuple[str, str] | None, half: _PortableSides, single: _PortableSides
) -> None:
    for dtype, sizes in (("float16", half), ("float32", single)):
        for host, sides in zip(_IMAGE_HOSTS, sizes, strict=True):
            profile: _Profile = (*host, (), (digest,))
            if provider and sides:
                PROFILE_BUILDERS[ref, profile] = provider
            for side in sides:
                for layout in (*_FEATURE_GPU_BYTES, *_HOST_RGB, "f32-bchw-contiguous"):
                    key: MeasuredKey = (ref, "portable", dtype, layout, (side, side))
                    APPROVED[key] = (*APPROVED.get(key, ()), profile)


for _ref, _portable_features in _PORTABLE_FEATURES.items():
    _register_portable_features(_ref, *_portable_features)


def _register_classifiers(
    provider: tuple[str, str],
    libraries: tuple[str, ...],
    sizes: tuple[tuple[int, int], ...],
    checkpoints: dict[str, tuple[str, ...]],
) -> None:
    for ref, digests in checkpoints.items():
        for host in _IMAGE_HOSTS:
            profile = (*host, libraries, digests)
            PROFILE_BUILDERS[ref, profile] = provider
            for layout in (*_CLASSIFIER_LAYOUTS, *_HOST_RGB):
                for size in sizes:
                    if (ref, layout, size) in _HOST_RGB_EXCLUDED or (host, ref, layout, size) in _CLASSIFIER_EXCLUDED:
                        continue
                    key: MeasuredKey = (ref, "kernels", "float16", layout, size)
                    APPROVED[key] = (*APPROVED.get(key, ()), profile)


_register_classifiers(
    ("timm", "1.0.30"),
    _CONVNEXT_KERNELS,
    (*_CLASSIFIER_SIZES, (384, 384)),
    {
        "convnext_base.fb_in22k_ft_in1k_384@1": ("bc0cfafc7d7755e8271f51343c4374725bf6409c0434e64028a863c4aca7d9fe",),
        "convnext_small.fb_in22k_ft_in1k_384@1": ("17e4aa3c6ba437a7ba160dc2792c86ec35a22d4a9d51443f0422e97e14f49097",),
        "convnext_tiny.fb_in22k_ft_in1k_384@1": ("a5cbe10cfa2e90ec787a082253033ac0a61de0264b68210815a988e53a1a5d7c",),
    },
)
_register_classifiers(
    ("timm", "1.0.30"),
    _CONVNEXT_KERNELS,
    _CLASSIFIER_SIZES,
    {
        "convnext_base.fb_in1k@1": ("0d397521d5943d55f8fda5d98560b70e9d8e6a4b68c26bdaf806669961123487",),
        "convnext_base.fb_in22k_ft_in1k@1": ("4853efc8d5dd3ed9b0f888a9c601d7556373599f944f9ac79af8b8ec81aa7381",),
        "convnext_large.fb_in1k@1": ("657d0be988c24d14138f74805c34c69b5e493596a92dadbd3a63e7079ddbe28e",),
        "convnext_large.fb_in22k_ft_in1k@1": ("e70c6c68fbd2bc7a4151f6004553116f0787dd9c08162fcfced6064f9fe77cee",),
        "convnext_small.fb_in1k@1": ("5ec5ed9e97fb835093aaf3e6c3fce406b160b367117b6a2b8c7b703386218d1b",),
        "convnext_small.fb_in22k_ft_in1k@1": ("2457488bec2ffcb2061b9e3fdd63360114549615e3e35ef6dc5c5efe549cbbc9",),
        "convnext_tiny.fb_in1k@1": ("08b9dc9c3a3a29421de7996761e176501896d1ae7fc3085cf56a643772329276",),
        "convnext_tiny.fb_in22k_ft_in1k@1": ("77b619e187de71bce58721689da0c009e84cc20677293d7d43105307e34d868a",),
    },
)
# Both in12k RMLP-2 variants remeasured with float32 MBConv operations, SHA-256
# 5ccd3ef9bbd9d8c74bf2cddb3653103d096d0fd5403c8ce8e8b731fb4548662f.
_register_classifiers(
    ("timm", "1.0.30"),
    _FVM_KERNELS,
    (*_CLASSIFIER_SIZES, (384, 384)),
    {"coatnet_rmlp_2_rw_384.sw_in12k_ft_in1k@1": ("91570c7af10fea0af03c1b0a49be3e4775596239890eb4193c75129b3045623e",)},
)
_register_classifiers(
    ("timm", "1.0.30"),
    _FVM_KERNELS,
    ((224, 224), (480, 640), (720, 1280)),
    {
        "mobilenetv1_100.ra4_e3600_r224_in1k@1": ("15c2f1411deb8e0533acbb41fe9523062f80d444d0393e7ad2b429f41378efc3",),
    },
)
_register_classifiers(
    ("timm", "1.0.30"),
    _FVM_KERNELS,
    (*_CLASSIFIER_SIZES, (256, 256)),
    {
        "fastvit_sa24.apple_dist_in1k@1": ("c38594c380a5542da9e6ac3c36af95ab180d54e8982c822c677e452e03217a10",),
        "fastvit_t12.apple_dist_in1k@1": ("eadebc66215173c3892da3bcb09b504c488aa242208cec16083d8d2b2c344fb0",),
        "fastvit_t8.apple_dist_in1k@1": ("9e31da81a225d20bc9e326baf1cc88ccc0e68fe2c43ea0154a870c409747f6aa",),
        "mobilenetv4_conv_medium.e500_r256_in1k@1": (
            "35ca23dc46c0075d9acdcab06d30e5395c4d97e422d8cb5e5e627823aeb7c1fa",
        ),
        "shvit_s4.in1k@1": ("5be4002f0bb6bde3bd57774b91357d5687f43b4dd780c71fd59c1523938f1b47",),
    },
)
_register_classifiers(
    ("timm", "1.0.30"),
    _FVM_KERNELS,
    (*_CLASSIFIER_SIZES, (288, 288)),
    {
        "efficientvit_b2.r288_in1k@1": ("f5726851b5c55fab49f8302a79c3a898814e11bc20df76cc23cab28ae15c7328",),
    },
)
_register_classifiers(
    ("timm", "1.0.30"),
    _FVM_KERNELS,
    _CLASSIFIER_SIZES,
    {
        "coatnet_0_rw_224.sw_in1k@1": ("efe01c8c139a4b0c360f508d10ae1217f7e3f3431fd85824438ed1110773366c",),
        "coatnet_1_rw_224.sw_in1k@1": ("ef617b9c8bfdb3e054e42f9681ccb4023b7be33fb76e69e6388a4ae22b135fbc",),
        "coatnet_2_rw_224.sw_in12k_ft_in1k@1": ("0a7274e508fc2f2a778ca7abfeadc31544b61424dd1c02624406747ce6caca15",),
        "coatnet_nano_rw_224.sw_in1k@1": ("555f9ea6286c8c2aed425a96fd6f2b00308e3974e318b6daf3918e81c1838a6e",),
        "coatnet_rmlp_1_rw2_224.sw_in12k_ft_in1k@1": (
            "12e9f7a9707028b2125f03c389f80d8d3202dd830b381f309a9f28c7a3eeb59f",
        ),
        "coatnet_rmlp_1_rw_224.sw_in1k@1": ("22cca9389ecf8b34b9200ef924eb9d69aa3056b67b29d7aaa565da2f8fe94456",),
        "coatnet_rmlp_2_rw_224.sw_in12k_ft_in1k@1": (
            "8558fd38c0c67be0425f3ca19752a7baa4356314940fa4954633a6395a97d973",
        ),
        "coatnet_rmlp_2_rw_224.sw_in1k@1": ("8509ce832ab69f94347fcf5ae641313d153ea3bd3ff039f51aaee9cb55c95941",),
        "coatnet_rmlp_nano_rw_224.sw_in1k@1": ("2cabe244f5200a5149d0b486bdd44ea7a512d874f0bec9c73c01e2866e156cac",),
        "convnextv2_base.fcmae_ft_in22k_in1k@1": ("3b04d2fd7f5268b706210542bd6b6833ad75d6a5e4612a1ae34e8414dbd50b81",),
        "davit_base.msft_in1k@1": ("cd12f8bd194e17d9e7faa4d34a7634a185b2f2d20f8cdf543a2b83831a43ed84",),
        "davit_small.msft_in1k@1": ("cef0f04c734989efdb4a76aef07a4cea8a968cdf74059d8bc15f38b74df25e8f",),
        "davit_tiny.msft_in1k@1": ("085937207d2e51c1d1e0a3ee5f3156994cce718dc02aef7fa8cec502784adda8",),
        "deit_base_patch16_224.fb_in1k@1": ("cd2da27b74ed7f68b599f16c77af3e1e80f01c75f9ad96029d22ce747a247e8e",),
        "docling-figure-classifier-v2.5@1": ("6bf1e44d6bce316dcade6eb9929d8f8d23b6e8d9d29062b3b4011cff87c7c3cd",),
        "efficientformer_l1.snap_dist_in1k@1": ("dab9ad0e328fe94a9c155497dc3f46cb456ae0223e19184d377e03adc3e3e08e",),
        "efficientformer_l3.snap_dist_in1k@1": ("ab0c5bfd7c1863e6b7625a08615d0ea88b6acb978d30fdd0fbb24e2e12da3e2a",),
        "efficientformer_l7.snap_dist_in1k@1": ("c497103536ff7d140713aea3d5122100f791e74c3f4fa132e471848b160b3d68",),
        "efficientformerv2_l.snap_dist_in1k@1": ("a92de90055b116562f85322e596494829e54d86c56471652e3c07ed39957c92a",),
        "efficientformerv2_s0.snap_dist_in1k@1": ("ad4ce93472a2589572d46370ea214937a10bd522e35da9ccb7b10fd7eeb68f0c",),
        "efficientformerv2_s1.snap_dist_in1k@1": ("3ef67aa25321c2a3d145e12ef4823e5f7da4356ed1656f9f1bd6b9af339e5655",),
        "efficientformerv2_s2.snap_dist_in1k@1": ("c46c28768173ee0e518b7cd94af1e832cb88d2115068a81386c08650cc22a24f",),
        "falconsai-nsfw-vit@1": ("97b2ce64ec146884b37f98ee7944ca4891aa72f6827dc0cb10684a1cbecd5830",),
        "focalnet_base_lrf.ms_in1k@1": ("e1c36016eaef14dc7e4eca4bdb1b23720c56278e593cbdb4e2a34a1b23915962",),
        "focalnet_base_srf.ms_in1k@1": ("05a7ff7cda7eeb0e9d37f4949fea9dbda64f754ed55bb7465b929c49b32fb155",),
        "focalnet_small_lrf.ms_in1k@1": ("c7d963802b47606d77fd3bc197e15192d98329c838d3ec967ad455baa56e7058",),
        "focalnet_small_srf.ms_in1k@1": ("2590faabe2cd764757c514e1624ec0db271e2faec3f07f5210a07e696032ad6b",),
        "focalnet_tiny_lrf.ms_in1k@1": ("f5f73a0b0430482a825f5b035925eef88df92f3ffe6ae4a0e81e71cf504c0a53",),
        "focalnet_tiny_srf.ms_in1k@1": ("fc5ae22ca9759f171412c54b6a866c0ca704946c5a92a011638fa6d2a052ce62",),
        "hgnetv2_b0.ssld_stage2_ft_in1k@1": ("a84094d2a9edc77106d797ee48ed41a806123f5ca786b32388f344577da0d150",),
        "hgnetv2_b1.ssld_stage2_ft_in1k@1": ("4a9d49b24bcab4d76136c5468ba9c982962cad85dda3efae4484446592331957",),
        "hgnetv2_b2.ssld_stage2_ft_in1k@1": ("184700043cfb108f74b88537344f37ab97060d2e47afe1485c823e551b85655a",),
        "hgnetv2_b3.ssld_stage2_ft_in1k@1": ("f9769b32ab1f6a4f127821f5776f6a19b736149af4f3ec22bab339748bf2dac7",),
        "hgnetv2_b4.ssld_stage2_ft_in1k@1": ("8d05f750c5301cd5c7d5139ae2417d13711da2c6ab067653579848bf31dcbeba",),
        "hgnetv2_b5.ssld_stage2_ft_in1k@1": ("839782a6a43c68f93821ebed03795fb3d38989a208acd1011e7e61dceb9d2693",),
        "hgnetv2_b6.ssld_stage2_ft_in1k@1": ("4febffb69be0dfa0773d15f1c800bdb51d220b9b6d1271ffe7567f815e68a745",),
        "pplcnet-doc-ori@1": (
            "3580978602f309c3554508dd85d4fe09b73a7e0d80d7f9e63258f5b72c390c69",
            "e8d6e7c5d264507e40e58a655779059d616b20d7441ea22047d829eb3931989c",
        ),
        "repvit_m0_9.dist_300e_in1k@1": ("89440fd4da9cadffbf80c36b7aef1c3e4aefa133348e3d93f348112f8eff75f9",),
        "repvit_m0_9.dist_450e_in1k@1": ("c2dd32622df856ea7a68d6b241c1623f0e6fbec8acde381a3519cb5a5463e9cf",),
        "repvit_m1_0.dist_300e_in1k@1": ("792cf8a2e2651a1584bb5f23b9e38c3bfdf38da0dd2ecc6f0bdffa858356daa0",),
        "repvit_m1_0.dist_450e_in1k@1": ("9350ed15b205ec9d4ebcde95333e8a9ad2ddda26510a358b57b81fd8a8fde055",),
        "repvit_m1_1.dist_300e_in1k@1": ("0c1a155cef8febda765b17e27a6a8d5c201281bf8247700f9aa311cbaa5f47fb",),
        "repvit_m1_1.dist_450e_in1k@1": ("071d227f69657c02d1bee8ae3317772ce7f9540af6f7865bf27e3f051e2cd160",),
        "repvit_m1_5.dist_300e_in1k@1": ("1df0cc52b089c5e3c2d6566eadcba0f508328a683f54b9170a55560f5ebe8ff0",),
        "repvit_m1_5.dist_450e_in1k@1": ("222d8399b87bc23e6b57557284d9660e09ca9ec950b840a3147f865b6175838f",),
        "repvit_m2_3.dist_300e_in1k@1": ("6fb7b94f16070547b1c6941873530093858edeef72cde0ce91f26e523501eff0",),
        "repvit_m2_3.dist_450e_in1k@1": ("14ae2ea276682bb33dfa8313abdca16ac8f8ee7cb76e95f938c431f39afd8d6f",),
        "shvit_s1.in1k@1": ("ba604812c7952d9b9c90fc0790651bfc669df573ca3d3bfdbdaec619a3986fad",),
        "shvit_s2.in1k@1": ("7a8861fe040a552ce75cf8d2dd7c443a69d51c56e8e5cc5d1219aa50677d0cee",),
        "shvit_s3.in1k@1": ("1d34510f19259c4ea7840e63fa4ed69d0160478c310eeb8bbd092c4e38ca41f1",),
        "starnet_s1.in1k@1": ("314e10df155cf83fc10ba60a936139c99dd21398a3ac44ab9d80933c402aaccd",),
        "starnet_s2.in1k@1": ("dc73c27d1b714e2642fa78343a31f1d98e2013bd26d598b916394bfc0ea15999",),
        "starnet_s3.in1k@1": ("7fbdee07ac6b324626b0998361fc194b565529beec8fe61bc0b1039954af0cec",),
        "starnet_s4.in1k@1": ("6d75002d5e77457c6a2fb5cbfe6d32f3504fbe8085792e8b701448a246b65911",),
        "swin_base_patch4_window7_224.ms_in22k_ft_in1k@1": (
            "c5d8c5ec47726ea2f4fd2b60954972ffe9d765f2c166812ffc2b1d61eef02cb8",
        ),
    },
)
_register_classifiers(
    ("timm", "1.0.30"),
    _FVM_CONV_ONLY,
    (*_CLASSIFIER_SIZES, (384, 384)),
    {
        "tiny_vit_21m_384.dist_in22k_ft_in1k@1": ("db553e0da53f9d97d1415b0d541cee1057954d4e17f279357d5e695ef55c2ed9",),
    },
)
_register_classifiers(
    ("timm", "1.0.30"),
    _FVM_CONV_ONLY,
    _CLASSIFIER_SIZES,
    {
        "tiny_vit_11m_224.dist_in22k_ft_in1k@1": ("b08354fdef9d217fc07df517162c1ae6f473e091c48b9575dc339e0bd538b1b6",),
        "tiny_vit_21m_224.dist_in22k_ft_in1k@1": ("e223acf2362cd6fc07f796cb54b103334626f3f6c8fe3765f242448b4d4d9301",),
        "tiny_vit_5m_224.dist_in22k_ft_in1k@1": ("6887cbcb87b340515b477b1582bdada6a7cafff15720dd1a9c102b3aaa579c82",),
    },
)
_register_classifiers(
    ("timm", "1.0.30"),
    _FVM_RESIZE_KERNELS,
    _CLASSIFIER_SIZES,
    {
        "vit_base_patch16_224.augreg2_in21k_ft_in1k@1": (
            "32aa17d6e17b43500f531d5f6dc9bc93e56ed8841b8a75682e1bb295d722405b",
        ),
    },
)
_register_classifiers(
    ("torchvision", "0.29.1+cu130"),
    _FVM_KERNELS,
    (*_CLASSIFIER_SIZES, (299, 299)),
    {
        "inception_v3.tv_in1k@1": ("0cc3c7bd75056d25e46cba549dc184522069b81e9787eff6df84f397bd52a5ef",),
    },
)
_register_classifiers(
    ("torchvision", "0.29.1+cu130"),
    _FVM_KERNELS,
    (*_CLASSIFIER_SIZES, (380, 380)),
    {
        "efficientnet_b4.tv_in1k@1": ("23ab8bcd5bdbef61a7a43b91adcad81f622fd7f36fb4935a569828d77888c44e",),
    },
)
_register_classifiers(
    ("torchvision", "0.29.1+cu130"),
    _FVM_KERNELS,
    (*_CLASSIFIER_SIZES, (384, 384)),
    {
        "efficientnet_v2_s.tv_in1k@1": ("dd5fe13b1d60ec15317ccc8ca158186e134d3366c3dde9cb9a4e301f2dc66c74",),
    },
)
_register_classifiers(
    ("torchvision", "0.29.1+cu130"),
    _FVM_KERNELS,
    _CLASSIFIER_SIZES,
    {
        "densenet121.tv_in1k@1": ("a639ec97d7c33b07ae66f0b5fb7d0192f95a3b11b7576c66c0126c2a727c4395",),
        "efficientnet_b0.tv_in1k@1": ("7f5810bc96def8f7552d5b7e68d53c4786f81167d28291b21c0d90e1fca14934",),
        "mobilenet_v3_large.tv2_in1k@1": ("5c1a416349c4cf298f2a6a5e2600ed0ee55e604713578f5e74e6bc8bcaef7997",),
        "regnety_160.tv2_in1k@1": ("3e4a00f98762869a435ac7ad78bdb65a43e6b1e7724e7204565c05154e940e52",),
        "squeezenet1_1.tv_in1k@1": ("b8a52dc049b60e4b6ab68ad0df457362afab8b6304b2febdc1650a5dab4d7e7b",),
    },
)
_register_classifiers(
    ("torchvision", "0.29.1+cu130"),
    _FVM_RESIZE_KERNELS,
    _CLASSIFIER_SIZES,
    {
        "mobilenet_v2.tv2_in1k@1": ("7ebf99e03e254b273379b23edca7ec0da9f48273b23a332b93c1c99d49e86e8f",),
        "resnet152.tv2_in1k@1": ("f82ba2614b9f35a7e1b8a26c229c30845634c5921dbc66621c5a1a524f926e44",),
        "resnet50.tv2_in1k@1": ("11ad3fa62ca79e40addfd354a8ec4b7c75143b3038b8d2a807fbc68deab379ca",),
    },
)


# Portable classifiers. All seven layouts passed on all three _IMAGE_HOSTS, including capture.
# Selection SHA-256 26d65417538c1bfe615792a2b1fdeb029eed54fec30c2ae38b2ebc0fe5442f27
def _register_portable_classifiers(
    provider: tuple[str, str],
    half: tuple[tuple[int, int], ...],
    single: tuple[tuple[int, int], ...],
    checkpoints: dict[str, tuple[str, ...]],
) -> None:
    for ref, digests in checkpoints.items():
        profiles = _profiles(((), digests), *_IMAGE_HOSTS)
        for profile in profiles:
            PROFILE_BUILDERS[ref, profile] = provider
        for dtype, sizes in (("float16", half), ("float32", single)):
            for layout in (*_CLASSIFIER_LAYOUTS, *_HOST_RGB):
                for size in sizes:
                    APPROVED[ref, "portable", dtype, layout, size] = profiles


_register_portable_classifiers(
    ("timm", "1.0.30"),
    _CLASSIFIER_SIZES,
    ((224, 224), (480, 640), (720, 1280)),
    {
        "hgnetv2_b4.ssld_stage2_ft_in1k@1": ("8d05f750c5301cd5c7d5139ae2417d13711da2c6ab067653579848bf31dcbeba",),
    },
)
_register_portable_classifiers(
    ("timm", "1.0.30"),
    _CLASSIFIER_SIZES,
    _CLASSIFIER_SIZES,
    {
        "efficientvit_b2.r288_in1k@1": ("f5726851b5c55fab49f8302a79c3a898814e11bc20df76cc23cab28ae15c7328",),
    },
)
_register_portable_classifiers(
    ("torchvision", "0.29.1+cu130"),
    _CLASSIFIER_SIZES,
    (),
    {
        "resnet50.tv2_in1k@1": ("11ad3fa62ca79e40addfd354a8ec4b7c75143b3038b8d2a807fbc68deab379ca",),
    },
)
_register_portable_classifiers(
    ("torchvision", "0.29.1+cu130"),
    _CLASSIFIER_SIZES,
    _CLASSIFIER_SIZES,
    {
        "efficientnet_b0.tv_in1k@1": ("7f5810bc96def8f7552d5b7e68d53c4786f81167d28291b21c0d90e1fca14934",),
        "mobilenet_v2.tv2_in1k@1": ("7ebf99e03e254b273379b23edca7ec0da9f48273b23a332b93c1c99d49e86e8f",),
    },
)


# Jetson Orin Nano Super 8 GB (25 W, clocks pinned), torch 2.11, measured with tools/graph_profile_device.py: each
# entry replays bit-identical outputs and is at least 5 % faster than eager. Comments: eager -> graph ms, peak reserved.
_TORCH_211_ORIN: _HostRuntime = ("2.11.0", "Orin", "native", None, None, None, None, 6)
_ORIN_NANO: dict[MeasuredKey, tuple[_Profile, ...]] = {
    # alexnet.tv_in1k 224x224 (12-13): 3.804 -> 3.331 ms (1.14x), peak reserved 306 -> 186 MiB.
    ("alexnet.tv_in1k@1", "kernels", "float16", "f32-bchw-contiguous", (224, 224)): _profiles(
        (
            (
                "cudnn_hacc@cudnn90300",
                "fvm_conv@ceb960b5dd29:sm_87",
                "fvm_extra@f4ed85605d3f:sm_87",
                "fvm_mb@055dee27c530:sm_87",
                "fvm_r3@f82678bf82e5:sm_87",
            ),
            ("7be5be791159472b1fbf3c69796f7cb30dca7ad8466c2df70058c37116cdee02",),
        ),
        _TORCH_211_ORIN,
    ),
    # anycalib-pinhole 1080x1920 (12-13): 223.980 -> 128.109 ms (1.75x), peak reserved 736 -> 776 MiB.
    ("anycalib-pinhole@1", "kernels", "float16", "f32-bchw-contiguous", (1080, 1920)): _profiles(
        (
            ("cudnn_hacc@cudnn90300", "dpt_fused@ce53793027e8:sm_87", "fastbb@5b37161647d8:sm_87"),
            ("e73b174563bcb90dc9a0e348ee64fbb898901d2a1786623e62fc0e3b176a1a38",),
        ),
        _TORCH_211_ORIN,
    ),
    # bisenet-face-parsing 512x512 (12-12): 16.017 -> 14.030 ms (1.14x), peak reserved 90 -> 114 MiB.
    ("bisenet-face-parsing@1", "kernels", "float16", "f32-bchw-contiguous", (512, 512)): _profiles(
        (
            ("cudnn_hacc@cudnn90300", "cutlass_conv@954ef2492f4c:sm_87", "igev@c667aeac5bd3:sm_87"),
            ("468e13ca13a9b43cc0881a9f99083a430e9c0a38abd935431d1c28ee94b26567",),
        ),
        _TORCH_211_ORIN,
    ),
    # bisenet-face-parsing 480x640 (12-12): 16.881 -> 15.072 ms (1.12x), peak reserved 92 -> 114 MiB.
    ("bisenet-face-parsing@1", "kernels", "float16", "f32-bchw-contiguous", (480, 640)): _profiles(
        (
            ("cudnn_hacc@cudnn90300", "cutlass_conv@954ef2492f4c:sm_87", "igev@c667aeac5bd3:sm_87"),
            ("468e13ca13a9b43cc0881a9f99083a430e9c0a38abd935431d1c28ee94b26567",),
        ),
        _TORCH_211_ORIN,
    ),
    # bisenet-face-parsing 720x1280 (12-12): 18.161 -> 16.992 ms (1.07x), peak reserved 142 -> 152 MiB.
    ("bisenet-face-parsing@1", "kernels", "float16", "f32-bchw-contiguous", (720, 1280)): _profiles(
        (
            ("cudnn_hacc@cudnn90300", "cutlass_conv@954ef2492f4c:sm_87", "igev@c667aeac5bd3:sm_87"),
            ("468e13ca13a9b43cc0881a9f99083a430e9c0a38abd935431d1c28ee94b26567",),
        ),
        _TORCH_211_ORIN,
    ),
    # c-radio-v3-b 224x224 (12-13): 15.415 -> 8.436 ms (1.83x), peak reserved 256 -> 234 MiB.
    ("c-radio-v3-b@1", "kernels", "float16", "f32-bchw-contiguous", (224, 224)): _profiles(
        (
            (
                "cudnn_hacc@cudnn90300",
                "fastbb@5b37161647d8:sm_87",
                "flash80@a3e82fa84b89:sm_87",
                "fvm_conv@ceb960b5dd29:sm_87",
                "fvm_extra@f4ed85605d3f:sm_87",
                "fvm_mb@055dee27c530:sm_87",
                "fvm_r3@f82678bf82e5:sm_87",
            ),
            ("27881c65f10ab2a16d4b2bda2d6f52ddc8410b0980837fc96914e72a7d190b9b",),
        ),
        _TORCH_211_ORIN,
    ),
    # clip-b16-laion2b 224x224 (12-18): 17.567 -> 8.088 ms (2.17x, bit-identical), peak reserved 208 -> 214 MiB.
    ("clip-b16-laion2b@1", "kernels", "float16", "f32-bchw-contiguous", (224, 224)): _profiles(
        (
            (
                "cudnn_hacc@cudnn90300",
                "fvm_conv@ceb960b5dd29:sm_87",
                "fvm_extra@f4ed85605d3f:sm_87",
                "fvm_mb@055dee27c530:sm_87",
                "fvm_r3@f82678bf82e5:sm_87",
                "torch_ln@3b6bb6d1c902:sm_87",
            ),
            ("35fcf20089626ce1534aa3d4d8d97a02ca79e171a1735d0c8d58e150eded9ad5",),
        ),
        _TORCH_211_ORIN,
    ),
    # siglip2-b16-512 224x224 (12-18): 19.352 -> 8.407 ms (2.30x, bit-identical), peak reserved 208 -> 234 MiB.
    ("siglip2-b16-512@1", "kernels", "float16", "f32-bchw-contiguous", (224, 224)): _profiles(
        (
            (
                "cudnn_hacc@cudnn90300",
                "fvm_conv@ceb960b5dd29:sm_87",
                "fvm_extra@f4ed85605d3f:sm_87",
                "fvm_mb@055dee27c530:sm_87",
                "fvm_r3@f82678bf82e5:sm_87",
                "torch_ln@3b6bb6d1c902:sm_87",
            ),
            ("dc3df9f40f64583d3f037fd8f08bf55768f520f3ee7db954d965f55f8b2ac7a2",),
        ),
        _TORCH_211_ORIN,
    ),
    # pe-core-s16-384 224x224 (12-18): 20.052 -> 4.539 ms (4.42x, bit-identical), peak reserved 64 -> 90 MiB.
    ("pe-core-s16-384@1", "kernels", "float16", "f32-bchw-contiguous", (224, 224)): _profiles(
        (
            (
                "cudnn_hacc@cudnn90300",
                "fvm_conv@ceb960b5dd29:sm_87",
                "fvm_extra@f4ed85605d3f:sm_87",
                "fvm_mb@055dee27c530:sm_87",
                "fvm_r3@f82678bf82e5:sm_87",
            ),
            ("b07ccd4489dcef7e1d2f3878a8232eb2457ba5b2d2086bd1512def4644cbfdda",),
        ),
        _TORCH_211_ORIN,
    ),
    # dinov2-vitb14 224x224 (12-18): 14.825 -> 10.657 ms (1.39x, bit-identical), peak reserved 206 -> 232 MiB.
    ("dinov2-vitb14@1", "kernels", "float16", "f32-bchw-contiguous", (224, 224)): _profiles(
        (
            (
                "dpt_fused@ce53793027e8:sm_87",
                "fastbb@5b37161647d8:sm_87",
                "torch_ln@3b6bb6d1c902:sm_87",
                "vit_gemm@c005aed69b5e:sm_87",
            ),
            ("0b8b82f85de91b424aded121c7e1dcc2b7bc6d0adeea651bf73a13307fad8c73",),
        ),
        _TORCH_211_ORIN,
    ),
    # rtmo-m 1080x1920 (12-18): 37.146 -> 35.152 ms (1.06x, bit-identical), peak reserved 174 -> 204 MiB.
    ("rtmo-m@1", "kernels", "float16", "pose-image", (("f32-chw-contiguous", (3, 1080, 1920)),)): _profiles(
        (
            (
                "box_nms@c6e28a71bde1:sm_87",
                "cudnn_hacc@cudnn90300",
                "fvm_conv@ceb960b5dd29:sm_87",
                "fvm_extra@f4ed85605d3f:sm_87",
                "fvm_mb@055dee27c530:sm_87",
                "fvm_r3@f82678bf82e5:sm_87",
                "pose_warp@8600cdf7168e:sm_87",
            ),
            ("39e78cc4afed7d1dd31ea73ee04842f7d8f8e695d900d41b90746e94728a01c3",),
        ),
        _TORCH_211_ORIN,
    ),
    # siglip2-l16-256 224x224 (12-18, random wts): 32.755 -> 22.604 ms (1.45x, identical), 648 -> 676 MiB.
    ("siglip2-l16-256@1", "kernels", "float16", "f32-bchw-contiguous", (224, 224)): _profiles(
        (
            (
                "cudnn_hacc@cudnn90300",
                "fvm_conv@ceb960b5dd29:sm_87",
                "fvm_extra@f4ed85605d3f:sm_87",
                "fvm_mb@055dee27c530:sm_87",
                "fvm_r3@f82678bf82e5:sm_87",
                "torch_ln@3b6bb6d1c902:sm_87",
            ),
            ("ffe422ca7824ec263dc6bac74806f3bb458a18ff6258eb7d01b918a4dc11907b",),
        ),
        _TORCH_211_ORIN,
    ),
    # siglip2-l16-512 224x224 (12-18, random wts): 31.570 -> 22.473 ms (1.40x, identical), 648 -> 674 MiB.
    ("siglip2-l16-512@1", "kernels", "float16", "f32-bchw-contiguous", (224, 224)): _profiles(
        (
            (
                "cudnn_hacc@cudnn90300",
                "fvm_conv@ceb960b5dd29:sm_87",
                "fvm_extra@f4ed85605d3f:sm_87",
                "fvm_mb@055dee27c530:sm_87",
                "fvm_r3@f82678bf82e5:sm_87",
                "torch_ln@3b6bb6d1c902:sm_87",
            ),
            ("d4176258770229ff56e6ec4235111b3238a470bc6f73e0b4d5d9a05857f0d192",),
        ),
        _TORCH_211_ORIN,
    ),
    # siglip2-so400m16-512 224x224 (12-18, random wts): 35.664 -> 32.625 ms (1.09x, identical), 868 -> 896 MiB.
    ("siglip2-so400m16-512@1", "kernels", "float16", "f32-bchw-contiguous", (224, 224)): _profiles(
        (
            (
                "cudnn_hacc@cudnn90300",
                "fvm_conv@ceb960b5dd29:sm_87",
                "fvm_extra@f4ed85605d3f:sm_87",
                "fvm_mb@055dee27c530:sm_87",
                "fvm_r3@f82678bf82e5:sm_87",
                "torch_ln@3b6bb6d1c902:sm_87",
            ),
            ("8e937c5c827ae7a5b79cadf66524f7eaa9ffeb8562364f5dd9a7db6874d643bc",),
        ),
        _TORCH_211_ORIN,
    ),
    # siglip2-so400m16-256 224x224 (12-18, random wts): 37.459 -> 32.881 ms (1.14x, identical), 870 -> 896 MiB.
    ("siglip2-so400m16-256@1", "kernels", "float16", "f32-bchw-contiguous", (224, 224)): _profiles(
        (
            (
                "cudnn_hacc@cudnn90300",
                "fvm_conv@ceb960b5dd29:sm_87",
                "fvm_extra@f4ed85605d3f:sm_87",
                "fvm_mb@055dee27c530:sm_87",
                "fvm_r3@f82678bf82e5:sm_87",
                "torch_ln@3b6bb6d1c902:sm_87",
            ),
            ("68c976f5691fd6a20187da6b3c6132601dba52242c349acf8534c64b99ab2b96",),
        ),
        _TORCH_211_ORIN,
    ),
    # c-radio-v3-l 224x224 (12-18, random wts): 28.207 -> 22.684 ms (1.24x, identical), 708 -> 672 MiB.
    ("c-radio-v3-l@1", "kernels", "float16", "f32-bchw-contiguous", (224, 224)): _profiles(
        (
            (
                "cudnn_hacc@cudnn90300",
                "fastbb@5b37161647d8:sm_87",
                "flash80@a3e82fa84b89:sm_87",
                "fvm_conv@ceb960b5dd29:sm_87",
                "fvm_extra@f4ed85605d3f:sm_87",
                "fvm_mb@055dee27c530:sm_87",
                "fvm_r3@f82678bf82e5:sm_87",
            ),
            ("2aedceebd3f8bd04a55bb23977dccf9d539724d715461f74db10c2a9b800e1a1",),
        ),
        _TORCH_211_ORIN,
    ),
    # lvface-s 480x640 (12-18, random wts): 16.526 -> 5.723 ms (2.89x, identical), 184 -> 208 MiB.
    ("lvface-s@1", "kernels", "float16", "f32-bchw-contiguous", (480, 640)): _profiles(
        (
            ("fvm_conv@ceb960b5dd29:sm_87",),
            ("6c62c43bde1ac646a90134105c562607ac8d6ab57e00414f5a5defa1558310a8",),
        ),
        _TORCH_211_ORIN,
    ),
    # dinov2-vitb14-reg 224x224 (12-18, random wts): 15.562 -> 10.855 ms (1.43x, identical), 206 -> 232 MiB.
    ("dinov2-vitb14-reg@1", "kernels", "float16", "f32-bchw-contiguous", (224, 224)): _profiles(
        (
            (
                "dpt_fused@ce53793027e8:sm_87",
                "fastbb@5b37161647d8:sm_87",
                "torch_ln@3b6bb6d1c902:sm_87",
                "vit_gemm@c005aed69b5e:sm_87",
            ),
            ("73182a088cf94833c94b1666d1c99e02fe87e2007bff57b564fb6206e25dba71",),
        ),
        _TORCH_211_ORIN,
    ),
    # lw-detr-medium-coco 800x1344 (12-18, random wts): 42.831 -> 28.290 ms (1.51x, identical), 120 -> 144 MiB.
    ("lw-detr-medium-coco@1", "kernels", "float16", "u8-chw-rgb-planar", (800, 1344)): _profiles(
        (
            (
                "cudnn_hacc@cudnn90300",
                "torch_ln@3b6bb6d1c902:sm_87",
            ),
            (
                "d04681b8a578091d2e6a0087e5aa5dd6ec3e08b39927c1bc4515df2c00b502f3",
                "1707a8b1112d469f8edea743604f9ee4c6c8a3d13be1f54e5853e07cce61e16c",
            ),
        ),
        _TORCH_211_ORIN,
    ),
    # lw-detr-large-coco 800x1344 (12-18, random wts): 49.994 -> 44.124 ms (1.13x, identical), reserved 206 -> 238 MiB.
    ("lw-detr-large-coco@1", "kernels", "float16", "u8-chw-rgb-planar", (800, 1344)): _profiles(
        (
            (
                "cudnn_hacc@cudnn90300",
                "torch_ln@3b6bb6d1c902:sm_87",
            ),
            (
                "4ce0d981459da716bc4b883a5d5d7dab437396c40f2d57722af20fa1edc09351",
                "c9d4a1066e29df42e9bbe81cdaf0cd877c0d500e90c50d5cfbbf606f23f4ac5c",
            ),
        ),
        _TORCH_211_ORIN,
    ),
    # lvface-l 480x640 (12-18, random wts): 30.394 -> 15.453 ms (1.97x, identical), reserved 530 -> 554 MiB.
    ("lvface-l@1", "kernels", "float16", "f32-bchw-contiguous", (480, 640)): _profiles(
        (
            ("fvm_conv@ceb960b5dd29:sm_87",),
            ("00bb4e6a5314065b736ebb4f82293064d3dbcc4253f178a54c2b09b9c1ec6905",),
        ),
        _TORCH_211_ORIN,
    ),
    # davit_small.msft_in1k 224x224 (12-18, random wts): 48.006 -> 10.445 ms (4.60x, identical), 232 -> 292 MiB.
    ("davit_small.msft_in1k@1", "kernels", "float16", "f32-bchw-contiguous", (224, 224)): _profiles(
        (
            (
                "cudnn_hacc@cudnn90300",
                "fvm_conv@ceb960b5dd29:sm_87",
                "fvm_extra@f4ed85605d3f:sm_87",
                "fvm_mb@055dee27c530:sm_87",
                "fvm_r3@f82678bf82e5:sm_87",
            ),
            ("cef0f04c734989efdb4a76aef07a4cea8a968cdf74059d8bc15f38b74df25e8f",),
        ),
        _TORCH_211_ORIN,
    ),
    # clip-l14-336-openai 224x224 (12-18, random wts): 32.194 -> 28.942 ms (1.11x, identical), reserved 646 -> 670 MiB.
    ("clip-l14-336-openai@1", "kernels", "float16", "f32-bchw-contiguous", (224, 224)): _profiles(
        (
            (
                "cudnn_hacc@cudnn90300",
                "fvm_conv@ceb960b5dd29:sm_87",
                "fvm_extra@f4ed85605d3f:sm_87",
                "fvm_mb@055dee27c530:sm_87",
                "fvm_r3@f82678bf82e5:sm_87",
                "torch_ln@3b6bb6d1c902:sm_87",
            ),
            ("18012c7809644a2614981b737de7a550d2bd244751678dad1eaaaffad0c4930a",),
        ),
        _TORCH_211_ORIN,
    ),
    # coatnet_2_rw_224.sw_in12k_ft_in1k 224x224 (12-18): 42.000 -> 18.492 ms (2.27x, identical), 262 -> 380 MiB.
    ("coatnet_2_rw_224.sw_in12k_ft_in1k@1", "kernels", "float16", "f32-bchw-contiguous", (224, 224)): _profiles(
        (
            (
                "cudnn_hacc@cudnn90300",
                "fvm_conv@ceb960b5dd29:sm_87",
                "fvm_extra@f4ed85605d3f:sm_87",
                "fvm_mb@055dee27c530:sm_87",
                "fvm_r3@f82678bf82e5:sm_87",
            ),
            ("0a7274e508fc2f2a778ca7abfeadc31544b61424dd1c02624406747ce6caca15",),
        ),
        _TORCH_211_ORIN,
    ),
    # davit_base.msft_in1k 224x224 (12-18): 47.233 -> 13.105 ms (3.60x, identical), reserved 286 -> 358 MiB.
    ("davit_base.msft_in1k@1", "kernels", "float16", "f32-bchw-contiguous", (224, 224)): _profiles(
        (
            (
                "cudnn_hacc@cudnn90300",
                "fvm_conv@ceb960b5dd29:sm_87",
                "fvm_extra@f4ed85605d3f:sm_87",
                "fvm_mb@055dee27c530:sm_87",
                "fvm_r3@f82678bf82e5:sm_87",
            ),
            ("cd12f8bd194e17d9e7faa4d34a7634a185b2f2d20f8cdf543a2b83831a43ed84",),
        ),
        _TORCH_211_ORIN,
    ),
    # resnet50.tv2_in1k 224x224 (12-18, random wts): 8.222 -> 3.898 ms (2.11x, identical), reserved 78 -> 134 MiB.
    ("resnet50.tv2_in1k@1", "kernels", "float16", "f32-bchw-contiguous", (224, 224)): _profiles(
        (
            (
                "cudnn_hacc@cudnn90300",
                "fvm_conv@ceb960b5dd29:sm_87",
                "fvm_extra@f4ed85605d3f:sm_87",
                "fvm_mb@055dee27c530:sm_87",
                "fvm_r3@f82678bf82e5:sm_87",
            ),
            ("11ad3fa62ca79e40addfd354a8ec4b7c75143b3038b8d2a807fbc68deab379ca",),
        ),
        _TORCH_211_ORIN,
    ),
    # dinov3-convnext-tiny 224x224 (12-18, random wts): 8.703 -> 6.224 ms (1.40x, identical), reserved 92 -> 114 MiB.
    ("dinov3-convnext-tiny@1", "kernels", "float16", "f32-bchw-contiguous", (224, 224)): _profiles(
        (
            (
                "fs@4d5e5a1be799:sm_87",
                "fvm_conv@ceb960b5dd29:sm_87",
                "fvm_seg@58079d9f4f49:sm_87",
            ),
            ("bd30a9459d6149564ef53af6e8a1999980953b009b94cde836ac1bac4d339cb2",),
        ),
        _TORCH_211_ORIN,
    ),
    # convnext_tiny.fb_in22k_ft_in1k_384 224x224 (12-18, random wts): 12.226 -> 10.839 ms (1.13x), 110 -> 114 MiB.
    ("convnext_tiny.fb_in22k_ft_in1k_384@1", "kernels", "float16", "f32-bchw-contiguous", (224, 224)): _profiles(
        (
            (
                "fs@4d5e5a1be799:sm_87",
                "fvm_conv@ceb960b5dd29:sm_87",
                "fvm_seg@58079d9f4f49:sm_87",
            ),
            ("a5cbe10cfa2e90ec787a082253033ac0a61de0264b68210815a988e53a1a5d7c",),
        ),
        _TORCH_211_ORIN,
    ),
    # convnext_tiny.fb_in22k_ft_in1k 224x224 (12-18, random wts): 11.615 -> 5.695 ms (2.04x, identical), 90 -> 116 MiB.
    ("convnext_tiny.fb_in22k_ft_in1k@1", "kernels", "float16", "f32-bchw-contiguous", (224, 224)): _profiles(
        (
            (
                "fs@4d5e5a1be799:sm_87",
                "fvm_conv@ceb960b5dd29:sm_87",
                "fvm_seg@58079d9f4f49:sm_87",
            ),
            ("77b619e187de71bce58721689da0c009e84cc20677293d7d43105307e34d868a",),
        ),
        _TORCH_211_ORIN,
    ),
    # dinov3-vitb16 224x224 (12-18, random wts): 12.358 -> 7.495 ms (1.65x, identical), reserved 208 -> 212 MiB.
    ("dinov3-vitb16@1", "kernels", "float16", "f32-bchw-contiguous", (224, 224)): _profiles(
        (
            (
                "dpt_fused@ce53793027e8:sm_87",
                "fastbb@5b37161647d8:sm_87",
                "vit_gemm@c005aed69b5e:sm_87",
            ),
            ("9a21ac3df0c63839d62612dda6f454d816c25611cc7a52966ed5a5a94921dc8b",),
        ),
        _TORCH_211_ORIN,
    ),
    # dinov3-vits16 224x224 (12-18, random wts): 12.787 -> 4.042 ms (3.16x, identical), reserved 60 -> 62 MiB.
    ("dinov3-vits16@1", "kernels", "float16", "f32-bchw-contiguous", (224, 224)): _profiles(
        (
            (
                "dpt_fused@ce53793027e8:sm_87",
                "fastbb@5b37161647d8:sm_87",
                "vit_gemm@c005aed69b5e:sm_87",
            ),
            ("4610ad75edef83e75afdebf162d148dc628045ea6cbb83d67d4708c709c4f91d",),
        ),
        _TORCH_211_ORIN,
    ),
    # clip-b16-openai-text 480x640 (12-18, random wts): 14.447 -> 9.108 ms (1.59x, identical), reserved 362 -> 386 MiB.
    ("clip-b16-openai-text@1", "kernels", "float16", "f32-bchw-contiguous", (480, 640)): _profiles(
        (
            ("fvm_conv@ceb960b5dd29:sm_87",),
            (
                "eaf1c9089a8553c913d27ea66407f8bfc2be9989c80c9f331ddb3d63d4c5e8ad",
                "ec89c7b09c749a60aae3c9cd910516f24b58214a7df060b48962d14c469cfbf0",
                "3f0c4f7d2086b61b38487075278ea9ed04edb53a03cbb045b86c27190fa8fb69",
                "9fd691f7c8039210e0fced15865466c65820d09b63988b0174bfe25de299051a",
            ),
        ),
        _TORCH_211_ORIN,
    ),
    # dinov3-convnext-base 224x224 (12-18, random wts): 17.857 -> 10.956 ms (1.63x, identical), reserved 198 -> 220 MiB.
    ("dinov3-convnext-base@1", "kernels", "float16", "f32-bchw-contiguous", (224, 224)): _profiles(
        (
            (
                "fs@4d5e5a1be799:sm_87",
                "fvm_conv@ceb960b5dd29:sm_87",
                "fvm_seg@58079d9f4f49:sm_87",
            ),
            ("ec90bd798b5fc5b8e30443796a6c24a7a73e28ad85c6c0ceda78b1d249a694cc",),
        ),
        _TORCH_211_ORIN,
    ),
    # dinov3-convnext-small 224x224 (12-18, random wts): 14.945 -> 10.549 ms (1.42x, identical), 134 -> 156 MiB.
    ("dinov3-convnext-small@1", "kernels", "float16", "f32-bchw-contiguous", (224, 224)): _profiles(
        (
            (
                "fs@4d5e5a1be799:sm_87",
                "fvm_conv@ceb960b5dd29:sm_87",
                "fvm_seg@58079d9f4f49:sm_87",
            ),
            ("8182492b73345ceb449ed6be0de486d778a73afb273ba2684de785a71ef1da9d",),
        ),
        _TORCH_211_ORIN,
    ),
    # hgnetv2_b5.ssld_stage2_ft_in1k 224x224 (12-18, random wts): 20.419 -> 6.005 ms (3.40x, identical), 124 -> 184 MiB.
    ("hgnetv2_b5.ssld_stage2_ft_in1k@1", "kernels", "float16", "f32-bchw-contiguous", (224, 224)): _profiles(
        (
            (
                "cudnn_hacc@cudnn90300",
                "fvm_conv@ceb960b5dd29:sm_87",
                "fvm_extra@f4ed85605d3f:sm_87",
                "fvm_mb@055dee27c530:sm_87",
                "fvm_r3@f82678bf82e5:sm_87",
            ),
            ("839782a6a43c68f93821ebed03795fb3d38989a208acd1011e7e61dceb9d2693",),
        ),
        _TORCH_211_ORIN,
    ),
    # convnext_base.fb_in22k 224x224 (12-18): 22.492 -> 10.504 ms (2.14x, identical), reserved 198 -> 220 MiB.
    ("convnext_base.fb_in22k@1", "kernels", "float16", "f32-bchw-contiguous", (224, 224)): _profiles(
        (
            (
                "fs@4d5e5a1be799:sm_87",
                "fvm_conv@ceb960b5dd29:sm_87",
                "fvm_seg@58079d9f4f49:sm_87",
            ),
            ("0f09df05894c7fd1e78569daaae9e839a7b3bc5666587a08ba1d8e8cea63a8a4",),
        ),
        _TORCH_211_ORIN,
    ),
    # pe-spatial-b16-512 224x224 (12-18): 17.923 -> 8.699 ms (2.06x, identical), reserved 208 -> 234 MiB.
    ("pe-spatial-b16-512@1", "kernels", "float16", "f32-bchw-contiguous", (224, 224)): _profiles(
        (
            (
                "cudnn_hacc@cudnn90300",
                "fvm_conv@ceb960b5dd29:sm_87",
                "fvm_extra@f4ed85605d3f:sm_87",
                "fvm_mb@055dee27c530:sm_87",
                "fvm_r3@f82678bf82e5:sm_87",
            ),
            ("aa56bd9f500f5c5dc3ae1daf9c600c3cd1c347baaf92047ba5ed9db2d53778ab",),
        ),
        _TORCH_211_ORIN,
    ),
    # efficientformer_l3.snap_dist_in1k 224x224 (12-18, random wts): 20.477 -> 5.216 ms (3.93x), 120 -> 186 MiB.
    ("efficientformer_l3.snap_dist_in1k@1", "kernels", "float16", "f32-bchw-contiguous", (224, 224)): _profiles(
        (
            (
                "cudnn_hacc@cudnn90300",
                "fvm_conv@ceb960b5dd29:sm_87",
                "fvm_extra@f4ed85605d3f:sm_87",
                "fvm_mb@055dee27c530:sm_87",
                "fvm_r3@f82678bf82e5:sm_87",
            ),
            ("ab0c5bfd7c1863e6b7625a08615d0ea88b6acb978d30fdd0fbb24e2e12da3e2a",),
        ),
        _TORCH_211_ORIN,
    ),
    # lvface-b 480x640 (12-18, random wts): 28.719 -> 8.962 ms (3.20x, identical), reserved 250 -> 274 MiB.
    ("lvface-b@1", "kernels", "float16", "f32-bchw-contiguous", (480, 640)): _profiles(
        (
            ("fvm_conv@ceb960b5dd29:sm_87",),
            ("143ded01bf5794aafff91fcd1e3f3408bfbf6b890fc8482274f1c97a82fa7542",),
        ),
        _TORCH_211_ORIN,
    ),
    # resnet152.tv2_in1k 224x224 (12-18, random wts): 20.627 -> 7.694 ms (2.68x, identical), reserved 198 -> 234 MiB.
    ("resnet152.tv2_in1k@1", "kernels", "float16", "f32-bchw-contiguous", (224, 224)): _profiles(
        (
            (
                "cudnn_hacc@cudnn90300",
                "fvm_conv@ceb960b5dd29:sm_87",
                "fvm_extra@f4ed85605d3f:sm_87",
                "fvm_mb@055dee27c530:sm_87",
                "fvm_r3@f82678bf82e5:sm_87",
            ),
            ("f82ba2614b9f35a7e1b8a26c229c30845634c5921dbc66621c5a1a524f926e44",),
        ),
        _TORCH_211_ORIN,
    ),
    # convnext_small.fb_in22k_ft_in1k_384 224x224 (12-18, random wts): 20.424 -> 17.690 ms (1.15x), 152 -> 156 MiB.
    ("convnext_small.fb_in22k_ft_in1k_384@1", "kernels", "float16", "f32-bchw-contiguous", (224, 224)): _profiles(
        (
            (
                "fs@4d5e5a1be799:sm_87",
                "fvm_conv@ceb960b5dd29:sm_87",
                "fvm_seg@58079d9f4f49:sm_87",
            ),
            ("17e4aa3c6ba437a7ba160dc2792c86ec35a22d4a9d51443f0422e97e14f49097",),
        ),
        _TORCH_211_ORIN,
    ),
    # bioclip 224x224 (12-18): 17.000 -> 8.195 ms (2.07x, identical), reserved 208 -> 214 MiB.
    ("bioclip@1", "kernels", "float16", "f32-bchw-contiguous", (224, 224)): _profiles(
        (
            (
                "cudnn_hacc@cudnn90300",
                "fvm_conv@ceb960b5dd29:sm_87",
                "fvm_extra@f4ed85605d3f:sm_87",
                "fvm_mb@055dee27c530:sm_87",
                "fvm_r3@f82678bf82e5:sm_87",
                "torch_ln@3b6bb6d1c902:sm_87",
            ),
            ("e380384f0c30d425d8c6c40f24471f9dd497fbdfa734a89c461a94aee95f0ef4",),
        ),
        _TORCH_211_ORIN,
    ),
    # coatnet_0_rw_224.sw_in1k 224x224 (12-18, random wts): 21.127 -> 7.061 ms (2.99x, identical), 130 -> 190 MiB.
    ("coatnet_0_rw_224.sw_in1k@1", "kernels", "float16", "f32-bchw-contiguous", (224, 224)): _profiles(
        (
            (
                "cudnn_hacc@cudnn90300",
                "fvm_conv@ceb960b5dd29:sm_87",
                "fvm_extra@f4ed85605d3f:sm_87",
                "fvm_mb@055dee27c530:sm_87",
                "fvm_r3@f82678bf82e5:sm_87",
            ),
            ("efe01c8c139a4b0c360f508d10ae1217f7e3f3431fd85824438ed1110773366c",),
        ),
        _TORCH_211_ORIN,
    ),
    # convnext_small.fb_in22k_ft_in1k 224x224 (12-18, random wts): 21.470 -> 8.714 ms (2.46x), 132 -> 158 MiB.
    ("convnext_small.fb_in22k_ft_in1k@1", "kernels", "float16", "f32-bchw-contiguous", (224, 224)): _profiles(
        (
            (
                "fs@4d5e5a1be799:sm_87",
                "fvm_conv@ceb960b5dd29:sm_87",
                "fvm_seg@58079d9f4f49:sm_87",
            ),
            ("2457488bec2ffcb2061b9e3fdd63360114549615e3e35ef6dc5c5efe549cbbc9",),
        ),
        _TORCH_211_ORIN,
    ),
    # convnext_small.fb_in1k 224x224 (12-18, random wts): 20.684 -> 8.529 ms (2.43x, identical), 132 -> 158 MiB.
    ("convnext_small.fb_in1k@1", "kernels", "float16", "f32-bchw-contiguous", (224, 224)): _profiles(
        (
            (
                "fs@4d5e5a1be799:sm_87",
                "fvm_conv@ceb960b5dd29:sm_87",
                "fvm_seg@58079d9f4f49:sm_87",
            ),
            ("5ec5ed9e97fb835093aaf3e6c3fce406b160b367117b6a2b8c7b703386218d1b",),
        ),
        _TORCH_211_ORIN,
    ),
    # convnext_base.fb_in22k_ft_in1k 224x224 (12-18, random wts): 22.064 -> 10.806 ms (2.04x), 218 -> 222 MiB.
    ("convnext_base.fb_in22k_ft_in1k@1", "kernels", "float16", "f32-bchw-contiguous", (224, 224)): _profiles(
        (
            (
                "fs@4d5e5a1be799:sm_87",
                "fvm_conv@ceb960b5dd29:sm_87",
                "fvm_seg@58079d9f4f49:sm_87",
            ),
            ("4853efc8d5dd3ed9b0f888a9c601d7556373599f944f9ac79af8b8ec81aa7381",),
        ),
        _TORCH_211_ORIN,
    ),
    # convnext_large.fb_in22k_ft_in1k 224x224 (12-18): 21.824 -> 17.810 ms (1.23x, identical), reserved 444 -> 470 MiB.
    ("convnext_large.fb_in22k_ft_in1k@1", "kernels", "float16", "f32-bchw-contiguous", (224, 224)): _profiles(
        (
            (
                "fs@4d5e5a1be799:sm_87",
                "fvm_conv@ceb960b5dd29:sm_87",
                "fvm_seg@58079d9f4f49:sm_87",
            ),
            ("e70c6c68fbd2bc7a4151f6004553116f0787dd9c08162fcfced6064f9fe77cee",),
        ),
        _TORCH_211_ORIN,
    ),
    # convnext_small.fb_in22k 224x224 (12-18, random wts): 20.035 -> 8.346 ms (2.40x, identical), 132 -> 156 MiB.
    ("convnext_small.fb_in22k@1", "kernels", "float16", "f32-bchw-contiguous", (224, 224)): _profiles(
        (
            (
                "fs@4d5e5a1be799:sm_87",
                "fvm_conv@ceb960b5dd29:sm_87",
                "fvm_seg@58079d9f4f49:sm_87",
            ),
            ("73a192db2a11f1afd86556fcbcdf589dab94af7d4e5a0fe3d57f492bca5159e1",),
        ),
        _TORCH_211_ORIN,
    ),
    # dinov3-vitl16 224x224 (12-19, random wts): 24.265 -> 20.514 ms (1.18x, identical), reserved 648 -> 632 MiB.
    ("dinov3-vitl16@1", "kernels", "float16", "f32-bchw-contiguous", (224, 224)): _profiles(
        (
            (
                "dpt_fused@ce53793027e8:sm_87",
                "fastbb@5b37161647d8:sm_87",
                "vit_gemm@c005aed69b5e:sm_87",
            ),
            ("dcb2e45127cccbf1601e5f42fef165eea275c8e5213197e8dcf3f48822718179",),
        ),
        _TORCH_211_ORIN,
    ),
    # convnext_large.fb_in1k 224x224 (12-18): 20.496 -> 17.674 ms (1.16x, identical), reserved 444 -> 470 MiB.
    ("convnext_large.fb_in1k@1", "kernels", "float16", "f32-bchw-contiguous", (224, 224)): _profiles(
        (
            (
                "fs@4d5e5a1be799:sm_87",
                "fvm_conv@ceb960b5dd29:sm_87",
                "fvm_seg@58079d9f4f49:sm_87",
            ),
            ("657d0be988c24d14138f74805c34c69b5e493596a92dadbd3a63e7079ddbe28e",),
        ),
        _TORCH_211_ORIN,
    ),
    # focalnet_tiny_lrf.ms_in1k 224x224 (12-19, random wts): 29.450 -> 8.524 ms (3.45x, identical), 100 -> 154 MiB.
    ("focalnet_tiny_lrf.ms_in1k@1", "kernels", "float16", "f32-bchw-contiguous", (224, 224)): _profiles(
        (
            (
                "cudnn_hacc@cudnn90300",
                "fvm_conv@ceb960b5dd29:sm_87",
                "fvm_extra@f4ed85605d3f:sm_87",
                "fvm_mb@055dee27c530:sm_87",
                "fvm_r3@f82678bf82e5:sm_87",
            ),
            ("f5f73a0b0430482a825f5b035925eef88df92f3ffe6ae4a0e81e71cf504c0a53",),
        ),
        _TORCH_211_ORIN,
    ),
    # hgnetv2_b6.ssld_stage2_ft_in1k 224x224 (12-19, random wts): 25.491 -> 11.433 ms (2.23x), 284 -> 296 MiB.
    ("hgnetv2_b6.ssld_stage2_ft_in1k@1", "kernels", "float16", "f32-bchw-contiguous", (224, 224)): _profiles(
        (
            (
                "cudnn_hacc@cudnn90300",
                "fvm_conv@ceb960b5dd29:sm_87",
                "fvm_extra@f4ed85605d3f:sm_87",
                "fvm_mb@055dee27c530:sm_87",
                "fvm_r3@f82678bf82e5:sm_87",
            ),
            ("4febffb69be0dfa0773d15f1c800bdb51d220b9b6d1271ffe7567f815e68a745",),
        ),
        _TORCH_211_ORIN,
    ),
    # coatnet_rmlp_1_rw_224.sw_in1k 224x224 (12-19, random wts): 33.959 -> 11.016 ms (3.08x, identical), 174 -> 282 MiB.
    ("coatnet_rmlp_1_rw_224.sw_in1k@1", "kernels", "float16", "f32-bchw-contiguous", (224, 224)): _profiles(
        (
            (
                "cudnn_hacc@cudnn90300",
                "fvm_conv@ceb960b5dd29:sm_87",
                "fvm_extra@f4ed85605d3f:sm_87",
                "fvm_mb@055dee27c530:sm_87",
                "fvm_r3@f82678bf82e5:sm_87",
            ),
            ("22cca9389ecf8b34b9200ef924eb9d69aa3056b67b29d7aaa565da2f8fe94456",),
        ),
        _TORCH_211_ORIN,
    ),
    # coatnet_1_rw_224.sw_in1k 224x224 (12-19, random wts): 33.647 -> 11.722 ms (2.87x, identical), 174 -> 286 MiB.
    ("coatnet_1_rw_224.sw_in1k@1", "kernels", "float16", "f32-bchw-contiguous", (224, 224)): _profiles(
        (
            (
                "cudnn_hacc@cudnn90300",
                "fvm_conv@ceb960b5dd29:sm_87",
                "fvm_extra@f4ed85605d3f:sm_87",
                "fvm_mb@055dee27c530:sm_87",
                "fvm_r3@f82678bf82e5:sm_87",
            ),
            ("ef617b9c8bfdb3e054e42f9681ccb4023b7be33fb76e69e6388a4ae22b135fbc",),
        ),
        _TORCH_211_ORIN,
    ),
    # coatnet_rmlp_2_rw_224.sw_in1k 224x224 (12-19, random wts): 34.346 -> 14.804 ms (2.32x, identical), 272 -> 374 MiB.
    ("coatnet_rmlp_2_rw_224.sw_in1k@1", "kernels", "float16", "f32-bchw-contiguous", (224, 224)): _profiles(
        (
            (
                "cudnn_hacc@cudnn90300",
                "fvm_conv@ceb960b5dd29:sm_87",
                "fvm_extra@f4ed85605d3f:sm_87",
                "fvm_mb@055dee27c530:sm_87",
                "fvm_r3@f82678bf82e5:sm_87",
            ),
            ("8509ce832ab69f94347fcf5ae641313d153ea3bd3ff039f51aaee9cb55c95941",),
        ),
        _TORCH_211_ORIN,
    ),
    # rtdetrv2-ms-coco 800x1344 (12-19, random wts): 33.331 -> 30.729 ms (1.08x, identical), reserved 166 -> 192 MiB.
    ("rtdetrv2-ms-coco@1", "kernels", "float16", "u8-chw-rgb-planar", (800, 1344)): _profiles(
        (
            (
                "cudnn_hacc@cudnn90300",
                "detr_ops@5548b3f667e8:sm_87",
                "fvm_conv@ceb960b5dd29:sm_87",
            ),
            ("f2df6de019052b6f8fff31f6c2258c2aebc0a24663a4a4e4e957dd8deb446d80",),
        ),
        _TORCH_211_ORIN,
    ),
    # u2net-human-seg 1080x1920 (12-19, random wts): 38.685 -> 29.426 ms (1.31x, identical), reserved 236 -> 346 MiB.
    ("u2net-human-seg@1", "kernels", "float16", "f32-bchw-contiguous", (1080, 1920)): _profiles(
        (
            (
                "cudnn_hacc@cudnn90300",
                "cutlass_conv@954ef2492f4c:sm_87",
                "fvm_conv@ceb960b5dd29:sm_87",
                "igev@c667aeac5bd3:sm_87",
                "resize_cat@23f7901ee7c0:sm_87",
                "resize_cat_px@963a7ffdd5fe:sm_87",
            ),
            ("13f0396e3f6fbc1d7ab55a8558640bef306a59b9110a5c595eb949ff69cf2414",),
        ),
        _TORCH_211_ORIN,
    ),
    # rtdetrv2-l-coco 800x1344 (12-19, random wts): 43.759 -> 37.078 ms (1.18x, identical), reserved 210 -> 228 MiB.
    ("rtdetrv2-l-coco@1", "kernels", "float16", "u8-chw-rgb-planar", (800, 1344)): _profiles(
        (
            (
                "cudnn_hacc@cudnn90300",
                "detr_ops@5548b3f667e8:sm_87",
                "fvm_conv@ceb960b5dd29:sm_87",
            ),
            ("a1f30829515a5096702dbf2ab2e06b5b0c7c6cd96234c257d9862abe45f03641",),
        ),
        _TORCH_211_ORIN,
    ),
    # efficientformerv2_l.snap_dist_in1k 224x224 (12-19, random wts): 49.995 -> 7.305 ms (6.84x), 170 -> 224 MiB.
    ("efficientformerv2_l.snap_dist_in1k@1", "kernels", "float16", "f32-bchw-contiguous", (224, 224)): _profiles(
        (
            (
                "cudnn_hacc@cudnn90300",
                "fvm_conv@ceb960b5dd29:sm_87",
                "fvm_extra@f4ed85605d3f:sm_87",
                "fvm_mb@055dee27c530:sm_87",
                "fvm_r3@f82678bf82e5:sm_87",
            ),
            ("a92de90055b116562f85322e596494829e54d86c56471652e3c07ed39957c92a",),
        ),
        _TORCH_211_ORIN,
    ),
    # focalnet_small_srf.ms_in1k 224x224 (12-19, random wts): 46.908 -> 11.870 ms (3.95x, identical), 180 -> 286 MiB.
    ("focalnet_small_srf.ms_in1k@1", "kernels", "float16", "f32-bchw-contiguous", (224, 224)): _profiles(
        (
            (
                "cudnn_hacc@cudnn90300",
                "fvm_conv@ceb960b5dd29:sm_87",
                "fvm_extra@f4ed85605d3f:sm_87",
                "fvm_mb@055dee27c530:sm_87",
                "fvm_r3@f82678bf82e5:sm_87",
            ),
            ("2590faabe2cd764757c514e1624ec0db271e2faec3f07f5210a07e696032ad6b",),
        ),
        _TORCH_211_ORIN,
    ),
    # focalnet_base_srf.ms_in1k 224x224 (12-19, random wts): 48.370 -> 15.212 ms (3.18x, identical), 234 -> 324 MiB.
    ("focalnet_base_srf.ms_in1k@1", "kernels", "float16", "f32-bchw-contiguous", (224, 224)): _profiles(
        (
            (
                "cudnn_hacc@cudnn90300",
                "fvm_conv@ceb960b5dd29:sm_87",
                "fvm_extra@f4ed85605d3f:sm_87",
                "fvm_mb@055dee27c530:sm_87",
                "fvm_r3@f82678bf82e5:sm_87",
            ),
            ("05a7ff7cda7eeb0e9d37f4949fea9dbda64f754ed55bb7465b929c49b32fb155",),
        ),
        _TORCH_211_ORIN,
    ),
    # rtdetrv4-m-coco 800x1344 (12-19, random wts): 51.437 -> 25.322 ms (2.03x, identical), reserved 124 -> 170 MiB.
    ("rtdetrv4-m-coco@1", "kernels", "float16", "u8-chw-rgb-planar", (800, 1344)): _profiles(
        (
            (
                "cudnn_hacc@cudnn90300",
                "detr_ops@5548b3f667e8:sm_87",
                "dw_conv@385f62689c48:sm_87",
                "fvm_conv@ceb960b5dd29:sm_87",
            ),
            ("8f1bd54437e9a227dc41ff3f65986f15097a4aab27e6a4e944c845e441f27501",),
        ),
        _TORCH_211_ORIN,
    ),
    # rf-detr-l-coco 800x1344 (12-19, random wts): 51.749 -> 29.433 ms (1.76x, identical), reserved 156 -> 180 MiB.
    ("rf-detr-l-coco@1", "kernels", "float16", "u8-chw-rgb-planar", (800, 1344)): _profiles(
        (
            (
                "fastbb@5b37161647d8:sm_87",
                "fvm_conv@ceb960b5dd29:sm_87",
                "rfdetr_input@90cb9c5e35c6:sm_87",
                "torch_ln@3b6bb6d1c902:sm_87",
            ),
            ("0f4e20e19a99c0f8a62b5685f57f6c8b5c371c59081feda6752a0561a79ccf38",),
        ),
        _TORCH_211_ORIN,
    ),
    # focalnet_small_lrf.ms_in1k 224x224 (12-19, random wts): 51.041 -> 13.391 ms (3.81x, identical), 182 -> 288 MiB.
    ("focalnet_small_lrf.ms_in1k@1", "kernels", "float16", "f32-bchw-contiguous", (224, 224)): _profiles(
        (
            (
                "cudnn_hacc@cudnn90300",
                "fvm_conv@ceb960b5dd29:sm_87",
                "fvm_extra@f4ed85605d3f:sm_87",
                "fvm_mb@055dee27c530:sm_87",
                "fvm_r3@f82678bf82e5:sm_87",
            ),
            ("c7d963802b47606d77fd3bc197e15192d98329c838d3ec967ad455baa56e7058",),
        ),
        _TORCH_211_ORIN,
    ),
    # focalnet_base_lrf.ms_in1k 224x224 (12-19, random wts): 52.443 -> 16.894 ms (3.10x, identical), 236 -> 328 MiB.
    ("focalnet_base_lrf.ms_in1k@1", "kernels", "float16", "f32-bchw-contiguous", (224, 224)): _profiles(
        (
            (
                "cudnn_hacc@cudnn90300",
                "fvm_conv@ceb960b5dd29:sm_87",
                "fvm_extra@f4ed85605d3f:sm_87",
                "fvm_mb@055dee27c530:sm_87",
                "fvm_r3@f82678bf82e5:sm_87",
            ),
            ("e1c36016eaef14dc7e4eca4bdb1b23720c56278e593cbdb4e2a34a1b23915962",),
        ),
        _TORCH_211_ORIN,
    ),
    # rf-detr-seg-m-coco 800x1344 (12-19, random wts): 68.366 -> 35.947 ms (1.90x, identical), reserved 292 -> 344 MiB.
    ("rf-detr-seg-m-coco@1", "kernels", "float16", "u8-chw-rgb-planar", (800, 1344)): _profiles(
        (
            (
                "fastbb@5b37161647d8:sm_87",
                "fvm_conv@ceb960b5dd29:sm_87",
                "rfdetr_input@90cb9c5e35c6:sm_87",
                "torch_ln@3b6bb6d1c902:sm_87",
            ),
            ("3ad325094735f431aee9962a8d204d68eb5bfc393d53e7e836e70998fef5ea58",),
        ),
        _TORCH_211_ORIN,
    ),
    # deim-l-coco 800x1344 (12-19, random wts): 62.398 -> 33.208 ms (1.88x, identical), reserved 154 -> 162 MiB.
    ("deim-l-coco@1", "kernels", "float16", "u8-chw-rgb-planar", (800, 1344)): _profiles(
        (
            (
                "cudnn_hacc@cudnn90300",
                "detr_ops@5548b3f667e8:sm_87",
                "dw_conv@385f62689c48:sm_87",
                "fvm_conv@ceb960b5dd29:sm_87",
            ),
            ("a9ac1f9bf51a41a7ec02c373c85e0109f84908dde11d80759b43248dcb638baa",),
        ),
        _TORCH_211_ORIN,
    ),
    # rf-detr-seg-l-coco 800x1344 (12-19, random wts): 80.957 -> 49.485 ms (1.64x, identical), reserved 324 -> 430 MiB.
    ("rf-detr-seg-l-coco@1", "kernels", "float16", "u8-chw-rgb-planar", (800, 1344)): _profiles(
        (
            (
                "fastbb@5b37161647d8:sm_87",
                "fvm_conv@ceb960b5dd29:sm_87",
                "rfdetr_input@90cb9c5e35c6:sm_87",
                "torch_ln@3b6bb6d1c902:sm_87",
            ),
            ("ca7b7c630ba22496067cc4f034c4e70c8e47fd7adcea04c3a49aa8c1755cbe6b",),
        ),
        _TORCH_211_ORIN,
    ),
    # dfine-x-coco 800x1344 (12-19, random wts): 68.006 -> 53.184 ms (1.28x, identical), reserved 234 -> 246 MiB.
    ("dfine-x-coco@1", "kernels", "float16", "u8-chw-rgb-planar", (800, 1344)): _profiles(
        (
            (
                "cudnn_hacc@cudnn90300",
                "detr_ops@5548b3f667e8:sm_87",
                "dw_conv@385f62689c48:sm_87",
                "fvm_conv@ceb960b5dd29:sm_87",
            ),
            ("3ac6ea37c6c995ed65a10beeda703249e97aac1bb40bda18cfaa1c2f6cdca4c5",),
        ),
        _TORCH_211_ORIN,
    ),
    # rtdetrv4-x-coco 800x1344 (12-19): 68.713 -> 52.125 ms (1.32x, identical), reserved 234 -> 246 MiB.
    ("rtdetrv4-x-coco@1", "kernels", "float16", "u8-chw-rgb-planar", (800, 1344)): _profiles(
        (
            (
                "cudnn_hacc@cudnn90300",
                "detr_ops@5548b3f667e8:sm_87",
                "dw_conv@385f62689c48:sm_87",
                "fvm_conv@ceb960b5dd29:sm_87",
            ),
            ("2925ec2e53d48e6141db8601c8656566219e696cd63bf8d6955190cae6bfd3f9",),
        ),
        _TORCH_211_ORIN,
    ),
    # rtdetrv4-l-coco 800x1344 (12-19, random wts): 60.664 -> 33.484 ms (1.81x, identical), reserved 154 -> 162 MiB.
    ("rtdetrv4-l-coco@1", "kernels", "float16", "u8-chw-rgb-planar", (800, 1344)): _profiles(
        (
            (
                "cudnn_hacc@cudnn90300",
                "detr_ops@5548b3f667e8:sm_87",
                "dw_conv@385f62689c48:sm_87",
                "fvm_conv@ceb960b5dd29:sm_87",
            ),
            ("935c691dbd4f282a6a4ba59a57d77f13ad6963411dbb1b29615a72af2452f6e1",),
        ),
        _TORCH_211_ORIN,
    ),
    # rtdetrv2-m-coco 800x1344 (12-19, random wts): 34.480 -> 24.810 ms (1.39x, identical), reserved 170 -> 182 MiB.
    ("rtdetrv2-m-coco@1", "kernels", "float16", "u8-chw-rgb-planar", (800, 1344)): _profiles(
        (
            (
                "cudnn_hacc@cudnn90300",
                "detr_ops@5548b3f667e8:sm_87",
                "fvm_conv@ceb960b5dd29:sm_87",
            ),
            ("ff617569a0b78adb857b3e7aefe10186e4222cdbf9661135ee0eb864c3fdb03e",),
        ),
        _TORCH_211_ORIN,
    ),
    # detr-r50-coco 800x1344 (12-19, random wts): 53.439 -> 49.413 ms (1.08x, identical), reserved 226 -> 256 MiB.
    ("detr-r50-coco@1", "kernels", "float16", "u8-chw-rgb-planar", (800, 1344)): _profiles(
        (
            (
                "cudnn_hacc@cudnn90300",
                "detr_ops@5548b3f667e8:sm_87",
                "fvm_conv@ceb960b5dd29:sm_87",
                "torch_resize@0599c3abea1f:sm_87",
            ),
            ("e632da11ec76ae67bac2f8579fbed3724e08dead7d200ca13e019b197784eadc",),
        ),
        _TORCH_211_ORIN,
    ),
    # hed 1080x1920 (12-19, random wts): 49.593 -> 46.112 ms (1.08x, identical), reserved 250 -> 248 MiB.
    ("hed@1", "kernels", "float16", "f32-bchw-contiguous", (1080, 1920)): _profiles(
        (
            (
                "cv_resample@4579046fe937:sm_87",
                "fvm_conv@ceb960b5dd29:sm_87",
            ),
            ("5ca93762ffd68a29fee1af9d495bf6aab80ae86f08905fb35472a083a4c7a8fa",),
        ),
        _TORCH_211_ORIN,
    ),
    # dfine-l-coco 800x1344 (12-19, random wts): 65.047 -> 33.108 ms (1.96x, identical), reserved 154 -> 164 MiB.
    ("dfine-l-coco@1", "kernels", "float16", "u8-chw-rgb-planar", (800, 1344)): _profiles(
        (
            (
                "cudnn_hacc@cudnn90300",
                "detr_ops@5548b3f667e8:sm_87",
                "dw_conv@385f62689c48:sm_87",
                "fvm_conv@ceb960b5dd29:sm_87",
            ),
            ("4e9d77ba937ab6eb8537b183c1c05372262daaa552e7682d721417042e24a8dc",),
        ),
        _TORCH_211_ORIN,
    ),
    # deim-x-coco 800x1344 (12-19, random wts): 71.903 -> 53.413 ms (1.35x, identical), reserved 234 -> 246 MiB.
    ("deim-x-coco@1", "kernels", "float16", "u8-chw-rgb-planar", (800, 1344)): _profiles(
        (
            (
                "cudnn_hacc@cudnn90300",
                "detr_ops@5548b3f667e8:sm_87",
                "dw_conv@385f62689c48:sm_87",
                "fvm_conv@ceb960b5dd29:sm_87",
            ),
            ("e729436f96d95e78dbf67452bf3fb654cd5bed37de43067f5cf0aafb24d0fc7a",),
        ),
        _TORCH_211_ORIN,
    ),
    # segnext-mscan-s-ade20k 1024x2048 (12-19, random wts): 67.166 -> 60.876 ms (1.10x, identical), 202 -> 260 MiB.
    ("segnext-mscan-s-ade20k@1", "kernels", "float16", "f32-bchw-contiguous", (1024, 2048)): _profiles(
        (
            (
                "fvm_conv@ceb960b5dd29:sm_87",
                "fvm_extra@f4ed85605d3f:sm_87",
                "fvm_mb@055dee27c530:sm_87",
                "fvm_r3@f82678bf82e5:sm_87",
                "seg_conv@f1f3acbd6e15:sm_87",
                "seg_up@35b8eb9187a2:sm_87",
            ),
            ("ae9f7baa30817e62e36c9058ea3eeab0952baa3ce7ce52afef01423f68cbe1d8",),
        ),
        _TORCH_211_ORIN,
    ),
    # vitpose-base-simple 1080x1920 (12-19, random wts): 91.824 -> 84.190 ms (1.09x, identical), 312 -> 328 MiB.
    (
        "vitpose-base-simple@1",
        "kernels",
        "float16",
        "pose-boxes",
        (("f32-chw-contiguous", (3, 1080, 1920)), ("f32-p4-cuda-contiguous", (15, 4))),
    ): _profiles(
        (
            (
                "fvm_conv@ceb960b5dd29:sm_87",
                "torch_ln@3b6bb6d1c902:sm_87",
            ),
            ("85375373893ddd3641f3912821073e53f5435f9e966e1dca59d004454bfe4fdf",),
        ),
        _TORCH_211_ORIN,
    ),
    # segnext-mscan-t-ade20k 1024x2048 (12-20): 52.495 -> 47.707 ms (1.10x, identical), reserved 126 -> 144 MiB.
    ("segnext-mscan-t-ade20k@1", "kernels", "float16", "f32-bchw-contiguous", (1024, 2048)): _profiles(
        (
            (
                "fvm_conv@ceb960b5dd29:sm_87",
                "fvm_extra@f4ed85605d3f:sm_87",
                "fvm_mb@055dee27c530:sm_87",
                "fvm_r3@f82678bf82e5:sm_87",
                "seg_conv@f1f3acbd6e15:sm_87",
                "seg_up@35b8eb9187a2:sm_87",
            ),
            ("226138b438730509f8e1af8df54e2499f53f21cbab0ed2b0098fd1c44dbb347e",),
        ),
        _TORCH_211_ORIN,
    ),
    # pidinet 1080x1920 (12-20): 79.705 -> 71.885 ms (1.11x, identical), reserved 306 -> 330 MiB.
    ("pidinet@1", "kernels", "float16", "f32-bchw-contiguous", (1080, 1920)): _profiles(
        (
            (
                "cv_resample@4579046fe937:sm_87",
                "fvm_conv@ceb960b5dd29:sm_87",
            ),
            ("80860ac267258b5f27486e0ef152a211d0b08120f62aeb185a050acc30da486c",),
        ),
        _TORCH_211_ORIN,
    ),
    # lineart 1080x1920 (12-20): 81.106 -> 71.373 ms (1.14x, identical), reserved 328 -> 328 MiB.
    ("lineart@1", "kernels", "float16", "f32-bchw-contiguous", (1080, 1920)): _profiles(
        (
            (
                "cudnn_hacc@cudnn90300",
                "cutlass_conv@954ef2492f4c:sm_87",
                "cv_resample@4579046fe937:sm_87",
                "igev@c667aeac5bd3:sm_87",
                "vol_norm@fe79e8c717fa:sm_87",
            ),
            ("c686ced2a666b4850b4bb6ccf0748031c3eda9f822de73a34b8979970d90f0c6",),
        ),
        _TORCH_211_ORIN,
    ),
    # lineart-coarse 1080x1920 (12-20): 81.499 -> 71.433 ms (1.14x, identical), reserved 328 -> 328 MiB.
    ("lineart-coarse@1", "kernels", "float16", "f32-bchw-contiguous", (1080, 1920)): _profiles(
        (
            (
                "cudnn_hacc@cudnn90300",
                "cutlass_conv@954ef2492f4c:sm_87",
                "cv_resample@4579046fe937:sm_87",
                "igev@c667aeac5bd3:sm_87",
                "vol_norm@fe79e8c717fa:sm_87",
            ),
            ("30a534781061f34e83bb9406b4335da4ff2616c95d22a585c1245aa8363e74e0",),
        ),
        _TORCH_211_ORIN,
    ),
    # anyline 1080x1920 (12-20): 83.793 -> 77.647 ms (1.08x, identical), reserved 248 -> 272 MiB.
    ("anyline@1", "kernels", "float16", "f32-bchw-contiguous", (1080, 1920)): _profiles(
        (
            (
                "cv_resample@4579046fe937:sm_87",
                "edge_components@af3463a296e2:sm_87",
                "smish@0898d1a0a604:sm_87",
            ),
            ("a3c2d8a8ce9422555c787160bd46362d761325a565333c0e3f6a53e0bae2abdb",),
        ),
        _TORCH_211_ORIN,
    ),
    # realplksr-nomoswebphoto-x4 512x512 (12-20, random wts): 1578.435 -> 1482.763 ms (1.06x), 228 -> 324 MiB.
    ("realplksr-nomoswebphoto-x4@1", "kernels", "float16", "f32-bchw-contiguous", (512, 512)): _profiles(
        (
            ("cudnn_hacc@cudnn90300",),
            ("9be0228f98156a100d6636d99b373ed2785b999723f9adc4cca504329ab157f2",),
        ),
        _TORCH_211_ORIN,
    ),
    # clip-b16-openai 224x224 (12-13): 15.879 -> 8.066 ms (1.97x), peak reserved 208 -> 234 MiB.
    ("clip-b16-openai@1", "kernels", "float16", "f32-bchw-contiguous", (224, 224)): _profiles(
        (
            (
                "cudnn_hacc@cudnn90300",
                "fvm_conv@ceb960b5dd29:sm_87",
                "fvm_extra@f4ed85605d3f:sm_87",
                "fvm_mb@055dee27c530:sm_87",
                "fvm_r3@f82678bf82e5:sm_87",
                "torch_ln@3b6bb6d1c902:sm_87",
            ),
            ("4b8699299b1e8997753c64b052ba32031449d5d853f55a039148560ee02b820f",),
        ),
        _TORCH_211_ORIN,
    ),
    # clip-b32-openai-text 480x640 (12-13): 13.991 -> 7.137 ms (1.96x), peak reserved 362 -> 384 MiB.
    ("clip-b32-openai-text@1", "kernels", "float16", "f32-bchw-contiguous", (480, 640)): _profiles(
        (
            ("fvm_conv@ceb960b5dd29:sm_87",),
            (
                "b575ef3c36f2a057fa19e221650105052d61cc9c1a972ec15019c6261ec98770",
                "a63082132ba4f97a80bea76823f544493bffa8082296d62d71581a4feff1576f",
                "5047b556ce86ccaf6aa22b3ffccfc52d391ea4accdab9c2f2407da5b742d4363",
                "f526393189112391ce6f9795d4695f704121ce452c3aad1f5335cc41337eba85",
            ),
        ),
        _TORCH_211_ORIN,
    ),
    # clipseg 1024x1024 (12-13): 20.478 -> 16.721 ms (1.22x), peak reserved 372 -> 400 MiB.
    ("clipseg@1", "kernels", "float16", "f32-bchw-contiguous", (1024, 1024)): _profiles(
        (
            ("fvm_conv@ceb960b5dd29:sm_87",),
            (
                "c023375966d31b3b1392764f7bd91df47098ce19f62f11b0263d8eedcf708bcd",
                "d00ca85d6b859f9d07b7cfb8ef26fe9771cb275b34c9368f2ecf603139307f55",
                "e089ad92ba36837a0d31433e555c8f45fe601ab5c221d4f607ded32d9f7a4349",
                "9fd691f7c8039210e0fced15865466c65820d09b63988b0174bfe25de299051a",
            ),
        ),
        _TORCH_211_ORIN,
    ),
    ("clipseg@1", "kernels", "float16", "concept-text", (("image-size", (1024, 1024)),)): _profiles(
        (
            ("fvm_conv@ceb960b5dd29:sm_87",),
            (
                "c023375966d31b3b1392764f7bd91df47098ce19f62f11b0263d8eedcf708bcd",
                "d00ca85d6b859f9d07b7cfb8ef26fe9771cb275b34c9368f2ecf603139307f55",
                "e089ad92ba36837a0d31433e555c8f45fe601ab5c221d4f607ded32d9f7a4349",
                "9fd691f7c8039210e0fced15865466c65820d09b63988b0174bfe25de299051a",
            ),
        ),
        _TORCH_211_ORIN,
    ),
    # convnext_tiny.fb_in1k 224x224 (12-13): 11.091 -> 5.622 ms (1.97x), peak reserved 90 -> 116 MiB.
    ("convnext_tiny.fb_in1k@1", "kernels", "float16", "f32-bchw-contiguous", (224, 224)): _profiles(
        (
            ("fs@4d5e5a1be799:sm_87", "fvm_conv@ceb960b5dd29:sm_87", "fvm_seg@58079d9f4f49:sm_87"),
            ("08b9dc9c3a3a29421de7996761e176501896d1ae7fc3085cf56a643772329276",),
        ),
        _TORCH_211_ORIN,
    ),
    # convnext_tiny.fb_in22k 224x224 (12-13): 10.950 -> 5.407 ms (2.03x), peak reserved 90 -> 114 MiB.
    ("convnext_tiny.fb_in22k@1", "kernels", "float16", "f32-bchw-contiguous", (224, 224)): _profiles(
        (
            ("fs@4d5e5a1be799:sm_87", "fvm_conv@ceb960b5dd29:sm_87", "fvm_seg@58079d9f4f49:sm_87"),
            ("2b40f8d53b566a8c08c0c75f93ff5ac6fa33bd213afb27ee40766af7ffe5943b",),
        ),
        _TORCH_211_ORIN,
    ),
    # convnextv2_base.fcmae_ft_in22k_in1k 224x224 (12-13): 44.851 -> 14.754 ms (3.04x), peak reserved 274 -> 298 MiB.
    # graph_sized cuBLAS GEMMs, not bit-identical: max |diff| 0.00879; goldens pass.
    ("convnextv2_base.fcmae_ft_in22k_in1k@1", "kernels", "float16", "f32-bchw-contiguous", (224, 224)): _profiles(
        (
            (
                "cudnn_hacc@cudnn90300",
                "fvm_conv@ceb960b5dd29:sm_87",
                "fvm_extra@f4ed85605d3f:sm_87",
                "fvm_mb@055dee27c530:sm_87",
                "fvm_r3@f82678bf82e5:sm_87",
            ),
            ("3b04d2fd7f5268b706210542bd6b6833ad75d6a5e4612a1ae34e8414dbd50b81",),
        ),
        _TORCH_211_ORIN,
    ),
    # davit_tiny.msft_in1k 224x224 (12-13): 25.468 -> 6.771 ms (3.76x), peak reserved 136 -> 168 MiB.
    ("davit_tiny.msft_in1k@1", "kernels", "float16", "f32-bchw-contiguous", (224, 224)): _profiles(
        (
            (
                "cudnn_hacc@cudnn90300",
                "fvm_conv@ceb960b5dd29:sm_87",
                "fvm_extra@f4ed85605d3f:sm_87",
                "fvm_mb@055dee27c530:sm_87",
                "fvm_r3@f82678bf82e5:sm_87",
            ),
            ("085937207d2e51c1d1e0a3ee5f3156994cce718dc02aef7fa8cec502784adda8",),
        ),
        _TORCH_211_ORIN,
    ),
    # deit_base_patch16_224.fb_in1k 224x224 (12-13): 14.240 -> 8.510 ms (1.67x), peak reserved 208 -> 234 MiB.
    # graph_sized cuBLAS GEMMs, not bit-identical: max |diff| 0.0156; goldens pass.
    ("deit_base_patch16_224.fb_in1k@1", "kernels", "float16", "f32-bchw-contiguous", (224, 224)): _profiles(
        (
            (
                "cudnn_hacc@cudnn90300",
                "fvm_conv@ceb960b5dd29:sm_87",
                "fvm_extra@f4ed85605d3f:sm_87",
                "fvm_mb@055dee27c530:sm_87",
                "fvm_r3@f82678bf82e5:sm_87",
            ),
            ("cd2da27b74ed7f68b599f16c77af3e1e80f01c75f9ad96029d22ce747a247e8e",),
        ),
        _TORCH_211_ORIN,
    ),
    # densenet121.tv_in1k 224x224 (12-13): 22.860 -> 5.177 ms (4.42x), peak reserved 58 -> 92 MiB.
    ("densenet121.tv_in1k@1", "kernels", "float16", "f32-bchw-contiguous", (224, 224)): _profiles(
        (
            (
                "cudnn_hacc@cudnn90300",
                "fvm_conv@ceb960b5dd29:sm_87",
                "fvm_extra@f4ed85605d3f:sm_87",
                "fvm_mb@055dee27c530:sm_87",
                "fvm_r3@f82678bf82e5:sm_87",
            ),
            ("a639ec97d7c33b07ae66f0b5fb7d0192f95a3b11b7576c66c0126c2a727c4395",),
        ),
        _TORCH_211_ORIN,
    ),
    # dfine-m-coco 1080x1920 (12-13): 50.631 -> 24.602 ms (2.06x), peak reserved 154 -> 180 MiB.
    ("dfine-m-coco@1", "kernels", "float16", "u8-chw-rgb-planar", (1080, 1920)): _profiles(
        (
            (
                "cudnn_hacc@cudnn90300",
                "detr_ops@5548b3f667e8:sm_87",
                "dw_conv@385f62689c48:sm_87",
                "fvm_conv@ceb960b5dd29:sm_87",
            ),
            ("5a53154fb87af91ad1ca3081599f21423a5681c46b613e15f2ff556837b02634",),
        ),
        _TORCH_211_ORIN,
    ),
    # dfine-m-coco 480x640 (12-13): 53.536 -> 24.953 ms (2.15x), peak reserved 124 -> 148 MiB.
    ("dfine-m-coco@1", "kernels", "float16", "u8-chw-rgb-planar", (480, 640)): _profiles(
        (
            (
                "cudnn_hacc@cudnn90300",
                "detr_ops@5548b3f667e8:sm_87",
                "dw_conv@385f62689c48:sm_87",
                "fvm_conv@ceb960b5dd29:sm_87",
            ),
            ("5a53154fb87af91ad1ca3081599f21423a5681c46b613e15f2ff556837b02634",),
        ),
        _TORCH_211_ORIN,
    ),
    # dfine-m-coco 720x1280 (12-13): 52.974 -> 24.256 ms (2.18x), peak reserved 138 -> 164 MiB.
    ("dfine-m-coco@1", "kernels", "float16", "u8-chw-rgb-planar", (720, 1280)): _profiles(
        (
            (
                "cudnn_hacc@cudnn90300",
                "detr_ops@5548b3f667e8:sm_87",
                "dw_conv@385f62689c48:sm_87",
                "fvm_conv@ceb960b5dd29:sm_87",
            ),
            ("5a53154fb87af91ad1ca3081599f21423a5681c46b613e15f2ff556837b02634",),
        ),
        _TORCH_211_ORIN,
    ),
    # dfine-m-coco 800x1344 (12-13): 49.245 -> 24.247 ms (2.03x), peak reserved 124 -> 170 MiB.
    ("dfine-m-coco@1", "kernels", "float16", "u8-chw-rgb-planar", (800, 1344)): _profiles(
        (
            (
                "cudnn_hacc@cudnn90300",
                "detr_ops@5548b3f667e8:sm_87",
                "dw_conv@385f62689c48:sm_87",
                "fvm_conv@ceb960b5dd29:sm_87",
            ),
            ("5a53154fb87af91ad1ca3081599f21423a5681c46b613e15f2ff556837b02634",),
        ),
        _TORCH_211_ORIN,
    ),
    # dfine-n-coco 1080x1920 (12-13): 38.457 -> 10.216 ms (3.76x), peak reserved 86 -> 88 MiB.
    ("dfine-n-coco@1", "kernels", "float16", "u8-chw-rgb-planar", (1080, 1920)): _profiles(
        (
            (
                "cudnn_hacc@cudnn90300",
                "detr_ops@5548b3f667e8:sm_87",
                "dw_conv@385f62689c48:sm_87",
                "fvm_conv@ceb960b5dd29:sm_87",
            ),
            ("19e06bdc873da819920a8d373b879721a5b9759d822f8213220bb09abbdab58b",),
        ),
        _TORCH_211_ORIN,
    ),
    # dfine-n-coco 480x640 (12-13): 40.457 -> 10.536 ms (3.84x), peak reserved 56 -> 82 MiB.
    ("dfine-n-coco@1", "kernels", "float16", "u8-chw-rgb-planar", (480, 640)): _profiles(
        (
            (
                "cudnn_hacc@cudnn90300",
                "detr_ops@5548b3f667e8:sm_87",
                "dw_conv@385f62689c48:sm_87",
                "fvm_conv@ceb960b5dd29:sm_87",
            ),
            ("19e06bdc873da819920a8d373b879721a5b9759d822f8213220bb09abbdab58b",),
        ),
        _TORCH_211_ORIN,
    ),
    # dfine-n-coco 720x1280 (12-13): 37.111 -> 9.781 ms (3.79x), peak reserved 72 -> 78 MiB.
    ("dfine-n-coco@1", "kernels", "float16", "u8-chw-rgb-planar", (720, 1280)): _profiles(
        (
            (
                "cudnn_hacc@cudnn90300",
                "detr_ops@5548b3f667e8:sm_87",
                "dw_conv@385f62689c48:sm_87",
                "fvm_conv@ceb960b5dd29:sm_87",
            ),
            ("19e06bdc873da819920a8d373b879721a5b9759d822f8213220bb09abbdab58b",),
        ),
        _TORCH_211_ORIN,
    ),
    # dfine-n-coco 800x1344 (12-13): 38.697 -> 9.873 ms (3.92x), peak reserved 78 -> 82 MiB.
    ("dfine-n-coco@1", "kernels", "float16", "u8-chw-rgb-planar", (800, 1344)): _profiles(
        (
            (
                "cudnn_hacc@cudnn90300",
                "detr_ops@5548b3f667e8:sm_87",
                "dw_conv@385f62689c48:sm_87",
                "fvm_conv@ceb960b5dd29:sm_87",
            ),
            ("19e06bdc873da819920a8d373b879721a5b9759d822f8213220bb09abbdab58b",),
        ),
        _TORCH_211_ORIN,
    ),
    # dfine-s-coco 1080x1920 (12-13): 40.998 -> 16.044 ms (2.56x), peak reserved 122 -> 140 MiB.
    ("dfine-s-coco@1", "kernels", "float16", "u8-chw-rgb-planar", (1080, 1920)): _profiles(
        (
            (
                "cudnn_hacc@cudnn90300",
                "detr_ops@5548b3f667e8:sm_87",
                "dw_conv@385f62689c48:sm_87",
                "fvm_conv@ceb960b5dd29:sm_87",
            ),
            ("a144baff3a27bfd538fe37b11fa8d4fca5744b8c054b5301e7c699a1379cd18f",),
        ),
        _TORCH_211_ORIN,
    ),
    # dfine-s-coco 480x640 (12-13): 44.050 -> 16.511 ms (2.67x), peak reserved 90 -> 134 MiB.
    ("dfine-s-coco@1", "kernels", "float16", "u8-chw-rgb-planar", (480, 640)): _profiles(
        (
            (
                "cudnn_hacc@cudnn90300",
                "detr_ops@5548b3f667e8:sm_87",
                "dw_conv@385f62689c48:sm_87",
                "fvm_conv@ceb960b5dd29:sm_87",
            ),
            ("a144baff3a27bfd538fe37b11fa8d4fca5744b8c054b5301e7c699a1379cd18f",),
        ),
        _TORCH_211_ORIN,
    ),
    # dfine-s-coco 720x1280 (12-13): 42.948 -> 15.760 ms (2.73x), peak reserved 106 -> 128 MiB.
    ("dfine-s-coco@1", "kernels", "float16", "u8-chw-rgb-planar", (720, 1280)): _profiles(
        (
            (
                "cudnn_hacc@cudnn90300",
                "detr_ops@5548b3f667e8:sm_87",
                "dw_conv@385f62689c48:sm_87",
                "fvm_conv@ceb960b5dd29:sm_87",
            ),
            ("a144baff3a27bfd538fe37b11fa8d4fca5744b8c054b5301e7c699a1379cd18f",),
        ),
        _TORCH_211_ORIN,
    ),
    # dfine-s-coco 800x1344 (12-13): 40.703 -> 15.781 ms (2.58x), peak reserved 112 -> 134 MiB.
    ("dfine-s-coco@1", "kernels", "float16", "u8-chw-rgb-planar", (800, 1344)): _profiles(
        (
            (
                "cudnn_hacc@cudnn90300",
                "detr_ops@5548b3f667e8:sm_87",
                "dw_conv@385f62689c48:sm_87",
                "fvm_conv@ceb960b5dd29:sm_87",
            ),
            ("a144baff3a27bfd538fe37b11fa8d4fca5744b8c054b5301e7c699a1379cd18f",),
        ),
        _TORCH_211_ORIN,
    ),
    # dinov2-vits14 224x224 (12-13): 14.150 -> 4.811 ms (2.94x), peak reserved 62 -> 84 MiB.
    ("dinov2-vits14@1", "kernels", "float16", "f32-bchw-contiguous", (224, 224)): _profiles(
        (
            (
                "dpt_fused@ce53793027e8:sm_87",
                "fastbb@5b37161647d8:sm_87",
                "torch_ln@3b6bb6d1c902:sm_87",
                "vit_gemm@c005aed69b5e:sm_87",
            ),
            ("b938bf1bc15cd2ec0feacfe3a1bb553fe8ea9ca46a7e1d8d00217f29aef60cd9",),
        ),
        _TORCH_211_ORIN,
    ),
    # docling-figure-classifier-v2.5 224x224 (12-13): 16.045 -> 3.220 ms (4.98x), peak reserved 44 -> 56 MiB.
    ("docling-figure-classifier-v2.5@1", "kernels", "float16", "f32-bchw-contiguous", (224, 224)): _profiles(
        (
            (
                "cudnn_hacc@cudnn90300",
                "fvm_conv@ceb960b5dd29:sm_87",
                "fvm_extra@f4ed85605d3f:sm_87",
                "fvm_mb@055dee27c530:sm_87",
                "fvm_r3@f82678bf82e5:sm_87",
            ),
            ("6bf1e44d6bce316dcade6eb9929d8f8d23b6e8d9d29062b3b4011cff87c7c3cd",),
        ),
        _TORCH_211_ORIN,
    ),
    # efficientformer_l1.snap_dist_in1k 224x224 (12-13): 12.160 -> 2.953 ms (4.12x), peak reserved 106 -> 154 MiB.
    ("efficientformer_l1.snap_dist_in1k@1", "kernels", "float16", "f32-bchw-contiguous", (224, 224)): _profiles(
        (
            (
                "cudnn_hacc@cudnn90300",
                "fvm_conv@ceb960b5dd29:sm_87",
                "fvm_extra@f4ed85605d3f:sm_87",
                "fvm_mb@055dee27c530:sm_87",
                "fvm_r3@f82678bf82e5:sm_87",
            ),
            ("dab9ad0e328fe94a9c155497dc3f46cb456ae0223e19184d377e03adc3e3e08e",),
        ),
        _TORCH_211_ORIN,
    ),
    # efficientformerv2_s0.snap_dist_in1k 224x224 (12-13): 20.624 -> 3.152 ms (6.54x), peak reserved 60 -> 66 MiB.
    ("efficientformerv2_s0.snap_dist_in1k@1", "kernels", "float16", "f32-bchw-contiguous", (224, 224)): _profiles(
        (
            (
                "cudnn_hacc@cudnn90300",
                "fvm_conv@ceb960b5dd29:sm_87",
                "fvm_extra@f4ed85605d3f:sm_87",
                "fvm_mb@055dee27c530:sm_87",
                "fvm_r3@f82678bf82e5:sm_87",
            ),
            ("ad4ce93472a2589572d46370ea214937a10bd522e35da9ccb7b10fd7eeb68f0c",),
        ),
        _TORCH_211_ORIN,
    ),
    # efficientnet_b0.tv_in1k 224x224 (12-13): 16.136 -> 3.165 ms (5.10x), peak reserved 40 -> 78 MiB.
    ("efficientnet_b0.tv_in1k@1", "kernels", "float16", "f32-bchw-contiguous", (224, 224)): _profiles(
        (
            (
                "cudnn_hacc@cudnn90300",
                "fvm_conv@ceb960b5dd29:sm_87",
                "fvm_extra@f4ed85605d3f:sm_87",
                "fvm_mb@055dee27c530:sm_87",
                "fvm_r3@f82678bf82e5:sm_87",
            ),
            ("7f5810bc96def8f7552d5b7e68d53c4786f81167d28291b21c0d90e1fca14934",),
        ),
        _TORCH_211_ORIN,
    ),
    # efficientnet_v2_s.tv_in1k 224x224 (12-13): 31.319 -> 9.456 ms (3.31x), peak reserved 72 -> 134 MiB.
    ("efficientnet_v2_s.tv_in1k@1", "kernels", "float16", "f32-bchw-contiguous", (224, 224)): _profiles(
        (
            (
                "cudnn_hacc@cudnn90300",
                "fvm_conv@ceb960b5dd29:sm_87",
                "fvm_extra@f4ed85605d3f:sm_87",
                "fvm_mb@055dee27c530:sm_87",
                "fvm_r3@f82678bf82e5:sm_87",
            ),
            ("dd5fe13b1d60ec15317ccc8ca158186e134d3366c3dde9cb9a4e301f2dc66c74",),
        ),
        _TORCH_211_ORIN,
    ),
    # efficientvit_b2.r288_in1k 224x224 (12-13): 13.493 -> 5.747 ms (2.35x), peak reserved 86 -> 138 MiB.
    ("efficientvit_b2.r288_in1k@1", "kernels", "float16", "f32-bchw-contiguous", (224, 224)): _profiles(
        (
            (
                "cudnn_hacc@cudnn90300",
                "fvm_conv@ceb960b5dd29:sm_87",
                "fvm_extra@f4ed85605d3f:sm_87",
                "fvm_mb@055dee27c530:sm_87",
                "fvm_r3@f82678bf82e5:sm_87",
            ),
            ("f5726851b5c55fab49f8302a79c3a898814e11bc20df76cc23cab28ae15c7328",),
        ),
        _TORCH_211_ORIN,
    ),
    # falconsai-nsfw-vit 224x224 (12-13): 12.696 -> 8.375 ms (1.52x), peak reserved 206 -> 212 MiB.
    # graph_sized cuBLAS GEMMs, not bit-identical: max |diff| 0.00391; goldens pass.
    ("falconsai-nsfw-vit@1", "kernels", "float16", "f32-bchw-contiguous", (224, 224)): _profiles(
        (
            (
                "cudnn_hacc@cudnn90300",
                "fvm_conv@ceb960b5dd29:sm_87",
                "fvm_extra@f4ed85605d3f:sm_87",
                "fvm_mb@055dee27c530:sm_87",
                "fvm_r3@f82678bf82e5:sm_87",
            ),
            ("97b2ce64ec146884b37f98ee7944ca4891aa72f6827dc0cb10684a1cbecd5830",),
        ),
        _TORCH_211_ORIN,
    ),
    # fastvit_sa24.apple_dist_in1k 256x256 (12-13): 16.004 -> 5.696 ms (2.81x), peak reserved 86 -> 138 MiB.
    ("fastvit_sa24.apple_dist_in1k@1", "kernels", "float16", "f32-bchw-contiguous", (256, 256)): _profiles(
        (
            (
                "cudnn_hacc@cudnn90300",
                "fvm_conv@ceb960b5dd29:sm_87",
                "fvm_extra@f4ed85605d3f:sm_87",
                "fvm_mb@055dee27c530:sm_87",
                "fvm_r3@f82678bf82e5:sm_87",
            ),
            ("c38594c380a5542da9e6ac3c36af95ab180d54e8982c822c677e452e03217a10",),
        ),
        _TORCH_211_ORIN,
    ),
    # gfpgan-v1.4 512x512 (12-13): 96.564 -> 87.003 ms (1.11x), peak reserved 404 -> 384 MiB.
    ("gfpgan-v1.4@1", "kernels", "float16", "f32-bchw-contiguous", (512, 512)): _profiles(
        (
            (
                "cudnn_hacc@cudnn90300",
                "dpt_fused@ce53793027e8:sm_87",
                "seg_up@35b8eb9187a2:sm_87",
                "style_weights@870e428c6d48:sm_87",
            ),
            ("e2cd4703ab14f4d01fd1383a8a8b266f9a5833dacee8e6a79d3bf21a1b6be5ad",),
        ),
        _TORCH_211_ORIN,
    ),
    # hgnetv2_b0.ssld_stage2_ft_in1k 224x224 (12-13): 12.827 -> 2.532 ms (5.07x), peak reserved 30 -> 78 MiB.
    ("hgnetv2_b0.ssld_stage2_ft_in1k@1", "kernels", "float16", "f32-bchw-contiguous", (224, 224)): _profiles(
        (
            (
                "cudnn_hacc@cudnn90300",
                "fvm_conv@ceb960b5dd29:sm_87",
                "fvm_extra@f4ed85605d3f:sm_87",
                "fvm_mb@055dee27c530:sm_87",
                "fvm_r3@f82678bf82e5:sm_87",
            ),
            ("a84094d2a9edc77106d797ee48ed41a806123f5ca786b32388f344577da0d150",),
        ),
        _TORCH_211_ORIN,
    ),
    # inception_v3.tv_in1k 224x224 (12-13): 14.371 -> 5.732 ms (2.51x), peak reserved 108 -> 180 MiB.
    ("inception_v3.tv_in1k@1", "kernels", "float16", "f32-bchw-contiguous", (224, 224)): _profiles(
        (
            (
                "cudnn_hacc@cudnn90300",
                "fvm_conv@ceb960b5dd29:sm_87",
                "fvm_extra@f4ed85605d3f:sm_87",
                "fvm_mb@055dee27c530:sm_87",
                "fvm_r3@f82678bf82e5:sm_87",
            ),
            ("0cc3c7bd75056d25e46cba549dc184522069b81e9787eff6df84f397bd52a5ef",),
        ),
        _TORCH_211_ORIN,
    ),
    # lvface-t 480x640 (12-13): 15.502 -> 3.019 ms (5.13x), peak reserved 60 -> 86 MiB.
    ("lvface-t@1", "kernels", "float16", "f32-bchw-contiguous", (480, 640)): _profiles(
        (("fvm_conv@ceb960b5dd29:sm_87",), ("1f5b73d6f7a18e431d95d2ccabb4d00dca2a6f2004eb74de2c5788d386cb59ec",)),
        _TORCH_211_ORIN,
    ),
    # lw-detr-small-coco 480x640 (12-12): 44.834 -> 19.630 ms (2.28x), peak reserved 80 -> 106 MiB.
    ("lw-detr-small-coco@1", "kernels", "float16", "u8-chw-rgb-planar", (480, 640)): _profiles(
        (
            ("cudnn_hacc@cudnn90300", "torch_ln@3b6bb6d1c902:sm_87"),
            (
                "0fda7252545d44e6b4f0ab10a8388f1565e3411e6c70cd38a137dcb866a0bbf2",
                "152597c899b33e07f929e501d2f3d9c87825b17170031632e33dceed172673b0",
            ),
        ),
        _TORCH_211_ORIN,
    ),
    # lw-detr-small-coco 720x1280 (12-12): 42.177 -> 20.284 ms (2.08x), peak reserved 108 -> 136 MiB.
    ("lw-detr-small-coco@1", "kernels", "float16", "u8-chw-rgb-planar", (720, 1280)): _profiles(
        (
            ("cudnn_hacc@cudnn90300", "torch_ln@3b6bb6d1c902:sm_87"),
            (
                "0fda7252545d44e6b4f0ab10a8388f1565e3411e6c70cd38a137dcb866a0bbf2",
                "152597c899b33e07f929e501d2f3d9c87825b17170031632e33dceed172673b0",
            ),
        ),
        _TORCH_211_ORIN,
    ),
    # lw-detr-small-coco 800x1344 (12-13): 43.790 -> 20.697 ms (2.12x), peak reserved 116 -> 134 MiB.
    ("lw-detr-small-coco@1", "kernels", "float16", "u8-chw-rgb-planar", (800, 1344)): _profiles(
        (
            ("cudnn_hacc@cudnn90300", "torch_ln@3b6bb6d1c902:sm_87"),
            (
                "0fda7252545d44e6b4f0ab10a8388f1565e3411e6c70cd38a137dcb866a0bbf2",
                "152597c899b33e07f929e501d2f3d9c87825b17170031632e33dceed172673b0",
            ),
        ),
        _TORCH_211_ORIN,
    ),
    # lw-detr-tiny-coco 1080x1920 (12-13): 36.480 -> 17.096 ms (2.13x), peak reserved 154 -> 154 MiB.
    ("lw-detr-tiny-coco@1", "kernels", "float16", "u8-chw-rgb-planar", (1080, 1920)): _profiles(
        (
            ("cudnn_hacc@cudnn90300", "torch_ln@3b6bb6d1c902:sm_87"),
            (
                "71b79e99f9bf606fc4085ae9df856aa81d452ddce4266942256f98106b4e3552",
                "42dece9592febf9a340a660014710507cbfa50d04b5dd9b67c5514a9978813e6",
            ),
        ),
        _TORCH_211_ORIN,
    ),
    # lw-detr-tiny-coco 480x640 (12-13): 37.413 -> 15.097 ms (2.48x), peak reserved 76 -> 100 MiB.
    ("lw-detr-tiny-coco@1", "kernels", "float16", "u8-chw-rgb-planar", (480, 640)): _profiles(
        (
            ("cudnn_hacc@cudnn90300", "torch_ln@3b6bb6d1c902:sm_87"),
            (
                "71b79e99f9bf606fc4085ae9df856aa81d452ddce4266942256f98106b4e3552",
                "42dece9592febf9a340a660014710507cbfa50d04b5dd9b67c5514a9978813e6",
            ),
        ),
        _TORCH_211_ORIN,
    ),
    # lw-detr-tiny-coco 720x1280 (12-13): 37.624 -> 15.684 ms (2.40x), peak reserved 82 -> 118 MiB.
    ("lw-detr-tiny-coco@1", "kernels", "float16", "u8-chw-rgb-planar", (720, 1280)): _profiles(
        (
            ("cudnn_hacc@cudnn90300", "torch_ln@3b6bb6d1c902:sm_87"),
            (
                "71b79e99f9bf606fc4085ae9df856aa81d452ddce4266942256f98106b4e3552",
                "42dece9592febf9a340a660014710507cbfa50d04b5dd9b67c5514a9978813e6",
            ),
        ),
        _TORCH_211_ORIN,
    ),
    # lw-detr-tiny-coco 800x1344 (12-13): 36.443 -> 15.943 ms (2.29x), peak reserved 104 -> 128 MiB.
    ("lw-detr-tiny-coco@1", "kernels", "float16", "u8-chw-rgb-planar", (800, 1344)): _profiles(
        (
            ("cudnn_hacc@cudnn90300", "torch_ln@3b6bb6d1c902:sm_87"),
            (
                "71b79e99f9bf606fc4085ae9df856aa81d452ddce4266942256f98106b4e3552",
                "42dece9592febf9a340a660014710507cbfa50d04b5dd9b67c5514a9978813e6",
            ),
        ),
        _TORCH_211_ORIN,
    ),
    # mobilenet_v3_large.tv2_in1k 224x224 (12-13): 10.385 -> 2.357 ms (4.41x), peak reserved 54 -> 68 MiB.
    ("mobilenet_v3_large.tv2_in1k@1", "kernels", "float16", "f32-bchw-contiguous", (224, 224)): _profiles(
        (
            (
                "cudnn_hacc@cudnn90300",
                "fvm_conv@ceb960b5dd29:sm_87",
                "fvm_extra@f4ed85605d3f:sm_87",
                "fvm_mb@055dee27c530:sm_87",
                "fvm_r3@f82678bf82e5:sm_87",
            ),
            ("5c1a416349c4cf298f2a6a5e2600ed0ee55e604713578f5e74e6bc8bcaef7997",),
        ),
        _TORCH_211_ORIN,
    ),
    # mobilenetv1_100.ra4_e3600_r224_in1k 224x224 (12-13): 4.329 -> 2.006 ms (2.16x), peak reserved 30 -> 76 MiB.
    ("mobilenetv1_100.ra4_e3600_r224_in1k@1", "kernels", "float16", "f32-bchw-contiguous", (224, 224)): _profiles(
        (
            (
                "cudnn_hacc@cudnn90300",
                "fvm_conv@ceb960b5dd29:sm_87",
                "fvm_extra@f4ed85605d3f:sm_87",
                "fvm_mb@055dee27c530:sm_87",
                "fvm_r3@f82678bf82e5:sm_87",
            ),
            ("15c2f1411deb8e0533acbb41fe9523062f80d444d0393e7ad2b429f41378efc3",),
        ),
        _TORCH_211_ORIN,
    ),
    # mobilenetv4_conv_medium.e500_r256_in1k 224x224 (12-13): 10.995 -> 2.782 ms (3.95x), peak reserved 62 -> 90 MiB.
    ("mobilenetv4_conv_medium.e500_r256_in1k@1", "kernels", "float16", "f32-bchw-contiguous", (224, 224)): _profiles(
        (
            (
                "cudnn_hacc@cudnn90300",
                "fvm_conv@ceb960b5dd29:sm_87",
                "fvm_extra@f4ed85605d3f:sm_87",
                "fvm_mb@055dee27c530:sm_87",
                "fvm_r3@f82678bf82e5:sm_87",
            ),
            ("35ca23dc46c0075d9acdcab06d30e5395c4d97e422d8cb5e5e627823aeb7c1fa",),
        ),
        _TORCH_211_ORIN,
    ),
    # parseq 32x128 (12-12): 39.605 -> 7.559 ms (5.24x), peak reserved 80 -> 126 MiB.
    ("parseq@1", "kernels", "float16", "u8-chw-rgb-interleaved", (32, 128)): _profiles(
        (
            ("pil_resample@12b8d696657f:sm_87", "window_norm@b5c8f77dd41d:sm_87"),
            ("bb5792a68e367476abca029cbf8699abc805f3d3dc7e57aae45c8ec4f7b7cd00",),
        ),
        _TORCH_211_ORIN,
    ),
    # parseq 480x640 (12-12): 39.954 -> 7.801 ms (5.12x), peak reserved 82 -> 128 MiB.
    ("parseq@1", "kernels", "float16", "u8-chw-rgb-interleaved", (480, 640)): _profiles(
        (
            ("pil_resample@12b8d696657f:sm_87", "window_norm@b5c8f77dd41d:sm_87"),
            ("bb5792a68e367476abca029cbf8699abc805f3d3dc7e57aae45c8ec4f7b7cd00",),
        ),
        _TORCH_211_ORIN,
    ),
    # parseq 720x1280 (12-12): 37.273 -> 8.705 ms (4.28x), peak reserved 80 -> 126 MiB.
    ("parseq@1", "kernels", "float16", "u8-chw-rgb-interleaved", (720, 1280)): _profiles(
        (
            ("pil_resample@12b8d696657f:sm_87", "window_norm@b5c8f77dd41d:sm_87"),
            ("bb5792a68e367476abca029cbf8699abc805f3d3dc7e57aae45c8ec4f7b7cd00",),
        ),
        _TORCH_211_ORIN,
    ),
    # parseq 1080x1920 (12-12): 37.082 -> 9.953 ms (3.73x), peak reserved 80 -> 126 MiB.
    ("parseq@1", "kernels", "float16", "u8-chw-rgb-interleaved", (1080, 1920)): _profiles(
        (
            ("pil_resample@12b8d696657f:sm_87", "window_norm@b5c8f77dd41d:sm_87"),
            ("bb5792a68e367476abca029cbf8699abc805f3d3dc7e57aae45c8ec4f7b7cd00",),
        ),
        _TORCH_211_ORIN,
    ),
    # pe-core-t16-384 224x224 (12-13): 17.001 -> 2.957 ms (5.75x), peak reserved 38 -> 42 MiB.
    ("pe-core-t16-384@1", "kernels", "float16", "f32-bchw-contiguous", (224, 224)): _profiles(
        (
            (
                "cudnn_hacc@cudnn90300",
                "fvm_conv@ceb960b5dd29:sm_87",
                "fvm_extra@f4ed85605d3f:sm_87",
                "fvm_mb@055dee27c530:sm_87",
                "fvm_r3@f82678bf82e5:sm_87",
            ),
            ("d97f3436c9bf0cf067d92954d868012df87b74d438d153e386a4d2295166c253",),
        ),
        _TORCH_211_ORIN,
    ),
    # pplcnet-doc-ori 224x224 (12-13): 5.874 -> 1.818 ms (3.23x), peak reserved 28 -> 54 MiB.
    ("pplcnet-doc-ori@1", "kernels", "float16", "f32-bchw-contiguous", (224, 224)): _profiles(
        (
            (
                "cudnn_hacc@cudnn90300",
                "fvm_conv@ceb960b5dd29:sm_87",
                "fvm_extra@f4ed85605d3f:sm_87",
                "fvm_mb@055dee27c530:sm_87",
                "fvm_r3@f82678bf82e5:sm_87",
            ),
            (
                "3580978602f309c3554508dd85d4fe09b73a7e0d80d7f9e63258f5b72c390c69",
                "e8d6e7c5d264507e40e58a655779059d616b20d7441ea22047d829eb3931989c",
            ),
        ),
        _TORCH_211_ORIN,
    ),
    # ppocrv6-tiny 480x640 (12-13): 55.549 -> 47.720 ms (1.16x), peak reserved 50 -> 146 MiB.
    ("ppocrv6-tiny@1", "kernels", "float16", "u8-chw-rgb-interleaved", (480, 640)): _profiles(
        (
            ("fvm_conv@ceb960b5dd29:sm_87", "ocr_levels@bef81a61761b:sm_87"),
            (
                "935c18972799dd8f2a2ff424b9f8b2c6adee4b89f3a76f0746210ec33ba9b3d8",
                "853f7ed317d4f2f80de646842e5bbc32f9d39c601562cbe466cda42e4bafb1b1",
                "b5b14770c7dcf092781e92f4278a2ae5f95048f08b4b8a04140e88cb2745f147",
                "bb2f8f54d1e25f28c71b6fa4fe23f5940e159cae27fbee96155c99f822156e57",
                "66170210bad538e83fff3c4a3867e547d6bf20b50d64b20347c4b913f3034ea1",
            ),
        ),
        _TORCH_211_ORIN,
    ),
    # regnety_160.tv2_in1k 224x224 (12-13): 18.602 -> 10.217 ms (1.82x), peak reserved 248 -> 294 MiB.
    ("regnety_160.tv2_in1k@1", "kernels", "float16", "f32-bchw-contiguous", (224, 224)): _profiles(
        (
            (
                "cudnn_hacc@cudnn90300",
                "fvm_conv@ceb960b5dd29:sm_87",
                "fvm_extra@f4ed85605d3f:sm_87",
                "fvm_mb@055dee27c530:sm_87",
                "fvm_r3@f82678bf82e5:sm_87",
            ),
            ("3e4a00f98762869a435ac7ad78bdb65a43e6b1e7724e7204565c05154e940e52",),
        ),
        _TORCH_211_ORIN,
    ),
    # repvit_m0_9.dist_300e_in1k 224x224 (12-13): 16.013 -> 2.975 ms (5.38x), peak reserved 36 -> 48 MiB.
    ("repvit_m0_9.dist_300e_in1k@1", "kernels", "float16", "f32-bchw-contiguous", (224, 224)): _profiles(
        (
            (
                "cudnn_hacc@cudnn90300",
                "fvm_conv@ceb960b5dd29:sm_87",
                "fvm_extra@f4ed85605d3f:sm_87",
                "fvm_mb@055dee27c530:sm_87",
                "fvm_r3@f82678bf82e5:sm_87",
            ),
            ("89440fd4da9cadffbf80c36b7aef1c3e4aefa133348e3d93f348112f8eff75f9",),
        ),
        _TORCH_211_ORIN,
    ),
    # resnet18.tv_in1k 224x224 (12-13): 4.374 -> 2.319 ms (1.89x), peak reserved 76 -> 120 MiB.
    ("resnet18.tv_in1k@1", "kernels", "float16", "f32-bchw-contiguous", (224, 224)): _profiles(
        (
            (
                "cudnn_hacc@cudnn90300",
                "fvm_conv@ceb960b5dd29:sm_87",
                "fvm_extra@f4ed85605d3f:sm_87",
                "fvm_mb@055dee27c530:sm_87",
                "fvm_r3@f82678bf82e5:sm_87",
            ),
            ("f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec",),
        ),
        _TORCH_211_ORIN,
    ),
    # retinaface-mobilenet0.25 480x640 (12-13): 15.162 -> 3.964 ms (3.82x), peak reserved 28 -> 54 MiB.
    (
        "retinaface-mobilenet0.25@1",
        "kernels",
        "float16",
        "pose-image",
        (("f32-chw-contiguous", (3, 480, 640)),),
    ): _profiles(
        (
            (
                "box_nms@c6e28a71bde1:sm_87",
                "cudnn_hacc@cudnn90300",
                "fvm_conv@ceb960b5dd29:sm_87",
                "fvm_extra@f4ed85605d3f:sm_87",
                "fvm_mb@055dee27c530:sm_87",
                "fvm_r3@f82678bf82e5:sm_87",
            ),
            ("2979b33ffafda5d74b6948cd7a5b9a7a62f62b949cef24e95fd15d2883a65220",),
        ),
        _TORCH_211_ORIN,
    ),
    # retinaface-mobilenet0.25 720x1280 (12-13): 15.052 -> 8.091 ms (1.86x), peak reserved 80 -> 86 MiB.
    (
        "retinaface-mobilenet0.25@1",
        "kernels",
        "float16",
        "pose-image",
        (("f32-chw-contiguous", (3, 720, 1280)),),
    ): _profiles(
        (
            (
                "box_nms@c6e28a71bde1:sm_87",
                "cudnn_hacc@cudnn90300",
                "fvm_conv@ceb960b5dd29:sm_87",
                "fvm_extra@f4ed85605d3f:sm_87",
                "fvm_mb@055dee27c530:sm_87",
                "fvm_r3@f82678bf82e5:sm_87",
            ),
            ("2979b33ffafda5d74b6948cd7a5b9a7a62f62b949cef24e95fd15d2883a65220",),
        ),
        _TORCH_211_ORIN,
    ),
    # rf-detr-keypoint-preview 1080x1920 (12-13): 77.472 -> 46.093 ms (1.68x), peak reserved 202 -> 216 MiB.
    (
        "rf-detr-keypoint-preview@1",
        "kernels",
        "float16",
        "pose-image",
        (("f32-chw-contiguous", (3, 1080, 1920)),),
    ): _profiles(
        (
            ("fastbb@5b37161647d8:sm_87", "rfdetr_input@90cb9c5e35c6:sm_87", "torch_ln@3b6bb6d1c902:sm_87"),
            ("2b70ddf51d2b9e026b340030c7d9bd2cdca2532d081ec16fce8d1695b0ce6d98",),
        ),
        _TORCH_211_ORIN,
    ),
    # rf-detr-keypoint-preview 480x640 (12-13): 77.559 -> 46.005 ms (1.69x), peak reserved 170 -> 192 MiB.
    (
        "rf-detr-keypoint-preview@1",
        "kernels",
        "float16",
        "pose-image",
        (("f32-chw-contiguous", (3, 480, 640)),),
    ): _profiles(
        (
            ("fastbb@5b37161647d8:sm_87", "rfdetr_input@90cb9c5e35c6:sm_87", "torch_ln@3b6bb6d1c902:sm_87"),
            ("2b70ddf51d2b9e026b340030c7d9bd2cdca2532d081ec16fce8d1695b0ce6d98",),
        ),
        _TORCH_211_ORIN,
    ),
    # rf-detr-keypoint-preview 720x1280 (12-13): 78.247 -> 46.091 ms (1.70x), peak reserved 174 -> 216 MiB.
    (
        "rf-detr-keypoint-preview@1",
        "kernels",
        "float16",
        "pose-image",
        (("f32-chw-contiguous", (3, 720, 1280)),),
    ): _profiles(
        (
            ("fastbb@5b37161647d8:sm_87", "rfdetr_input@90cb9c5e35c6:sm_87", "torch_ln@3b6bb6d1c902:sm_87"),
            ("2b70ddf51d2b9e026b340030c7d9bd2cdca2532d081ec16fce8d1695b0ce6d98",),
        ),
        _TORCH_211_ORIN,
    ),
    # rf-detr-m-coco 480x640 (12-13): 51.382 -> 22.222 ms (2.31x), peak reserved 124 -> 166 MiB.
    ("rf-detr-m-coco@1", "kernels", "float16", "u8-chw-rgb-planar", (480, 640)): _profiles(
        (
            (
                "fastbb@5b37161647d8:sm_87",
                "fvm_conv@ceb960b5dd29:sm_87",
                "rfdetr_input@90cb9c5e35c6:sm_87",
                "torch_ln@3b6bb6d1c902:sm_87",
            ),
            ("749ff6071828aaffac63e204c4f4135ed3d6cdae4d702e086c360edc3b5768c8",),
        ),
        _TORCH_211_ORIN,
    ),
    # rf-detr-m-coco 720x1280 (12-13): 49.790 -> 22.150 ms (2.25x), peak reserved 138 -> 180 MiB.
    ("rf-detr-m-coco@1", "kernels", "float16", "u8-chw-rgb-planar", (720, 1280)): _profiles(
        (
            (
                "fastbb@5b37161647d8:sm_87",
                "fvm_conv@ceb960b5dd29:sm_87",
                "rfdetr_input@90cb9c5e35c6:sm_87",
                "torch_ln@3b6bb6d1c902:sm_87",
            ),
            ("749ff6071828aaffac63e204c4f4135ed3d6cdae4d702e086c360edc3b5768c8",),
        ),
        _TORCH_211_ORIN,
    ),
    # rf-detr-m-coco 800x1344 (12-13): 51.221 -> 22.274 ms (2.30x), peak reserved 144 -> 186 MiB.
    ("rf-detr-m-coco@1", "kernels", "float16", "u8-chw-rgb-planar", (800, 1344)): _profiles(
        (
            (
                "fastbb@5b37161647d8:sm_87",
                "fvm_conv@ceb960b5dd29:sm_87",
                "rfdetr_input@90cb9c5e35c6:sm_87",
                "torch_ln@3b6bb6d1c902:sm_87",
            ),
            ("749ff6071828aaffac63e204c4f4135ed3d6cdae4d702e086c360edc3b5768c8",),
        ),
        _TORCH_211_ORIN,
    ),
    # rf-detr-n-coco 1080x1920 (12-13): 42.213 -> 11.444 ms (3.69x), peak reserved 156 -> 138 MiB.
    ("rf-detr-n-coco@1", "kernels", "float16", "u8-chw-rgb-planar", (1080, 1920)): _profiles(
        (
            (
                "fastbb@5b37161647d8:sm_87",
                "fvm_conv@ceb960b5dd29:sm_87",
                "rfdetr_input@90cb9c5e35c6:sm_87",
                "torch_ln@3b6bb6d1c902:sm_87",
            ),
            ("d8d6b9ee57d4d0ed2b1f305163624712a0532cb7bce0c747317984fc5457440d",),
        ),
        _TORCH_211_ORIN,
    ),
    # rf-detr-n-coco 480x640 (12-13): 43.832 -> 11.319 ms (3.87x), peak reserved 104 -> 130 MiB.
    ("rf-detr-n-coco@1", "kernels", "float16", "u8-chw-rgb-planar", (480, 640)): _profiles(
        (
            (
                "fastbb@5b37161647d8:sm_87",
                "fvm_conv@ceb960b5dd29:sm_87",
                "rfdetr_input@90cb9c5e35c6:sm_87",
                "torch_ln@3b6bb6d1c902:sm_87",
            ),
            ("d8d6b9ee57d4d0ed2b1f305163624712a0532cb7bce0c747317984fc5457440d",),
        ),
        _TORCH_211_ORIN,
    ),
    # rf-detr-n-coco 720x1280 (12-13): 44.983 -> 11.314 ms (3.98x), peak reserved 120 -> 146 MiB.
    ("rf-detr-n-coco@1", "kernels", "float16", "u8-chw-rgb-planar", (720, 1280)): _profiles(
        (
            (
                "fastbb@5b37161647d8:sm_87",
                "fvm_conv@ceb960b5dd29:sm_87",
                "rfdetr_input@90cb9c5e35c6:sm_87",
                "torch_ln@3b6bb6d1c902:sm_87",
            ),
            ("d8d6b9ee57d4d0ed2b1f305163624712a0532cb7bce0c747317984fc5457440d",),
        ),
        _TORCH_211_ORIN,
    ),
    # rf-detr-n-coco 800x1344 (12-13): 42.813 -> 11.287 ms (3.79x), peak reserved 126 -> 152 MiB.
    ("rf-detr-n-coco@1", "kernels", "float16", "u8-chw-rgb-planar", (800, 1344)): _profiles(
        (
            (
                "fastbb@5b37161647d8:sm_87",
                "fvm_conv@ceb960b5dd29:sm_87",
                "rfdetr_input@90cb9c5e35c6:sm_87",
                "torch_ln@3b6bb6d1c902:sm_87",
            ),
            ("d8d6b9ee57d4d0ed2b1f305163624712a0532cb7bce0c747317984fc5457440d",),
        ),
        _TORCH_211_ORIN,
    ),
    # rf-detr-s-coco 1080x1920 (12-13): 47.969 -> 17.315 ms (2.77x), peak reserved 168 -> 174 MiB.
    ("rf-detr-s-coco@1", "kernels", "float16", "u8-chw-rgb-planar", (1080, 1920)): _profiles(
        (
            (
                "fastbb@5b37161647d8:sm_87",
                "fvm_conv@ceb960b5dd29:sm_87",
                "rfdetr_input@90cb9c5e35c6:sm_87",
                "torch_ln@3b6bb6d1c902:sm_87",
            ),
            ("d81979a9213a2109345158ce9232668df4c1ae52e9b8db3f2ec0a8cbad959b33",),
        ),
        _TORCH_211_ORIN,
    ),
    # rf-detr-s-coco 480x640 (12-13): 48.350 -> 17.179 ms (2.81x), peak reserved 116 -> 144 MiB.
    ("rf-detr-s-coco@1", "kernels", "float16", "u8-chw-rgb-planar", (480, 640)): _profiles(
        (
            (
                "fastbb@5b37161647d8:sm_87",
                "fvm_conv@ceb960b5dd29:sm_87",
                "rfdetr_input@90cb9c5e35c6:sm_87",
                "torch_ln@3b6bb6d1c902:sm_87",
            ),
            ("d81979a9213a2109345158ce9232668df4c1ae52e9b8db3f2ec0a8cbad959b33",),
        ),
        _TORCH_211_ORIN,
    ),
    # rf-detr-s-coco 720x1280 (12-13): 45.943 -> 17.127 ms (2.68x), peak reserved 132 -> 158 MiB.
    ("rf-detr-s-coco@1", "kernels", "float16", "u8-chw-rgb-planar", (720, 1280)): _profiles(
        (
            (
                "fastbb@5b37161647d8:sm_87",
                "fvm_conv@ceb960b5dd29:sm_87",
                "rfdetr_input@90cb9c5e35c6:sm_87",
                "torch_ln@3b6bb6d1c902:sm_87",
            ),
            ("d81979a9213a2109345158ce9232668df4c1ae52e9b8db3f2ec0a8cbad959b33",),
        ),
        _TORCH_211_ORIN,
    ),
    # rf-detr-s-coco 800x1344 (12-13): 47.018 -> 17.173 ms (2.74x), peak reserved 138 -> 164 MiB.
    ("rf-detr-s-coco@1", "kernels", "float16", "u8-chw-rgb-planar", (800, 1344)): _profiles(
        (
            (
                "fastbb@5b37161647d8:sm_87",
                "fvm_conv@ceb960b5dd29:sm_87",
                "rfdetr_input@90cb9c5e35c6:sm_87",
                "torch_ln@3b6bb6d1c902:sm_87",
            ),
            ("d81979a9213a2109345158ce9232668df4c1ae52e9b8db3f2ec0a8cbad959b33",),
        ),
        _TORCH_211_ORIN,
    ),
    # rf-detr-seg-n-coco 480x640 (12-13): 52.711 -> 16.202 ms (3.25x), peak reserved 112 -> 138 MiB.
    ("rf-detr-seg-n-coco@1", "kernels", "float16", "u8-chw-rgb-planar", (480, 640)): _profiles(
        (
            (
                "fastbb@5b37161647d8:sm_87",
                "fvm_conv@ceb960b5dd29:sm_87",
                "rfdetr_input@90cb9c5e35c6:sm_87",
                "torch_ln@3b6bb6d1c902:sm_87",
            ),
            ("a44613a4ecd6b5ba61a62002c600b0b6cb7a9da2936a45317ec4b62c635fb99b",),
        ),
        _TORCH_211_ORIN,
    ),
    # rf-detr-seg-n-coco 720x1280 (12-13): 51.752 -> 16.198 ms (3.19x), peak reserved 126 -> 148 MiB.
    ("rf-detr-seg-n-coco@1", "kernels", "float16", "u8-chw-rgb-planar", (720, 1280)): _profiles(
        (
            (
                "fastbb@5b37161647d8:sm_87",
                "fvm_conv@ceb960b5dd29:sm_87",
                "rfdetr_input@90cb9c5e35c6:sm_87",
                "torch_ln@3b6bb6d1c902:sm_87",
            ),
            ("a44613a4ecd6b5ba61a62002c600b0b6cb7a9da2936a45317ec4b62c635fb99b",),
        ),
        _TORCH_211_ORIN,
    ),
    # rf-detr-seg-n-coco 800x1344 (12-13): 53.162 -> 16.222 ms (3.28x), peak reserved 132 -> 150 MiB.
    ("rf-detr-seg-n-coco@1", "kernels", "float16", "u8-chw-rgb-planar", (800, 1344)): _profiles(
        (
            (
                "fastbb@5b37161647d8:sm_87",
                "fvm_conv@ceb960b5dd29:sm_87",
                "rfdetr_input@90cb9c5e35c6:sm_87",
                "torch_ln@3b6bb6d1c902:sm_87",
            ),
            ("a44613a4ecd6b5ba61a62002c600b0b6cb7a9da2936a45317ec4b62c635fb99b",),
        ),
        _TORCH_211_ORIN,
    ),
    # rf-detr-seg-s-coco 480x640 (12-13): 55.349 -> 21.406 ms (2.59x), peak reserved 146 -> 150 MiB.
    ("rf-detr-seg-s-coco@1", "kernels", "float16", "u8-chw-rgb-planar", (480, 640)): _profiles(
        (
            (
                "fastbb@5b37161647d8:sm_87",
                "fvm_conv@ceb960b5dd29:sm_87",
                "rfdetr_input@90cb9c5e35c6:sm_87",
                "torch_ln@3b6bb6d1c902:sm_87",
            ),
            ("6de3da31b2572cac214a1c76cce4a92a13966d56390ac2b3a3de9a8dc2b2bca3",),
        ),
        _TORCH_211_ORIN,
    ),
    # rf-detr-seg-s-coco 720x1280 (12-13): 54.910 -> 21.450 ms (2.56x), peak reserved 160 -> 184 MiB.
    ("rf-detr-seg-s-coco@1", "kernels", "float16", "u8-chw-rgb-planar", (720, 1280)): _profiles(
        (
            (
                "fastbb@5b37161647d8:sm_87",
                "fvm_conv@ceb960b5dd29:sm_87",
                "rfdetr_input@90cb9c5e35c6:sm_87",
                "torch_ln@3b6bb6d1c902:sm_87",
            ),
            ("6de3da31b2572cac214a1c76cce4a92a13966d56390ac2b3a3de9a8dc2b2bca3",),
        ),
        _TORCH_211_ORIN,
    ),
    # rf-detr-seg-s-coco 800x1344 (12-13): 53.695 -> 21.311 ms (2.52x), peak reserved 146 -> 190 MiB.
    ("rf-detr-seg-s-coco@1", "kernels", "float16", "u8-chw-rgb-planar", (800, 1344)): _profiles(
        (
            (
                "fastbb@5b37161647d8:sm_87",
                "fvm_conv@ceb960b5dd29:sm_87",
                "rfdetr_input@90cb9c5e35c6:sm_87",
                "torch_ln@3b6bb6d1c902:sm_87",
            ),
            ("6de3da31b2572cac214a1c76cce4a92a13966d56390ac2b3a3de9a8dc2b2bca3",),
        ),
        _TORCH_211_ORIN,
    ),
    # rtdetrv2-s-coco 1080x1920 (12-13): 28.052 -> 19.071 ms (1.47x), peak reserved 160 -> 156 MiB.
    ("rtdetrv2-s-coco@1", "kernels", "float16", "u8-chw-rgb-planar", (1080, 1920)): _profiles(
        (
            ("cudnn_hacc@cudnn90300", "detr_ops@5548b3f667e8:sm_87", "fvm_conv@ceb960b5dd29:sm_87"),
            ("2ace52184b620204004509b72752ac7bfe64aadaf7fc1d076b18df8ab5a5c77e",),
        ),
        _TORCH_211_ORIN,
    ),
    # rtdetrv2-s-coco 480x640 (12-13): 30.660 -> 19.392 ms (1.58x), peak reserved 128 -> 146 MiB.
    ("rtdetrv2-s-coco@1", "kernels", "float16", "u8-chw-rgb-planar", (480, 640)): _profiles(
        (
            ("cudnn_hacc@cudnn90300", "detr_ops@5548b3f667e8:sm_87", "fvm_conv@ceb960b5dd29:sm_87"),
            ("2ace52184b620204004509b72752ac7bfe64aadaf7fc1d076b18df8ab5a5c77e",),
        ),
        _TORCH_211_ORIN,
    ),
    # rtdetrv2-s-coco 720x1280 (12-13): 28.491 -> 18.593 ms (1.53x), peak reserved 138 -> 152 MiB.
    ("rtdetrv2-s-coco@1", "kernels", "float16", "u8-chw-rgb-planar", (720, 1280)): _profiles(
        (
            ("cudnn_hacc@cudnn90300", "detr_ops@5548b3f667e8:sm_87", "fvm_conv@ceb960b5dd29:sm_87"),
            ("2ace52184b620204004509b72752ac7bfe64aadaf7fc1d076b18df8ab5a5c77e",),
        ),
        _TORCH_211_ORIN,
    ),
    # rtdetrv2-s-coco 800x1344 (12-13): 29.659 -> 18.762 ms (1.58x), peak reserved 144 -> 168 MiB.
    ("rtdetrv2-s-coco@1", "kernels", "float16", "u8-chw-rgb-planar", (800, 1344)): _profiles(
        (
            ("cudnn_hacc@cudnn90300", "detr_ops@5548b3f667e8:sm_87", "fvm_conv@ceb960b5dd29:sm_87"),
            ("2ace52184b620204004509b72752ac7bfe64aadaf7fc1d076b18df8ab5a5c77e",),
        ),
        _TORCH_211_ORIN,
    ),
    # rtdetrv4-s-coco 480x640 (12-13): 43.672 -> 16.564 ms (2.64x), peak reserved 90 -> 134 MiB.
    ("rtdetrv4-s-coco@1", "kernels", "float16", "u8-chw-rgb-planar", (480, 640)): _profiles(
        (
            (
                "cudnn_hacc@cudnn90300",
                "detr_ops@5548b3f667e8:sm_87",
                "dw_conv@385f62689c48:sm_87",
                "fvm_conv@ceb960b5dd29:sm_87",
            ),
            ("238a3f6537bf3b75b55e73f91f9d4cec8d21259b4908b3f21896f3e038b5a3ee",),
        ),
        _TORCH_211_ORIN,
    ),
    # rtdetrv4-s-coco 720x1280 (12-13): 42.349 -> 15.799 ms (2.68x), peak reserved 106 -> 128 MiB.
    ("rtdetrv4-s-coco@1", "kernels", "float16", "u8-chw-rgb-planar", (720, 1280)): _profiles(
        (
            (
                "cudnn_hacc@cudnn90300",
                "detr_ops@5548b3f667e8:sm_87",
                "dw_conv@385f62689c48:sm_87",
                "fvm_conv@ceb960b5dd29:sm_87",
            ),
            ("238a3f6537bf3b75b55e73f91f9d4cec8d21259b4908b3f21896f3e038b5a3ee",),
        ),
        _TORCH_211_ORIN,
    ),
    # rtdetrv4-s-coco 800x1344 (12-13): 42.560 -> 15.896 ms (2.68x), peak reserved 112 -> 134 MiB.
    ("rtdetrv4-s-coco@1", "kernels", "float16", "u8-chw-rgb-planar", (800, 1344)): _profiles(
        (
            (
                "cudnn_hacc@cudnn90300",
                "detr_ops@5548b3f667e8:sm_87",
                "dw_conv@385f62689c48:sm_87",
                "fvm_conv@ceb960b5dd29:sm_87",
            ),
            ("238a3f6537bf3b75b55e73f91f9d4cec8d21259b4908b3f21896f3e038b5a3ee",),
        ),
        _TORCH_211_ORIN,
    ),
    # rtmdet-s-coco 480x640 (12-13): 18.710 -> 13.763 ms (1.36x), peak reserved 64 -> 122 MiB.
    ("rtmdet-s-coco@1", "kernels", "float16", "u8-chw-rgb-planar", (480, 640)): _profiles(
        (
            (
                "cudnn_hacc@cudnn90300",
                "fvm_conv@ceb960b5dd29:sm_87",
                "fvm_extra@f4ed85605d3f:sm_87",
                "fvm_mb@055dee27c530:sm_87",
                "fvm_r3@f82678bf82e5:sm_87",
            ),
            ("387a891e157cf0ab57d76b3ffc17bf77247089d672532427930b3140f9e789d6",),
        ),
        _TORCH_211_ORIN,
    ),
    # rtmdet-s-coco 720x1280 (12-13): 18.472 -> 14.362 ms (1.29x), peak reserved 68 -> 116 MiB.
    ("rtmdet-s-coco@1", "kernels", "float16", "u8-chw-rgb-planar", (720, 1280)): _profiles(
        (
            (
                "cudnn_hacc@cudnn90300",
                "fvm_conv@ceb960b5dd29:sm_87",
                "fvm_extra@f4ed85605d3f:sm_87",
                "fvm_mb@055dee27c530:sm_87",
                "fvm_r3@f82678bf82e5:sm_87",
            ),
            ("387a891e157cf0ab57d76b3ffc17bf77247089d672532427930b3140f9e789d6",),
        ),
        _TORCH_211_ORIN,
    ),
    # rtmdet-s-coco 800x1344 (12-13): 19.847 -> 15.579 ms (1.27x), peak reserved 86 -> 120 MiB.
    ("rtmdet-s-coco@1", "kernels", "float16", "u8-chw-rgb-planar", (800, 1344)): _profiles(
        (
            (
                "cudnn_hacc@cudnn90300",
                "fvm_conv@ceb960b5dd29:sm_87",
                "fvm_extra@f4ed85605d3f:sm_87",
                "fvm_mb@055dee27c530:sm_87",
                "fvm_r3@f82678bf82e5:sm_87",
            ),
            ("387a891e157cf0ab57d76b3ffc17bf77247089d672532427930b3140f9e789d6",),
        ),
        _TORCH_211_ORIN,
    ),
    # rtmdet-tiny-coco 800x1344 (12-13): 17.698 -> 14.155 ms (1.25x), peak reserved 62 -> 92 MiB.
    ("rtmdet-tiny-coco@1", "kernels", "float16", "u8-chw-rgb-planar", (800, 1344)): _profiles(
        (
            (
                "cudnn_hacc@cudnn90300",
                "fvm_conv@ceb960b5dd29:sm_87",
                "fvm_extra@f4ed85605d3f:sm_87",
                "fvm_mb@055dee27c530:sm_87",
                "fvm_r3@f82678bf82e5:sm_87",
            ),
            ("78e30dcce0c6f594eaff0d6977b84b4103688b4aff0ad1aa16008a8cc854a7fb",),
        ),
        _TORCH_211_ORIN,
    ),
    # rtmo-s 480x640 (12-13): 29.941 -> 19.316 ms (1.55x), peak reserved 82 -> 178 MiB.
    ("rtmo-s@1", "kernels", "float16", "pose-image", (("f32-chw-contiguous", (3, 480, 640)),)): _profiles(
        (
            (
                "box_nms@c6e28a71bde1:sm_87",
                "cudnn_hacc@cudnn90300",
                "fvm_conv@ceb960b5dd29:sm_87",
                "fvm_extra@f4ed85605d3f:sm_87",
                "fvm_mb@055dee27c530:sm_87",
                "fvm_r3@f82678bf82e5:sm_87",
                "pose_warp@8600cdf7168e:sm_87",
            ),
            ("dac2bf749bbfb51e69ca577ca0327dff4433e3be9a56b782f0b7ef94fb45247e",),
        ),
        _TORCH_211_ORIN,
    ),
    # rtmo-s 720x1280 (12-13): 25.166 -> 15.756 ms (1.60x), peak reserved 98 -> 114 MiB.
    ("rtmo-s@1", "kernels", "float16", "pose-image", (("f32-chw-contiguous", (3, 720, 1280)),)): _profiles(
        (
            (
                "box_nms@c6e28a71bde1:sm_87",
                "cudnn_hacc@cudnn90300",
                "fvm_conv@ceb960b5dd29:sm_87",
                "fvm_extra@f4ed85605d3f:sm_87",
                "fvm_mb@055dee27c530:sm_87",
                "fvm_r3@f82678bf82e5:sm_87",
                "pose_warp@8600cdf7168e:sm_87",
            ),
            ("dac2bf749bbfb51e69ca577ca0327dff4433e3be9a56b782f0b7ef94fb45247e",),
        ),
        _TORCH_211_ORIN,
    ),
    # rtmo-s 1080x1920 (12-13): 25.476 -> 16.114 ms (1.58x), peak reserved 114 -> 140 MiB.
    ("rtmo-s@1", "kernels", "float16", "pose-image", (("f32-chw-contiguous", (3, 1080, 1920)),)): _profiles(
        (
            (
                "box_nms@c6e28a71bde1:sm_87",
                "cudnn_hacc@cudnn90300",
                "fvm_conv@ceb960b5dd29:sm_87",
                "fvm_extra@f4ed85605d3f:sm_87",
                "fvm_mb@055dee27c530:sm_87",
                "fvm_r3@f82678bf82e5:sm_87",
                "pose_warp@8600cdf7168e:sm_87",
            ),
            ("dac2bf749bbfb51e69ca577ca0327dff4433e3be9a56b782f0b7ef94fb45247e",),
        ),
        _TORCH_211_ORIN,
    ),
    # rtmo-t 1080x1920 (12-13): 25.346 -> 10.019 ms (2.53x), peak reserved 108 -> 88 MiB.
    ("rtmo-t@1", "kernels", "float16", "pose-image", (("f32-chw-contiguous", (3, 1080, 1920)),)): _profiles(
        (
            (
                "box_nms@c6e28a71bde1:sm_87",
                "cudnn_hacc@cudnn90300",
                "fvm_conv@ceb960b5dd29:sm_87",
                "fvm_extra@f4ed85605d3f:sm_87",
                "fvm_mb@055dee27c530:sm_87",
                "fvm_r3@f82678bf82e5:sm_87",
                "pose_warp@8600cdf7168e:sm_87",
            ),
            ("f48f75cbd59d7026b1d18378ef3e408c80f25b50144ba07deeebc4dc5e54714c",),
        ),
        _TORCH_211_ORIN,
    ),
    # rtmo-t 480x640 (12-13): 30.353 -> 13.658 ms (2.22x), peak reserved 78 -> 110 MiB.
    ("rtmo-t@1", "kernels", "float16", "pose-image", (("f32-chw-contiguous", (3, 480, 640)),)): _profiles(
        (
            (
                "box_nms@c6e28a71bde1:sm_87",
                "cudnn_hacc@cudnn90300",
                "fvm_conv@ceb960b5dd29:sm_87",
                "fvm_extra@f4ed85605d3f:sm_87",
                "fvm_mb@055dee27c530:sm_87",
                "fvm_r3@f82678bf82e5:sm_87",
                "pose_warp@8600cdf7168e:sm_87",
            ),
            ("f48f75cbd59d7026b1d18378ef3e408c80f25b50144ba07deeebc4dc5e54714c",),
        ),
        _TORCH_211_ORIN,
    ),
    # rtmo-t 720x1280 (12-13): 29.478 -> 13.212 ms (2.23x), peak reserved 74 -> 122 MiB.
    ("rtmo-t@1", "kernels", "float16", "pose-image", (("f32-chw-contiguous", (3, 720, 1280)),)): _profiles(
        (
            (
                "box_nms@c6e28a71bde1:sm_87",
                "cudnn_hacc@cudnn90300",
                "fvm_conv@ceb960b5dd29:sm_87",
                "fvm_extra@f4ed85605d3f:sm_87",
                "fvm_mb@055dee27c530:sm_87",
                "fvm_r3@f82678bf82e5:sm_87",
                "pose_warp@8600cdf7168e:sm_87",
            ),
            ("f48f75cbd59d7026b1d18378ef3e408c80f25b50144ba07deeebc4dc5e54714c",),
        ),
        _TORCH_211_ORIN,
    ),
    # rtmpose-m 480x640 (12-13): 15.385 -> 14.282 ms (1.08x), peak reserved 92 -> 144 MiB.
    (
        "rtmpose-m@1",
        "kernels",
        "float16",
        "pose-boxes",
        (("f32-chw-contiguous", (3, 480, 640)), ("f32-p4-cuda-contiguous", (5, 4))),
    ): _profiles(
        (
            (
                "cudnn_hacc@cudnn90300",
                "fvm_conv@ceb960b5dd29:sm_87",
                "fvm_extra@f4ed85605d3f:sm_87",
                "fvm_mb@055dee27c530:sm_87",
                "fvm_r3@f82678bf82e5:sm_87",
                "pose_warp@8600cdf7168e:sm_87",
            ),
            ("e48f03d0cfe1285ee8b6d3457ac3ce33a4594a92b080053ab1ec4a7e300975f2",),
        ),
        _TORCH_211_ORIN,
    ),
    # rtmpose-t 480x640 (12-13): 12.899 -> 7.727 ms (1.67x), peak reserved 50 -> 76 MiB.
    (
        "rtmpose-t@1",
        "kernels",
        "float16",
        "pose-boxes",
        (("f32-chw-contiguous", (3, 480, 640)), ("f32-p4-cuda-contiguous", (5, 4))),
    ): _profiles(
        (
            (
                "cudnn_hacc@cudnn90300",
                "fvm_conv@ceb960b5dd29:sm_87",
                "fvm_extra@f4ed85605d3f:sm_87",
                "fvm_mb@055dee27c530:sm_87",
                "fvm_r3@f82678bf82e5:sm_87",
                "pose_warp@8600cdf7168e:sm_87",
            ),
            ("026a1439c5695f74f2e6e744427fc8190b57d630923eb772c1e9b4409a036f2f",),
        ),
        _TORCH_211_ORIN,
    ),
    # segformer-b0-ade20k 1024x2048 (12-13): 24.639 -> 20.419 ms (1.21x), peak reserved 112 -> 172 MiB.
    ("segformer-b0-ade20k@1", "kernels", "float16", "f32-bchw-contiguous", (1024, 2048)): _profiles(
        (
            (
                "cudnn_hacc@cudnn90300",
                "fvm_conv@ceb960b5dd29:sm_87",
                "fvm_extra@f4ed85605d3f:sm_87",
                "fvm_mb@055dee27c530:sm_87",
                "fvm_r3@f82678bf82e5:sm_87",
                "seg_up@35b8eb9187a2:sm_87",
                "torch_ln@3b6bb6d1c902:sm_87",
                "window_norm@b5c8f77dd41d:sm_87",
            ),
            (
                "209caa9091e4632f7c8883c11170cd08ad29af68b23c09590aa4a5befb1a2a7f",
                "6ae39addd01de6b1b8bde2cf677d43a5cd733424b8d186de3f95d1c51fee23f9",
            ),
        ),
        _TORCH_211_ORIN,
    ),
    # segformer-b0-ade20k 1080x1920 (12-13): 23.773 -> 18.997 ms (1.25x), peak reserved 110 -> 190 MiB.
    ("segformer-b0-ade20k@1", "kernels", "float16", "f32-bchw-contiguous", (1080, 1920)): _profiles(
        (
            (
                "cudnn_hacc@cudnn90300",
                "fvm_conv@ceb960b5dd29:sm_87",
                "fvm_extra@f4ed85605d3f:sm_87",
                "fvm_mb@055dee27c530:sm_87",
                "fvm_r3@f82678bf82e5:sm_87",
                "seg_up@35b8eb9187a2:sm_87",
                "torch_ln@3b6bb6d1c902:sm_87",
                "window_norm@b5c8f77dd41d:sm_87",
            ),
            (
                "209caa9091e4632f7c8883c11170cd08ad29af68b23c09590aa4a5befb1a2a7f",
                "6ae39addd01de6b1b8bde2cf677d43a5cd733424b8d186de3f95d1c51fee23f9",
            ),
        ),
        _TORCH_211_ORIN,
    ),
    # segformer-b0-ade20k 480x640 (12-13): 21.619 -> 13.519 ms (1.60x), peak reserved 78 -> 102 MiB.
    ("segformer-b0-ade20k@1", "kernels", "float16", "f32-bchw-contiguous", (480, 640)): _profiles(
        (
            (
                "cudnn_hacc@cudnn90300",
                "fvm_conv@ceb960b5dd29:sm_87",
                "fvm_extra@f4ed85605d3f:sm_87",
                "fvm_mb@055dee27c530:sm_87",
                "fvm_r3@f82678bf82e5:sm_87",
                "seg_up@35b8eb9187a2:sm_87",
                "torch_ln@3b6bb6d1c902:sm_87",
                "window_norm@b5c8f77dd41d:sm_87",
            ),
            (
                "209caa9091e4632f7c8883c11170cd08ad29af68b23c09590aa4a5befb1a2a7f",
                "6ae39addd01de6b1b8bde2cf677d43a5cd733424b8d186de3f95d1c51fee23f9",
            ),
        ),
        _TORCH_211_ORIN,
    ),
    # segformer-b0-ade20k 720x1280 (12-13): 23.193 -> 18.019 ms (1.29x), peak reserved 94 -> 134 MiB.
    ("segformer-b0-ade20k@1", "kernels", "float16", "f32-bchw-contiguous", (720, 1280)): _profiles(
        (
            (
                "cudnn_hacc@cudnn90300",
                "fvm_conv@ceb960b5dd29:sm_87",
                "fvm_extra@f4ed85605d3f:sm_87",
                "fvm_mb@055dee27c530:sm_87",
                "fvm_r3@f82678bf82e5:sm_87",
                "seg_up@35b8eb9187a2:sm_87",
                "torch_ln@3b6bb6d1c902:sm_87",
                "window_norm@b5c8f77dd41d:sm_87",
            ),
            (
                "209caa9091e4632f7c8883c11170cd08ad29af68b23c09590aa4a5befb1a2a7f",
                "6ae39addd01de6b1b8bde2cf677d43a5cd733424b8d186de3f95d1c51fee23f9",
            ),
        ),
        _TORCH_211_ORIN,
    ),
    # shufflenet_v2_x1_0.tv_in1k 224x224 (12-13): 3.614 -> 3.189 ms (1.13x), peak reserved 36 -> 58 MiB.
    ("shufflenet_v2_x1_0.tv_in1k@1", "kernels", "float16", "f32-bchw-contiguous", (224, 224)): _profiles(
        (
            (
                "cudnn_hacc@cudnn90300",
                "fvm_conv@ceb960b5dd29:sm_87",
                "fvm_extra@f4ed85605d3f:sm_87",
                "fvm_mb@055dee27c530:sm_87",
                "fvm_r3@f82678bf82e5:sm_87",
            ),
            ("5666bf0f80d1e7f8fb61f6a65742b9c27c37f3208c1f087cdcd7c1ec1aa8b848",),
        ),
        _TORCH_211_ORIN,
    ),
    # shvit_s1.in1k 224x224 (12-13): 20.471 -> 2.467 ms (8.30x), peak reserved 42 -> 58 MiB.
    ("shvit_s1.in1k@1", "kernels", "float16", "f32-bchw-contiguous", (224, 224)): _profiles(
        (
            (
                "cudnn_hacc@cudnn90300",
                "fvm_conv@ceb960b5dd29:sm_87",
                "fvm_extra@f4ed85605d3f:sm_87",
                "fvm_mb@055dee27c530:sm_87",
                "fvm_r3@f82678bf82e5:sm_87",
            ),
            ("ba604812c7952d9b9c90fc0790651bfc669df573ca3d3bfdbdaec619a3986fad",),
        ),
        _TORCH_211_ORIN,
    ),
    # siglip2-b16-256 224x224 (12-13): 17.285 -> 8.386 ms (2.06x), peak reserved 208 -> 234 MiB.
    ("siglip2-b16-256@1", "kernels", "float16", "f32-bchw-contiguous", (224, 224)): _profiles(
        (
            (
                "cudnn_hacc@cudnn90300",
                "fvm_conv@ceb960b5dd29:sm_87",
                "fvm_extra@f4ed85605d3f:sm_87",
                "fvm_mb@055dee27c530:sm_87",
                "fvm_r3@f82678bf82e5:sm_87",
                "torch_ln@3b6bb6d1c902:sm_87",
            ),
            ("13ab9d238865f89b14005c5e92a099add04cbfab331a64245acab813509cb2b0",),
        ),
        _TORCH_211_ORIN,
    ),
    # squeezenet1_1.tv_in1k 224x224 (12-13): 4.186 -> 1.757 ms (2.38x), peak reserved 10 -> 16 MiB.
    ("squeezenet1_1.tv_in1k@1", "kernels", "float16", "f32-bchw-contiguous", (224, 224)): _profiles(
        (
            (
                "cudnn_hacc@cudnn90300",
                "fvm_conv@ceb960b5dd29:sm_87",
                "fvm_extra@f4ed85605d3f:sm_87",
                "fvm_mb@055dee27c530:sm_87",
                "fvm_r3@f82678bf82e5:sm_87",
            ),
            ("b8a52dc049b60e4b6ab68ad0df457362afab8b6304b2febdc1650a5dab4d7e7b",),
        ),
        _TORCH_211_ORIN,
    ),
    # starnet_s1.in1k 224x224 (12-13): 12.914 -> 2.599 ms (4.97x), peak reserved 36 -> 48 MiB.
    ("starnet_s1.in1k@1", "kernels", "float16", "f32-bchw-contiguous", (224, 224)): _profiles(
        (
            (
                "cudnn_hacc@cudnn90300",
                "fvm_conv@ceb960b5dd29:sm_87",
                "fvm_extra@f4ed85605d3f:sm_87",
                "fvm_mb@055dee27c530:sm_87",
                "fvm_r3@f82678bf82e5:sm_87",
            ),
            ("314e10df155cf83fc10ba60a936139c99dd21398a3ac44ab9d80933c402aaccd",),
        ),
        _TORCH_211_ORIN,
    ),
    # swin_base_patch4_window7_224.ms_in22k_ft_in1k 224x224 (12-13): 34.597 -> 11.506 ms (3.01x),
    # peak reserved 218 -> 242 MiB.
    # graph_sized cuBLAS GEMMs, not bit-identical: max |diff| 0.0254; goldens pass.
    (
        "swin_base_patch4_window7_224.ms_in22k_ft_in1k@1",
        "kernels",
        "float16",
        "f32-bchw-contiguous",
        (224, 224),
    ): _profiles(
        (
            (
                "cudnn_hacc@cudnn90300",
                "fvm_conv@ceb960b5dd29:sm_87",
                "fvm_extra@f4ed85605d3f:sm_87",
                "fvm_mb@055dee27c530:sm_87",
                "fvm_r3@f82678bf82e5:sm_87",
            ),
            ("c5d8c5ec47726ea2f4fd2b60954972ffe9d765f2c166812ffc2b1d61eef02cb8",),
        ),
        _TORCH_211_ORIN,
    ),
    # tiny_vit_5m_224.dist_in22k_ft_in1k 224x224 (12-13): 14.884 -> 3.849 ms (3.87x), peak reserved 40 -> 64 MiB.
    ("tiny_vit_5m_224.dist_in22k_ft_in1k@1", "kernels", "float16", "f32-bchw-contiguous", (224, 224)): _profiles(
        (("fvm_conv@ceb960b5dd29:sm_87",), ("6887cbcb87b340515b477b1582bdada6a7cafff15720dd1a9c102b3aaa579c82",)),
        _TORCH_211_ORIN,
    ),
    # tipsv2-b14 224x224 (12-13): 13.895 -> 10.827 ms (1.28x), peak reserved 206 -> 232 MiB.
    ("tipsv2-b14@1", "kernels", "float16", "f32-bchw-contiguous", (224, 224)): _profiles(
        (
            ("dpt_fused@ce53793027e8:sm_87", "fastbb@5b37161647d8:sm_87"),
            ("c19aec1a777c381cc3d351b4882c56fc3041505c8f5b97535816a92dce3d20c5",),
        ),
        _TORCH_211_ORIN,
    ),
    # u2net 1080x1920 (12-13): 36.860 -> 29.266 ms (1.26x), peak reserved 236 -> 346 MiB.
    ("u2net@1", "kernels", "float16", "f32-bchw-contiguous", (1080, 1920)): _profiles(
        (
            (
                "cudnn_hacc@cudnn90300",
                "cutlass_conv@954ef2492f4c:sm_87",
                "fvm_conv@ceb960b5dd29:sm_87",
                "igev@c667aeac5bd3:sm_87",
                "resize_cat@23f7901ee7c0:sm_87",
                "resize_cat_px@963a7ffdd5fe:sm_87",
            ),
            ("10025a17f49cd3208afc342b589890e402ee63123d6f2d289a4a0903695cce58",),
        ),
        _TORCH_211_ORIN,
    ),
    # uvdoc 512x512 (12-12): 13.138 -> 8.201 ms (1.60x), peak reserved 62 -> 68 MiB.
    ("uvdoc@1", "kernels", "float16", "f32-bchw-contiguous", (512, 512)): _profiles(
        (
            ("cudnn_hacc@cudnn90300", "cutlass_conv@954ef2492f4c:sm_87", "igev@c667aeac5bd3:sm_87"),
            ("7e90861b8a516eb4bc51f84bd889cb77275743d2d1d3ca8091951ec9f2b7da23",),
        ),
        _TORCH_211_ORIN,
    ),
    # vit_base_patch16_224.augreg2_in21k_ft_in1k 224x224 (12-13): 13.512 -> 8.575 ms (1.58x),
    # peak reserved 208 -> 234 MiB.
    # graph_sized cuBLAS GEMMs, not bit-identical: max |diff| 0.0234; goldens pass.
    (
        "vit_base_patch16_224.augreg2_in21k_ft_in1k@1",
        "kernels",
        "float16",
        "f32-bchw-contiguous",
        (224, 224),
    ): _profiles(
        (
            (
                "cudnn_hacc@cudnn90300",
                "fvm_conv@ceb960b5dd29:sm_87",
                "fvm_extra@f4ed85605d3f:sm_87",
                "fvm_mb@055dee27c530:sm_87",
                "fvm_r3@f82678bf82e5:sm_87",
            ),
            ("32aa17d6e17b43500f531d5f6dc9bc93e56ed8841b8a75682e1bb295d722405b",),
        ),
        _TORCH_211_ORIN,
    ),
    # vitpose-plus-small 480x640 (12-13): 23.705 -> 22.508 ms (1.05x), peak reserved 122 -> 160 MiB.
    (
        "vitpose-plus-small@1",
        "kernels",
        "float16",
        "pose-boxes",
        (("f32-chw-contiguous", (3, 480, 640)), ("f32-p4-cuda-contiguous", (5, 4))),
    ): _profiles(
        (
            ("fvm_conv@ceb960b5dd29:sm_87", "torch_ln@3b6bb6d1c902:sm_87"),
            ("f7bad8ed09eeeb2a7de6b38faaa8a88d07838e23e9c06a2a782099bca7467cb9",),
        ),
        _TORCH_211_ORIN,
    ),
    # yolox-s 1080x1920 (12-13): 17.948 -> 13.918 ms (1.29x), peak reserved 114 -> 124 MiB.
    ("yolox-s@1", "kernels", "float16", "u8-chw-rgb-planar", (1080, 1920)): _profiles(
        (
            (
                "cudnn_hacc@cudnn90300",
                "fvm_conv@ceb960b5dd29:sm_87",
                "fvm_extra@f4ed85605d3f:sm_87",
                "fvm_mb@055dee27c530:sm_87",
                "fvm_r3@f82678bf82e5:sm_87",
            ),
            ("f55ded7181e1b0c13285c56e7790b8f0e8f8db590fe4edb37f0b7f345c913a30",),
        ),
        _TORCH_211_ORIN,
    ),
    # yolox-s 480x640 (12-13): 14.731 -> 10.516 ms (1.40x), peak reserved 60 -> 120 MiB.
    ("yolox-s@1", "kernels", "float16", "u8-chw-rgb-planar", (480, 640)): _profiles(
        (
            (
                "cudnn_hacc@cudnn90300",
                "fvm_conv@ceb960b5dd29:sm_87",
                "fvm_extra@f4ed85605d3f:sm_87",
                "fvm_mb@055dee27c530:sm_87",
                "fvm_r3@f82678bf82e5:sm_87",
            ),
            ("f55ded7181e1b0c13285c56e7790b8f0e8f8db590fe4edb37f0b7f345c913a30",),
        ),
        _TORCH_211_ORIN,
    ),
    # yolox-s 720x1280 (12-13): 16.698 -> 12.655 ms (1.32x), peak reserved 78 -> 120 MiB.
    ("yolox-s@1", "kernels", "float16", "u8-chw-rgb-planar", (720, 1280)): _profiles(
        (
            (
                "cudnn_hacc@cudnn90300",
                "fvm_conv@ceb960b5dd29:sm_87",
                "fvm_extra@f4ed85605d3f:sm_87",
                "fvm_mb@055dee27c530:sm_87",
                "fvm_r3@f82678bf82e5:sm_87",
            ),
            ("f55ded7181e1b0c13285c56e7790b8f0e8f8db590fe4edb37f0b7f345c913a30",),
        ),
        _TORCH_211_ORIN,
    ),
    # yolox-s 800x1344 (12-13): 18.353 -> 13.880 ms (1.32x), peak reserved 84 -> 122 MiB.
    ("yolox-s@1", "kernels", "float16", "u8-chw-rgb-planar", (800, 1344)): _profiles(
        (
            (
                "cudnn_hacc@cudnn90300",
                "fvm_conv@ceb960b5dd29:sm_87",
                "fvm_extra@f4ed85605d3f:sm_87",
                "fvm_mb@055dee27c530:sm_87",
                "fvm_r3@f82678bf82e5:sm_87",
            ),
            ("f55ded7181e1b0c13285c56e7790b8f0e8f8db590fe4edb37f0b7f345c913a30",),
        ),
        _TORCH_211_ORIN,
    ),
    # yolox-tiny 1080x1920 (12-13): 17.272 -> 7.442 ms (2.32x), peak reserved 108 -> 114 MiB.
    ("yolox-tiny@1", "kernels", "float16", "u8-chw-rgb-planar", (1080, 1920)): _profiles(
        (
            (
                "cudnn_hacc@cudnn90300",
                "fvm_conv@ceb960b5dd29:sm_87",
                "fvm_extra@f4ed85605d3f:sm_87",
                "fvm_mb@055dee27c530:sm_87",
                "fvm_r3@f82678bf82e5:sm_87",
            ),
            ("9de513de589ac98bb92d3bca53b5af7b9acfa9b0bacb831f7999d0f7afaee8f0",),
        ),
        _TORCH_211_ORIN,
    ),
    # yolox-tiny 480x640 (12-13): 15.898 -> 6.067 ms (2.62x), peak reserved 36 -> 90 MiB.
    ("yolox-tiny@1", "kernels", "float16", "u8-chw-rgb-planar", (480, 640)): _profiles(
        (
            (
                "cudnn_hacc@cudnn90300",
                "fvm_conv@ceb960b5dd29:sm_87",
                "fvm_extra@f4ed85605d3f:sm_87",
                "fvm_mb@055dee27c530:sm_87",
                "fvm_r3@f82678bf82e5:sm_87",
            ),
            ("9de513de589ac98bb92d3bca53b5af7b9acfa9b0bacb831f7999d0f7afaee8f0",),
        ),
        _TORCH_211_ORIN,
    ),
    # yolox-tiny 720x1280 (12-13): 17.512 -> 7.283 ms (2.40x), peak reserved 60 -> 88 MiB.
    ("yolox-tiny@1", "kernels", "float16", "u8-chw-rgb-planar", (720, 1280)): _profiles(
        (
            (
                "cudnn_hacc@cudnn90300",
                "fvm_conv@ceb960b5dd29:sm_87",
                "fvm_extra@f4ed85605d3f:sm_87",
                "fvm_mb@055dee27c530:sm_87",
                "fvm_r3@f82678bf82e5:sm_87",
            ),
            ("9de513de589ac98bb92d3bca53b5af7b9acfa9b0bacb831f7999d0f7afaee8f0",),
        ),
        _TORCH_211_ORIN,
    ),
    # yolox-tiny 800x1344 (12-13): 16.960 -> 7.267 ms (2.33x), peak reserved 62 -> 90 MiB.
    ("yolox-tiny@1", "kernels", "float16", "u8-chw-rgb-planar", (800, 1344)): _profiles(
        (
            (
                "cudnn_hacc@cudnn90300",
                "fvm_conv@ceb960b5dd29:sm_87",
                "fvm_extra@f4ed85605d3f:sm_87",
                "fvm_mb@055dee27c530:sm_87",
                "fvm_r3@f82678bf82e5:sm_87",
            ),
            ("9de513de589ac98bb92d3bca53b5af7b9acfa9b0bacb831f7999d0f7afaee8f0",),
        ),
        _TORCH_211_ORIN,
    ),
    # yunet-n 480x640 (12-13): 6.393 -> 3.600 ms (1.78x), peak reserved 24 -> 48 MiB.
    ("yunet-n@1", "kernels", "float16", "pose-image", (("f32-chw-contiguous", (3, 480, 640)),)): _profiles(
        (
            (
                "box_nms@c6e28a71bde1:sm_87",
                "cudnn_hacc@cudnn90300",
                "fvm_conv@ceb960b5dd29:sm_87",
                "fvm_extra@f4ed85605d3f:sm_87",
                "fvm_mb@055dee27c530:sm_87",
                "fvm_r3@f82678bf82e5:sm_87",
            ),
            ("9c7c9e14a4d60e57491d77e4d8b0d451bd834f300e05c0dea7fd1f6533817b06",),
        ),
        _TORCH_211_ORIN,
    ),
    # zipdepth-base 994x1482 (12-13): 12.273 -> 9.690 ms (1.27x), peak reserved 86 -> 168 MiB.
    ("zipdepth-base@1", "kernels", "float16", "f32-bchw-contiguous", (994, 1482)): _profiles(
        (("fvm_conv@ceb960b5dd29:sm_87",), ("a55910bb0b99c8c5e641cb9206e810b269690ad94e8a2ef08c827c4679391a65",)),
        _TORCH_211_ORIN,
    ),
    # coatnet_nano_rw_224.sw_in1k 224x224 (12-13): 21.352 -> 5.268 ms (4.05x), peak reserved 68 -> 130 MiB.
    ("coatnet_nano_rw_224.sw_in1k@1", "kernels", "float16", "f32-bchw-contiguous", (224, 224)): _profiles(
        (
            (
                "cudnn_hacc@cudnn90300",
                "fvm_conv@ceb960b5dd29:sm_87",
                "fvm_extra@f4ed85605d3f:sm_87",
                "fvm_mb@055dee27c530:sm_87",
                "fvm_r3@f82678bf82e5:sm_87",
            ),
            ("555f9ea6286c8c2aed425a96fd6f2b00308e3974e318b6daf3918e81c1838a6e",),
        ),
        _TORCH_211_ORIN,
    ),
    # focalnet_tiny_srf.ms_in1k 224x224 (12-13): 27.004 -> 7.620 ms (3.54x), peak reserved 102 -> 154 MiB.
    ("focalnet_tiny_srf.ms_in1k@1", "kernels", "float16", "f32-bchw-contiguous", (224, 224)): _profiles(
        (
            (
                "cudnn_hacc@cudnn90300",
                "fvm_conv@ceb960b5dd29:sm_87",
                "fvm_extra@f4ed85605d3f:sm_87",
                "fvm_mb@055dee27c530:sm_87",
                "fvm_r3@f82678bf82e5:sm_87",
            ),
            ("fc5ae22ca9759f171412c54b6a866c0ca704946c5a92a011638fa6d2a052ce62",),
        ),
        _TORCH_211_ORIN,
    ),
    # geocalib-pinhole 1080x1920 (12-13): 317.659 -> 211.358 ms (1.50x), peak reserved 330 -> 474 MiB.
    ("geocalib-pinhole@1", "kernels", "float16", "f32-bchw-contiguous", (1080, 1920)): _profiles(
        (("cudnn_hacc@cudnn90300",), ("86d6aeacd8bbd974c59ce39f61854e00d36911c732ad89be471476fd708722ac",)),
        _TORCH_211_ORIN,
    ),
    # geocalib-pinhole 480x640 (12-13): 297.275 -> 159.368 ms (1.87x), peak reserved 250 -> 330 MiB.
    ("geocalib-pinhole@1", "kernels", "float16", "f32-bchw-contiguous", (480, 640)): _profiles(
        (("cudnn_hacc@cudnn90300",), ("86d6aeacd8bbd974c59ce39f61854e00d36911c732ad89be471476fd708722ac",)),
        _TORCH_211_ORIN,
    ),
    # fastvit_t8.apple_dist_in1k 256x256 (12-16): 7.875 -> 2.981 ms (2.64x), peak reserved 34 -> 62 MiB.
    ("fastvit_t8.apple_dist_in1k@1", "kernels", "float16", "f32-bchw-contiguous", (256, 256)): _profiles(
        (
            (
                "cudnn_hacc@cudnn90300",
                "fvm_conv@ceb960b5dd29:sm_87",
                "fvm_extra@f4ed85605d3f:sm_87",
                "fvm_mb@055dee27c530:sm_87",
                "fvm_r3@f82678bf82e5:sm_87",
            ),
            ("9e31da81a225d20bc9e326baf1cc88ccc0e68fe2c43ea0154a870c409747f6aa",),
        ),
        _TORCH_211_ORIN,
    ),
    # rtmdet-nano-person 800x1344 (12-16): 24.690 -> 5.871 ms (4.21x), peak reserved 50 -> 48 MiB.
    ("rtmdet-nano-person@1", "kernels", "float16", "u8-chw-rgb-planar", (800, 1344)): _profiles(
        (
            (
                "cudnn_hacc@cudnn90300",
                "fvm_conv@ceb960b5dd29:sm_87",
                "fvm_extra@f4ed85605d3f:sm_87",
                "fvm_mb@055dee27c530:sm_87",
                "fvm_r3@f82678bf82e5:sm_87",
            ),
            ("05d8511e7b3fabc62e27d2f624179e004ad14ee63a86ca9d9d22c88f3db0eee1",),
        ),
        _TORCH_211_ORIN,
    ),
    # starnet_s2.in1k 224x224 (12-16): 11.215 -> 2.410 ms (4.65x), peak reserved 34 -> 48 MiB.
    ("starnet_s2.in1k@1", "kernels", "float16", "f32-bchw-contiguous", (224, 224)): _profiles(
        (
            (
                "cudnn_hacc@cudnn90300",
                "fvm_conv@ceb960b5dd29:sm_87",
                "fvm_extra@f4ed85605d3f:sm_87",
                "fvm_mb@055dee27c530:sm_87",
                "fvm_r3@f82678bf82e5:sm_87",
            ),
            ("dc73c27d1b714e2642fa78343a31f1d98e2013bd26d598b916394bfc0ea15999",),
        ),
        _TORCH_211_ORIN,
    ),
    # u2netp 1080x1920 (12-16): 39.487 -> 15.810 ms (2.50x), peak reserved 134 -> 138 MiB.
    ("u2netp@1", "kernels", "float16", "f32-bchw-contiguous", (1080, 1920)): _profiles(
        (
            (
                "cudnn_hacc@cudnn90300",
                "cutlass_conv@954ef2492f4c:sm_87",
                "fvm_conv@ceb960b5dd29:sm_87",
                "igev@c667aeac5bd3:sm_87",
                "resize_cat@23f7901ee7c0:sm_87",
                "resize_cat_px@963a7ffdd5fe:sm_87",
            ),
            ("e7567cde013fb64813973ce6e1ecc25a80c05c3ca7adbc5a54f3c3d90991b854",),
        ),
        _TORCH_211_ORIN,
    ),
    # deim-n-coco 800x1344 (12-16): 38.004 -> 9.835 ms (3.86x), peak reserved 78 -> 82 MiB.
    ("deim-n-coco@1", "kernels", "float16", "u8-chw-rgb-planar", (800, 1344)): _profiles(
        (
            (
                "cudnn_hacc@cudnn90300",
                "detr_ops@5548b3f667e8:sm_87",
                "dw_conv@385f62689c48:sm_87",
                "fvm_conv@ceb960b5dd29:sm_87",
            ),
            ("8536a97a57bad2951cb4679e8578be225e4a19db678ab568a44e538f4f0fc917",),
        ),
        _TORCH_211_ORIN,
    ),
    # pe-spatial-t16-512 224x224 (12-16): 16.262 -> 2.914 ms (5.58x), peak reserved 36 -> 42 MiB.
    ("pe-spatial-t16-512@1", "kernels", "float16", "f32-bchw-contiguous", (224, 224)): _profiles(
        (
            (
                "cudnn_hacc@cudnn90300",
                "fvm_conv@ceb960b5dd29:sm_87",
                "fvm_extra@f4ed85605d3f:sm_87",
                "fvm_mb@055dee27c530:sm_87",
                "fvm_r3@f82678bf82e5:sm_87",
            ),
            ("7242055f36d8973c569cfdd1c26ebdef0f4c00e8e4acdad1a7ffc6e94fa8043a",),
        ),
        _TORCH_211_ORIN,
    ),
    # repvit_m0_9.dist_450e_in1k 224x224 (12-16): 15.784 -> 2.975 ms (5.31x), peak reserved 36 -> 46 MiB.
    ("repvit_m0_9.dist_450e_in1k@1", "kernels", "float16", "f32-bchw-contiguous", (224, 224)): _profiles(
        (
            (
                "cudnn_hacc@cudnn90300",
                "fvm_conv@ceb960b5dd29:sm_87",
                "fvm_extra@f4ed85605d3f:sm_87",
                "fvm_mb@055dee27c530:sm_87",
                "fvm_r3@f82678bf82e5:sm_87",
            ),
            ("c2dd32622df856ea7a68d6b241c1623f0e6fbec8acde381a3519cb5a5463e9cf",),
        ),
        _TORCH_211_ORIN,
    ),
    # starnet_s3.in1k 224x224 (12-16): 13.762 -> 2.866 ms (4.80x), peak reserved 42 -> 58 MiB.
    ("starnet_s3.in1k@1", "kernels", "float16", "f32-bchw-contiguous", (224, 224)): _profiles(
        (
            (
                "cudnn_hacc@cudnn90300",
                "fvm_conv@ceb960b5dd29:sm_87",
                "fvm_extra@f4ed85605d3f:sm_87",
                "fvm_mb@055dee27c530:sm_87",
                "fvm_r3@f82678bf82e5:sm_87",
            ),
            ("7fbdee07ac6b324626b0998361fc194b565529beec8fe61bc0b1039954af0cec",),
        ),
        _TORCH_211_ORIN,
    ),
    # parseq-tiny 32x128 (12-16): 39.047 -> 5.012 ms (7.79x), peak reserved 34 -> 80 MiB.
    # Eager kernels was slower than portable (launch-bound: GPU 4 % busy).
    ("parseq-tiny@1", "kernels", "float16", "u8-chw-rgb-interleaved", (32, 128)): _profiles(
        (
            ("pil_resample@12b8d696657f:sm_87", "window_norm@b5c8f77dd41d:sm_87"),
            ("e7a21b543c98e67414a584c93b1dbb71c26e9463ae4aaa391d54e833660a4711",),
        ),
        _TORCH_211_ORIN,
    ),
    # efficientformerv2_s1.snap_dist_in1k 224x224 (12-16): 24.900 -> 3.676 ms (6.77x), reserved 66 -> 82 MiB, identical.
    ("efficientformerv2_s1.snap_dist_in1k@1", "kernels", "float16", "f32-bchw-contiguous", (224, 224)): _profiles(
        (
            (
                "cudnn_hacc@cudnn90300",
                "fvm_conv@ceb960b5dd29:sm_87",
                "fvm_extra@f4ed85605d3f:sm_87",
                "fvm_mb@055dee27c530:sm_87",
                "fvm_r3@f82678bf82e5:sm_87",
            ),
            ("3ef67aa25321c2a3d145e12ef4823e5f7da4356ed1656f9f1bd6b9af339e5655",),
        ),
        _TORCH_211_ORIN,
    ),
    # fastvit_t12.apple_dist_in1k 256x256 (12-16): 9.529 -> 3.508 ms (2.72x), reserved 38 -> 88 MiB, bit-identical.
    ("fastvit_t12.apple_dist_in1k@1", "kernels", "float16", "f32-bchw-contiguous", (256, 256)): _profiles(
        (
            (
                "cudnn_hacc@cudnn90300",
                "fvm_conv@ceb960b5dd29:sm_87",
                "fvm_extra@f4ed85605d3f:sm_87",
                "fvm_mb@055dee27c530:sm_87",
                "fvm_r3@f82678bf82e5:sm_87",
            ),
            ("eadebc66215173c3892da3bcb09b504c488aa242208cec16083d8d2b2c344fb0",),
        ),
        _TORCH_211_ORIN,
    ),
    # hgnetv2_b1.ssld_stage2_ft_in1k 224x224 (12-16): 13.614 -> 2.774 ms (4.91x), reserved 50 -> 76 MiB, bit-identical.
    ("hgnetv2_b1.ssld_stage2_ft_in1k@1", "kernels", "float16", "f32-bchw-contiguous", (224, 224)): _profiles(
        (
            (
                "cudnn_hacc@cudnn90300",
                "fvm_conv@ceb960b5dd29:sm_87",
                "fvm_extra@f4ed85605d3f:sm_87",
                "fvm_mb@055dee27c530:sm_87",
                "fvm_r3@f82678bf82e5:sm_87",
            ),
            ("4a9d49b24bcab4d76136c5468ba9c982962cad85dda3efae4484446592331957",),
        ),
        _TORCH_211_ORIN,
    ),
    # repvit_m1_0.dist_300e_in1k 224x224 (12-16): 17.100 -> 3.093 ms (5.53x), reserved 38 -> 54 MiB, bit-identical.
    ("repvit_m1_0.dist_300e_in1k@1", "kernels", "float16", "f32-bchw-contiguous", (224, 224)): _profiles(
        (
            (
                "cudnn_hacc@cudnn90300",
                "fvm_conv@ceb960b5dd29:sm_87",
                "fvm_extra@f4ed85605d3f:sm_87",
                "fvm_mb@055dee27c530:sm_87",
                "fvm_r3@f82678bf82e5:sm_87",
            ),
            ("792cf8a2e2651a1584bb5f23b9e38c3bfdf38da0dd2ecc6f0bdffa858356daa0",),
        ),
        _TORCH_211_ORIN,
    ),
    # repvit_m1_0.dist_450e_in1k 224x224 (12-16): 16.026 -> 3.087 ms (5.19x), reserved 38 -> 54 MiB, bit-identical.
    ("repvit_m1_0.dist_450e_in1k@1", "kernels", "float16", "f32-bchw-contiguous", (224, 224)): _profiles(
        (
            (
                "cudnn_hacc@cudnn90300",
                "fvm_conv@ceb960b5dd29:sm_87",
                "fvm_extra@f4ed85605d3f:sm_87",
                "fvm_mb@055dee27c530:sm_87",
                "fvm_r3@f82678bf82e5:sm_87",
            ),
            ("9350ed15b205ec9d4ebcde95333e8a9ad2ddda26510a358b57b81fd8a8fde055",),
        ),
        _TORCH_211_ORIN,
    ),
    # starnet_s4.in1k 224x224 (12-16): 19.376 -> 3.548 ms (5.46x), reserved 44 -> 68 MiB, bit-identical.
    ("starnet_s4.in1k@1", "kernels", "float16", "f32-bchw-contiguous", (224, 224)): _profiles(
        (
            (
                "cudnn_hacc@cudnn90300",
                "fvm_conv@ceb960b5dd29:sm_87",
                "fvm_extra@f4ed85605d3f:sm_87",
                "fvm_mb@055dee27c530:sm_87",
                "fvm_r3@f82678bf82e5:sm_87",
            ),
            ("6d75002d5e77457c6a2fb5cbfe6d32f3504fbe8085792e8b701448a246b65911",),
        ),
        _TORCH_211_ORIN,
    ),
    # zipdepth-base-npu 384x384 (12-16): 9.710 -> 5.125 ms (1.89x), reserved 50 -> 76 MiB, bit-identical.
    ("zipdepth-base-npu@1", "kernels", "float16", "f32-bchw-contiguous", (384, 384)): _profiles(
        (("fvm_conv@ceb960b5dd29:sm_87",), ("627c04fda584133ead4310074884a4a037061b4c01ba86e73e492ea30fab570d",)),
        _TORCH_211_ORIN,
    ),
    # repvit_m1_1.dist_300e_in1k 224x224 (12-16): 15.806 -> 3.114 ms (5.08x), reserved 42 -> 58 MiB, identical.
    ("repvit_m1_1.dist_300e_in1k@1", "kernels", "float16", "f32-bchw-contiguous", (224, 224)): _profiles(
        (
            (
                "cudnn_hacc@cudnn90300",
                "fvm_conv@ceb960b5dd29:sm_87",
                "fvm_extra@f4ed85605d3f:sm_87",
                "fvm_mb@055dee27c530:sm_87",
                "fvm_r3@f82678bf82e5:sm_87",
            ),
            ("0c1a155cef8febda765b17e27a6a8d5c201281bf8247700f9aa311cbaa5f47fb",),
        ),
        _TORCH_211_ORIN,
    ),
    # repvit_m1_1.dist_450e_in1k 224x224 (12-16): 14.724 -> 3.080 ms (4.78x), reserved 42 -> 58 MiB, identical.
    ("repvit_m1_1.dist_450e_in1k@1", "kernels", "float16", "f32-bchw-contiguous", (224, 224)): _profiles(
        (
            (
                "cudnn_hacc@cudnn90300",
                "fvm_conv@ceb960b5dd29:sm_87",
                "fvm_extra@f4ed85605d3f:sm_87",
                "fvm_mb@055dee27c530:sm_87",
                "fvm_r3@f82678bf82e5:sm_87",
            ),
            ("071d227f69657c02d1bee8ae3317772ce7f9540af6f7865bf27e3f051e2cd160",),
        ),
        _TORCH_211_ORIN,
    ),
    # zipdepth-base-npu 994x1482 (12-16): 11.108 -> 8.254 ms (1.35x), reserved 86 -> 150 MiB, identical.
    ("zipdepth-base-npu@1", "kernels", "float16", "f32-bchw-contiguous", (994, 1482)): _profiles(
        (("fvm_conv@ceb960b5dd29:sm_87",), ("627c04fda584133ead4310074884a4a037061b4c01ba86e73e492ea30fab570d",)),
        _TORCH_211_ORIN,
    ),
    # deim-s-coco 800x1344 (12-16): 40.506 -> 16.161 ms (2.51x), reserved 112 -> 134 MiB, identical.
    ("deim-s-coco@1", "kernels", "float16", "u8-chw-rgb-planar", (800, 1344)): _profiles(
        (
            (
                "cudnn_hacc@cudnn90300",
                "detr_ops@5548b3f667e8:sm_87",
                "dw_conv@385f62689c48:sm_87",
                "fvm_conv@ceb960b5dd29:sm_87",
            ),
            ("a089c9eb798f8a0322e05f757fe8e8188eee34aa578788a35ec253bcec8a6b38",),
        ),
        _TORCH_211_ORIN,
    ),
    # tiny_vit_11m_224.dist_in22k_ft_in1k 224x224 (12-16): 14.225 -> 4.222 ms (3.37x), reserved 62 -> 66 MiB, identical.
    ("tiny_vit_11m_224.dist_in22k_ft_in1k@1", "kernels", "float16", "f32-bchw-contiguous", (224, 224)): _profiles(
        (("fvm_conv@ceb960b5dd29:sm_87",), ("b08354fdef9d217fc07df517162c1ae6f473e091c48b9575dc339e0bd538b1b6",)),
        _TORCH_211_ORIN,
    ),
    # efficientformerv2_s2.snap_dist_in1k 224x224 (12-17): 35.600 -> 5.144 ms (6.92x), reserved 88 -> 118 MiB, same.
    ("efficientformerv2_s2.snap_dist_in1k@1", "kernels", "float16", "f32-bchw-contiguous", (224, 224)): _profiles(
        (
            (
                "cudnn_hacc@cudnn90300",
                "fvm_conv@ceb960b5dd29:sm_87",
                "fvm_extra@f4ed85605d3f:sm_87",
                "fvm_mb@055dee27c530:sm_87",
                "fvm_r3@f82678bf82e5:sm_87",
            ),
            ("c46c28768173ee0e518b7cd94af1e832cb88d2115068a81386c08650cc22a24f",),
        ),
        _TORCH_211_ORIN,
    ),
    # hgnetv2_b2.ssld_stage2_ft_in1k 224x224 (12-17): 16.889 -> 3.472 ms (4.86x), reserved 46 -> 96 MiB, bit-identical.
    ("hgnetv2_b2.ssld_stage2_ft_in1k@1", "kernels", "float16", "f32-bchw-contiguous", (224, 224)): _profiles(
        (
            (
                "cudnn_hacc@cudnn90300",
                "fvm_conv@ceb960b5dd29:sm_87",
                "fvm_extra@f4ed85605d3f:sm_87",
                "fvm_mb@055dee27c530:sm_87",
                "fvm_r3@f82678bf82e5:sm_87",
            ),
            ("184700043cfb108f74b88537344f37ab97060d2e47afe1485c823e551b85655a",),
        ),
        _TORCH_211_ORIN,
    ),
    # shvit_s2.in1k 224x224 (12-17): 21.990 -> 3.012 ms (7.30x), reserved 48 -> 92 MiB, bit-identical.
    ("shvit_s2.in1k@1", "kernels", "float16", "f32-bchw-contiguous", (224, 224)): _profiles(
        (
            (
                "cudnn_hacc@cudnn90300",
                "fvm_conv@ceb960b5dd29:sm_87",
                "fvm_extra@f4ed85605d3f:sm_87",
                "fvm_mb@055dee27c530:sm_87",
                "fvm_r3@f82678bf82e5:sm_87",
            ),
            ("7a8861fe040a552ce75cf8d2dd7c443a69d51c56e8e5cc5d1219aa50677d0cee",),
        ),
        _TORCH_211_ORIN,
    ),
    # shvit_s3.in1k 224x224 (12-17): 21.830 -> 2.903 ms (7.52x), reserved 52 -> 98 MiB, bit-identical.
    ("shvit_s3.in1k@1", "kernels", "float16", "f32-bchw-contiguous", (224, 224)): _profiles(
        (
            (
                "cudnn_hacc@cudnn90300",
                "fvm_conv@ceb960b5dd29:sm_87",
                "fvm_extra@f4ed85605d3f:sm_87",
                "fvm_mb@055dee27c530:sm_87",
                "fvm_r3@f82678bf82e5:sm_87",
            ),
            ("1d34510f19259c4ea7840e63fa4ed69d0160478c310eeb8bbd092c4e38ca41f1",),
        ),
        _TORCH_211_ORIN,
    ),
    # repvit_m1_5.dist_300e_in1k 224x224 (12-17): 24.568 -> 4.380 ms (5.61x), reserved 54 -> 78 MiB, bit-identical.
    ("repvit_m1_5.dist_300e_in1k@1", "kernels", "float16", "f32-bchw-contiguous", (224, 224)): _profiles(
        (
            (
                "cudnn_hacc@cudnn90300",
                "fvm_conv@ceb960b5dd29:sm_87",
                "fvm_extra@f4ed85605d3f:sm_87",
                "fvm_mb@055dee27c530:sm_87",
                "fvm_r3@f82678bf82e5:sm_87",
            ),
            ("1df0cc52b089c5e3c2d6566eadcba0f508328a683f54b9170a55560f5ebe8ff0",),
        ),
        _TORCH_211_ORIN,
    ),
    # repvit_m1_5.dist_450e_in1k 224x224 (12-17): 26.192 -> 4.398 ms (5.96x), reserved 54 -> 78 MiB, bit-identical.
    ("repvit_m1_5.dist_450e_in1k@1", "kernels", "float16", "f32-bchw-contiguous", (224, 224)): _profiles(
        (
            (
                "cudnn_hacc@cudnn90300",
                "fvm_conv@ceb960b5dd29:sm_87",
                "fvm_extra@f4ed85605d3f:sm_87",
                "fvm_mb@055dee27c530:sm_87",
                "fvm_r3@f82678bf82e5:sm_87",
            ),
            ("222d8399b87bc23e6b57557284d9660e09ca9ec950b840a3147f865b6175838f",),
        ),
        _TORCH_211_ORIN,
    ),
    # coatnet_rmlp_nano_rw_224.sw_in1k 224x224 (12-17): 21.398 -> 5.653 ms (3.79x), reserved 68 -> 124 MiB, identical.
    ("coatnet_rmlp_nano_rw_224.sw_in1k@1", "kernels", "float16", "f32-bchw-contiguous", (224, 224)): _profiles(
        (
            (
                "cudnn_hacc@cudnn90300",
                "fvm_conv@ceb960b5dd29:sm_87",
                "fvm_extra@f4ed85605d3f:sm_87",
                "fvm_mb@055dee27c530:sm_87",
                "fvm_r3@f82678bf82e5:sm_87",
            ),
            ("2cabe244f5200a5149d0b486bdd44ea7a512d874f0bec9c73c01e2866e156cac",),
        ),
        _TORCH_211_ORIN,
    ),
    # hgnetv2_b3.ssld_stage2_ft_in1k 224x224 (12-17): 18.889 -> 3.972 ms (4.76x), reserved 76 -> 126 MiB, bit-identical.
    ("hgnetv2_b3.ssld_stage2_ft_in1k@1", "kernels", "float16", "f32-bchw-contiguous", (224, 224)): _profiles(
        (
            (
                "cudnn_hacc@cudnn90300",
                "fvm_conv@ceb960b5dd29:sm_87",
                "fvm_extra@f4ed85605d3f:sm_87",
                "fvm_mb@055dee27c530:sm_87",
                "fvm_r3@f82678bf82e5:sm_87",
            ),
            ("f9769b32ab1f6a4f127821f5776f6a19b736149af4f3ec22bab339748bf2dac7",),
        ),
        _TORCH_211_ORIN,
    ),
    # shvit_s4.in1k 256x256 (12-17): 28.007 -> 3.398 ms (8.24x), reserved 58 -> 108 MiB, bit-identical.
    ("shvit_s4.in1k@1", "kernels", "float16", "f32-bchw-contiguous", (256, 256)): _profiles(
        (
            (
                "cudnn_hacc@cudnn90300",
                "fvm_conv@ceb960b5dd29:sm_87",
                "fvm_extra@f4ed85605d3f:sm_87",
                "fvm_mb@055dee27c530:sm_87",
                "fvm_r3@f82678bf82e5:sm_87",
            ),
            ("5be4002f0bb6bde3bd57774b91357d5687f43b4dd780c71fd59c1523938f1b47",),
        ),
        _TORCH_211_ORIN,
    ),
    # efficientnet_b4.tv_in1k 224x224 (12-17): 31.350 -> 11.689 ms (2.68x), reserved 84 -> 130 MiB, bit-identical.
    ("efficientnet_b4.tv_in1k@1", "kernels", "float16", "f32-bchw-contiguous", (224, 224)): _profiles(
        (
            (
                "cudnn_hacc@cudnn90300",
                "fvm_conv@ceb960b5dd29:sm_87",
                "fvm_extra@f4ed85605d3f:sm_87",
                "fvm_mb@055dee27c530:sm_87",
                "fvm_r3@f82678bf82e5:sm_87",
            ),
            ("23ab8bcd5bdbef61a7a43b91adcad81f622fd7f36fb4935a569828d77888c44e",),
        ),
        _TORCH_211_ORIN,
    ),
    # deim-m-coco 800x1344 (12-17): 47.580 -> 25.022 ms (1.90x), reserved 124 -> 170 MiB, bit-identical.
    ("deim-m-coco@1", "kernels", "float16", "u8-chw-rgb-planar", (800, 1344)): _profiles(
        (
            (
                "cudnn_hacc@cudnn90300",
                "detr_ops@5548b3f667e8:sm_87",
                "dw_conv@385f62689c48:sm_87",
                "fvm_conv@ceb960b5dd29:sm_87",
            ),
            ("2b6cd0582a4aa711f583982057b7fb0f3daebdd98e4dc168824714014c3219bc",),
        ),
        _TORCH_211_ORIN,
    ),
    # hgnetv2_b4.ssld_stage2_ft_in1k 224x224 (12-17): 12.561 -> 4.077 ms (3.08x), reserved 88 -> 102 MiB, bit-identical.
    ("hgnetv2_b4.ssld_stage2_ft_in1k@1", "kernels", "float16", "f32-bchw-contiguous", (224, 224)): _profiles(
        (
            (
                "cudnn_hacc@cudnn90300",
                "fvm_conv@ceb960b5dd29:sm_87",
                "fvm_extra@f4ed85605d3f:sm_87",
                "fvm_mb@055dee27c530:sm_87",
                "fvm_r3@f82678bf82e5:sm_87",
            ),
            ("8d05f750c5301cd5c7d5139ae2417d13711da2c6ab067653579848bf31dcbeba",),
        ),
        _TORCH_211_ORIN,
    ),
    # tiny_vit_21m_224.dist_in22k_ft_in1k 224x224 (12-17): 14.119 -> 5.893 ms (2.40x), reserved 84 -> 90 MiB, identical.
    ("tiny_vit_21m_224.dist_in22k_ft_in1k@1", "kernels", "float16", "f32-bchw-contiguous", (224, 224)): _profiles(
        (("fvm_conv@ceb960b5dd29:sm_87",), ("e223acf2362cd6fc07f796cb54b103334626f3f6c8fe3765f242448b4d4d9301",)),
        _TORCH_211_ORIN,
    ),
    # tiny_vit_21m_384.dist_in22k_ft_in1k 384x384 (12-17): 14.783 -> 13.786 ms (1.07x), reserved 140 -> 144 MiB, same.
    ("tiny_vit_21m_384.dist_in22k_ft_in1k@1", "kernels", "float16", "f32-bchw-contiguous", (384, 384)): _profiles(
        (("fvm_conv@ceb960b5dd29:sm_87",), ("db553e0da53f9d97d1415b0d541cee1057954d4e17f279357d5e695ef55c2ed9",)),
        _TORCH_211_ORIN,
    ),
    # mobilenet_v2.tv2_in1k 224x224 (12-17): 6.332 -> 2.207 ms (2.87x), reserved 30 -> 62 MiB, bit-identical.
    ("mobilenet_v2.tv2_in1k@1", "kernels", "float16", "f32-bchw-contiguous", (224, 224)): _profiles(
        (
            (
                "cudnn_hacc@cudnn90300",
                "fvm_conv@ceb960b5dd29:sm_87",
                "fvm_extra@f4ed85605d3f:sm_87",
                "fvm_mb@055dee27c530:sm_87",
                "fvm_r3@f82678bf82e5:sm_87",
            ),
            ("7ebf99e03e254b273379b23edca7ec0da9f48273b23a332b93c1c99d49e86e8f",),
        ),
        _TORCH_211_ORIN,
    ),
    # dinov2-vits14-reg 224x224 (12-17): 14.777 -> 4.859 ms (3.04x), reserved 62 -> 84 MiB, bit-identical.
    ("dinov2-vits14-reg@1", "kernels", "float16", "f32-bchw-contiguous", (224, 224)): _profiles(
        (
            (
                "dpt_fused@ce53793027e8:sm_87",
                "fastbb@5b37161647d8:sm_87",
                "torch_ln@3b6bb6d1c902:sm_87",
                "vit_gemm@c005aed69b5e:sm_87",
            ),
            ("f433177089a681826f849f194ece3bb48f4d63fb38d32fc837e3dc7a4e5641fb",),
        ),
        _TORCH_211_ORIN,
    ),
    # pe-spatial-s16-512 224x224 (12-17): 17.053 -> 4.482 ms (3.80x), reserved 62 -> 88 MiB, bit-identical.
    ("pe-spatial-s16-512@1", "kernels", "float16", "f32-bchw-contiguous", (224, 224)): _profiles(
        (
            (
                "cudnn_hacc@cudnn90300",
                "fvm_conv@ceb960b5dd29:sm_87",
                "fvm_extra@f4ed85605d3f:sm_87",
                "fvm_mb@055dee27c530:sm_87",
                "fvm_r3@f82678bf82e5:sm_87",
            ),
            ("ed334e352f8490867ca875ce13f8db766497f32a30f88b3a6c87da89a2649229",),
        ),
        _TORCH_211_ORIN,
    ),
    # repvit_m2_3.dist_300e_in1k 224x224 (12-17): 31.235 -> 7.158 ms (4.36x), reserved 106 -> 146 MiB, bit-identical.
    ("repvit_m2_3.dist_300e_in1k@1", "kernels", "float16", "f32-bchw-contiguous", (224, 224)): _profiles(
        (
            (
                "cudnn_hacc@cudnn90300",
                "fvm_conv@ceb960b5dd29:sm_87",
                "fvm_extra@f4ed85605d3f:sm_87",
                "fvm_mb@055dee27c530:sm_87",
                "fvm_r3@f82678bf82e5:sm_87",
            ),
            ("6fb7b94f16070547b1c6941873530093858edeef72cde0ce91f26e523501eff0",),
        ),
        _TORCH_211_ORIN,
    ),
    # repvit_m2_3.dist_450e_in1k 224x224 (12-17): 32.360 -> 7.177 ms (4.51x), reserved 106 -> 146 MiB, bit-identical.
    ("repvit_m2_3.dist_450e_in1k@1", "kernels", "float16", "f32-bchw-contiguous", (224, 224)): _profiles(
        (
            (
                "cudnn_hacc@cudnn90300",
                "fvm_conv@ceb960b5dd29:sm_87",
                "fvm_extra@f4ed85605d3f:sm_87",
                "fvm_mb@055dee27c530:sm_87",
                "fvm_r3@f82678bf82e5:sm_87",
            ),
            ("14ae2ea276682bb33dfa8313abdca16ac8f8ee7cb76e95f938c431f39afd8d6f",),
        ),
        _TORCH_211_ORIN,
    ),
}

# JetPack's torch 2.11 wheel pairs with torchvision 0.26.0; the desktop pin is 0.29.1.
for _key, _orin in _ORIN_NANO.items():
    APPROVED[_key] = APPROVED.get(_key, ()) + _orin
    if BUILDER_VERSIONS.get(_key[0], ("",))[0] == "torchvision":
        for _profile in _orin:
            PROFILE_BUILDERS[_key[0], _profile] = ("torchvision", "0.26.0")


# Only the decoder step replays. The vision tower stays eager. Use one graph
# per loaded model and capture after a repeat of the same beam and source shape.
_FLORENCE_RESOURCES: _Resources = (
    ("torch_ln@14774effda82:sm_120",),
    (
        "1d75deda84dfa81fb6c09301f3fed00f9695059568bbb1403a6bf299cd84fc37",
        "2a4dfe9885d183da121f239ada734bd700ee6908b650a7a25ab32eb104fe1d7a",
        "0251459c49cc358ac033b5d4b8569e61ac22bde5d76be404b97a44cfb33fb12e",
        "1ce1664773c50f3e0cc8842619a93edc4624525b728b188a9e0be33b7726adc5",
        "62f3e696da74f8869a68ddb529a9b3e14eb25b21c592cb3dea6179bf944df6a0",
        "1396ec5a0a7adfe1c04fb777b09e8ba753be6dbb5868212ab3c3ef39d91fe031",
        "cd0e3bf41a39b1276503fbd273bc03b9afc70d7a15ea681a92a1b4b77f858ee6",
        "72ff172dc769bc1551b1b4211628ce3271643bc60379e4da45d85a9be9332c39",
        "3ad7001f773409abe6bba33eac92662611a73d72f459bda2f00d2a221dd31ce4",
        "cb5f80bd9afa767bb1bb798ee5f0a79eae45239b8e72506166b4218175a16723",
        "ed19656ea1707df69134c4af35c8ceda2cc9860bf2c3495026153a133670ab5e",
    ),
)
for _prompt in (
    "<CAPTION>",
    "<CAPTION_TO_PHRASE_GROUNDING>",
    "<DENSE_REGION_CAPTION>",
    "<DETAILED_CAPTION>",
    "<MORE_DETAILED_CAPTION>",
    "<OCR>",
    "<OCR_WITH_REGION>",
    "<OD>",
    "<OPEN_VOCABULARY_DETECTION>",
    "<REFERRING_EXPRESSION_SEGMENTATION>",
    "<REGION_PROPOSAL>",
    "<REGION_TO_CATEGORY>",
    "<REGION_TO_DESCRIPTION>",
    "<REGION_TO_OCR>",
    "<REGION_TO_SEGMENTATION>",
):
    for _beams in (1, 3):
        _decode_key: MeasuredKey = (
            "florence-2-base@1",
            "kernels",
            "float16",
            f"decode-{_prompt}",
            (("beams", (_beams,)), ("limit", (1024,))),
        )
        APPROVED[_decode_key] = _profiles(_FLORENCE_RESOURCES, _TORCH_214_NATIVE_OMP_UNSET_THREADS_8)


# Launch-bound screen 2026-12-20: `_graph_tuning.tune` at 384x640 (kernels mode, exact on three flips), one host
# runtime: torch 2.14.1+cu130, eight threads. Steady ms eager -> replay, peak reserved MiB, receipt SHA-256 prefix.
_PAIR_384X640 = (("f32-bchw-contiguous", (1, 3, 384, 640)), ("f32-bchw-contiguous", (1, 3, 384, 640)))
_SCREEN_2026_12_20: tuple[tuple[str, str, tuple[str, ...], str], ...] = (
    # 90.73 -> 38.51 ms (2.36x), 254 MiB, 04481777c43cb3fd
    (
        "memflow@1",
        "flow-pair",
        ("dw_conv@fbaaf88d6894:sm_120", "raft_flow@6e1c8530f1b3:sm_120"),
        "694cc33c1ac5945798aaf001e7b26a7966a01873879b6d03e5f3d54c97e28d36",
    ),
    # 98.93 -> 38.55 ms (2.57x), 252 MiB, 55c1f171deb100e2
    (
        "memflow-kitti@1",
        "flow-pair",
        ("dw_conv@fbaaf88d6894:sm_120", "raft_flow@6e1c8530f1b3:sm_120"),
        "c3ecadb24486ad04eaeeb153f88620fbf931c69b3dab48a8f32ef4d6329fef5c",
    ),
    # 91.03 -> 38.58 ms (2.36x), 254 MiB, 7e0390d0df8e620e
    (
        "memflow-sintel@1",
        "flow-pair",
        ("dw_conv@fbaaf88d6894:sm_120", "raft_flow@6e1c8530f1b3:sm_120"),
        "47c0ecd567612e518018a278dae5b2cfae5c61d2c720e44dfb63b20cad91daf3",
    ),
    # 23.54 -> 8.61 ms (2.73x), 230 MiB, 51fea41c6446dd82
    (
        "las2-h@1",
        "stereo-pair",
        (
            "cudnn_hacc@cudnn92400",
            "cutlass_conv@988138e042cb:sm_120",
            "igev@9e0975f1e04d:sm_120",
            "stereo_ops@7ebc7fe3c176:sm_120",
        ),
        "758585a25c3a332711f92a28ad1437e08080fb714ad1146de7cf2c01ce8479f4",
    ),
    # 22.90 -> 9.48 ms (2.41x), 318 MiB, b4a2447259661caf
    (
        "rt-monster-plusplus-mix-all@1",
        "stereo-pair",
        (
            "cudnn_hacc@cudnn92400",
            "cutlass_conv@988138e042cb:sm_120",
            "fastbb@7d058322634d:sm_120",
            "igev@9e0975f1e04d:sm_120",
            "monster_gwc@ae91cf593883:sm_120",
            "stereo_ops@7ebc7fe3c176:sm_120",
        ),
        "0741dd6f622bf772045de87be5922f026d7702f4d39d15ada6aba5173161dd65",
    ),
    # deform_conv bed8be26c52e (pipelined small tiles), `_graph_tuning.tune` 2026-12-21: 19.32 -> 9.55 ms (2.02x),
    # 244 MiB, receipt f12b9cd86f8faf63
    (
        "aanet-plus-sceneflow@1",
        "stereo-pair",
        (
            "cudnn_hacc@cudnn92400",
            "cutlass_conv@988138e042cb:sm_120",
            "deform_conv@bed8be26c52e:sm_120",
            "hitnet_conv@2f47e916a370:sm_120",
            "igev@9e0975f1e04d:sm_120",
        ),
        "d3e13ef00d3d5384dd0e3db3851398ab66846d3e5f17344fd72b12896863b7bd",
    ),
    # deform_conv bed8be26c52e (pipelined small tiles), `_graph_tuning.tune` 2026-12-21: 16.27 -> 7.97 ms (2.04x),
    # 222 MiB, receipt 2f908257b0e777f9
    (
        "aanet-sceneflow@1",
        "stereo-pair",
        (
            "cudnn_hacc@cudnn92400",
            "cutlass_conv@988138e042cb:sm_120",
            "deform_conv@bed8be26c52e:sm_120",
            "hitnet_conv@2f47e916a370:sm_120",
            "igev@9e0975f1e04d:sm_120",
        ),
        "5aa5a24e2ba8936ef527905f088c21d1dcd813fe43d320f977ced90b54b1eb62",
    ),
    # 10.11 -> 4.60 ms (2.20x), 166 MiB, a83f3bc670067e29
    (
        "neuflow-v2@1",
        "flow-pair",
        ("cudnn_hacc@cudnn92400", "raft_flow@6e1c8530f1b3:sm_120"),
        "76152c8068f247a7d073aa13e61da8cb4c3c6a798076d4dc8e20f7995fcc019f",
    ),
    # 6.31 -> 3.19 ms (1.98x), 140 MiB, 359563def42f4ec4
    (
        "recover-mn@1",
        "flow-pair",
        (
            "cudnn_hacc@cudnn92400",
            "dpt_fused@2dd983796ead:sm_120",
            "flow_upsample@f04744f34ea7:sm_120",
            "fvm_conv@6d85b96c7969:sm_120",
            "recover_motion@19f53c9206b0:sm_120",
        ),
        "b187dc6f4de8a2e97411c4462ec886cdf5bb1aeac37a75fae2bcb1a2d4d00fd7",
    ),
    # 109.56 -> 79.41 ms (1.38x), 600 MiB, 41b3f8fae822ff17
    (
        "mocha-v1-sceneflow@1",
        "stereo-pair",
        (
            "cudnn_hacc@cudnn92400",
            "cutlass_conv@988138e042cb:sm_120",
            "igev@9e0975f1e04d:sm_120",
            "mocha@757b90f1dbe1:sm_120",
            "stereo_ops@7ebc7fe3c176:sm_120",
        ),
        "4d26f51d632145ff080b4c516fad958ef1a8c37914d6a1be81bec2b48e7dbe50",
    ),
    # 108.21 -> 78.78 ms (1.37x), 580 MiB, 7e458ffeb146e74a
    (
        "mocha-v2-sceneflow@1",
        "stereo-pair",
        (
            "cudnn_hacc@cudnn92400",
            "cutlass_conv@988138e042cb:sm_120",
            "igev@9e0975f1e04d:sm_120",
            "mocha@757b90f1dbe1:sm_120",
            "stereo_ops@7ebc7fe3c176:sm_120",
        ),
        "b7cd8969158b3f658c646fc32aa5b369d602e003f26b8ca0d3dd21390c761bc8",
    ),
    # 36.77 -> 23.77 ms (1.55x), 442 MiB, 7e43b98c5aedb1c3
    (
        "waft-stereo-s@1",
        "stereo-pair",
        (
            "cudnn_hacc@cudnn92400",
            "cutlass_conv@988138e042cb:sm_120",
            "dpt_fused@2dd983796ead:sm_120",
            "fastbb@7d058322634d:sm_120",
            "group_silu@235de3003a5f:sm_120",
            "igev@9e0975f1e04d:sm_120",
            "norm_act@85c1ca5313fb:sm_120",
            "stereo_warp@5da764f89213:sm_120",
        ),
        "340d6bff17adff7d4b488b394250464abd9c9dcdee4682f7014f247011b5cef9",
    ),
    # 7.35 -> 5.19 ms (1.42x), 278 MiB, 10cf0284999c1ff2
    (
        "ema-vfi-small@1",
        "interpolation-midpoint-pair",
        (
            "cudnn_hacc@cudnn92400",
            "ema_warp@4974d6834555:sm_120",
            "fvm_conv@6d85b96c7969:sm_120",
            "fvm_extra@3208ce525a91:sm_120",
            "fvm_mb@720dd3f29bf7:sm_120",
            "fvm_r3@f54eb890e23c:sm_120",
            "sr_ops@bdc1ebcdeb83:sm_120",
        ),
        "ef0e455a7fe75c24d415bbcd83c29a9c0134ba853942bde0cd4dc4ed01e3f98f",
    ),
    # 7.34 -> 5.20 ms (1.41x), 278 MiB, fc77001e0824d740
    (
        "ema-vfi-small-t@1",
        "interpolation-midpoint-pair",
        (
            "cudnn_hacc@cudnn92400",
            "ema_warp@4974d6834555:sm_120",
            "fvm_conv@6d85b96c7969:sm_120",
            "fvm_extra@3208ce525a91:sm_120",
            "fvm_mb@720dd3f29bf7:sm_120",
            "fvm_r3@f54eb890e23c:sm_120",
            "sr_ops@bdc1ebcdeb83:sm_120",
        ),
        "ad845671f7250d408937718aca19eaf87aa1ca79215070f7641eea332b703233",
    ),
)
for _ref, _task, _kernels, _weights in _SCREEN_2026_12_20:
    APPROVED[_ref, "kernels", "float16", _task, _PAIR_384X640] = _profiles(
        (_kernels, (_weights,)), _TORCH_214_NATIVE_OMP_UNSET_THREADS_8
    )

# Matching pairs 2026-12-21: `_graph_tuning.tune` (exact on three flips) replays each image's extractor graph. One host
# runtime: torch 2.14.1+cu130, eight threads. Steady ms eager -> replay at 384x640 / 480x640, peak reserved MiB:
# xfeat 6.40 -> 4.63 / 6.43 -> 5.01, 208 / 236; xfeat-lighterglue 17.15 -> 15.39 / 17.01 -> 15.65, 246 / 254.
# aliked-lightglue fails the total-time bar (-3 %). Receipts SHA-256 f11997a2b039, efc1396f8410, 5d1c364225b3,
# 0c736c99bab8 (results/2026-12-21_matching_pair_graphs.md).
_XFEAT_WEIGHTS = "0f5187fd7bedd26c7fe6acc9685444493a165a35ecc087b33c2db3627f3ea10b"
_MATCHING_2026_12_21: tuple[tuple[str, tuple[str, ...], tuple[str, ...]], ...] = (
    ("xfeat@1", ("keypoint_nms@3197f5fcd2db:sm_120",), (_XFEAT_WEIGHTS,)),
    (
        "xfeat-lighterglue@1",
        ("dual_softmax@6a9335bac0ab:sm_120", "keypoint_nms@3197f5fcd2db:sm_120"),
        (_XFEAT_WEIGHTS, "766102df37f11189efe5b0811d1f47c72b22629b79bfabfcfff9d2a2f84654b8"),
    ),
)
for _ref, _kernels, _weight_files in _MATCHING_2026_12_21:
    for _h, _w in ((384, 640), (480, 640)):
        _image: TensorSignature = ("f32-bchw-contiguous", (1, 3, _h, _w))
        APPROVED[_ref, "kernels", "float32", "matching-pair", (_image, _image)] = _profiles(
            (_kernels, _weight_files), _TORCH_214_NATIVE_OMP_UNSET_THREADS_8
        )

# aliked-lightglue after the 2026-12-21 ALIKED / LightGlue kernel round, same trial and host runtime: 384x640 steady
# 8.68 -> 7.87 ms, total 131.0 -> 123.5 ms, 282 MiB reserved, receipt 19e08ed8d38c; 480x640 (total -3.3 %) and 768x1024
# (-4.5 %) stay eager (results/2026-12-21_lightglue_pair_graphs.md).
_ALIKED_LG_IMAGE: TensorSignature = ("f32-bchw-contiguous", (1, 3, 384, 640))
APPROVED["aliked-lightglue@1", "kernels", "float16", "matching-pair", (_ALIKED_LG_IMAGE, _ALIKED_LG_IMAGE)] = _profiles(
    (
        (
            "aliked_sddh@c02410c90ea4:sm_120",
            "aliked_stem@df7746c33cbe:sm_120",
            "cudnn_hacc@cudnn92400",
            "cutlass_conv@988138e042cb:sm_120",
            "deform_conv@bed8be26c52e:sm_120",
            "flash_hacc@2d398ef664a9:sm_120",
            "igev@9e0975f1e04d:sm_120",
            "lightglue_ops@2b0e4b510fd0:sm_120",
            "norm_act@85c1ca5313fb:sm_120",
            "resize_cat@60f9273249a3:sm_120",
            "vit_gemm@1ace44bff523:sm_120",
        ),
        (
            "d975e965b105311a6143194852297dff4f02aea5cc2e10cecfed966ca0e22503",
            "5be8704840ed662d9d8c561bf7279c222092674e7eb05fd0feab94899e9d82f2",
        ),
    ),
    _TORCH_214_NATIVE_OMP_UNSET_THREADS_8,
)
