"""Upload batch 1 (2026-12-07): fp16 conversions of permissive, ungated, single-file safetensors weights.

One record per fastforks ref; used by convert_batch1.py, verify_batch1.py and upload_batch1.py. Licence evidence
was fetched live on 2026-12-07 (HF API `cardData.license`, `gated`, `sha`; GitHub `/license` API); see UPLOAD_BATCH1.md.
"""

from __future__ import annotations

C = "/home/florian/.cache/fastforks"
W = "/home/florian/projects/data/ff-weights"

LIC = {  # spdx -> (HF front-matter tag, family code licence url)
    "Apache-2.0": "apache-2.0",
    "BSD-3-Clause": "bsd-3-clause",
    "MIT": "mit",
}

DFINE = dict(
    family="detection/models/dfine",
    licence="Apache-2.0",
    gh="https://github.com/Peterande/D-FINE/blob/master/LICENSE",
    copyright="D-FINE authors (Yansong Peng, Hebei Li, Peixi Wu, Yueyi Zhang, Xiaoyan Sun, Feng Wu)",
    by="Peng et al., D-FINE: Redefine Regression Task in DETRs as Fine-grained Distribution Refinement (ICLR 2025); "
    "transformers port by the ustc-community",
    data="COCO 2017 train (no Objects365: the `-coco` checkpoints, not `obj2coco`); HGNetv2 backbone ImageNet "
    "pre-training (PaddlePaddle, Apache-2.0)",
)
SEARAFT = dict(
    family="flow/models/sea_raft",
    licence="BSD-3-Clause",
    gh="https://github.com/princeton-vl/SEA-RAFT/blob/main/LICENSE",
    copyright="Copyright (c) 2024, Princeton Vision & Learning Lab",
    by="Wang, Lipson and Deng, SEA-RAFT: Simple, Efficient, Accurate RAFT for Optical Flow (ECCV 2024), "
    "Princeton Vision & Learning Lab",
    data="TartanAir, FlyingChairs, FlyingThings3D (C+T), plus Sintel / KITTI / HD1K (TSKH) and Spring / KITTI "
    "fine-tunes as named; ResNet backbone ImageNet initialisation (torchvision, BSD-3-Clause)",
)
MEMFOF = dict(
    family="flow/models/memfof",
    licence="BSD-3-Clause",
    gh="https://github.com/msu-video-group/memfof/blob/dev/LICENSE",
    copyright="Copyright (c) 2024, Princeton Vision & Learning Lab; Copyright (c) 2025, MSU Graphics & Media Lab",
    by="Bargatin, Chistov, Yakovenko and Vatolin, MEMFOF: High-Resolution Training for Memory-Efficient "
    "Multi-Frame Optical Flow Estimation (ICCV 2025), MSU Graphics & Media Lab",
    # base_model chain: only the authors' own egorchistov/optical-flow-MEMFOF-* repos (all bsd-3-clause)
    data="TartanAir, FlyingThings3D, Sintel / KITTI / HD1K / Spring (TSKH) and the named fine-tunes",
    # the kernels mode runs the feature / context encoders on float32 weights: float16 copies moved memfof@1 past the
    # kernels golden bound (mean 0.00101 > 0.00099); with both kept in float32 the output equals the original's
    keep=("cnet.", "fnet."),
)

BATCH: list[dict] = []
for ref, hf, rev, name, sha, size in [
    (
        "dfine-s-coco",
        "ustc-community/dfine-small-coco",
        "f79e65b5fbb33ceb9d3ebba042955d7410c608f8",
        "dfine-small-coco.safetensors",
        "a144baff",
        41497620,
    ),
    (
        "dfine-m-coco",
        "ustc-community/dfine-medium-coco",
        "4ab9f5e466432f4fcf9a9a023da6aa5ecc9c9829",
        "dfine-medium-coco.safetensors",
        "5a53154f",
        78699728,
    ),
    (
        "dfine-l-coco",
        "ustc-community/dfine-large-coco",
        "aa8f8211545e4cff5adf52ea512f9ac74a9824ec",
        "dfine-large-coco.safetensors",
        "4e9d77ba",
        125618504,
    ),
    (
        "dfine-x-coco",
        "ustc-community/dfine-xlarge-coco",
        "ea4f6be7350bbe3c199ec6febc74168346cb5a68",
        "dfine-xlarge-coco.safetensors",
        "3ac6ea37",
        251619400,
    ),
]:
    BATCH.append(dict(DFINE, ref=ref, hf=hf, rev=rev, name=name, sha_prefix=sha, size=size, path=f"{W}/{name}"))
for ref, hf, rev in [
    ("sea-raft-m", "MemorySlices/Tartan-C-T-TSKH432x960-M", "85a47dc9096cca6e907ef9100dc1847a19b26a2a"),
    ("sea-raft-m-kitti", "MemorySlices/Tartan-C-T-TSKH-kitti432x960-M", "695dd3938858641b87d85b87d2e478004b4bdbbc"),
    ("sea-raft-m-spring", "MemorySlices/Tartan-C-T-TSKH-spring540x960-M", "eb97ef34ba5d856c3fa2cdcd073150c057ac8b69"),
    ("sea-raft-m-things", "MemorySlices/Tartan-C-T432x960-M", "0ab5da9ac5e6b9c174f420b876ae3d85449c07dd"),
]:
    name = hf.split("/")[1] + ".safetensors"
    BATCH.append(dict(SEARAFT, ref=ref, hf=hf, rev=rev, name=name, path=f"{C}/sea_raft/{name}"))
for ref, hf, rev in [
    ("memfof", "egorchistov/optical-flow-MEMFOF-Tartan-T-TSKH", "6c6c9aa3ad64f93aee8efbc2f7a6e4535814ee96"),
    ("memfof-kitti", "egorchistov/optical-flow-MEMFOF-Tartan-T-TSKH-kitti", "c5df484ef137ca2ab9759f3458474a525747ef4d"),
    (
        "memfof-sintel",
        "egorchistov/optical-flow-MEMFOF-Tartan-T-TSKH-sintel",
        "53575708ab235a6f75fdfe3c9d85218da4a6eaa4",
    ),
    (
        "memfof-spring",
        "egorchistov/optical-flow-MEMFOF-Tartan-T-TSKH-spring",
        "bd8e677a6bafce8872494bc880abc0a38b515657",
    ),
]:
    name = hf.split("optical-flow-")[1] + ".safetensors"
    BATCH.append(dict(MEMFOF, ref=ref, hf=hf, rev=rev, name=name, path=f"{C}/memfof/{name}"))
BATCH += [
    dict(
        ref="birefnet-lite",
        family="matting/models/birefnet",
        hf="ZhengPeng7/BiRefNet_lite",
        rev="aa62cd87eafb9cc43056d08ef3615a14628b831d",
        name="birefnet_lite.safetensors",
        path=f"{C}/birefnet/birefnet_lite.safetensors",
        licence="MIT",
        gh="https://github.com/ZhengPeng7/BiRefNet/blob/main/LICENSE",
        copyright="Copyright (c) 2024 ZhengPeng",
        by="Zheng, Gao, Fan, Liu, Laaksonen, Ouyang and Sebe, Bilateral Reference for High-Resolution Dichotomous "
        "Image Segmentation (CAAI AIR 2024)",
        data="DIS5K / HRSOD-style salient-object and matting sets; Swin-T backbone ImageNet pre-training (MIT)",
    ),
    dict(
        ref="ben2",
        family="matting/models/ben2",
        hf="PramaLLC/BEN2",
        rev="e48a20765fb421d19dcdb0bf3cc61e802ca5ec8f",
        name="ben2.safetensors",
        path=f"{C}/ben2/ben2.safetensors",
        licence="MIT",
        gh="https://github.com/PramaLLC/BEN2/blob/main/LICENSE",
        copyright="Copyright (c) 2025 Prama LLC",
        by="Prama LLC (Meyer and Spruyt), BEN2: Background Erase Network (BEN2_Base, the open model)",
        data="DIS5K plus Prama LLC's own data (per the authors' card)",
    ),
    dict(
        ref="megaloc",
        family="retrieval/models/megaloc",
        hf="gberton/MegaLoc",
        rev="a0f34722c4297ff787e022433799250180860af7",
        name="megaloc.safetensors",
        path=f"{W}/megaloc/megaloc.safetensors",
        licence="MIT",
        gh="https://github.com/gmberton/MegaLoc/blob/main/LICENSE",
        copyright="Copyright (c) 2024 Gabriele Berton, Carlo Masone",
        by="Berton and Masone, MegaLoc: One Retrieval to Place Them All (CVPR 2025 workshops)",
        data="GSV-Cities, MSLS, SF-XL and other place-recognition sets; DINOv2 backbone (Apache-2.0)",
    ),
]
for b in BATCH:
    b["repo"] = f"{b['ref']}-fp16"
    b["out"] = b["name"].replace(".safetensors", "-fp16.safetensors")
