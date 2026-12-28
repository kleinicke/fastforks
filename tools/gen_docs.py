"""Generate the model pages of the docs (`docs/models/<task>.md`) and the core's model index from the cards.

The index `src/fastforks/<task>/known_models.toml` maps every model id outside the core wheel to its distribution
(dists.toml), so the core can name the package to install for a model that is not installed.

    uv run python tools/gen_docs.py          # write
    uv run python tools/gen_docs.py --check  # exit 1 if a page is out of date

tests/test_docs.py runs the check.
"""

from __future__ import annotations

import argparse
import functools
import json
import math
import re
import statistics
import sys
from collections import Counter
from pathlib import Path
from typing import TYPE_CHECKING, NamedTuple

if sys.version_info >= (3, 11):
    import tomllib
else:  # Python 3.10: fastforks-core depends on tomli there
    import tomli as tomllib

import _devices
import goldens
from fastforks._core import licences, registry
from fastforks._core.cards import kernel_label, planned_reason
from fastforks._core.sizes import card_size_lines
from fastforks._core.tasks import spec

if TYPE_CHECKING:
    from fastforks._core.cards import ModelCard, Variant

ROOT = Path(__file__).resolve().parents[1]
_COMMERCIAL = {"yes": "yes", "no": "**no**", "unclear": "unclear (treat as no)"}
# Measured accuracy / speed / memory per task: rows written by the experiment's eval scripts (docs/data/README.md).
# task -> dataset id -> column title (also the column order); stereo titles state the bad-pixel threshold of _BAD_THR.
_DATASETS = {
    "stereo": {
        "eth3d": "ETH3D two-view train, bad > 1 px % / EPE",
        "eth3d-fixed-416x704": "ETH3D two-view train, fixed 416 x 704, bad > 1 px % / EPE",
        "middH": "Middlebury 2014 trainingH, bad > 2 px % / EPE",
        "middH-fixed-375x1242": "Middlebury 2014 trainingH, fixed 375 x 1242, bad > 2 px % / EPE",
        "kitti2015-train-stereo-fixed-384x1248": "KITTI 2015 stereo training, fixed 384 x 1248, D1 % / EPE",
    },
    "depth": {
        "nyu": "NYUv2 test, AbsRel / delta1",
        "nyu-prompt-every4": "NYUv2 test (every 4th: 164 images) with a 192x256 depth prompt, AbsRel / delta1 (metric)",
        "nyu-prompt-every4-fixed-480x640": "NYUv2 test (164 images at 480 x 640), metric AbsRel / delta1",
        "ibims-prompt": "iBims-1 (100 images) with a 192x256 depth prompt, AbsRel / delta1 (metric)",
        "ibims": "iBims-1, AbsRel / delta1",
        "ibims-first10": "iBims-1, first 10 images, AbsRel / delta1",
        "nyu-first10": "NYUv2 test (first 10 images), AbsRel / delta1",
        "nyu-first100": "NYUv2 test (first 100 images), AbsRel / delta1",
        "eth3d": "ETH3D two-view train left, AbsRel / delta1",
        "middH": "Middlebury 2014 trainingH left, AbsRel / delta1",
        "nyu-normals": "NYUv2 test normals, mean / median angle deg, % < 11.25 / < 30 deg",
        "ibims-normals": "iBims-1 normals, mean / median angle deg, % < 11.25 / < 30 deg",
        "tum-video-110": "TUM RGB-D video (3 sequences, first 110 frames each), AbsRel / delta1",
        "tum-video-1000": "TUM RGB-D video (3 sequences, first 1000 frames each), AbsRel / delta1",
    },
    "segmentation": {
        "ade20k-val": "ADE20K val, every 4th image, mIoU / aAcc %",
        "ade20k-val-every40-fixed-1024x2048": "ADE20K val (50 images), fixed 1024 x 2048, mIoU / aAcc %",
        "coco-val2017-persons-every10": "COCO val2017 persons, every 10th image, person IoU %",
        "atr-test-shard-200": "ATR mirror test split (200 images), mIoU / aAcc %",
        "lapa-test-common-face-parts": "LaPa test (2,000 images), common face parts, mIoU / aAcc %",
    },
    "detection": {
        "coco-val2017-every10": "COCO val2017, every 10th image, box mAP",
        "coco-val2017-every10-fixed-320x320": "COCO val2017, every 10th image at fixed 320 x 320, box mAP",
        "coco-val2017-every100-fixed-320x320": "COCO val2017, 50 images at fixed 320 x 320, box mAP",
        "coco-val2017-every10-fixed-800x1344": "COCO val2017, every 10th image at fixed 800 x 1344, box mAP",
        "coco-val2017-every20": "COCO val2017, every 20th image, box mAP",
        "coco-val2017-every25": "COCO val2017, every 25th image (200), box mAP",
        "coco-val2017-every10-person": "COCO val2017, every 10th image, box AP of the person class",
        "coco-val2017-every1": "COCO val2017, all 5000 images, box mAP",
        "dsb2018-every1": "2018 Data Science Bowl nuclei (134 stage1_train images), AP at IoU 0.5 / 0.75 / 0.9 / mean over 0.5-0.95 %",  # noqa: E501
    },
    "promptable_segmentation": {
        "coco-val2017-every10": "COCO val2017, every 10th image, point prompts, mIoU best of 3 / single mask %",
        "coco-val2017-every100-first-instance-point": "COCO val2017, single point, best-of-3 / single-mask mIoU %",
        "coco-val2017-every10-text": "COCO val2017, every 10th image, class-name prompts, box / mask mAP",
        "coco-val2017-every10-class-mask": "COCO val2017, every 10th image, class masks, class / prompt mIoU %",
        "coco-val2017-oneshot-k3": "COCO val2017, one-shot episodes (3 per class), class mIoU %",
        "davis2017-val-every3": "DAVIS 2017 val, every 3rd sequence, video tracking, J&F / J / F %",
        "davis2017-val-every1": "DAVIS 2017 val, video tracking, J&F / J / F %",
    },
    "features": {
        "imagenet-val-knn-train10000-test5000-seed0-k20": "ImageNet-1k val, kNN top-1 % (k = 20, 10000 labelled / "
        "5000 test images)"
    },
    "multiview": {
        "dtu-scans1-9-24-33-75-view24": "DTU scans 1, 9, 24, 33, 75, view 24 + 7 sources, AbsRel / delta1 %",
        "dtu-scans1-9-24-33-75-view24-336x518": "DTU (five scans), view 24 + 7 sources at 336 x 518, AbsRel",
        "dtu-five-scan-view24-480x640": "DTU (five scans), view 24 + 7 sources at 480 x 640, AbsRel / delta1 %",
        "dtu-five-scan-view24-448x672": "DTU, view 24 + 7 sources at 448 x 672, AbsRel / delta1 % / MAE mm",
        "dtu-five-scan-view24-448x672-fp16": "DTU FP16, view 24 + 7 sources at 448 x 672, AbsRel / delta1 % / MAE mm",
        "mipnerf360-cameras-8v": "Mip-NeRF 360, cameras from 8 photos, AUC@5 / 15 / 30 deg (%)",
        "mipnerf360-cameras-24v": "Mip-NeRF 360, cameras from 24 photos, AUC@5 / 15 / 30 deg (%)",
        "realestate10k-examples-2v": "RealEstate10K example scenes, 2 context views, RGB PSNR / SSIM",
        "realestate10k-examples-8v": "RealEstate10K example scenes, 8 context views, RGB PSNR / SSIM",
    },
    "classification": {
        "imagenet-val-subset5000-seed0": "ImageNet-1k val, 5000 random images, top-1 / top-5 %",
        "imagenet-val-every50": "ImageNet-1k val, one image per class (1,000), top-1 / top-5 %",
        "coco-val2017-first500-tags": "COCO val2017 (first 500 images), tag F1 at 0.35 vs the original fp32 / top-1 agreement %",  # noqa: E501
        "unsafebench-test-sexual": (
            "UnsafeBench test (Sexual), balanced accuracy / accuracy / recall / precision / F1 %"
        ),
    },
    "pose": {
        "coco-val2017-every10-keypoints-gtbox": "COCO val2017, every 10th image, GT person boxes, keypoint AP",
        "lapa-test-6-anchors": (
            "LaPa test (2000 faces), six eye / mouth corners, error / outer eye-corner distance %, faces found %"
        ),
        "coco-wholebody-val-hands-64px": (
            "COCO-WholeBody val2017 hands of at least 64 px, whole image in, error / box size %, "
            "keypoints within 10 % %, hands found %"
        ),
        "coco-val2017-every1-keypoints-gtbox": "COCO val2017, ground-truth person boxes, keypoint AP",
        "coco-val2017-every1-keypoints": "COCO val2017, predicted people, keypoint AP",
        "coco-val2017-every10-keypoints": "COCO val2017, every 10th image, predicted people, keypoint AP",
        "coco-wholebody-val-every1-gtbox": (
            "COCO-WholeBody val, ground-truth person boxes, keypoint AP of all 133 points / body / feet / face / hands"
        ),
        "coco-wholebody-val-hands-gtbox": "COCO-WholeBody validation (1,568 images), hand PCK@0.2 % / EPE in px",
        "lapa-test-landmarks-gtbox": "LaPa test (2,000 images), annotated face boxes, normalized mean error (%)",
        "ap10k-val1-paired-oks-gtbox": "AP-10K validation split 1, annotated animal boxes, paired OKS (%)",
        "widerface-val-every4": "WIDER FACE val, every 4th image (807), face box AP easy / medium / hard",
    },
    "flow": {
        "kitti2015-train": "KITTI 2015 train, EPE / Fl-all %",
        "kitti2015-train-first100": "KITTI 2015 first 100 train pairs, EPE / Fl-all %",
        "kitti2015-train-flow-resized-375x1242": "KITTI 2015 train, resized to 375 x 1242, EPE / Fl-all %",
        "kitti2015-train-flow-resized-1080x1920": "KITTI 2015 train, resized to 1080 x 1920, EPE / Fl-all %",
        "kitti2015-train-flow-fixed-384x1248": "KITTI 2015 train (200 pairs), fixed 384 x 1248, EPE / Fl-all %",
        "kitti2015-train-flow-fixed-384x1248-fp16": "KITTI 2015 train (200 pairs) at 384 x 1248 FP16, EPE / Fl-all %",
        "kitti2015-train-flow-first50-fixed-384x1248": "KITTI 2015 first 50 train pairs, 384 x 1248, EPE / Fl-all %",
        "kitti2015-train-flow-first10-fixed-384x1248": "KITTI 2015 first 10 train pairs, 384 x 1248, EPE / Fl-all %",
    },
    "edges": {
        "yorkurban-102-structural": "YorkUrban test (102 images), line segment sAP@5 / @10 / @15 %",
        "bsds500-test-no-thinning": "BSDS500 test (200 images), boundary ODS / OIS / AP %",
        "bsds500-test-first75-no-thinning": "BSDS500 test (first 75 images), boundary ODS / OIS / AP %",
    },
    "ocr": {
        "iiit5k-test-lexicon-free": "IIIT5K test word crops, word accuracy / normalized edit similarity %",
        "iiit5k-test-every10-lexicon-free": "IIIT5K test (300 crops), word accuracy / normalized edit similarity %",
    },
    "volume": {
        "totalseg-subset-3mm": "TotalSegmentator test subset (8 CT cases), 3 mm, mean Dice",
        "totalseg-subset-6mm": "TotalSegmentator test subset (8 CT cases), 6 mm, mean Dice",
        "totalseg-subset-1.5mm-8": "TotalSegmentator test subset (8 CT cases), 1.5 mm, mean Dice",
        "totalseg-subset-1.5mm": "TotalSegmentator test subset (7 CT cases), 1.5 mm, mean Dice",
        "totalseg-ct-s0013": "TotalSegmentator CT s0013, mean Dice over present classes",
        "totalseg-nninteractive-prompts-96": "TotalSegmentator test subset (8 CT cases x 12 prompts), mean Dice vs the "
        "ground-truth mask",
        "totalseg-featparity-8": "TotalSegmentator test subset (8 CT cases), encoder features vs the original fp32: "
        "cosine (worst case) / relative L2",
        "totalseg-featparity-portable32-8": "TotalSegmentator test subset (8 CT cases), encoder features vs portable "
        "FP32: cosine (worst case) / relative L2",
    },
    "interpolation": {
        "davis2017-triplets180": "DAVIS 2017 480p, 2 frame triplets per video (180), PSNR / SSIM",
        "davis2017-triplets-fixed-480x854": "DAVIS 2017 (172 native 480 x 854 triplets), PSNR / SSIM",
        "davis2017-triplets-fixed-480x854-sampled16": "DAVIS 2017 (16 selected 480 x 854 triplets), PSNR / SSIM",
        "davis2017-first-triplet-1080p": "DAVIS 2017, the first triplet per video resized to 1080p (90), PSNR",
    },
    "restoration": {
        "celeba-test-daefr-512": "DAEFR CelebA-Test (3,000 aligned faces, 512 x 512), RGB PSNR / SSIM",
        "div2k-val-inpainting-mask50": "DIV2K validation, 25 centre crops with two masks each, masked RGB PSNR (dB)",
        "div2k-val-x4": "DIV2K validation (100 images), bicubic x4 LR -> HR, PSNR / SSIM (Y)",
        "div2k-val-x2": "DIV2K validation (100 images), bicubic x2 LR -> HR, PSNR / SSIM (Y)",
        "div2k-val-x2-every2": "DIV2K validation (every second image, 50 images), bicubic x2 LR -> HR, PSNR / SSIM (Y)",
        "div2k-val-x4-every2": "DIV2K validation (every 2nd: 50 images), bicubic x4 LR -> HR, PSNR / SSIM (Y)",
        "div2k-val-x4-every4": "DIV2K validation (every 4th: 25 images), bicubic x4 LR -> HR, PSNR / SSIM (Y)",
        "div2k-val-x4-crop256-every4": "DIV2K validation, every fourth image, 256 x 256 LR crops, PSNR / SSIM (Y)",
        "div2k-val-x2-crop512-n4": "DIV2K validation, 4 centre crops 512 px, bicubic x2 LR -> HR, PSNR / SSIM (Y) / PSNR to the original",  # noqa: E501
        "div2k-val-x2-crop512-n2": "DIV2K validation, 2 centre crops 512 px, bicubic x2 LR -> HR, PSNR / SSIM (Y) / PSNR to the original",  # noqa: E501
        "div2k-val-x2-crop64-every4-rgb": "DIV2K validation, 25 bicubic x2 center crops of 64 x 64 LR pixels, RGB PSNR",
        "div2k-val-x2-crop512-every4-rgb": "DIV2K, 25 bicubic x2 center crops of 512 x 512 LR pixels, RGB PSNR",
        "div2k-val-x2-crop512-every8-rgb": "DIV2K, 13 bicubic x2 center crops of 512 x 512 LR pixels, RGB PSNR",
        "seedvr2-clips-n4": "4 video clips (first frame), PSNR to the original's output",
        "seedvr2-clips-n2": "2 video clips (first frame), PSNR to the original's output",
        "div2k-val-x2-every4": "DIV2K validation (every 4th: 25 images), bicubic x2 LR -> HR, PSNR / SSIM (Y)",
        "gopro-test-every4": "GoPro test (every 4th: 278 frames), deblurring, PSNR / SSIM (RGB)",
        "gopro-test-every15": "GoPro test (every 15th: 75 frames), deblurring, PSNR / SSIM (RGB)",
        "sidd-val": "SIDD validation (1280 crops), denoising, PSNR / SSIM (RGB)",
        "sidd-val-every2": "SIDD validation (every 2nd: 640 crops), denoising, PSNR / SSIM (RGB)",
        "rain100l": "Rain100L test (100 images), deraining, PSNR / SSIM (Y)",
        "rain100h": "Rain100H test (100 images), deraining, PSNR / SSIM (Y)",
    },
    "matching": {
        "megadepth1500": "MegaDepth-1500, relative pose AUC@5 / @10 / @20 degrees",
        "megadepth1500-every5-fixed-768x1024": "MegaDepth-1500, 300 pairs at 768 x 1024, pose AUC@5 / @10 / @20",
        "megadepth1500-every50-fixed-768x1024": "MegaDepth-1500, 30 pairs at 768 x 1024, pose AUC@5 / @10 / @20",
        "megadepth1500-fixed-768x1024-sampled12": "MegaDepth-1500, 12 selected 768 x 1024 pairs, AUC@5 / @10 / @20",
        "megadepth1500-every5": "MegaDepth-1500, every 5th pair, relative pose AUC@5 / @10 / @20 degrees",
        "megadepth1500-every10": "MegaDepth-1500, every 10th pair, relative pose AUC@5 / @10 / @20 degrees",
        "scannet-1500-indoor": "ScanNet-1500 indoor pairs at 480 x 640, relative pose AUC@5 / @10 / @20 degrees",
        "scannet-1500-fixed-768x1024-sampled12": "ScanNet-1500, 12 selected 768 x 1024 pairs, pose AUC@5 / @10 / @20",
    },
    "matting": {
        "dis-vd": "DIS5K validation (DIS-VD), all 470 images, MAE / max F-beta",
        "dis-vd-every2": "DIS5K validation (DIS-VD), every 2nd image (235), MAE / max F-beta",
        "aim500": "AIM-500, all 500 images, generated trimaps, SAD / MSE x 1000 (unknown region)",
        "aim500-every5": "AIM-500, every 5th image (100), generated trimaps, SAD / MSE x 1000 (unknown region)",
        "youtubematte-512x288-every2": "YouTubeMatte 512 x 288, every 2nd clip (32 x 100 frames), first-frame mask, "
        "MAD x 1000 / MSE x 1000 / dtSSD x 100",
    },
    "retrieval": {
        "st-lucia": "St Lucia, all 1464 queries against the 1549 database images, recall@1 / @5 % (25 m)",
        "st-lucia-every5": "St Lucia, every 5th query (293) against the 1549 database images, recall@1 / @5 % (25 m)",
        "coco-val2017-every5-captions": (
            "COCO val2017 captions, every 5th image (1000 images, 5 captions each), recall@1 / @5 % "
            "image to text / text to image"
        ),
        "calfw-6000-pairs": "CALFW (cross-age LFW), 6000 official pairs, 10-fold verification accuracy / AUC %",
    },
    "calibration": {
        "lamar2k": "LaMAR2k, all 2000 images, roll / pitch / vertical FoV error AUC@5 degrees %",
        "lamar2k-every10": "LaMAR2k, every 10th image (200), roll / pitch / vertical FoV error AUC@5 degrees %",
        "lamar2k-every20": "LaMAR2k, every 20th image (100), roll / pitch / vertical FoV error AUC@5 degrees %",
        "lamar2k-fixed-480x640": "LaMAR2k, all 2000 images resized to 480 x 640, vertical FoV AUC@5 degrees %",
        "lamar2k-every40-fixed-1080x1920": "LaMAR2k every 40th image at 1080 x 1920, vertical FoV AUC@5 degrees %",
        "lamar2k-every20-portrait": "LaMAR2k, 97 portrait images from every 20th entry, angle AUC@5 degrees %",
    },
    "tracking": {
        "tapvid-davis-first-every3": "TAP-Vid DAVIS (query first), every 3rd video, AJ / delta_avg / OA %",
        "tapvid-davis-first": "TAP-Vid DAVIS (query first), AJ / delta_avg / OA %",
        "tapvid-davis-first16-every3-up-to20": "TAP-Vid DAVIS (10 clips), first 16 frames and up to 20 queries, "
        "AJ / delta_avg / OA %",
        "tapvid-davis-fixed-24x256-480x854": "TAP-Vid DAVIS, 24 frames at 480 x 854 and 256 queries, "
        "AJ / delta_avg / OA %",
        "tapvid-davis-fixed-8x16": "TAP-Vid DAVIS, 8 frames and 16 queries per clip, AJ / delta_avg / OA %",
        "tapvid-davis-fixed-8x16-256": "TAP-Vid DAVIS, 8 frames at 256 x 256 and 16 queries, AJ / delta_avg / OA %",
        "tapvid-davis-fixed-24x16-256": "TAP-Vid DAVIS, 24 frames at 256 x 256 and 16 queries, AJ / delta_avg / OA %",
    },
}
_BAD_THR = {"eth3d": 1.0, "eth3d-fixed-416x704": 1.0, "middH": 2.0, "middH-fixed-375x1242": 2.0}  # stereo
# task or (task, dataset) -> ((metric, format, title suffix), ...), count key, noun; a metric with a suffix is optional:
# shown where the row has it, its suffix appended to the dataset title where a row of the table has it
_Metric = tuple[str, str, str]
_METRICS: dict[str | tuple[str, str], tuple[tuple[_Metric, ...], str, str]] = {
    "stereo": ((("bad", "{:.2f}", ""), ("epe", "{:.3f}", "")), "n_pairs", "pairs"),
    "depth": (
        (("rel_absrel", "{:.4f}", ""), ("rel_d1", "{:.4f}", ""), ("met_absrel", "{:.4f}", " / AbsRel in metres")),
        "n_images",
        "images",
    ),
    **{
        ("depth", d): ((("met_absrel", "{:.4f}", ""), ("met_d1", "{:.4f}", "")), "n_images", "images")
        for d in ("nyu-prompt-every4", "nyu-prompt-every4-fixed-480x640", "ibims-prompt")
    },
    **{
        ("depth", d): (
            (("ang_mean", "{:.2f}", ""), ("ang_median", "{:.2f}", ""), ("a11.25", "{:.2f}", ""), ("a30", "{:.2f}", "")),
            "n_images",
            "images",
        )
        for d in ("nyu-normals", "ibims-normals")
    },
    "segmentation": ((("miou", "{:.2f}", ""), ("aacc", "{:.2f}", "")), "n", "images"),
    ("segmentation", "coco-val2017-persons-every10"): ((("person_iou", "{:.2f}", ""),), "n", "images"),
    "detection": ((("box_map", "{:.2f}", ""), ("mask_map", "{:.2f}", " / mask mAP")), "n", "images"),
    ("detection", "dsb2018-every1"): (
        (("ap50", "{:.1f}", ""), ("ap75", "{:.1f}", ""), ("ap90", "{:.1f}", ""), ("dsb", "{:.1f}", "")),
        "n",
        "images",
    ),
    ("detection", "coco-val2017-every10-person"): ((("person_ap", "{:.2f}", ""),), "n", "images"),
    "promptable_segmentation": ((("miou_best", "{:.2f}", ""), ("miou_single", "{:.2f}", "")), "n", "images"),
    ("promptable_segmentation", "coco-val2017-every10-text"): (
        (("box_map", "{:.2f}", ""), ("mask_map", "{:.2f}", "")),
        "n",
        "images",
    ),
    ("promptable_segmentation", "coco-val2017-every10-class-mask"): (
        (("miou_class", "{:.2f}", ""), ("miou_prompt", "{:.2f}", "")),
        "n",
        "images",
    ),
    ("promptable_segmentation", "coco-val2017-oneshot-k3"): ((("miou", "{:.2f}", ""),), "n", "episodes"),
    **{
        ("promptable_segmentation", d): (
            (("jf", "{:.2f}", ""), ("j", "{:.2f}", ""), ("f", "{:.2f}", "")),
            "n",
            "objects",
        )
        for d in ("davis2017-val-every3", "davis2017-val-every1")
    },
    "features": ((("top1", "{:.2f}", ""),), "n", "images"),
    "multiview": ((("absrel", "{:.4f}", ""), ("d125", "{:.2f}", ""), ("mae_mm", "{:.2f}", " / MAE mm")), "n", "scans"),
    ("multiview", "dtu-scans1-9-24-33-75-view24-336x518"): ((("absrel", "{:.5f}", ""),), "n", "scans"),
    **{
        ("multiview", dataset): ((("psnr", "{:.2f}", ""), ("ssim", "{:.4f}", "")), "n", "views")
        for dataset in ("realestate10k-examples-2v", "realestate10k-examples-8v")
    },
    **{
        ("multiview", f"mipnerf360-cameras-{n}v"): (
            (("auc5", "{:.1f}", ""), ("auc15", "{:.1f}", ""), ("auc30", "{:.1f}", "")),
            "n",
            "photo sets",
        )
        for n in (8, 24)
    },
    "classification": ((("top1", "{:.2f}", ""), ("top5", "{:.2f}", "")), "n", "images"),
    ("classification", "coco-val2017-first500-tags"): (
        (("tag_f1", "{:.2f}", ""), ("top1_agree", "{:.2f}", "")),
        "n",
        "images",
    ),
    ("classification", "unsafebench-test-sexual"): (
        (
            ("balanced_accuracy", "{:.2f}", ""),
            ("top1", "{:.2f}", ""),
            ("nsfw_recall", "{:.2f}", ""),
            ("safe_recall", "{:.2f}", ""),
            ("nsfw_precision", "{:.2f}", ""),
            ("nsfw_f1", "{:.2f}", ""),
        ),
        "n",
        "images",
    ),
    "pose": ((("keypoint_ap", "{:.1f}", ""),), "n", "images"),
    ("pose", "widerface-val-every4"): (
        (("ap_easy", "{:.3f}", ""), ("ap_medium", "{:.3f}", ""), ("ap_hard", "{:.3f}", "")),
        "n",
        "images",
    ),
    "flow": ((("epe", "{:.3f}", ""), ("fl_all", "{:.2f}", "")), "n", "pairs"),
    "edges": ((("sap5", "{:.2f}", ""), ("sap10", "{:.2f}", ""), ("sap15", "{:.2f}", "")), "n", "images"),
    **{
        ("edges", dataset): ((("ods", "{:.2f}", ""), ("ois", "{:.2f}", ""), ("ap", "{:.2f}", "")), "n", "images")
        for dataset in ("bsds500-test-no-thinning", "bsds500-test-first75-no-thinning")
    },
    "ocr": ((("word_accuracy", "{:.2f}", ""), ("ned", "{:.2f}", "")), "n", "words"),
    ("pose", "coco-wholebody-val-every1-gtbox"): (
        tuple((f"{k}_ap", "{:.1f}", "") for k in ("whole", "body", "foot", "face", "hands")),
        "n",
        "images",
    ),
    ("pose", "coco-wholebody-val-hands-gtbox"): ((("pck20", "{:.2f}", ""), ("epe", "{:.2f}", "")), "n", "hands"),
    ("pose", "lapa-test-landmarks-gtbox"): ((("nme_pct", "{:.4f}", ""),), "n", "faces"),
    ("pose", "ap10k-val1-paired-oks-gtbox"): ((("paired_oks", "{:.3f}", ""),), "n", "animals"),
    "interpolation": ((("psnr", "{:.2f}", ""), ("ssim", "{:.4f}", "")), "n", "triplets"),
    "volume": ((("dice", "{:.4f}", ""),), "n", "cases"),
    ("volume", "totalseg-nninteractive-prompts-96"): (
        (
            ("dice", "{:.4f}", ""),
            ("agree", "{:.4f}", " / agreement with the original"),
            ("portable_agree", "{:.4f}", " / agreement with portable FP16"),
        ),
        "n",
        "prompted runs",
    ),
    ("volume", "totalseg-featparity-8"): ((("cos_min", "{:.5f}", ""), ("rel_l2", "{:.4g}", "")), "n", "cases"),
    ("volume", "totalseg-featparity-portable32-8"): (
        (("cos_min", "{:.5f}", ""), ("rel_l2", "{:.4g}", "")),
        "n",
        "cases",
    ),
    "restoration": ((("psnr", "{:.2f}", ""), ("ssim", "{:.4f}", "")), "n", "images"),
    ("restoration", "div2k-val-inpainting-mask50"): ((("psnr", "{:.4f}", ""),), "n", "masks"),
    ("restoration", "div2k-val-x2-crop64-every4-rgb"): ((("psnr", "{:.4f}", ""),), "n", "images"),
    ("restoration", "div2k-val-x2-crop512-every4-rgb"): ((("psnr", "{:.4f}", ""),), "n", "images"),
    **{
        ("restoration", d): (
            (("psnr", "{:.2f}", ""), ("ssim", "{:.4f}", ""), ("psnr_orig", "{:.2f}", "")),
            "n",
            "images",
        )
        for d in ("div2k-val-x2-crop512-n4", "div2k-val-x2-crop512-n2")
    },
    **{
        ("restoration", d): ((("psnr_orig", "{:.2f}", ""),), "n", "clips")
        for d in ("seedvr2-clips-n4", "seedvr2-clips-n2")
    },
    "matching": ((("auc5", "{:.1f}", ""), ("auc10", "{:.1f}", ""), ("auc20", "{:.1f}", "")), "n", "pairs"),
    "tracking": ((("aj", "{:.2f}", ""), ("delta_avg", "{:.2f}", ""), ("oa", "{:.2f}", "")), "n", "videos"),
    **{
        ("tracking", d): ((("aj", "{:.2f}", ""), ("delta_avg", "{:.2f}", ""), ("oa", "{:.2f}", "")), "n", "clips")
        for d in (
            "tapvid-davis-fixed-8x16",
            "tapvid-davis-fixed-8x16-256",
            "tapvid-davis-fixed-24x256-480x854",
            "tapvid-davis-fixed-24x16-256",
        )
    },
    "matting": ((("mae", "{:.4f}", ""), ("max_fbeta", "{:.4f}", "")), "n", "images"),
    "retrieval": ((("r1", "{:.2f}", ""), ("r5", "{:.2f}", "")), "n", "queries"),
    ("retrieval", "coco-val2017-every5-captions"): (
        (("i2t_r1", "{:.2f}", ""), ("i2t_r5", "{:.2f}", ""), ("t2i_r1", "{:.2f}", ""), ("t2i_r5", "{:.2f}", "")),
        "n",
        "images",
    ),
    ("retrieval", "calfw-6000-pairs"): ((("acc", "{:.2f}", ""), ("auc", "{:.2f}", "")), "n", "pairs"),
    ("pose", "lapa-test-6-anchors"): ((("nme", "{:.3f}", ""), ("found", "{:.1f}", "")), "n", "faces"),
    ("pose", "coco-wholebody-val-hands-64px"): (
        (("nme", "{:.2f}", ""), ("pck10", "{:.1f}", ""), ("found", "{:.1f}", "")),
        "n",
        "hands",
    ),
    "calibration": (
        (("roll_auc5", "{:.1f}", "dash"), ("pitch_auc5", "{:.1f}", "dash"), ("vfov_auc5", "{:.1f}", "")),
        "n",
        "images",
    ),
    **{
        ("matting", d): ((("sad", "{:.2f}", ""), ("mse", "{:.3f}", "")), "n", "images")
        for d in ("aim500", "aim500-every5")
    },
    ("matting", "youtubematte-512x288-every2"): (
        (("mad", "{:.2f}", ""), ("mse", "{:.2f}", ""), ("dtssd", "{:.2f}", "")),
        "n",
        "clips",
    ),
}
# task or (task, dataset) -> protocol sentence of the measured tables (task first, then each shown dataset)
_PROTOCOL = {
    ("stereo", "eth3d-fixed-416x704"): "Use the same 416 x 704 centre crop in both views of all 27 training pairs. "
    "Exclude ground-truth correspondences outside the crop and score the non-occluded pixels. ",
    ("stereo", "middH-fixed-375x1242"): "Use all 15 trainingH pairs with a shared centre crop and edge padding. "
    "Score valid non-occluded pixels and exclude right-image correspondences outside the crop. "
    "Average the per-pair endpoint error and share of pixels with error above 2 pixels. ",
    ("stereo", "kitti2015-train-stereo-fixed-384x1248"): "All 200 KITTI 2015 training pairs, padded on the right "
    "and bottom. D1 is the share of valid pixels with error above both 3 px and 5% of ground truth. EPE is averaged "
    "over the per-pair mean absolute errors. ",
    "depth": "Aligned depth scores fit scale and shift by least squares, in disparity space for inverse-depth models. "
    "Metric depth scores follow each dataset's protocol. Both average over images. ",
    ("depth", "tum-video-110"): "Video: one call per sequence, one scale + shift per sequence, AbsRel / delta1 over "
    "all its pixels with Kinect depth, mean over sequences. ",
    ("depth", "nyu-normals"): "Normals: angle to the ground-truth normal over the pixels with ground truth (Marigold's "
    "evaluation sets), mean over images. ",
    ("depth", "nyu-prompt-every4"): "Prompt depth models: the prompt is a 192x256 low-resolution depth built from the "
    "ground truth (mean of the valid pixels per cell, holes filled with the nearest cell), the output is metric depth "
    "compared without any scale fit; AbsRel / delta1 over the pixels with ground truth, mean over images. The prompt "
    "comes from the ground truth, so the numbers are not comparable with the paper's (ARKitScenes / ScanNet++ with "
    "a LiDAR prompt, L1 in mm): they compare our modes with the original. ",
    ("depth", "nyu-prompt-every4-fixed-480x640"): "Every fourth NYUv2 test image. Resize RGB to 480 x 640 and pass the "
    "same 192 x 256 depth prompt pooled from ground truth to both backends. Resize the output to the label grid for "
    "metric AbsRel and delta1 without a scale fit. ",
    ("depth", "ibims-prompt"): "Prompt depth models: the prompt is a 192x256 low-resolution depth built from the "
    "ground truth (mean of the valid pixels per cell, holes filled with the nearest cell), the output is metric depth "
    "compared without any scale fit; AbsRel / delta1 over the pixels with ground truth, mean over images. The prompt "
    "comes from the ground truth, so the numbers are not comparable with the paper's (ARKitScenes / ScanNet++ with "
    "a LiDAR prompt, L1 in mm): they compare our modes with the original. ",
    ("classification", "coco-val2017-first500-tags"): "Tagger agreement uses the original FP32 network as the "
    "reference on the same COCO images with white square padding and tensor resizing. Tag F1 compares the tags "
    "above probability 0.35, micro-averaged over the images. Top-1 agreement counts images with the same most likely "
    "tag. The original FP16 measurement casts both the network and inputs directly to half precision. ",
    ("detection", "coco-val2017-every10-fixed-800x1344"): "Resize the same 500 RGB inputs to 800 x 1344. Use one "
    "prepared prompt for all 80 COCO classes and score the top 100 query/class pairs per image. ",
    ("detection", "coco-val2017-every10-fixed-320x320"): "Fixed FP32 graph, one prepared prompt for all 80 COCO "
    "class names. Score the top 100 query/class pairs per image. The public TensorRT exporter remains gated. ",
    ("detection", "coco-val2017-every100-fixed-320x320"): "The same FP32 320 x 320 preparation and top 100 "
    "predictions for all 80 classes, restricted to every 100th validation image in filename order. ",
    ("segmentation", "ade20k-val"): "Each image at its own size, argmax of the logits. ",
    ("segmentation", "atr-test-shard-200"): "The 200-image ckotait/ATRDataset test split. Scores use one pixel "
    "confusion matrix across the split with 18 classes and ignore label 255. ",
    ("segmentation", "ade20k-val-every40-fixed-1024x2048"): "Every 40th ADE20K validation image. Resize RGB inputs "
    "to 1024 x 2048 and resample predictions to native annotation size with nearest-neighbor interpolation. "
    "Score all modes with the same labels and ignore mask. ",
    ("segmentation", "lapa-test-common-face-parts"): "Scores use one pixel confusion matrix across the split. "
    "Left and right eyes share one class, and left and right brows share one class. Labels outside the eight "
    "shared foreground classes count as background. ",
    ("edges", "yorkurban-102-structural"): "All 102 YorkUrban images in the DT-LSD release. Each M-LSD mode uses "
    "512-pixel short-side detection, cubic resizing, a score and length threshold of 0.1, and up to 200 segments. "
    "Structural AP matches endpoints on a 256 x 256 coordinate grid, testing both endpoint orders and matching "
    "each annotation at most once. ",
    ("edges", "bsds500-test-no-thinning"): "All 200 BSDS500 test images. The benchmark uses the official "
    "boundary correspondence with a tolerance of 0.0075 of the image diagonal. ODS, OIS and AP use 99 thresholds "
    "on 8-bit predictions without thinning. ",
    ("edges", "bsds500-test-first75-no-thinning"): "The first 75 BSDS500 test images by filename. Scores use the "
    "official boundary correspondence at 0.0075 of the image diagonal and 99 thresholds on 8-bit predictions "
    "without thinning. ",
    ("ocr", "iiit5k-test-lexicon-free"): "The 3,000 official cropped test words, with no lexicon. Exact accuracy "
    "and normalized edit similarity compare lowercase ASCII letters and digits. Similarity is one minus edit "
    "distance divided by the longer word's length, averaged over the crops. For a model that also detects text, "
    "this benchmark runs only its recognition network on the supplied word crop. ",
    ("segmentation", "coco-val2017-persons-every10"): "Any body part counts as person; ground truth = the COCO person "
    "masks. ",
    ("pose", "coco-wholebody-val-every1-gtbox"): "Each part is scored over the people with a labelled point in it, "
    "with the COCO-WholeBody sigmas; hands = mean of left and right. The papers use detector boxes and the flip test, "
    "so their numbers differ. ",
    ("pose", "coco-wholebody-val-hands-gtbox"): "One prediction per annotated hand box. PCK is the mean across "
    "landmarks of the fraction within 20% of the longer box side. EPE is the mean pixel distance across annotated "
    "landmarks. Flip testing is disabled. ",
    "detection": "pycocotools COCOeval of the top 100 detections per image. ",
    (
        "pose",
        "coco-val2017-every1-keypoints-gtbox",
    ): "Top-down on the ground-truth person boxes (non-crowd, at least one labelled keypoint), no flip test; "
    "people ranked by the mean of their 17 keypoint scores (not mmpose's rescoring and OKS-NMS), so not the papers' "
    "AP; pycocotools OKS AP; whole-body models scored on their 17 body keypoints. ",
    ("pose", "lapa-test-landmarks-gtbox"): "One prediction per annotated face box with flip testing disabled. "
    "Mean visible-landmark error is divided by the distance between annotated eye landmarks 66 and 79. ",
    ("pose", "ap10k-val1-paired-oks-gtbox"): "One prediction per annotated animal box with flip testing disabled. "
    "Average the keypoint similarities of the matched predictions with the AP-10K keypoint scales. ",
    ("pose", "widerface-val-every4"): "Each image at its own size, score threshold 0.02 and NMS IoU 0.45 (the "
    "authors' evaluation settings), the official toolkit's AP at IoU 0.5 over the subset's faces. ",
    ("pose", "coco-val2017-every10-keypoints-gtbox"): "Top-down on the same every-tenth-image subset for all modes, "
    "ground-truth person boxes, no flip test; people ranked by the mean of their first 17 keypoint scores; "
    "pycocotools OKS AP on COCO body joints. ",
    ("pose", "coco-val2017-every1-keypoints"): "Bottom-up on all 5,000 validation images, no ground-truth boxes; "
    "people ranked by their predicted person score, after model-specific decoding; pycocotools OKS AP. ",
    ("pose", "coco-val2017-every10-keypoints"): "Bottom-up on the same every-tenth-image subset for all modes, "
    "ranked by predicted person score after model-specific decoding; pycocotools OKS AP. ",
    ("promptable_segmentation", "coco-val2017-every10"): "One point per ground-truth instance (the interior point "
    "farthest from the border); IoU of the best-scored of 3 masks / of the single mask. ",
    ("promptable_segmentation", "coco-val2017-every100-first-instance-point"): "Every 100th validation image in "
    "filename order. Give one interior point for the first non-crowd instance with a nonempty mask and score IoU "
    "for the highest-scored of three masks and the single-mask output. ",
    ("promptable_segmentation", "coco-val2017-every10-text"): "One text prompt (the COCO class name) per class in the "
    "image; the top 100 instances go to pycocotools COCOeval. ",
    ("promptable_segmentation", "coco-val2017-every10-class-mask"): "One text prompt per present COCO class. The "
    "label is the union of the class's non-crowd masks. Scores average pixel IoU aggregated per class, and IoU per "
    "image and prompt. ",
    ("promptable_segmentation", "coco-val2017-oneshot-k3"): "In-context: per COCO class 3 (reference, target) pairs "
    "drawn with seed 0 from the images whose class covers >= 2 %, the class's non-crowd instances as one mask; "
    "foreground IoU summed per class, mean over the 80 classes. ",
    **{
        ("promptable_segmentation", d): "Semi-supervised: every object's first-frame mask as `input_masks`, `video` "
        "forward at 480p; the lower object id wins where masks overlap; J (IoU) and F (boundary) as "
        "davis2017-evaluation, mean over objects. "
        for d in ("davis2017-val-every3", "davis2017-val-every1")
    },
    "features": "Two disjoint seeded subsets of the val folders; each image shorter side 256 (bicubic), centre crop "
    "224, the CLS / pooled feature; cosine kNN, vote weighted by similarity. ",
    ("multiview", "dtu-five-scan-view24-480x640"): "Scans 1, 9, 24, 33 and 75. Use view 24 and its seven best "
    "paired views, resize to 480 x 640, and align the reference depth by median scale before averaging the scans. ",
    ("multiview", "dtu-five-scan-view24-448x672"): "Scans 1, 9, 24, 33 and 75. Resize view 24 and its seven paired "
    "views to 448 x 672 with scaled camera intrinsics. Both modes use the camera-baseline depth range. Depth is "
    "resized back to the target before scoring valid pixels. ",
    ("multiview", "dtu-five-scan-view24-448x672-fp16"): "Scans 1, 9, 24, 33 and 75. Resize view 24 and its seven "
    "paired views to 448 x 672 with scaled intrinsics. Both FP16 modes use the camera-baseline depth range. Depth is "
    "resized back to the target before scoring valid pixels. ",
    ("multiview", "dtu-scans1-9-24-33-75-view24"): "640x512 crops, the 7 most co-visible views as sources. "
    "Ground truth is depth rendered from the structured-light "
    "points. AbsRel / delta1 over GT pixels, after per-image median scaling unless the model takes the cameras "
    "(calibrated MVS, error in mm). PatchMatchNet, DepthSplat, MVSplat and ReSplat receive the 425-935 mm depth "
    "range. MVSAnywhere derives its range from the camera baselines. ",
    ("multiview", "dtu-scans1-9-24-33-75-view24-336x518"): "Resize the eight DTU images to 336 x 518 "
    "and the reference depth with nearest-neighbor sampling. Align the predicted depth by median scale on valid "
    "reference pixels before averaging AbsRel over the five scans. ",
    **{
        ("multiview", dataset): "The two scenes from the ReSplat example archive, with fixed context and "
        "held-out target views from the authors' evaluation index. Mean RGB PSNR and SSIM over the target views. "
        for dataset in ("realestate10k-examples-2v", "realestate10k-examples-8v")
    },
    **{
        ("multiview", f"mipnerf360-cameras-{n}v"): f"{n} photos spread evenly over each of the nine scenes ({draws}). "
        "The error of a pair of photos is the larger angle between its estimated and COLMAP's relative rotation "
        "or direction of translation; AUC@t is the area under the share of pairs below an error, up to t degrees. "
        for n, draws in ((8, "three draws"), (24, "one draw"))
    },
    "flow": "Frames _10 -> _11 at full size against the flow_occ ground truth; EPE = mean of the per-pair mean "
    "end-point error, Fl-all = share of all valid pixels with an error > 3 px and > 5 % of the GT magnitude. ",
    **{
        ("flow", f"kitti2015-train-flow-resized-{height}x{width}"): (
            f"Bilinearly resize both images to {height} x {width} for the benchmark. "
            "Sample the predicted flow back onto the original pixel grid and scale horizontal and vertical "
            "displacements by their respective dimension ratios. Use align_corners=False in both directions. "
            "Compare on the 200 training pairs separately from native-resolution KITTI scores. "
        )
        for height, width in ((375, 1242), (1080, 1920))
    },
    ("flow", "kitti2015-train-first100"): "Use the first 100 training pairs in filename order. ",
    **{
        ("flow", dataset): "The fixed-shape comparison pads the bottom and right with edge pixels to 384 x 1248. "
        "Metrics use predictions cropped to each original ground-truth grid. "
        for dataset in (
            "kitti2015-train-flow-fixed-384x1248",
            "kitti2015-train-flow-fixed-384x1248-fp16",
            "kitti2015-train-flow-first50-fixed-384x1248",
            "kitti2015-train-flow-first10-fixed-384x1248",
        )
    },
    ("restoration", "div2k-val-x2-crop64-every4-rgb"): "Every fourth DIV2K validation image. A 64 x 64 center crop "
    "of the official bicubic x2 input is restored at 128 x 128 and compared with the corresponding original pixels. "
    "PSNR uses RGB in [0, 1] and is averaged over the 25 crops. Both modes use resident BF16 weights and seed 666. ",
    ("restoration", "celeba-test-daefr-512"): "The 3,000 paired degraded inputs and clean targets from DAEFR's "
    "CelebA-Test archives. Score aligned 512 x 512 RGB outputs rounded to eight bits, with no border crop. ",
    ("restoration", "div2k-val-x2-crop512-every4-rgb"): "Every fourth DIV2K validation image. Restore a 512 x 512 "
    "center crop of the bicubic x2 input at 1024 x 1024. Average RGB PSNR over 25 aligned targets using streamed BF16 "
    "weights and seed 666. Compilation covers the VAE encoder and decoder. ",
    ("restoration", "div2k-val-x4-crop256-every4"): "Every fourth DIV2K validation image, using aligned 256 x 256 LR "
    "center crops and their original HR targets. PSNR and SSIM use the Y channel after rounding the output to uint8 "
    "and cropping a four-pixel border. ",
    **{
        ("restoration", d): "DIV2K validation HR images and the official bicubic LR images (x4 or x2, the model's "
        "scale), one pass without tiles; PSNR and SSIM (Gaussian 11 x 11, sigma 1.5) on the Y channel (BT.601) of the "
        "output rounded to uint8, `scale` px border cropped, averaged over the images. Real-ESRGAN is trained for "
        "real-world degradations, not bicubic, so its PSNR is low: the numbers compare our modes with the original, "
        "not with PSNR-oriented upscalers. "
        for d in _DATASETS["restoration"]
        if d.startswith("div2k") and "crop" not in d
    },
    **{
        ("restoration", d): "SeedVR2 is a generative one-step restorer, so PSNR is only a fidelity check. Each of the "
        "centre 512 px crops of DIV2K validation HR images (a tiny subset: generation is slow) is downscaled with "
        "bicubic x2 (PIL) and restored x2 by the model, one pass; PSNR and SSIM (Gaussian 11 x 11, sigma 1.5) on the Y "
        "channel of the uint8 output with a 2 px border cropped, averaged over the crops; PSNR to the original = "
        "RGB uint8 PSNR of our output against the authors' output of the same input and settings. The original is "
        "the authors' inference code, bf16. No perceptual metric (LPIPS) is given: the lpips package and its network "
        "weights are not part of the test environment. "
        for d in ("div2k-val-x2-crop512-n4", "div2k-val-x2-crop512-n2")
    },
    **{
        ("restoration", d): "First frame of each clip (clips of 2 to 10 frames, x2); PSNR of our output (RGB, uint8) "
        "against the authors' output of the same clip; there is no ground truth for these clips. "
        for d in ("seedvr2-clips-n4", "seedvr2-clips-n2")
    },
    **{
        ("restoration", d): "Each degraded image at its own size, one pass without tiles (the model pads internally); "
        "PSNR and SSIM of the output rounded to uint8 on RGB, no border crop, averaged over the images (the authors' "
        "test scripts). "
        for d in _DATASETS["restoration"]
        if d.startswith(("gopro", "sidd"))
    },
    **{
        ("restoration", d): "Each rainy image at its own size, one pass without tiles; PSNR and SSIM of the output "
        "rounded to uint8 on the Y channel (BT.601), no border crop, averaged over the images (Restormer's MATLAB "
        "evaluation). "
        for d in _DATASETS["restoration"]
        if d.startswith("rain")
    },
    "volume": "A small subset of real CT cases of the TotalSegmentator dataset (not the full test split), each run at "
    "its card's spacing (1.5 or 3 mm) in the same pipeline; mean over the cases of the Dice (0 to 1) averaged over "
    "the classes present, against the ground-truth segmentations (vertebrae_L6 of the subset has no counterpart and "
    "is skipped). Original = TotalSegmentator 2.18.0, default fp16 autocast. ",
    ("volume", "totalseg-nninteractive-prompts-96"): "nnInteractive: per case 12 simulated prompts (point, box, "
    "scribble, point + box on 3 organs), one interaction each; Dice of the predicted mask against the ground-truth "
    "organ mask, mean over the runs. Agreement is Dice against the original FP16 or portable FP16 mask as labelled. ",
    ("volume", "totalseg-ct-s0013"): "A paired check on one labeled CT at the variant's spacing. The compiled or "
    "TensorRT patch network runs inside the same PyTorch sliding-window pipeline. ",
    ("volume", "totalseg-featparity-8"): "Encoder models have no task head, so they are judged by their output: the "
    "encoder feature maps against the original fp32 maps (cosine similarity, worst case over the cases and the mean "
    "over the maps; relative L2 error, mean). Original (fp32) is the reference; the original fp16 row shows the error "
    "the original itself has in half precision. ",
    ("volume", "totalseg-featparity-portable32-8"): "For the standalone ViT TensorRT comparison, both runs used the "
    "same normalized 192³ CT crops and FP32 with TF32 disabled. Relative L2 is the mean over the eight cases. ",
    "interpolation": "DAVIS 2017 trainval 480p (JPEG), frames 0 / 2 and 20 / 22 of each of the 90 videos give the "
    "frame 1 / 21 at time 0.5, compared with the real one: PSNR and SSIM (Gaussian 11 x 11, sigma 1.5) of the "
    "output rounded to uint8, on RGB in [0, 1], averaged over the triplets for the 180-triplet benchmark. ",
    ("interpolation", "davis2017-triplets-fixed-480x854"): "The fixed-shape comparison uses all 172 triplets at the "
    "native 480 x 854 size and follows the same scoring protocol. ",
    ("interpolation", "davis2017-triplets-fixed-480x854-sampled16"): "The 16-triplet comparison includes the six "
    "largest PSNR changes with TensorRT running both RAFT encoders, plus ten evenly spaced additional triplets. ",
    ("interpolation", "davis2017-first-triplet-1080p"): "The fixed 1080p validation resizes the first three frames of "
    "each DAVIS video with bilinear interpolation and measures RGB PSNR before rounding the predicted middle frame. ",
    "matching": "Dense matchers: 5000 matches per pair sampled from the warp by certainty (upstream's balanced KDE "
    "sampling); sparse matchers: all their matches of one call (LightGlue, XFeat: LightGlue's MegaDepth-1500 setting; "
    "LoFTR, DeDoDe: their card defaults). OpenCV essential-matrix RANSAC (0.5 px threshold, normalised by the mean "
    "focal length); AUC of the larger of the rotation and translation-direction errors. ",
    ("matching", "scannet-1500-indoor"): "The LoFTR ScanNet split with 1,500 grayscale pairs at 480 x 640. "
    "The calibrated relative pose is scored by the larger rotation and translation-direction errors. ",
    ("matching", "megadepth1500-every5-fixed-768x1024"): "Both modes receive pairs resized to 768 x 1024. Map "
    "matched pixels to the calibrated evaluation coordinates and use the same RANSAC seed per pair. ",
    ("matching", "megadepth1500-every50-fixed-768x1024"): "Every 50th pair in MegaDepth-1500, resized to "
    "768 x 1024. Both modes use strict FP32 and the same calibrated coordinates and RANSAC seeds. ",
    **{
        ("matching", dataset): "The 12-pair LoFTR comparisons include the six worst pose changes from the original "
        "whole-graph TensorRT trials and the first six other pairs from those trials. Both modes use the same "
        "calibrated evaluation coordinates and RANSAC seeds. "
        for dataset in ("megadepth1500-fixed-768x1024-sampled12", "scannet-1500-fixed-768x1024-sampled12")
    },
    ("matching", "megadepth1500-every5"): "The same 300 pairs for all modes, so float32 and bfloat16 compare pair for "
    "pair. ",
    "tracking": "Query-first TAP-Vid protocol: frames resized to 256 x 256 (PIL Lanczos) before the model "
    "(AllTracker: the original frames, resized by the model), one query per track at its first visible point, "
    "tracked online (TAPNext, Track-On) or over the whole clip (TAPIR, AllTracker, LocoTrack); AJ, delta_avg "
    "(< 1, 2, 4, 8, 16 px at 256 x 256) and occlusion accuracy averaged over the videos. ",
    ("tracking", "tapvid-davis-first16-every3-up-to20"): "Ten DAVIS clips, every third clip, resized to 256 x 256. "
    "Use the first 16 frames with up to 20 annotated query-first tracks starting before frame 12. Both modes use the "
    "same frames and queries. Scores are averaged across clips. ",
    ("tracking", "tapvid-davis-fixed-24x256-480x854"): "The first 24 frames of all 30 DAVIS sequences are resized "
    "to 480 x 854. Prompt each visible annotated point on frames 0, 4, 8, 12, 16, 20 and 22. Fill the other slots "
    "with grid points on frame zero. Only the 3,403 annotated prompts count towards the scores, starting one frame "
    "after each prompt. Average over clips, separately from full-sequence scores. ",
    ("tracking", "tapvid-davis-fixed-8x16"): "The fixed export check uses 28 annotated eight-frame clips resized to "
    "480 x 854, with 16 queries sampled from frames 0, 2, and 4. Scores are averaged over clips after scoring the "
    "frames following each query in TAP-Vid's 256 x 256 coordinate system. ",
    ("tracking", "tapvid-davis-fixed-24x16-256"): "Use 28 annotated 24-frame clips at 256 x 256. Sample 16 "
    "visible queries across the three online windows and score the frames following each query. ",
    ("tracking", "tapvid-davis-fixed-8x16-256"): "The fixed export check uses 28 annotated eight-frame clips at "
    "256 x 256. Sample 16 visible queries from frames 0, 2, and 4 and score frames after each query. ",
    ("matting", "dis-vd-every2"): "Each image at its own size against its binary mask: MAE of the alpha, max F-beta "
    "(beta^2 = 0.3) over 256 thresholds (BiRefNet's evaluation). ",
    ("matting", "aim500-every5"): "Trimap-guided models, AIM-500: each image at its own size with a trimap made from "
    "its alpha (alpha 255 / 0 eroded by a 21 px ellipse = foreground / background, the rest unknown); SAD / 1000 and "
    "MSE of the 8-bit alpha in the unknown region (ViTMatte's evaluation). ",
    ("matting", "youtubematte-512x288-every2"): "Video matting, YouTubeMatte (MatAnyone's benchmark): each clip at "
    "512 x 288 with the authors' first-frame mask, the authors' evaluation settings (1 warm-up step, mask closing "
    "4 px); 8-bit alpha against the ground truth: mean absolute and squared difference and the temporal coherence "
    "error dtSSD (lower is better), averaged over frames, then clips. ",
    (
        "retrieval",
        "calfw-6000-pairs",
    ): "Crops of 112 x 112 aligned by the landmarks of RetinaFace; two crops are the same "
    "person above a threshold on their cosine similarity, chosen on nine tenths of the pairs and scored on the rest. ",
    ("retrieval", "coco-val2017-every5-captions"): "Cosine similarity of every image to every caption, and back. ",
    **dict.fromkeys(
        [("retrieval", "st-lucia"), ("retrieval", "st-lucia-every5")],
        "Every query's descriptor against every database descriptor (cosine similarity, exact top-k on the "
        "GPU); a query counts as found at k when one of its k nearest database images is within 25 m (UTM positions of "
        "the file names), the standard visual place recognition protocol. ",
    ),
    "calibration": "Each image at its own size (1440 x 1920 portrait); roll, pitch and vertical field of view of the "
    "fitted camera against the ground truth; AUC of the error up to 5 degrees (errors below 1 degree count as 1, "
    "siclib's `compute_auc(min_error=1)`), the GeoCalib paper's protocol. ",
    ("calibration", "lamar2k-fixed-480x640"): "Resize all 2,000 images to 480 x 640 before inference. Compare "
    "vertical field of view against the dataset labels with the standard LaMAR AUC scoring. ",
    ("calibration", "lamar2k-every40-fixed-1080x1920"): "Resize every 40th LaMAR image to 1080 x 1920. "
    "Compare vertical field of view against the dataset labels. ",
    ("calibration", "lamar2k-every20-portrait"): "Take every 20th LaMAR image and score the 97 portrait images "
    "at their original size. In TensorRT mode only the 416 x 320 field predictor is accelerated. ",
    ("calibration", "lamar2k-every20"): "Every 20th LaMAR image in its original orientation and size. "
    "The compiled mode accelerates field prediction and keeps the camera fit eager. ",
    **{
        ("classification", name): "fastforks: the model's own resize / crop on the GPU; original: the library's "
        "pretrained loader and its PIL eval transform. "
        for name in _DATASETS["classification"]
        if name.startswith("imagenet")
    },
    ("classification", "unsafebench-test-sexual"): "All 211 Sexual-category images from the official test split "
    "(150 unsafe, 61 safe), from LAION-5B and Lexica. Apply each implementation's normal resize and use the "
    "checkpoint's default top-1 prediction. Balanced accuracy averages unsafe and safe recall. ",
}
# family -> what its original columns ran where that differs from the original code under Details (note column)
_ORIGINAL_IS = {
    "crestereo": "original = the community PyTorch port (MegEngine 1.13 has no sm_120 build)",
    "sam3": "original = transformers `Sam3Model`, the port this code follows",
}
_MODES = ("upstream", "upstream-default", "portable", "kernels")
_EVAL_MODES = (
    "upstream",
    "upstream-fp32-strict",
    "upstream-fp16",
    "upstreamhalf",
    "portable",
    "portable32",
    "kernels",
    "compile",
    "tensorrt",
)
_EVAL_LABEL = {
    "upstream": "original fp32",
    "upstream-fp32-strict": "original strict fp32",
    "upstream-fp16": "original fp16",
    "upstreamhalf": "original half",
    "portable32": "portable fp32",
    "compile": "portable + torch.compile",
    "tensorrt": "TensorRT",
}
_PROTO = "Original = the original code named under Details, same checkpoint and protocol."


def _label(mode: str) -> str:
    """User-facing name of a speed/eval mode ('upstream' stays the internal key)."""
    return {"upstream": "original", "upstream-default": "original (fp32)"}.get(mode, mode)


# eval dataset id -> training-data id (_core/datasets.toml) of the same public images (NYU / iBims: no id, none known)
_EVAL_TRAIN_ID = {
    "eth3d": "eth3d",
    "eth3d-fixed-416x704": "eth3d",
    "middH": "middlebury",
    "middH-fixed-375x1242": "middlebury",
    "kitti2015-train": "kitti",
    "kitti2015-train-first100": "kitti",
    "kitti2015-train-stereo-fixed-384x1248": "kitti",
    "kitti2015-train-flow-resized-375x1242": "kitti",
    "kitti2015-train-flow-resized-1080x1920": "kitti",
    "kitti2015-train-flow-fixed-384x1248": "kitti",
    "kitti2015-train-flow-fixed-384x1248-fp16": "kitti",
    "kitti2015-train-flow-first50-fixed-384x1248": "kitti",
    "kitti2015-train-flow-first10-fixed-384x1248": "kitti",
}
_DAGGER = "\u2020"
_NOTE = {
    _DAGGER: "trained on this dataset's public images; not a zero-shot result",
    "?": "possibly in the training data",
}
_LEGEND = {
    _DAGGER: f"{_DAGGER} trained or fine-tuned on this dataset's public images; not a zero-shot result.",
    "?": "? training data not stated; overlap with this dataset's public images cannot be excluded.",
}


def _eval_rows(task: str) -> dict[str, list[dict]]:
    path = ROOT / "docs" / "data" / f"{task}_eval.jsonl"
    rows: dict[str, list[dict]] = {}
    for line in path.read_text(encoding="utf-8").splitlines() if path.is_file() else []:
        row = json.loads(line)
        if not row.get("cold"):  # cold-start rows (`cold: true`, no timings) are read by _startup
            rows.setdefault(row["ref"], []).append(row)
    return rows


def _speed_rows() -> dict[str, list[dict]]:
    """docs/data/speed.jsonl by model id (without revision)."""
    path = ROOT / "docs" / "data" / "speed.jsonl"
    rows: dict[str, list[dict]] = {}
    for line in path.read_text(encoding="utf-8").splitlines() if path.is_file() else []:
        row = json.loads(line)
        if row.get("status") == "oom" or (
            "error" in row and "ms" not in row
        ):  # no time: _oom reads OOM; errors stay in the maintainers' archive
            continue
        if not row.get("cold") or "ms" in row:  # speed_check rows: a fresh process, warm timings included
            rows.setdefault(row["ref"], []).append(row)
    return rows


@functools.cache
def _oom() -> frozenset[tuple[str, str, str]]:
    """(ref, mode, input) of the speed.jsonl rows that ran out of GPU memory (`status: "oom"`, no time)."""
    path = ROOT / "docs" / "data" / "speed.jsonl"
    lines = path.read_text(encoding="utf-8").splitlines() if path.is_file() else []
    rows = [json.loads(line) for line in lines if line.strip()]
    timed: dict[tuple[str, str, str], str] = {}  # newest date of a measured (ms) row per key
    for r in rows:
        if r.get("status") != "oom" and "ms" in r and r.get("ms") is not None:
            key = (r["ref"], r["mode"], r["input"])
            timed[key] = max(timed.get(key, ""), r.get("date", ""))
    return frozenset(  # an OOM row not newer than a measured row of its key is stale (e.g. before streaming)
        (r["ref"], r["mode"], r["input"])
        for r in rows
        if r.get("status") == "oom" and timed.get((r["ref"], r["mode"], r["input"]), "") < r.get("date", "")
    )


NM = "not measured"
_NO_ORIG = "n/a"  # original cell of a card whose original cannot be run; the reason is a note under the table
_NOK = "no kernels"  # kernels cell of a card without a kernels mode; the card's reason is a note under the table
DASH = "\u2013"
_SPEED_MODES = ("upstream-default", "upstream", "portable", "kernels")  # fixed line order inside a table cell


_PLAIN_NOTES = {"original mixed_precision flag", "original default fp32"}  # convention, said once in the intro


def _note(row: dict) -> str:
    """The row's note without the convention parts (the intro says what original and original (fp32) are)."""
    text = "; ".join(p for p in row.get("note", "").split("; ") if p not in _PLAIN_NOTES)
    return text.replace("fork-port: ", "").replace("golden", "reference").replace("@1", "")


def _peak(row: dict | None) -> str:
    if row is None or "peak_alloc_mb" not in row:
        return DASH
    res = row.get("peak_reserved_mb")  # None: the framework has no reserved figure (TensorFlow)
    return f"{row['peak_alloc_mb']} / " + (DASH if res is None else str(res))


def _trt_peaks(row: dict | None) -> tuple[int, int] | None:
    """A TensorRT row's peak (allocated, reserved) MiB = engine device memory + torch-side peak; None if unknown.

    Rows from `tools/speed_check.py` since 2026-11-12 carry the sum in `peak_*_mb` (torch side in `torch_peak_*_mb`);
    older rows have the torch-side peak there and the engine's memory in `device_mb` (no `device_mb`: unknown).
    """
    if row is None or "peak_alloc_mb" not in row:
        return None
    if "torch_peak_alloc_mb" in row:
        return row["peak_alloc_mb"], row["peak_reserved_mb"]
    if "device_mb" not in row:
        return None
    return row["device_mb"] + row["peak_alloc_mb"], row["device_mb"] + row["peak_reserved_mb"]


def _trt_peak(row: dict | None) -> str:
    """Report estimated allocator peaks or a measured process peak, whichever the run recorded."""
    if row is None or "fails" in row:
        return DASH
    peaks = _trt_peaks(row)
    if peaks is not None:
        return f"{peaks[0]} / {peaks[1]}"
    return f"{row['nvml_peak_mb']} process" if row.get("nvml_peak_mb") is not None else "unknown"


def _ms_str(ms: object) -> str:
    """A time in ms to 3 significant digits (all digits from 1000 ms): `3.48`, `20.1`, `214`."""
    if not isinstance(ms, int | float) or isinstance(ms, bool) or not math.isfinite(ms) or ms == 0:
        return str(ms)
    return f"{ms:.{max(0, 2 - math.floor(math.log10(abs(float(f'{ms:.3g}')))))}f}"  # 99.96 -> 100, not 100.0


def _ms_cell(row: dict | None, *, oom: bool = False) -> str:
    """A speed row's time; an fp32 original (fp16 unsupported or non-finite) is marked; no row: OOM if it ran out."""
    if row is None:
        return "OOM" if oom else DASH
    fp32 = row["mode"] == "upstream" and row.get("protocol", "").endswith("float32")
    return f"{_ms_str(row['ms'])} (fp32)" if fp32 else _ms_str(row["ms"])


def _faster(*rows: dict | None) -> dict | None:
    """The faster of the timed rows (speed-ups use the faster of original fp16 / fp32: a conservative headline)."""
    return min((r for r in rows if r), key=lambda r: r["ms"], default=None)


def _orig(fp16: dict | None, fp32: dict | None) -> dict | None:
    """The original row a speed-up uses; an fp32 row with a `dtype` is no stand-in for a missing fp16 original."""
    return _faster(fp16, None if fp16 is None and fp32 and fp32.get("dtype") else fp32)


_COMPILE_LABEL = {"compile": "portable + torch.compile", "tensorrt": "TensorRT fp16"}  # speed_compile.jsonl modes
_ENGINE_PRECISION = {"float32": "fp32", "bfloat16": "bf16"}
_ENGINE_PART = {
    "triposr": "triplane generation",
    "promptable_segmentation": "image encoder",
    "clipseg": "segmentation network on a normalized 352x352 image and precomputed text embedding",
    "rcnn": "backbone + FPN",
    "pose": "network on person crops",
    "retinaface": "network",  # face detectors: the whole image, decoding and NMS outside
    "yunet": "network",
    "ppocrv5": "text detector",
    "ppocrv6": "text detector",
    "cellpose_sam": "one batch of 256x256 tiles",
    "nnfoundation": "encoder on a normalized, padded volume; memory estimated",
    "nninteractive": "U-Net on one prepared 8-channel, 192³ patch; memory estimated",
    "anyline": "full line map; memory estimated",
    "locotrack": "8 frames with 16 queries",
    "ppocrv5": "text detection network",  # recognition of the found lines runs outside the engine
    "ppocrv6": "text detection network",
}  # task / family: `module()`


@functools.cache
def _engine_part(model_id: str, *, standalone: bool = False) -> str:
    """Scope of the TensorRT measurement, including a build outside the public exporter."""
    build = ", standalone build" if standalone else ""
    for task in registry.TASKS:
        for card, v in registry.cards(task).values():
            if v.id == model_id and (part := _ENGINE_PART.get(card.family) or _ENGINE_PART.get(task)):
                subject, separator, qualifier = part.partition("; ")
                return f" ({subject} only{separator}{qualifier}{build})"
    return " (standalone build)" if standalone else ""


def _backend_part(row: dict) -> str:
    """Scope of the measured backend call, with a TensorRT default for older rows."""
    if part := row.get("backend_part"):
        return f" ({part})"
    if row["mode"] == "tensorrt":
        return _engine_part(row["ref"], standalone=bool(row.get("standalone_build")))
    return ""


@functools.cache
def _compile_rows() -> dict[tuple[str, str, str], dict]:
    """Latest compile and TensorRT rows by model, mode and input size, respecting card gates."""
    path = ROOT / "docs" / "data" / "speed_compile.jsonl"
    rows = {
        (r["ref"], r["mode"], r.get("comparison_input", r["input"])): r
        for r in map(json.loads, path.read_text(encoding="utf-8").splitlines() if path.is_file() else [])
    }
    variants = {v.id: v for t in registry.TASKS for _, v in registry.cards(t).values()}
    for ref, mode, size in list(rows):
        if mode == "compile" and (v := variants.get(ref)) and planned_reason(v, "tensorrt"):
            # A different-size standalone measurement must not hide a card restriction at this input.
            rows.setdefault((ref, "tensorrt", size), {"ref": ref, "input": size, "mode": "tensorrt", "fails": PLANNED})
    for (ref, mode, size), r in rows.items():
        standalone = mode == "tensorrt" and r.get("standalone_build")
        if (v := variants.get(ref)) and mode in {"compile", "tensorrt"} and planned_reason(v, mode) and not standalone:
            rows[ref, mode, size] = {**r, "fails": PLANNED}
            rows[ref, mode, size].pop("ms", None)
    return rows


def _compiled_inputs(model_id: str) -> set[str]:
    """Inputs with a successful compile or TensorRT measurement, including backend-specific sizes."""
    return {
        size
        for (ref, mode, size), row in _compile_rows().items()
        if ref == model_id and mode in _COMPILE_LABEL and not row.get("fails") and row.get("ms") is not None
    }


def _setup_seconds(row: dict | None) -> float | None:
    """Return the measured setup duration when all required timings were collected."""
    if row is None or "fails" in row:
        return None
    if row["mode"] == "compile":
        return row.get("compile_s")
    if total := row.get("export_and_build_s"):
        return total
    export = row.get("onnx_export_s")
    build = row.get("engine_build_s")
    return export + build if export is not None and build is not None else None


def _shared_scene(model_id: str, size: str, cells: list[dict | None]) -> str:
    """Name the input once only if every timed backend used the same scene."""
    compiled = [_compile_rows().get((model_id, mode, size)) for mode in _COMPILE_LABEL]
    scenes = {_scene(r.get("scene", "")) for r in (*cells, *compiled) if r and r.get("ms") is not None}
    return scenes.pop() if len(scenes) == 1 else ""


def _scene_time(row: dict, shared_scene: str) -> str:
    """Keep the numeric time first for the website importer."""
    ms = _ms_str(row["ms"])
    if not shared_scene and (scene := _scene(row.get("scene", ""))):
        return f"{ms} ({scene})"
    return ms


def _compile_lines(model_id: str, size: str, scene: str) -> tuple[list[tuple[str, str, str]], list[str]]:
    """The compile / TensorRT cell lines (label, time, memory) of one variant and input, and their one-time setup."""
    lines, setup = [], []
    for mode, label in _COMPILE_LABEL.items():
        r = _compile_rows().get((model_id, mode, size))
        if r is None:
            continue
        if "fails" in r:
            lines.append((label, _fail_cell(r["fails"]), DASH))
            continue
        precision = _ENGINE_PRECISION.get(r.get("engine_dtype", ""))
        name = f"TensorRT {precision}" if mode == "tensorrt" and precision else label
        ms = _scene_time(r, scene) + _backend_part(r)
        lines.append((name, ms, _trt_peak(r) if mode == "tensorrt" else _peak(r)))
        first = _setup_seconds(r)
        if first is not None:
            steps = "cold Inductor cache" if mode == "compile" else "ONNX + engine"
            setup.append(f"{name} {first:.0f} s ({steps})")
    return lines, setup


# variant params that change the work per call
_COMPUTE_KEYS = ("max_disp", "disp_range", "iters", "valid_iters", "resize")


def _fmt_param(x: object) -> str:
    """A variant parameter for a label: lists as `a x b`, e.g. the mmseg resize [`mmseg`, 2048, 512] as `2048x512`."""
    if isinstance(x, list | tuple):
        nums = [str(i) for i in x if isinstance(i, int)]
        return "x".join(nums) if nums else " ".join(map(str, x))
    return str(x)


def setting(variants: list, v: Variant) -> str:
    """The compute setting that tells `v` from the other variants of its family, e.g. `max_disp 768`; else ''."""
    parts = [
        f"{k} {_fmt_param(v.params[k])}"
        for k in _COMPUTE_KEYS
        if k in v.params and len({repr(w.params.get(k)) for w in variants}) > 1
    ]
    return ", ".join(parts)


def labelled(variants: list, v: Variant) -> str:
    """`id`, followed by the compute setting where variants of the family differ in one."""
    return f"`{v.id}`" + (f" ({setting(variants, v)})" if setting(variants, v) else "")


def same_as(ids: list[str], cells: dict[str, object]) -> dict[str, str]:
    """{id: the earlier id with identical measured cells}: variants of identical network and settings share a row."""
    first: dict[str, str] = {}
    out = {}
    for i in ids:
        key = repr(cells[i])
        if key in first and cells[i]:
            out[i] = first[key]
        else:
            first.setdefault(key, i)
    return out


def _same_note(dups: dict[str, str]) -> list[str]:
    """One note per shown variant: the variants whose identical measurements are left out."""
    by: dict[str, list[str]] = {}
    for i, first in dups.items():
        by.setdefault(first, []).append(i)
    return [
        f"- {_ids_of(ids)}: same network and settings as `{first}`, measured once (rows not repeated)."
        for first, ids in by.items()
    ]


_HOST = "\u2021"
_HOST_PREP = re.compile(
    r"\bCPU (cv2|PIL|resize|crop|uint8)|\(CPU\)|resize [\w ]*on the CPU|\bhost (OpenCV|crop)|host-side p|decoded PIL"
    r"|PIL (bicubic|preprocessing)|ZScoreNormalization on the CPU|numpy (frames |RGB )?in\b"
)  # in the notes of the original's rows
_HOST_LEGEND = (
    f"{_HOST} The original prepares its input on the CPU (resize or crop, then the upload), as its authors' code does. "
    "fastforks does this on the GPU, from an image that is already there: part of the speed-up is this step."
)


def _ratio(slow: dict | None, fast: dict | None) -> str:
    if not (slow and fast and _comparison_compatible(slow, fast)):
        return DASH
    return f"{slow['ms'] / fast['ms']:.1f}x{_host_mark(slow, fast)}"


def _host_mark(slow: dict, fast: dict) -> str:
    """The mark of a speed-up over a row that includes work on the CPU which the faster row does not have."""
    on_cpu = [bool(_HOST_PREP.search(r.get("note") or "")) for r in (slow, fast)]
    return f" {_HOST}" if on_cpu == [True, False] and "comparison_scope" not in fast else ""


def _host_legend(lines: list[str]) -> list[str]:
    """The mark's explanation below a table that uses it."""
    return ["", _HOST_LEGEND] if any(_HOST in line for line in lines) else []


def _md_table(head: list[str], rows: list[list[str]], keep: int = 2) -> list[str]:
    """Markdown table lines; a column whose cells are all a dash (nothing measured for the task) is left out.

    The first `keep` columns (model, commercial use) always stay.
    """
    use = [i for i in range(len(head)) if i < keep or any(r[i] != DASH for r in rows)]
    lines = ["| " + " | ".join(head[i] for i in use) + " |", "|" + "---|" * len(use)]
    return lines + ["| " + " | ".join(r[i] for i in use) + " |" for r in rows]


@functools.cache
def stream_rows() -> dict[str, list[dict]]:
    """Explicit resident and streamed measurements per variant, including out-of-memory runs."""
    rows: dict[str, list[dict]] = {}
    for line in (ROOT / "docs/data/speed_options.jsonl").read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        options = row.get("options", {})
        if set(options) == {"stream"} and isinstance(options["stream"], bool):
            rows.setdefault(row["ref"], []).append(row)
    return rows


def _stream_table(card: ModelCard) -> list[str]:
    """Compare explicit stream settings from the same model build, workload and environment."""
    if "stream" not in card.options:
        return []
    pairs: dict[tuple[str, ...], dict[bool, str]] = {}
    measurements = stream_rows()
    for row in (entry for v in card.variants for entry in measurements.get(v.id, ())):
        options = row["options"]
        key = tuple(row[k] for k in ("ref", "mode", "input", "gpu", "torch", "scene", "commit", "protocol"))
        if row.get("status") == "oom":
            cell = "Out of memory"
        elif row.get("ms") is not None and row.get("peak_reserved_mb") is not None:
            cell = f"{row['ms']:,.2f} ms / {row['peak_reserved_mb']:,} MiB"
        else:
            continue
        pairs.setdefault(key, {})[options["stream"]] = cell
    rows = [
        [name, mode, size, gpu.removeprefix("NVIDIA GeForce "), torch, pair[False], pair[True]]
        for (name, mode, size, gpu, torch, *_), pair in sorted(pairs.items())
        if pair.keys() == {False, True}
    ]
    if not rows:
        return []
    return [
        "",
        "### Weight streaming",
        "",
        (
            "Warm inference time and peak reserved GPU memory for the same input with both settings. "
            "Streamed weights use pinned host memory."
        ),
        "",
        *_md_table(
            ["Model", "Mode", "Input", "GPU", "PyTorch", "Resident (`stream=False`)", "Streamed (`stream=True`)"], rows
        ),
    ]


def _speed_scene(row: dict) -> dict[str, str]:
    """Normalize labels known to use the same default synthetic fixture."""
    label = " ".join((row.get("scene") or "").split())
    if not label:
        return {}
    key = label.casefold()
    if key in {
        "synthetic (fastforks bench)",
        "synthetic (fastforks bench), one point prompt",
        "synthetic (fastforks bench), two frames",
    }:
        key = "synthetic"
    if match := re.fullmatch(r"synthetic \(fastforks bench\), (\d+) views", key):
        # Prefer explicit VxHxW. Historical two-dimensional labels used per-checkpoint defaults.
        explicit = re.fullmatch(r"(\d+)x\d+x\d+", row.get("input") or "")
        legacy = {"mapanything-apache": 9, "patchmatchnet": 5}.get(row.get("ref"), 8)
        views = int(explicit[1]) if explicit else legacy
        if int(match[1]) == row.get("views", views) == views:
            key = "synthetic"
    return {"scene": label, "scene_key": key}


def _scene_compatible(a: dict | None, b: dict | None) -> bool:
    """Keep legacy comparisons with unrecorded provenance and reject an explicit scene conflict."""
    if a and b and "views" in a and "views" in b and a["views"] != b["views"]:
        return False
    left, right = (_speed_scene(row).get("scene_key") if row else None for row in (a, b))
    return not (left and right and left != right)


_SCOPE_LABELS = {
    "image-to-triplane": "Image to triplane, excluding mesh extraction",
    "image-to-mesh": "Image to coloured mesh",
    "cpu-ct-to-cpu-labels": "CPU CT to CPU labels",
    "cpu-ct-to-cpu-labels-nnunet-resampling": "CPU CT to CPU labels with nnU-Net cubic resampling",
    "cpu-ct-to-cpu-labels-totalseg218": "CPU CT to CPU labels with TotalSegmentator 2.18 resampling",
    "cpu-ct-to-cpu-labels-per-call-load": "CPU CT to CPU labels, weights loaded per call",
    "cuda-volume-to-cuda-labels": "CUDA volume to CUDA labels",
    "cuda-rgb-to-cpu-edge-map": "CUDA RGB to CPU edge map",
    "cuda-rgb-to-cuda-edge-map": "CUDA RGB to CUDA edge map",
    "word-crop-to-text": "Word crop to decoded text",
    "word-crop-to-logits": "Word crop to CUDA logits",
    "decoded-cpu-rgb-to-cpu-detections": "Decoded CPU RGB to CPU detections",
    "cuda-rgb-to-cuda-detections": "CUDA RGB to CUDA detections",
    "decoded-cpu-rgb-to-cuda-descriptor": "Decoded CPU RGB to CUDA image descriptor",
    "cuda-rgb-to-cuda-descriptor": "CUDA RGB to CUDA image descriptor",
    "decoded-cpu-rgb-to-cpu-depth": "Decoded CPU RGB to CPU depth",
    "decoded-cpu-rgb-clip-to-cpu-depth": "Decoded CPU RGB clip to CPU depth",
    "cuda-rgb-to-cuda-depth": "CUDA RGB to CUDA depth",
    "cuda-rgb-float32-clip-to-cuda-depth": "CUDA RGB clip to CUDA depth",
}


def _legacy_ct_scope(row: dict, mode: str, note: str) -> str:
    """Timing boundaries of the verified 200-cube TotalSegmentator adapters."""
    if mode in {"upstream", "upstream-default"}:
        if "cpu numpy in, labels out; weights load per call" in note:
            return "cpu-ct-to-cpu-labels-per-call-load"
        if "cpu nifti input and labels out" in note:
            if row["ref"].endswith(("-3mm", "-6mm")):
                return "cpu-ct-to-cpu-labels-nnunet-resampling"
            return "cpu-ct-to-cpu-labels"
        return ""
    resident = (
        "gpu-resident input and output" in note
        or "whole public volume call with cuda-resident input and output" in note
        or "whole volume with cuda input and output" in note
        or "portable preprocessing and aggregation unchanged" in note
        or row.get("backend_part") == "compiled patch network inside the full sliding-window call"
        or (mode == "tensorrt" and row.get("source") == "results/raw/2026-11-18_totalseg_patch_trt")
    )
    return "cuda-volume-to-cuda-labels" if resident else ""


def _legacy_comparison_scope(row: dict) -> str:
    """Infer scopes only for identified legacy benchmark protocols."""
    ref, size, mode = (row.get(key, "") for key in ("ref", "input", "mode"))
    note = (row.get("note") or "").casefold()
    if ref.startswith("totalsegmentator-") and size == "200x200":
        return _legacy_ct_scope(row, mode, note)
    if ref == "triposr" and not row.get("standalone_build"):
        # The public and compiled calls extract the coloured mesh. The ONNX module returns only the triplane.
        return "image-to-triplane" if mode == "tensorrt" else "image-to-mesh"
    return _legacy_image_scope(row, mode, note)


def _legacy_image_scope(row: dict, mode: str, note: str) -> str:
    """Identify differences in preprocessing and output decoding for older image rows."""
    ref, size = row.get("ref"), row.get("input")
    if row.get("task") == "edges" and size == "1080x1920":
        if "huggingface/controlnet_aux@" in note and "host opencv resize" in note:
            return "cuda-rgb-to-cpu-edge-map"
        if mode in {"portable", "kernels", "compile", "tensorrt"} and not row.get("standalone_build"):
            return "cuda-rgb-to-cuda-edge-map"
    if ref in {"parseq", "parseq-tiny"} and size == "32x128":
        return "word-crop-to-logits" if mode == "tensorrt" else "word-crop-to-text"
    if row.get("task") == "depth" and row.get("backend_part") in {
        "single-image call, CUDA tensor input",
        "single-image engine",
    }:
        return "cuda-rgb-to-cuda-depth"
    return ""


def _speed_scope(row: dict) -> dict[str, str]:
    """The timing boundary where recorded or verified from the benchmark implementation."""
    key = row.get("comparison_scope") or _legacy_comparison_scope(row)
    meta = {"comparison_scope": key} if key else {}
    if label := _SCOPE_LABELS.get(key):
        meta["scope_label"] = label
    return meta


def _comparison_compatible(a: dict | None, b: dict | None) -> bool:
    """Keep legacy ratios with unknown scope, rejecting an explicit scene or timing boundary conflict."""
    left, right = (_speed_scope(row).get("comparison_scope") if row else None for row in (a, b))
    return _scene_compatible(a, b) and not (left and right and left != right)


def _scene(scene: str) -> str:
    """Short scene name of a speed row: 'KITTI 2015', 'Middlebury 2014 half', 'synthetic'."""
    if scene.startswith("KITTI 2015"):
        return "KITTI 2015"
    if scene.startswith("Middlebury 2014 trainingH"):
        return "Middlebury 2014 half"
    if scene.startswith("synthetic"):
        return "synthetic"
    # A comma inside a photo caption precedes the size notes, e.g. "(woman_hands.jpg, two hands), scaled ...".
    depth = 0
    for i, char in enumerate(scene):
        if char == "," and not depth:
            return scene[:i]
        depth += (char == "(") - (char == ")")
    return scene


def _pixels(size: str) -> int:
    """Pixel count for an image or a fixed-length clip."""
    return math.prod(map(int, size.split("x")))


def _ids_of(ids: list[str]) -> str:
    return ", ".join(f"`{i}`" for i in ids)


_STARTUP_HEAD = (
    "load: from the load call until the model is on the GPU; first call: the whole first inference call, including "
    "one normal inference (see the speed table for the warm time). The weight file is in the file cache already; loads "
    "measured before 2026-12-25 may include reading it from the disk."
)
_LATER = {
    "stereo": "994x1482",
    "segmentation": "1024x2048",
    "promptable_segmentation": "1024x1024",
}  # not the sweep's first size
_WARM = "\u2020"
_WARM_NOTE = f"{_WARM} measured after the portable load or an earlier input in the same process."


def _cold_rows() -> dict[str, list[dict]]:
    """Cold-start rows (`cold: true`) of docs/data/speed.jsonl by id; none until the release pass records them."""
    path = ROOT / "docs" / "data" / "speed.jsonl"
    out: dict[str, list[dict]] = {}
    for line in path.read_text(encoding="utf-8").splitlines() if path.is_file() else []:
        row = json.loads(line)
        if row.get("cold"):
            out.setdefault(row["ref"], []).append(row)
    return out


def _startup(task: str, rows: list[dict], cold_rows: list[dict]) -> dict[str, tuple[dict, str, str]]:
    """Startup row per mode: `{mode: (row, load mark, first-call mark)}`.

    Prefer the first inference of a fresh process, then the task's standard size, then the largest size with a recorded
    first call. Mark loads after the portable load and first calls after an earlier input in the same process.
    """
    all_rows = [r for r in [*rows, *cold_rows] if "first_call_s" in r]
    std = _std_input(task, {})
    out = {}
    for mode in ("upstream", "portable", "kernels"):
        mine = [r for r in all_rows if r["mode"] == mode or (mode == "upstream" and r["mode"] == "upstream-default")]
        if mode == "upstream" and any(r["mode"] == "upstream" for r in mine):
            mine = [r for r in mine if r["mode"] == "upstream"]
        if not mine:
            continue
        cold = [r for r in mine if r.get("cold") and r.get("first_call_cold") is not False]
        cold.sort(key=lambda r: not r.get("weights_cached"))  # stable: such a load did not wait for the disk
        r = (cold or [x for x in mine if x["input"] == std] or [max(mine, key=lambda x: _pixels(x["input"]))])[0]
        warm = not r.get("cold") and mode != "upstream"
        first_warm = r.get("first_call_cold") is False or (warm and r["input"] == _LATER.get(task))
        out[mode] = (
            r,
            _WARM if warm and mode == "kernels" else "",
            _WARM if first_warm else "",
        )
    return out


def _startup_notes(
    task: str, measured: list, rows: dict[str, list[dict]], cold_rows: dict[str, list[dict]]
) -> list[str]:
    """Load / first-call times per variant and the timing protocol."""
    notes = []
    used = False
    for v in measured:
        by = _startup(task, rows[v.id], cold_rows.get(v.id, []))
        if by:
            parts = ", ".join(
                f"{_label(m)} {r.get('load_s', DASH)}{lm} s / {r['first_call_s']}{fm} s"
                + (f" ({r['input']})" if r["input"] != _std_input(task, {}) else "")
                for m, (r, lm, fm) in by.items()
            )
            notes.append(f"- `{v.id}` load / first call: {parts}")
            used = used or any(lm or fm for _, lm, fm in by.values())
    if used:
        notes.append(f"- {_WARM_NOTE}")
    protos: dict[str, list[str]] = {}
    for v in measured:
        sample = next((r for r in rows[v.id] if not r["mode"].startswith("upstream")), rows[v.id][0])
        protos.setdefault(sample["protocol"], []).append(v.id)
    for proto, ids in protos.items():
        who = "" if len(protos) == 1 else f"{_ids_of(ids)}: "
        notes.append(f"- Protocol, {who}{proto}")
    return notes


def _env_note(rows: dict[str, list[dict]]) -> str:
    """GPU / torch of all speed rows of a task, for the page intro."""
    rs = [r for v in rows.values() for r in v]
    gpus = sorted({r["gpu"].removeprefix("NVIDIA GeForce ") for r in rs})
    torches = sorted({r["torch"] for r in rs if r.get("torch")})
    return ", ".join(gpus) + "".join(f", torch {t}" for t in torches)


def _speed(
    card: ModelCard, rows: dict[str, list[dict]], cold_rows: dict[str, list[dict]]
) -> tuple[list[str], list[str]]:
    """Speed and peak memory: (the table, the notes); one table row per variant and input, backends as cell lines."""
    oom_at = {v.id: {size for ref, _, size in _oom() if ref == v.id} for v in card.variants}
    compiled = {v.id: _compiled_inputs(v.id) for v in card.variants}
    measured = [v for v in card.variants if v.id in rows or oom_at[v.id] or compiled[v.id]]
    if not measured:
        return [f"Speed and memory {NM} for: {_ids_of([v.id for v in card.variants])}."], []
    lines = [
        "| variant | input | backend | time (ms) | peak memory (MiB, allocated / reserved) |",
        "|---|---|---|---|---|",
    ]
    measured_all = list(card.variants)
    notes = []
    nok = "kernels" not in card.modes
    notes += [
        f"- {label}: {reason.rstrip('.')}."
        for label, reason in ((_NOK, nok and card.no_kernels_reason), ("original not timed", card.no_original_reason))
        if reason
    ]
    given: dict[tuple[str, str], list[str]] = {}
    dups = same_as(
        [v.id for v in measured if v.id in rows],
        {v.id: sorted((r["mode"], r["input"], r["ms"]) for r in rows[v.id]) for v in measured if v.id in rows},
    )
    notes += _same_note(dups)
    for v in measured:
        if v.id in dups:
            continue
        sizes = sorted({r["input"] for r in rows[v.id]} if v.id in rows else oom_at[v.id], key=_pixels)
        std = _std_input(card.task, {})
        if card.task == "multiview":
            # The website takes the first row for memory. Keep all sizes, with the overview workload first.
            preferred = sorted(sizes, key=lambda size: size != std)
        else:
            preferred = [std] if std in sizes else sizes[-1:]
        extra_sizes = sorted(compiled[v.id] - set(preferred), key=_pixels)
        for size in [*preferred, *extra_sizes]:
            by = {r["mode"]: r for r in rows.get(v.id, []) if r["input"] == size}
            oom = {m for m in _SPEED_MODES if (v.id, m, size) in _oom()}
            modes = [m for m in _SPEED_MODES if m in by or m in oom or m in ("upstream", "portable", "kernels")]
            cells = [by.get(m) for m in modes]
            scene = _shared_scene(v.id, size, cells)
            inp = f"{scene} ({size})" if scene else size
            extra, setup = _compile_lines(v.id, size, scene)
            names = "<br>".join([*(_label(m) for m in modes), *(e[0] for e in extra)])
            ms = "<br>".join(
                [
                    *(
                        _scene_time(r, scene) if r else "OOM" if m in oom else _NOK if m == "kernels" and nok else DASH
                        for m, r in zip(modes, cells, strict=True)
                    )
                ]
                + [e[1] for e in extra]
            )
            mem = "<br>".join(
                [
                    *(
                        _NOK if m == "kernels" and nok and r is None else _peak(r)
                        for m, r in zip(modes, cells, strict=True)
                    ),
                    *(e[2] for e in extra),
                ]
            )
            lines.append(f"| {labelled(measured_all, v)} | {inp} | {names} | {ms} | {mem} |")
            if setup:
                notes.append(f"- `{v.id}` {size}, first call: {', '.join(setup)}.")
            for m in modes:
                if (r := by.get(m)) and _note(r):
                    given.setdefault((v.id, _note(r)), []).append(f"{_label(m)} {size}")
    notes += [f"- `{vid}` {', '.join(where)}: {text}" for (vid, text), where in given.items()]
    notes += _startup_notes(card.task, [v for v in measured if v.id in rows], rows, cold_rows)
    missing = [v.id for v in card.variants if v not in measured]
    if missing:
        notes.append(f"- Speed and memory {NM} for: {_ids_of(missing)}.")
    return lines, notes


def parity_text(card: ModelCard, tol: dict) -> str:
    """The checked precision per family: CPU float32, and the GPU check at the card's default dtypes."""
    px = card.task == "stereo"  # disparity in pixels; every other output is compared in its own units

    def lim(x: float) -> str:
        return f"{x * 100:g} %" if tol.get("relative") else f"{x} px" if px else f"{x}"

    dts = {"portable": card.portable_cuda_dtype, "kernels": card.kernels_dtype}
    gpu = (
        f"GPU, {dts['portable']} (the default), portable and kernels"
        if dts["portable"] == dts["kernels"]
        else f"GPU, portable {dts['portable']} and kernels {dts['kernels']} (the defaults)"
    )
    if "kernels" not in card.modes:
        gpu = f"GPU, portable {card.portable_cuda_dtype}"
    of = " of the reference's median |value|" if tol.get("relative") else ""
    of += "" if px else f" (absolute error of the output `{card.outputs[0]}`)"
    return (
        f"CPU, float32: max |diff| <= {tol['cpu_atol']} vs the original. "
        f"{gpu}: mean |diff| <= {lim(tol['gpu_mean'])} and p99 <= {lim(tol['gpu_p99'])}{of}."
    )


def _parity(card: ModelCard) -> list[str]:
    """Parity with the original code: the family's tolerances and the recorded GPU error of every kernels variant."""
    store = goldens.load(card.family, card.task)
    tol = store["tolerance"]
    lines = [
        "",
        "### Parity",
        "",
        parity_text(card, tol)
        + (
            f" On real pairs up to 720x1280 the limits are mean {tol['real_gpu_mean']} / "
            f"p99 {tol['real_gpu_p99']} (precision-sensitive there, see Limitations)."
            if "real_gpu_mean" in tol
            else ""
        ),
        "",
        "| variant | kernels error vs original, mean / p99 | GPU, torch | kernels used |",
        "|---|---|---|---|",
    ]
    for v in card.variants:
        rec = store["validated"].get(v.ref)
        if "kernels" not in card.modes or planned_reason(v, "kernels"):
            lines.append(f"| `{v.id}` | no kernels backend | - | - |")
        elif rec is None or "mean_px" not in rec:
            lines.append(f"| `{v.id}` | {NM} | - | - |")
        else:
            gpu = rec["gpu"].removeprefix("NVIDIA GeForce ") + ", torch " + rec["torch"]
            kernels = ", ".join(f"`{k}`" for k in rec["kernels"])
            lines.append(f"| `{v.id}` | {rec['mean_px']} / {rec['p99_px']} | {gpu} | {kernels} |")
    return lines


def _gaps(task: str) -> list[dict[str, str]]:
    """Per family of `task`: what the model page shows as 'not measured' (the GPU to-do list)."""
    speed, acc = _speed_rows(), _eval_rows(task)
    out = []
    for card in {c.family: c for c, _ in registry.cards(task).values()}.values():
        ids = [v.id for v in card.variants]
        store = goldens.load(card.family, card.task)
        sp = [r for i in ids for r in speed.get(i, [])]
        ac = [r for i in ids for r in acc.get(i, [])]
        n_sp = sum(i in speed for i in ids)
        n_ac = sum(i in acc for i in ids)
        n_par = (
            sum("mean_px" in store["validated"].get(v.ref, {}) for v in card.variants)
            if "kernels" in card.modes
            else None
        )
        out.append(
            {
                "family": f"{task}/{card.family}",
                "variants": str(len(ids)),
                "speed": f"{n_sp}/{len(ids)}" if n_sp < len(ids) else "ok",
                "speed upstream": "ok" if any(r["mode"] == "upstream" for r in sp) else "missing",
                "peak mem upstream": "ok"
                if any(r["mode"] == "upstream" and ("peak_alloc_mb" in r or "peak_rss_mb" in r) for r in sp)
                else "missing",
                "peak reserved": "ok"
                if all("peak_reserved_mb" in r for r in sp if not r["mode"].startswith("upstream")) and sp
                else "missing",
                "accuracy": f"{n_ac}/{len(ids)}" if n_ac < len(ids) else "ok",
                "accuracy upstream": "ok" if any(r["mode"] == "upstream" for r in ac) else "missing",
                "kernels parity": "no kernels"
                if n_par is None
                else (f"{n_par}/{len(ids)}" if n_par < len(ids) else "ok"),
                "limitations": "ok" if card.limitations else "missing",
            }
        )
    return out


def _accuracy(task: str, by: dict[tuple[str, str], dict], mode: str, dataset: str) -> str:
    r = by.get((mode, dataset))
    if r is None:
        return ""
    metrics, count, noun = _METRICS.get((task, dataset)) or _METRICS[task]
    err = r.get("error", "")
    if err.startswith("OOM"):  # the original at this size does not fit the GPU
        return "out of memory"
    if err.startswith("call: ") and mode.startswith("upstream"):  # the original itself fails on this data
        return "fails (" + ": ".join(err.split(": ")[1:3]).lstrip("_") + ")"
    if err and not err.startswith("non-finite"):
        msg = f"{r['ref']} {mode} {dataset}: no cell for the error {err!r}"
        raise ValueError(msg)
    m = r.get("metrics") or r
    n, full = r.get(count), by.get(("portable", dataset), r).get(count)
    cell = " / ".join(  # opt "dash": a dash where the model has no such output (e.g. calibration without gravity)
        fmt.format(m[k]) if k in m else _DASH for k, fmt, opt in metrics if opt in ("", "dash") or k in m
    )
    cell += f" ({n} {noun})" if n and full and n < full else ""
    return cell + (" (NaN / inf output)" if err else "")


# (eval, model id or family) -> mark, where the card's list of training sets does not settle it
_KNOWN_OVERLAP = {
    ("dis-vd", "inspyrenet"): _DAGGER,  # its model zoo: trained on DIS-TR / VD / TE1-4
    ("dis-vd", "isnet-general-use"): "?",  # training data not named; a fifth of the academic model's error
    ("eth3d", "las2"): "",  # arXiv 2606.24457, table II: trained without the four target domains
    ("middH", "las2"): "",
}


def _overlap(card: ModelCard, v: Variant, dataset: str) -> str:
    """Mark of an accuracy cell: dagger if the training data holds the eval images, `?` if unstated, else ''."""
    for name in (v.id, card.family):
        if (known := _KNOWN_OVERLAP.get((dataset.removesuffix("-every2"), name))) is not None:
            return known
    train = _EVAL_TRAIN_ID.get(dataset)
    if train is None:
        return ""
    ids = card.variant_licence(v).training_data
    return _DAGGER if train in ids else "?" if licences.UNSTATED in ids else ""


def _where(gpu: str, torch: str, commit: str, date: str) -> str:
    """Where a row set was measured; rows without a commit (history of the development repository) omit it."""
    return f"{gpu}, torch {torch}, " + (f"fastforks {commit}, " if commit else "") + date


def _span(days: set[str]) -> str:
    """`2026-11-05`, or `2026-11-05 to 2026-11-06` for rows of several days."""
    return " to ".join(dict.fromkeys((min(days), max(days))))


def _suffixes(task: str, dataset: str, rows: list[dict]) -> list[str]:
    """Title suffixes of the optional metrics of `dataset` that one of `rows` has."""
    metrics = (_METRICS.get((task, dataset)) or _METRICS[task])[0]
    return [opt for k, _, opt in metrics if opt not in ("", "dash") and any(k in (r.get("metrics") or r) for r in rows)]


def _eval_mode(row: dict) -> str:
    """Keep precision-specific evaluation tiers separate when collectors store a generic mode."""
    mode = row["mode"]
    if mode == "portable" and row.get("tier") == "portable32":
        return "portable32"
    if mode == "upstream":
        if row.get("tier") == "upstreamhalf" or row.get("dtype") == "bfloat16":
            return "upstreamhalf"
        if row.get("tier") == "upstream16" or row.get("dtype") == "float16":
            return "upstream-fp16"
    return mode


def _measured(task: str, card: ModelCard, rows: dict[str, list[dict]]) -> list[str]:
    """Accuracy (original fp32 / fp16, portable, kernels) of the measured variants (speed: the speed tables)."""
    measured = [v for v in card.variants if v.id in rows]
    if not measured:
        return []
    mine = [r for v in measured for r in rows[v.id]]
    titles = _DATASETS[task]
    sets = [d for d in titles if any(r["dataset"] == d for r in mine)]
    meta: dict[str, set[tuple[str, str]]] = {}  # mode -> {(gpu, torch)}
    commits: dict[str, set[str]] = {}  # mode -> fastforks commits (a campaign may move to a fix commit)
    days: dict[str, set[str]] = {}  # mode -> dates (a run may cross midnight)
    for r in mine:
        if not r["mode"].startswith("upstream"):
            mode = _eval_mode(r)
            meta.setdefault(mode, set()).add((r["gpu"], r["torch"]))
            commits.setdefault(mode, set()).add(r["commit"])
            days.setdefault(mode, set()).add(r["date"][:10])
    thr = {r["bad_thr"] for r in mine if "bad_thr" in r and r["bad_thr"] != _BAD_THR.get(r["dataset"])}
    if any(len(m) > 1 for m in meta.values()) or thr or len(sets) != len({r["dataset"] for r in mine}):
        msg = f"{card.family}: rows of a mode need one gpu / torch, known datasets and thresholds: {meta} {thr}"
        raise ValueError(msg)
    per_mode = {
        mode: (*next(iter(m)), " / ".join(sorted(commits[mode])), _span(days[mode])) for mode, m in meta.items()
    }
    per_mode = {mode: w for mode, w in per_mode.items() if mode in _EVAL_MODES}  # the modes the table shows
    if len(set(per_mode.values())) <= 1:
        where = _where(*next(iter(per_mode.values()))) + ". " if per_mode else ""
    else:  # e.g. a kernels backend re-measured after a kernel change
        where = "; ".join(f"{mode}: {_where(*per_mode[mode])}" for mode in _EVAL_MODES if mode in per_mode) + ". "
    shown = [m for m in _EVAL_MODES if any(_eval_mode(r) == m for r in mine)]
    lines = [
        "",
        "### Measured",
        "",
        _PROTOCOL.get(task, "") + "".join(dict.fromkeys(_PROTOCOL.get((task, d), "") for d in sets)) + _PROTO,
        "",
        f"| variant | dataset | {' | '.join(_EVAL_LABEL.get(m, m) for m in shown)} | note |",
        f"|---|---|{'---|' * len(shown)}---|",
    ]
    for v in measured:
        by = {(_eval_mode(r), r["dataset"]): r for r in rows[v.id]}
        for d in sets:
            if not any(k[1] == d for k in by):
                continue
            title = titles[d] + "".join(_suffixes(task, d, [r for r in rows[v.id] if r["dataset"] == d]))
            cells = [_accuracy(task, by, m, d) for m in shown]
            note = "; ".join(n for n in (_NOTE.get(_overlap(card, v, d), ""), _ORIGINAL_IS.get(card.family, "")) if n)
            lines.append(f"| `{v.id}` | {title} | {' | '.join(cells)} | {note} |")
    if "upstream-fp32-strict" in shown:
        lines += [
            "",
            (
                "LightGlue's default FP32 configuration uses FP16 attention in both implementations. "
                "The original strict FP32 run disables FlashAttention, mixed precision and TF32. "
                "Disabling FlashAttention also selects the authors' lower point-pruning threshold."
            ),
        ]
    lines += ["", "Measured on " + where.rstrip(". ") + "."] if where else []
    return lines


def _name(v: Variant) -> str:
    """The name shown in the docs: without the tag where the default tag resolves (`alexnet`), else the id."""
    return v.id.split(".", 1)[0] if v.default_tag else v.id


def _option(card: ModelCard, name: str) -> str:
    """`name` = default with its bounds and what it changes if not the outputs (`ModelCard.option_bounds`)."""
    notes = [b for b in (card.option_bounds(name), card.option_effect.get(name, "")) if b]
    notes = [f"{n} only" if n in {"speed", "precision"} else n for n in notes]
    notes += [f"also `{a}`" for a, n in card.option_aliases.items() if n == name]
    return f"`{name}` = {card.options[name]}" + (f" ({'; '.join(notes)})" if notes else "")


def _output(card: ModelCard, name: str) -> str:
    """An output name of a card; those that are not a field of the result live in its `extras`."""
    return name if name in spec(card.task).standard else f"{name} (in `extras`)"


def _variant(v: Variant) -> str:
    return f"`{v.id}`" + (f" (default of `{v.id.split('.', 1)[0]}`)" if v.default_tag else "")


def _data(ids: tuple[str, ...]) -> str:
    return ", ".join(
        "not stated by the authors" if i == licences.UNSTATED else licences.datasets()[i].name for i in ids
    )


def data_text(ids: tuple[str, ...], note: str | None) -> str:
    """Training data line: the dataset names with the card's note; the note alone when no dataset is named."""
    if not note:
        return _data(ids)
    return note if ids == (licences.UNSTATED,) else f"{_data(ids)} ({note})"


def _plain() -> dict[str, str]:
    """docs/data/plain.toml: family -> plain-language description."""
    path = ROOT / "docs" / "data" / "plain.toml"
    return tomllib.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}


def _first_sentences(text: str, n: int = 2) -> str:
    """The first `n` sentences of a card summary."""
    parts = re.split(r"(?<=[.!?])\s+(?=[A-Z])", text.strip())
    return " ".join(parts[:n])


def _licence_line(card: ModelCard) -> str:
    """One line: commercial use per group of variants with the reason (from the card's status)."""
    groups: dict[tuple[str, tuple[str, ...]], list[str]] = {}
    for v in card.variants:
        st = card.status(v)
        groups.setdefault((st.commercial, tuple(st.reasons)), []).append(v.id)
    parts = []
    for (com, reasons), ids in groups.items():
        text = _COMMERCIAL[com] + (f" ({'; '.join(reasons)})" if reasons else "")
        parts.append(text if len(groups) == 1 else f"{_ids_of(ids)}: {text}")
    return "Commercial use: " + "; ".join(parts) + "."


def _std_input(task: str, _speed: dict[str, list[dict]] | None = None) -> str:
    """The task's standard input. Multiview dimensions are views x height x width."""
    return _STD_SIZE.get(task, _STD_DEFAULT)


def _at(rows: list[dict], size: str) -> str:
    """The input to show for one model: the standard size, else the largest input its kernels row has."""
    ins = {r["input"] for r in rows if r["mode"] == "kernels"}
    return size if size in ins or not ins else max(ins, key=_pixels)


def _mem_ratio(mem: object, *originals: dict | None) -> str:
    """`, 0.62x`: kernels peak reserved / the smallest original peak reserved (conservative), else empty."""
    orig = [r["peak_reserved_mb"] for r in originals if r and isinstance(r.get("peak_reserved_mb"), int | float)]
    if not orig or not isinstance(mem, int | float) or isinstance(mem, bool):
        return ""
    x = mem / min(orig)
    return f", {x:.2g}x" if x < 1 else f", {x:.1f}x"


def _summary_table(task: str, speed: dict[str, list[dict]], rows: dict[str, list[dict]], size: str) -> list[str]:
    """One row per model id; speed cells are the speed rows at `size`, else the fixed-size table's cells."""
    fixed = _fixed_sizes()
    overview_rows = _overview_rows(task, fixed, speed, rows)
    ov = {r["id"]: r for r in overview_rows}
    scores = _SCORES.get(task, ())
    columns = _score_columns(task, overview_rows)
    head = ["model", "commercial", *(_score_title(scores[i]) for i in columns)]
    head += ["kernels time (ms),<br>speed-up vs original", "kernels peak memory (MiB, reserved),<br>ratio to original"]
    body: list[list[str]] = []
    marks = set()
    for card, v in registry.cards(task).values():
        r = ov[v.id]
        at = _at(speed.get(v.id, []), size)
        by = {x["mode"]: x for x in speed.get(v.id, []) if x["input"] == at}
        mx, orig = by.get("kernels"), _orig(by.get("upstream"), by.get("upstream-default"))
        cell = fixed.get((v.id, "kernels"), {}).get(at)
        if mx:
            ms, mem = mx["ms"], mx.get("peak_reserved_mb", _DASH)
        elif isinstance(cell, tuple):
            ms, mem = cell[0], cell[2]
        else:
            ms, mem = (_NOK, _NOK) if "kernels" not in card.modes or planned_reason(v, "kernels") else (_DASH, _DASH)
        speedup = f", {_ratio(orig, mx)}" if mx and orig and _comparison_compatible(orig, mx) else ""
        original_peaks = (
            row for mode in ("upstream", "upstream-default") if _comparison_compatible(mx, row := by.get(mode))
        )
        mem = f"{mem}{_mem_ratio(mem, *original_peaks)}"
        cells = [
            f"[`{_name(v)}`](#{card.family})"
            + (f" ({setting(card.variants, v)})" if setting(card.variants, v) else ""),
            card.status(v).commercial,
        ]
        for i in columns:
            value, mark = r["scores"][i] or (None, "")
            marks.add(mark)
            cells.append(_DASH if value is None else scores[i].fmt.format(value) + (f" {mark}" if mark else ""))
        body.append([*cells, _ms_str(ms) + speedup + (f" ({at})" if size != at else ""), mem])
    lines = _md_table(head, body)
    lines += _host_legend(lines)
    for m in (_DAGGER, "?"):
        lines += ["", _LEGEND[m]] if m in marks else []
    return [*_guide(task, [{**r, "link": f"#{r['family']}"} for r in overview_rows]), *lines]


TASK_IO = {
    "stereo": "Input: a rectified left / right image pair. Output: a disparity map (pixels, left view).",
    "flow": (
        "Input: two RGB images (consecutive frames). Output: per-pixel motion from the first to the second "
        "(dx, dy in pixels)."
    ),
    "restoration": (
        "Input: one RGB image. Output: the restored (upscaled) image, `model.scale` x the input size, RGB in "
        "[0, 1]. `tile=` runs large images in overlapping tiles (as ComfyUI)."
    ),
    "interpolation": (
        "Input: two RGB images (consecutive frames). Output: the frame between them at `timestep` (0.5 by default; 0 "
        "= the first, 1 = the second), RGB in [0, 1]."
    ),
    "depth": (
        "Input: one RGB image. Output: a depth or inverse-depth map. `kind` (a card field, `result.kind`) says what "
        "the numbers mean: `metric` = metres; `scale_invariant`, `affine_invariant`, `affine_invariant_log` (log "
        "depth) and `affine_invariant_inverse` are relative (unknown scale or shift, not metres). Metric models that "
        "use the focal length take "
        "`model(image, intrinsics=K)` (K `[3, 3]`, pixels of the input): `metric3d-vit-large` and `da3metric-large` "
        "need it for correct metres (`da3metric-large`: metres = output x focal / 300; without `intrinsics=` a 300 px "
        "focal length is assumed, wrong for a real camera). `unidepth-v2-vitl14`, `unik3d-vitl`, `depth-pro` and "
        "MoGe estimate the camera themselves (given `intrinsics=` replace `fx`); `zoedepth-nk` and the relative "
        "models (`da3mono-large` too) take none. Normals-only models (`kind` `none`) return `result.normals` "
        "`[B, H, W, 3]` (unit vectors, camera frame: x right, y down, z forward)."
    ),
    "classification": "Input: one RGB image. Output: ImageNet-1k class logits.",
    "detection": "Input: one RGB image. Output: boxes, class labels, scores and instance masks.",
    "matching": (
        "Input: two RGB images of one scene. Output: for every pixel of the first image its position in the second "
        "(x, y in pixels) and a certainty that the pixel is visible in both. Sparse matchers (LightGlue) return "
        "the keypoints of both images and the index pairs of the matched ones instead. To reconstruct camera poses "
        "from an image folder with these matchers, see [structure from motion](../sfm.md)."
    ),
    "matting": (
        "Input: one RGB image (trimap-guided models also a trimap: background / unknown / foreground). Output: an "
        "alpha matte `[H, W]` in [0, 1] at the input size: 1 = foreground (background removal, dichotomous / salient "
        "object segmentation)."
    ),
    "edges": (
        "Input: one RGB image. Output: a line / edge map `[H, W]` in [0, 1] at the input size (1 = line), the "
        "ControlNet preprocessors (line art, HED, PiDiNet, TEED / Anyline); M-LSD also returns straight line segments."
    ),
    "vision_language": (
        "Give an RGB image and a task prompt, such as `<CAPTION>`, `<OCR>` or "
        "`<OPEN_VOCABULARY_DETECTION>red car`. The result includes generated token IDs, raw text and a "
        "task-keyed answer in `parsed`. Coordinates use the original image size. Reuse an image with "
        "`encoded = model.encode_image(image)` and `model(encoded, prompt=...)`. Benchmarks time a complete "
        "caption with three beams, including the image encoder. Generation time depends on the answer length."
    ),
    "ocr": (
        "Input: one RGB image. Output: the text lines in reading order: a quad `[N, 4, 2]` per line, its text and a "
        "confidence `[N]` (text detector + recogniser; recognisers alone read the whole image as one line)."
    ),
    "pose": (
        "Input: one RGB image and a box per person. Output: keypoints with confidence scores for every person. "
        "The body mesh models `sam-3d-body-dinov3-h` and `gem-x-body` place people in a camera: "
        "`model(image, boxes=..., intrinsics=K)` (K `[3, 3]` in pixels of the input, or `[B, 3, 3]` one per image); "
        "without `intrinsics=` they assume a default camera (see their cards)."
    ),
    "volume": (
        "Input: a CT volume `[D, H, W]` in Hounsfield units and its voxel spacing in mm (`volume.read_nifti` reads "
        "both from a NIfTI file). Output: a class index per voxel `[D, H, W]` on the input grid (0 = background). "
        "Encoder models (nnFoundation) take a CT or MRI volume and give its encoder feature maps. "
        "For a trained nnU-Net v2 folder or checkpoint, see the [nnU-Net v2 loader](../api/volume.md#nnu-net-v2)."
    ),
    "features": "Input: one RGB image. Output: dense patch features and a pooled image feature.",
    "multiview": (
        "Input: several images of one scene (posed and calibrated for multi-view stereo, unposed otherwise). "
        "Output: depth maps and, where the model predicts them, cameras and 3-D points. "
        "The standard speed input is 8x512x640 (views x height x width). Models may resize the images internally. "
        "The DTU depth test uses the same dimensions on real scans. TripoSR uses one image to reconstruct a mesh."
    ),
    "segmentation": "Input: one RGB image. Output: per-pixel class labels (logits with `logits=True`).",
    "promptable_segmentation": "Input: one image plus a point, box or text prompt. Output: masks with quality scores.",
    "retrieval": (
        "Input: one RGB image. Output: a global descriptor `[D]` (unit L2 norm) for image retrieval / visual place "
        "recognition; `fastforks.retrieval.top_k` and `pairs` find the nearest images (cosine similarity) on the GPU."
    ),
    "calibration": (
        "Input: one RGB image. Output: the camera intrinsics `[3, 3]` and, where the model estimates them, the up "
        "direction in the camera frame, roll, pitch and vertical field of view."
    ),
    "tracking": (
        "Input: a video (its frames in order) and query points `(t, x, y)`. Output: the position of every query in "
        "every frame and the probability that it is visible there."
    ),
}


_TITLE = {"depth": "Monocular depth"}  # page titles that differ from the task name


def _title(task: str) -> str:
    return _TITLE.get(task, task.capitalize().replace("_", " "))


def render(task: str, *, cold_rows: dict[str, list[dict]] | None = None) -> str:
    """Markdown page of all models of `task`."""
    families = {card.family: card for card, _ in registry.cards(task).values()}
    rows, speed = _eval_rows(task), _speed_rows()
    if cold_rows is None:
        cold_rows = _cold_rows()
    std = _std_input(task, speed)
    basis = "eight 512 x 640 images per scene for depth" if task == "multiview" else f"one input, {std}"
    gpu = _env_note({i: rs for i, rs in speed.items() if i in {v.id for c in families.values() for v in c.variants}})
    lines = [
        f"# {_title(task)} models (one image)" if task == "depth" else f"# {_title(task)} models",
        "",
        "<!-- Generated by tools/gen_docs.py from the model cards; do not edit. -->",
        "",
        (
            f"{len(registry.cards(task))} {task.replace('_', ' ')} models. Each section says what the model is, "
            "whether it may be used commercially and how fast it is; licences and checks are under Details."
        ),
        "",
        TASK_IO[task],
        "",
        (
            f"Measured on {gpu or _devices.reference().name}; `fastforks bench MODEL --size HxW` measures yours. "
            f"The summary uses {basis}: kernels time with its speed-up over the faster original run, and kernels "
            "peak reserved memory with its ratio to the smaller original one. "
            "Where measured (one variant per family), a variant's table also lists portable under `torch.compile` "
            "and the fp16 TensorRT engine of portable ([export](../export.md); "
            "memory: the engine's device memory + torch's peak). "
            f"{_DASH} = not measured; no kernels = the family has no kernels backend (reason under its table). "
            "Reserved memory is the allocator's cache: kernels (CUDA graphs, cuDNN workspaces) can reserve a few "
            "percent to some tens of percent more than portable at the same allocated peak."
        ),
        "",
        _other_devices_line("../"),
        "",
        *_summary_table(task, speed, rows, std),
    ]
    plain = _plain()
    used = {i for card, v in registry.cards(task).values() for i in card.status(v).training_data} - {licences.UNSTATED}
    for card in families.values():
        lic = card.licence
        table, notes = _speed(card, speed, cold_rows)
        lines += [
            "",
            f'<a id="{card.family}"></a>',
            "",
            f"## {card.name}",
            "",
            plain.get(card.family) or _first_sentences(card.summary),
            "",
            _licence_line(card),
            "",
            *table,
            *_stream_table(card),
            "",
            "<details><summary>Details</summary>",
            "",
            f"- Original code: <{card.upstream}> at `{card.upstream_commit[:12]}`",
            f"- Code licence: {lic.code} ({lic.code_class}); files: {', '.join(f'`{f}`' for f in lic.files)}",
            f"- Weights licence: {licences.describe_weights(lic.weights, lic.code)}",
            *(
                f"  - `{v.id}`: {licences.describe_weights(vl.weights, vl.code)}"
                for v in card.variants
                if v.licence and (vl := card.variant_licence(v)) and vl.weights != lic.weights
            ),
            *(
                [f"- Licence evidence: {lic.evidence if ' ' in lic.evidence else f'<{lic.evidence}>'}"]
                if lic.evidence
                else []
            ),
            f"- Training data: {data_text(lic.training_data, lic.training_note)}",
            *(
                f"  - `{v.id}`: {data_text(vl.training_data, vl.training_note)}"
                for v in card.variants
                if v.licence
                and (vl := card.variant_licence(v))
                and (vl.training_data, vl.training_note) != (lic.training_data, lic.training_note)
            ),
            *(f"- Licence note: {n}" for n in card.licence_notes),
            *([f"- Options: {', '.join(_option(card, k) for k in card.options)}"] if card.options else []),
            f"- Kernel libraries: {', '.join(kernel_label(card, k, f'`{k}`') for k in card.kernel_libs) or 'none'}"
            + (
                f" ({card.no_kernels_reason})"
                if card.no_kernels_reason
                else " (no kernels backend)"
                if not card.kernel_libs
                else ""
            ),
            f"- Variants: {', '.join(_variant(v) for v in card.variants)}",
            *_planned_line(card),
            f"- Outputs: {', '.join(_output(card, o) for o in card.outputs)}"
            + "".join(f"; {k}: `{val}`" for k, val in card.output_info.items()),
            *card_size_lines(card),
            *notes,
            *_measured(task, card, rows),
            *_parity(card),
            *(["", "### Limitations", "", *(f"- {x}" for x in card.limitations)] if card.limitations else []),
            "",
            "</details>",
        ]
    lines += [
        "",
        "## All models",
        "",
        "<details><summary>Modes, licences, training data and outputs per model</summary>",
        "",
        (
            "Commercial status per variant: `yes` if the code and the weights licence both allow commercial use (the "
            "training data is listed but does not change it; weights without a licence of their own are assumed to "
            "carry the code licence); `no` if either forbids it; `unclear` for custom licence terms (treat as no)."
        ),
        "",
        "| model | modes | code licence | weights licence | training data | commercial | outputs |",
        "|---|---|---|---|---|---|---|",
    ]
    for card, v in registry.cards(task).values():
        st = card.status(v)
        lines.append(
            f"| [`{_name(v)}`](#{card.family}) | {', '.join(registry.variant_card(card, v).modes)} "
            f"| {card.licence.code} | {st.weights} | {', '.join(st.training_data)} | {_COMMERCIAL[st.commercial]}"
            f"{' (' + '; '.join(st.reasons) + ')' if st.reasons else ''} "
            f"| {', '.join(card.outputs)} |"
        )
    lines += ["", "</details>"]
    lines += ["", "## Training datasets", "", "| id | dataset | licence | commercial use |", "|---|---|---|---|"]
    lines += [
        f"| `{d.id}` | [{d.name}]({d.url}) | {d.licence} | {d.commercial} |"
        for d in licences.datasets().values()
        if d.id in used
    ]
    return "\n".join(lines) + "\n"


def known_models(task: str) -> str:
    """The model id -> distribution index of `task` (TOML): the models that are not in the core wheel."""
    dists = tomllib.loads((ROOT / "dists.toml").read_text(encoding="utf-8"))
    by_class = {
        cls: name for name, spec in dists.items() if task in spec.get("tasks", (task,)) for cls in spec["code_classes"]
    }
    lines = [
        "# Generated by tools/gen_docs.py from the model cards and dists.toml; do not edit.",
        "# Every model id of the task outside the core wheel -> its distribution (named in 'not installed' errors).",
    ]
    ids = {**registry.cards(task), **registry.default_tags(task)}  # untagged timm names too
    lines += [
        f'"{model_id}" = "{by_class[card.licence.code_class]}"'
        for model_id, (card, _) in sorted(ids.items())
        if card.licence.code_class in by_class
    ]
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------------------------------- overview page
OVERVIEW = ROOT / "docs" / "overview.md"
_SIZE_BEGIN, _SIZE_END = "<!-- sizes:begin", "<!-- sizes:end -->"
# one standard size per task for the overview, the model pages' summary, the startup table and the speed-ups
_STD_SIZE = {
    "stereo": "994x1482",
    "depth": "994x1482",
    "segmentation": "1024x2048",
    "classification": "224x224",
    "features": "224x224",
    "promptable_segmentation": "1024x1024",
    "detection": "800x1344",
    "flow": "1080x1920",
    "matching": "768x1024",
    "interpolation": "1080x1920",
    "restoration": "512x512",
    "matting": "1080x1920",
    "tracking": "480x854",
    "retrieval": "480x640",
    "vision_language": "480x640",
    "calibration": "1080x1920",
    "volume": "200x200",
    "multiview": "8x512x640",
}
_STD_DEFAULT = "1080x1920"


class _Score(NamedTuple):
    """One measurement that compares models of a task: a line of picks, and a column if it covers half of the models."""

    title: str
    dataset: str
    key: str
    fmt: str = "{:.1f}"
    higher: bool = True  # a higher value is better
    gain: float = 0.5  # the smallest difference worth a slower model


_SCORES = {
    "stereo": (
        _Score("ETH3D bad > 1 px (%)", "eth3d", "bad", "{:.2f}", higher=False, gain=0.05),
        _Score("Middlebury half size bad > 2 px (%)", "middH", "bad", "{:.2f}", higher=False, gain=0.2),
    ),
    "depth": (
        _Score("NYUv2 AbsRel (scale+shift aligned)", "nyu", "rel_absrel", "{:.4f}", higher=False, gain=0.001),
        _Score("Depth in metres, NYUv2 AbsRel", "nyu", "met_absrel", "{:.4f}", higher=False, gain=0.002),
        _Score("Surface normals, NYUv2 mean angle (deg)", "nyu-normals", "ang_mean", higher=False, gain=0.2),
    ),
    "classification": (_Score("ImageNet top-1 (%)", "imagenet-val-subset5000-seed0", "top1"),),
    "segmentation": (_Score("ADE20K mIoU (%)", "ade20k-val", "miou"),),
    "matting": (_Score("DIS-VD MAE", "dis-vd-every2", "mae", "{:.4f}", higher=False, gain=0.001),),
    "edges": (_Score("BSDS500 ODS (%)", "bsds500-test-first75-no-thinning", "ods"),),
    "promptable_segmentation": (
        _Score("COCO mIoU, one point per object (%)", "coco-val2017-every10", "miou_best"),
        _Score("Text prompts, COCO mask AP", "coco-val2017-every10-text", "mask_map"),
        _Score("Objects in videos, DAVIS 2017 J&F (%)", "davis2017-val-every3", "jf"),
    ),
    "detection": (
        _Score("COCO box AP", "coco-val2017-every10", "box_map"),
        _Score("Instance masks, COCO mask AP", "coco-val2017-every10", "mask_map"),
        _Score("People only, COCO box AP", "coco-val2017-every10-person", "person_ap"),
    ),
    "ocr": (_Score("IIIT5K words read right (%)", "iiit5k-test-lexicon-free", "word_accuracy"),),
    "pose": (
        _Score("COCO keypoint AP (person boxes given)", "coco-val2017-every1-keypoints-gtbox", "keypoint_ap"),
        _Score("Poses without a person detector, COCO keypoint AP", "coco-val2017-every1-keypoints", "keypoint_ap"),
        _Score("Face detection, WIDER FACE hard AP", "widerface-val-every4", "ap_hard", "{:.2f}", gain=0.01),
        _Score(
            "Face landmarks, LaPa mean error (%)",
            "lapa-test-landmarks-gtbox",
            "nme_pct",
            "{:.2f}",
            higher=False,
            gain=0.05,
        ),
    ),
    "features": (
        _Score("ImageNet 20-nearest-neighbour top-1 (%)", "imagenet-val-knn-train10000-test5000-seed0-k20", "top1"),
    ),
    "retrieval": (
        _Score("Places, St Lucia recall@1 (%)", "st-lucia", "r1"),
        _Score("Images by text, COCO recall@1 (%)", "coco-val2017-every5-captions", "t2i_r1"),
    ),
    "calibration": (_Score("LaMAR field of view AUC@5 deg (%)", "lamar2k", "vfov_auc5"),),
    "multiview": (
        _Score("Cameras from 8 photos, Mip-NeRF 360 AUC@5 deg (%)", "mipnerf360-cameras-8v", "auc5", gain=1.0),
        _Score("DTU depth AbsRel", "dtu-scans1-9-24-33-75-view24", "absrel", "{:.4f}", higher=False, gain=0.0005),
    ),
    "flow": (_Score("KITTI 2015 train EPE (px)", "kitti2015-train", "epe", "{:.3f}", higher=False, gain=0.05),),
    "matching": (_Score("MegaDepth-1500 pose AUC@5 deg (%)", "megadepth1500", "auc5"),),
    "tracking": (_Score("TAP-Vid DAVIS average Jaccard (%)", "tapvid-davis-first-every3", "aj"),),
    "interpolation": (_Score("DAVIS PSNR (dB)", "davis2017-triplets180", "psnr", "{:.2f}", gain=0.1),),
    "volume": (
        _Score("CT organs at 3 mm, Dice", "totalseg-subset-3mm", "dice", "{:.3f}", gain=0.005),
        _Score("CT organs at 1.5 mm, Dice", "totalseg-subset-1.5mm-8", "dice", "{:.3f}", gain=0.005),
    ),
}
_GIVEN_CAMERA = ("da3metric-large", "metric3d-vit-large")  # their metres were measured with the camera's focal length
# what the numbers do not show: which models are made for which job (no hand-typed measurements here)
_PICK_NOTES = {
    "stereo": "ETH3D has small grey images, Middlebury large indoor photos with fine detail.",
    "depth": (
        "Depth in metres: `da3metric-large` needs the focal length (`intrinsics=`), "
        "`depth-anything-v2-metric-hypersim-*` are for rooms and `-vkitti-*` for streets. Videos without flicker: "
        "`video-depth-anything-*` (their time here is one image; a clip takes far less per frame). Filling in a "
        "sensor's depth map: `any2full-*`, `lingbot-depth`, `prompt-depth-anything-*`, `omni-dc`."
    ),
    "classification": "Other labels: `wd-*-tagger-v3` (tags of drawings), `falconsai-nsfw-vit`, `pplcnet-doc-ori` "
    "(which way up a page is), `docling-figure-classifier-v2.5`.",
    "segmentation": "Other labels: `bisenet-face-parsing` and `segformer-b5-face-parsing` (parts of a face), "
    "`segformer-b2-clothes`, `sapiens*` (body parts).",
    "matting": "`vitmatte-*` refine a rough mask (trimap) and `matanyone` follows a person through a video.",
    "edges": "BSDS500 measures outlines as people draw them. `lineart*` and `anyline` make line drawings for image "
    "generators, `mlsd` straight lines.",
    "detection": "Objects named in a text: `mm-grounding-dino-*`, `llmdet-*`, `owlv2-*`. Cells: `cellpose-sam`; trees "
    "and birds from the air: `deepforest-*`; tables: `tatr-*`. `lw-detr-*` and `yolox-*` were measured on fewer "
    "images: their AP (under each model) cannot be compared with this list.",
    "pose": "Whole body with hands and face: `dwpose-*`, `rtmw-*`; hands: `rtmpose-m-hand5`, "
    "`mediapipe-hand-landmarker`; animals: `rtmpose-m-ap10k`; 3D bodies: `sam-3d-body-dinov3-h`, `nlf-l`, "
    "`gem-x-body`.",
    "features": "The ConvNeXts learned ImageNet-22k's labels, which helps them here; for dense tasks (matching, depth, "
    "segmentation) take `dinov3-*` or `dinov2-*`. Animals and plants: `bioclip*`.",
    "retrieval": "Faces: `lvface-*`. Animals and plants: `bioclip*`.",
    "multiview": "`patchmatchnet` and `mvsanywhere` need the camera poses; `loopmap`, `vggt-*`, `pi3*`, `da3-*`, "
    "`lingbot-map` and `mapanything-apache` find them. The `*splat*` models make Gaussians for new views, `triposr` "
    "a mesh from one photo. Time and memory for 8 to 96 photos: "
    "[many photos](../benchmarks.md#many-photos-of-one-scene).",
    "restoration": "Upscaling real photos and video frames: `realesrgan-*` and `realesr-general-x4v3` (fast), "
    "`swinir-l-x4-real` and `real-hat-gan-x4` (slower). Clean images that were only made smaller: `span-*` (fast), "
    "`dat-light-x4`, `swinir-m-*`, `hat-x4` (slow); on photos with noise or JPEG blocks these look soft. "
    "`drct-x4`, `swin2sr-x4` and `dat-x4` are slower than an equally good one of these. "
    "Blur, noise, rain: `nafnet-*`, `restormer-*`. Faces: `gfpgan-v1.4`, `codeformer`. Removing objects: `big-lama`. "
    "Curved pages: `uvdoc`.",
    "volume": "Any part you point at: `nninteractive`. Your own nnU-Net: `volume.load(folder)`.",
}
_STEP = 1.5  # neighbouring picks differ in speed by at least this factor
_DASH = "\u2013"
_CELL = re.compile(r"^([\d.]+) ms(?: \(n=\d+\))? / (\d+) / (\d+)$")


def _fixed_sizes() -> dict[tuple[str, str], dict[str, tuple[float, int, int] | str]]:
    """Fixed-size table of docs/benchmarks.md: `{(id, mode): {size column: (ms, alloc MiB, reserved MiB) | status}}`."""
    text = (ROOT / "docs" / "benchmarks.md").read_text(encoding="utf-8").split(_SIZE_BEGIN, 1)[1].split(_SIZE_END, 1)[0]
    head: list[str] = []
    out: dict[tuple[str, str], dict[str, tuple[float, int, int] | str]] = {}
    for line in text.splitlines():
        cells = [c.strip() for c in line.strip().strip("|").split("|")] if line.startswith("|") else []
        if cells[:2] == ["model", "mode"]:
            head = [c.removeprefix("12 MP ") for c in cells[2:]]
        elif head and len(cells) == len(head) + 2 and cells[1] in ("portable", "kernels"):
            row = {}
            for size, cell in zip(head, cells[2:], strict=True):
                m = _CELL.match(cell)
                row[size] = (float(m[1]), int(m[2]), int(m[3])) if m else cell
            out[cells[0].split("@")[0], cells[1]] = row
    return out


def _slug(title: str) -> str:
    """GitHub / mkdocs anchor of a heading."""
    return re.sub(r"[^\w\- ]", "", title.lower()).replace(" ", "-")


def _ms(v: tuple[float, int, int] | str | None) -> str:
    return _DASH if v is None or v in ("-", "SKIPPED") else f"{v[0]:.1f}" if isinstance(v, tuple) else str(v)


def _fixed_cell(speed_row: dict | None, table_cell: object) -> object:
    """(ms, allocated, reserved) of a speed row of the same input if there is one, else the fixed-size table's cell."""
    if speed_row and "peak_alloc_mb" in speed_row:
        return (speed_row["ms"], speed_row["peak_alloc_mb"], speed_row["peak_reserved_mb"])
    return table_cell


def _scored(card: ModelCard, v: Variant, score: _Score, rows: list[dict]) -> tuple[float, str] | None:
    """(value, mark) of one variant: kernels before portable; None if it was not measured or got more than the image."""
    if score.key == "met_absrel" and v.id in _GIVEN_CAMERA:
        return None
    by = {
        _eval_mode(r): m[score.key]
        for r in rows
        if r["dataset"] == score.dataset and score.key in (m := r.get("metrics") or r)
    }
    value = next((by[m] for m in ("kernels", "portable", "portable32") if m in by), None)
    return None if value is None else (value, _overlap(card, v, score.dataset))


def _overview_rows(task: str, fixed: dict, speed: dict[str, list[dict]], acc: dict[str, list[dict]]) -> list[dict]:
    """One dict per variant of `task`: card data, fixed-size cells, original code and accuracy."""
    size = _std_input(task)
    ids = {v.id for card, _ in registry.cards(task).values() for v in card.variants}
    originals = [r for i in ids for r in speed.get(i, []) if r["mode"] in ("upstream", "upstream-default")]
    orig_size = (
        size
        if any(r["input"] == size for r in originals)
        else max((r["input"] for r in originals), key=lambda s: int(s.split("x")[0]) * int(s.split("x")[1]), default="")
    )
    rows = []
    seen = set()
    for card, _ in registry.cards(task).values():
        for v in card.variants:
            if v.id in seen:
                continue
            seen.add(v.id)
            mine = {(r["mode"], r["input"]): r for r in speed.get(v.id, [])}
            at = _at(speed.get(v.id, []), size)  # a speed row of the same input beats the older cell
            mx, pt = (
                _fixed_cell(mine.get((m, at)), fixed.get((v.id, m), {}).get(size)) for m in ("kernels", "portable")
            )
            # Single-view mesh reconstruction and legacy multiview profiles use different workloads.
            osz = at if task == "multiview" else orig_size
            orig = _orig(mine.get(("upstream", osz)), mine.get(("upstream-default", osz)))
            max_o = mine.get(("kernels", osz))
            if orig and max_o and _comparison_compatible(orig, max_o):
                speedup = (orig["ms"] / max_o["ms"], f"original ({osz})")
            elif (
                isinstance(mx, tuple)
                and isinstance(pt, tuple)
                and _comparison_compatible(mine.get(("portable", at)), mine.get(("kernels", at)))
            ):
                speedup = (pt[0] / mx[0], "portable")
            else:
                speedup = None
            best = mx if isinstance(mx, tuple) else pt if isinstance(pt, tuple) else None
            rows.append(
                {
                    "id": v.id,
                    "name": _name(v),
                    "link": f"models/{task}.md#{_slug(card.name)}",
                    "family": card.family,
                    "commercial": card.status(v).commercial,
                    "kernels": mx,
                    "portable": pt,
                    "original": orig["ms"] if orig else None,
                    "no_orig": card.no_original_reason if orig is None else "",
                    "orig_oom": orig is None and (v.id, "upstream", osz) in _oom(),
                    "port_oom": pt is None and (v.id, "portable", size) in _oom(),
                    "orig_size": osz,
                    "speedup": speedup,
                    "scores": [_scored(card, v, score, acc.get(v.id, [])) for score in _SCORES.get(task, ())],
                    "ms": best[0] if best else None,
                    "at": at,
                }
            )
    rows.sort(key=lambda r: (r["ms"] is None, r["ms"] or 0.0, r["id"]))
    return [{**r, "std": size} for r in rows]


def _front(rows: list[dict], i: int, score: _Score) -> list[dict]:
    """The rows that are the most accurate at their speed by score `i`, fastest first, `_STEP` apart in time."""

    def error(r: dict) -> float:
        return -r["scores"][i][0] if score.higher else r["scores"][i][0]

    front: list[dict] = []
    for r in sorted(rows, key=lambda r: (r["ms"], error(r), r["id"])):
        if not front or error(r) <= error(front[-1]) - score.gain:
            front.append(r)
    kept: list[dict] = []
    for r in reversed(front):  # the most accurate one always stays
        if not kept or r["ms"] * _STEP <= kept[-1]["ms"]:
            kept.append(r)
    return kept[::-1]


def _picks(task: str, rows: list[dict]) -> list[str]:
    """The 'which model' bullets of one task: per score, the models that are the most accurate at their speed.

    First those that may be used commercially, then what is better but may not, then what is better but may have been
    trained on the images of the check.
    """
    out = []
    for i, score in enumerate(_SCORES.get(task, ())):
        pool = [r for r in rows if r["ms"] is not None and r["scores"][i]]
        clean = [r for r in pool if not r["scores"][i][1]]
        free = _front([r for r in clean if r["commercial"] == "yes"], i, score)
        others = [r for r in _front(clean, i, score) if r["commercial"] != "yes"]
        unsure = [r for r in _front([r for r in pool if r["scores"][i][1] != _DAGGER], i, score) if r["scores"][i][1]]
        lists = [
            (label, picks)
            for label, picks in (
                ("", free),
                ("Better at their speed, not for commercial use", others),
                ("Better at their speed, but training data not stated", unsure),
            )
            if picks
        ]
        for n, (label, picks) in enumerate(lists):
            names = ", ".join(
                f"[`{r['name']}`]({r['link']}) ({r['ms']:.1f} ms, {score.fmt.format(r['scores'][i][0])}"
                f"{', non-commercial' if r['commercial'] != 'yes' and picks is unsure else ''})"
                for r in picks
            )
            title = "  - " + label if n else f"- {score.title}" + (f" ({label[0].lower()}{label[1:]})" if label else "")
            out.append(f"{title}: {names}.")
    return out


def _guide(task: str, rows: list[dict]) -> list[str]:
    """The picks of a task and what its numbers do not show."""
    picks = _picks(task, rows)
    return [
        *(["Best at their speed, fastest first:", "", *picks, ""] if picks else []),
        *([_PICK_NOTES[task], ""] if task in _PICK_NOTES else []),
    ]


def _score_title(score: _Score) -> str:
    return score.title + (" \u2191" if score.higher else " \u2193")


def _score_columns(task: str, rows: list[dict]) -> list[int]:
    """The scores of `task` that at least half of its models have."""
    n = len(_SCORES.get(task, ()))
    return [i for i in range(n) if 2 * sum(r["scores"][i] is not None for r in rows) >= len(rows)]


def _overview_task(task: str, fixed: dict, speed: dict, acc: dict) -> list[str]:
    rows = _overview_rows(task, fixed, speed, acc)
    std = rows[0]["std"]
    scores = _SCORES.get(task, ())
    columns = _score_columns(task, rows)
    lines = [
        f"## {_title(task)}",
        "",
        f"{len(rows)} models. Depth uses eight 512 x 640 images per scene. TripoSR uses one 512 x 512 image."
        if task == "multiview"
        else f"{len(rows)} models; size {std}.",
        "",
        *_guide(task, rows),
    ]
    head = ["model", "commercial use", *(_score_title(scores[i]) for i in columns)]
    head += [
        "original time (ms, its size)",
        "portable time (ms)",
        "kernels time (ms)",
        "kernels speed-up",
        "kernels peak memory (MiB, allocated)",
    ]
    marks = set()
    body = []
    for r in rows:
        cells = [f"[`{r['name']}`]({r['link']})", r["commercial"]]
        for i in columns:
            value, mark = r["scores"][i] or (None, "")
            marks.add(mark)
            cells.append(_DASH if value is None else scores[i].fmt.format(value) + (f" {mark}" if mark else ""))
        sp = r["speedup"]
        cells += [
            f"OOM ({r['orig_size']})"
            if r["orig_oom"]
            else (_NO_ORIG if r["no_orig"] else _DASH)
            if r["original"] is None
            else f"{r['original']:.1f} ({r['orig_size']})",
            f"OOM ({r['orig_size']})" if r["port_oom"] else _ms(r["portable"]),
            _ms(r["kernels"]) + (f" ({r['at']})" if r["at"] != std and r["kernels"] else ""),
            _DASH if sp is None else f"{sp[0]:.1f}x vs {sp[1]}",
            str(r["kernels"][1]) if isinstance(r["kernels"], tuple) else _DASH,
        ]
        body.append(cells)
    lines += _md_table(head, body)
    for m in (_DAGGER, "?"):
        lines += ["", _LEGEND[m]] if m in marks else []
    why: dict[str, list[str]] = {}
    for r in rows:
        if r["no_orig"] and r["original"] is None:
            why.setdefault(r["no_orig"], []).append(f"`{r['id']}`")
    lines += [f"- Original not timed ({', '.join(ids)}): {reason.rstrip('.')}." for reason, ids in why.items()]
    return lines


def overview() -> str:
    """The overview page: which model to use and the speed-ups, per task, from the cards and docs/data."""
    fixed, speed = _fixed_sizes(), _speed_rows()
    gpu = _devices.reference().name
    lines = [
        "# Which model to use",
        "",
        "<!-- Generated by tools/gen_docs.py from the model cards and docs/data; do not edit. -->",
        "",
        (
            f"Measured on one {gpu} at the size in each section header (median of warm runs); "
            "`fastforks bench MODEL --size HxW` measures your GPU. Each model links to its model page (licences, "
            "accuracy, more sizes); [benchmarks](benchmarks.md) explains the method."
        ),
        "",
        (
            "- `kernels` = our kernels, `portable` = plain PyTorch, `original` = the original code named on the model "
            "page (size in brackets)."
        ),
        (
            "- speed-up: `kernels` against the faster of original fp16 / fp32 where both were timed at the original's "
            "size, else against `portable` (labelled)."
        ),
        "- commercial use: `yes` only if the code and the weights licence both allow it.",
        (
            "- Best at their speed = no other model of the task is as fast and more accurate; the lists go in steps of "
            f"at least {_STEP:g}x in time. Many of the other models are here to compare with papers."
        ),
        (
            f"- Accuracy is a check on public images, not a leaderboard: {_DAGGER} = trained on that data (never "
            "listed as best), ? = training data not stated."
        ),
        (
            "- Peak memory = the kernels run's peak allocated GPU memory (CUDA, weights included); the model pages' "
            "summary tables list peak reserved (what the caching allocator holds, larger). "
            f"{_DASH} = not measured."
        ),
        f"- {_other_devices_line('')}",
    ]
    for task in registry.TASKS:
        lines += ["", *_overview_task(task, fixed, speed, _eval_rows(task))]
    return "\n".join(lines) + "\n"


_TABLE_BEGIN, _TABLE_END = "<!-- tables:begin", "<!-- tables:end -->"


def _speed_table(by: dict[str, dict[str, dict]], inputs: dict[str, str] | None = None) -> list[str]:
    """Table of one (task, scene), per model; `inputs` (model -> size) adds an input column.

    A column nothing was measured for is left out.
    """
    names = ["original fp32", "original", "portable", "kernels", "vs original", "vs portable"]
    groups = [("time (ms): ", 4), ("kernels speed-up: ", 2), ("peak memory (MiB, allocated / reserved): ", 3)]
    body = []
    for model_id, m in by.items():
        o32, o, pt, k = (m.get(mode) for mode in _SPEED_MODES)
        size = next(iter(m.values()))["input"]
        cells = [_ms_cell(m.get(mode), oom=(model_id, mode, size) in _oom()) for mode in _SPEED_MODES]
        cells += [_ratio(_orig(o, o32), k), _ratio(pt, k)]
        body.append([model_id, *cells, _peak(o), _peak(pt), _peak(k)])
    cols = [(groups[0][0], n) for n in names[:4]] + [(groups[1][0], n) for n in names[4:]]
    cols += [(groups[2][0], n) for n in ("original", "portable", "kernels")]
    use = [i for i in range(len(cols)) if any(r[i + 1] != DASH for r in body)]
    head, seen = ["model", *(["input"] if inputs else [])], set()
    for i in use:
        g, n = cols[i]
        head.append(n if g in seen else g + n)
        seen.add(g)
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    lines += [
        "| " + " | ".join([r[0], *([inputs[r[0]]] if inputs else []), *(r[i + 1] for i in use)]) + " |" for r in body
    ]
    return lines + _host_legend(lines)


_BENCH_NOTES = {
    ("multiview", "8x512x640"): (
        "",
        (
            "Each depth model receives eight 512 x 640 RGB images and may resize them internally. "
            "TripoSR reconstructs a mesh from one image. LoopMap uses BF16 by default. Its FP32 control "
            "disables both upstream autocast regions."
        ),
    )
}


def _bench_block() -> str:
    """Speed and memory tables per task and scene, from docs/data/speed.jsonl (the block of docs/benchmarks.md)."""
    speed, cold_rows = _speed_rows(), _cold_rows()
    tasks = {v.id: t for t in registry.TASKS for _, v in registry.cards(t).values()}
    groups: dict[tuple[str, str], dict[str, dict[str, dict[str, dict]]]] = {}  # (task, scene) -> model -> input
    for model_id, rows in sorted(speed.items()):
        for r in rows:
            if model_id in tasks and r["mode"] in _SPEED_MODES:
                key = (tasks[model_id], _scene(r["scene"]))
                groups.setdefault(key, {}).setdefault(model_id, {}).setdefault(r["input"], {})[r["mode"]] = r
    order = {t: i for i, t in enumerate(registry.TASKS)}
    out = [f"{_TABLE_BEGIN} (tools/gen_docs.py, from docs/data/speed.jsonl) -->"]
    for key in sorted(groups, key=lambda k: (order[k[0]], -len(groups[k]), k[1])):
        task, scene = key
        # one table per task and scene: each model at the standard size, else at the size most models share,
        # else at its own largest input (the model pages list every size)
        n = Counter(i for m in groups[key].values() for i in m)
        main = _STD_SIZE[task] if _STD_SIZE.get(task) in n else max(n, key=lambda i: (n[i], _pixels(i)))
        inputs = {m: main if main in by_in else max(by_in, key=_pixels) for m, by_in in groups[key].items()}
        by = {m: groups[key][m][i] for m, i in inputs.items()}
        if not any("kernels" in m or "portable" in m for m in by.values()):
            continue
        one = len(set(inputs.values())) == 1
        title = f"### {task.capitalize().replace('_', ' ')}, {scene}" + (f", {main}" if one else "")
        out += ["", title, "", *_speed_table(by, None if one else inputs)]
        out.extend(_BENCH_NOTES.get((task, main), ()))
    out += [
        "",
        "### Startup and first call",
        "",
        f"{_STARTUP_HEAD} Seconds, at each task's standard size (another size is shown in brackets).",
        "",
    ]
    out += [
        ("| model | load (s): original | portable | kernels | first call (s): original | portable | kernels |"),
        "|---|---|---|---|---|---|---|",
    ]
    used = False
    for task in registry.TASKS:
        for model_id in sorted(i for i in speed if tasks.get(i) == task):
            by = _startup(task, speed[model_id], cold_rows.get(model_id, []))
            cells = [
                (
                    f"{r[f]:.2f}{lm if f == 'load_s' else fm}"
                    + (f" ({r['input']})" if r["input"] != _std_input(task, {}) else "")
                )
                if (r := (by.get(mode) or (None,))[0]) and f in r
                else DASH
                for f in ("load_s", "first_call_s")
                for mode in ("upstream", "portable", "kernels")
                for lm, fm in [(by[mode][1], by[mode][2]) if mode in by else ("", "")]
            ]
            used = used or any(_WARM in c for c in cells)
            if any(c != DASH for c in cells):
                out.append(f"| {model_id} | " + " | ".join(cells) + " |")
    if used:
        out += ["", _WARM_NOTE]
    out.append(_TABLE_END)
    return "\n".join(out)


_COMPILE_BEGIN, _COMPILE_END = "<!-- compile:begin", "<!-- compile:end -->"


DEFERRED = "deferred: measure later (build >5 min)"  # `fails` of a row whose build / export ran over the 5 min lock
_FAIL_REASONS = (  # (pattern in the recorded error, short reason for the table); first match wins
    (r"^deferred", DEFERRED),
    (r"CUDA out of memory\. Tried to allocate ([\d.]+ \w+)", r"CUDA out of memory (requested \1)"),
    (r"cannot parse .*_aa and operator: Resize", "TensorRT: antialiased resize not supported"),
    (r"cannot parse .*operator: (\w+)", r"TensorRT parser: \1 node"),
    (r"engine build failed.*\[myelin", "TensorRT bug: Myelin internal error"),
    (r"TensorRT engine build failed", "TensorRT engine build failed"),
    (r"wrong output: an engine output is all NaN", "TensorRT: NaN output (onnxruntime on the same ONNX is right)"),
    (r"TorchExportError", "ONNX export: torch.export failed"),
    (r"ConversionError", "ONNX export: conversion failed"),
    (r"doesn't match model \((\d+)\)", r"ONNX export: fixed \1 px input"),
    (r"compilation subprocess exited", "Inductor: compile worker crashed"),
    (r"InductorError: SubprocException", "Inductor: Triton kernel does not compile (torch bug)"),
    (r"Guard failed on the same frame", "Dynamo guard error (torch bug)"),
    (r"version_counter for inference tensor", "Inductor: inference tensors"),
    (r"inference_mode expects no kwargs", "Dynamo: inference_mode in model code"),
    (r"expected size to be one of int", "Dynamo: numpy size in model code"),
    (r"CUDA driver error: invalid argument", "CUDA driver error (invalid argument)"),
)


def _fail_reason(msg: str) -> str:
    """Short table reason for a recorded `fails` message (the full text stays in the jsonl)."""
    if msg.startswith("unsupported: "):
        # These are reviewed explanations. Keep the cause intact and omit the troubleshooting history.
        return msg.partition(". Tried:")[0].partition("; ")[0]
    for pat, short in _FAIL_REASONS:
        if m := re.search(pat, msg):
            return m.expand(short)
    return re.sub(r"\x1b\[\d+m|/tmp/\S+/", "", msg.removeprefix("run: "))[:60]


PLANNED = "planned"  # a card-`[planned]` feature: not available in this release


def _planned_line(card: ModelCard) -> list[str]:
    """Explain each public API restriction alongside any measured standalone paths."""
    what = {
        "load": "loading",
        "compile": "`compile()`",
        "onnx": "ONNX / TensorRT export",
        "tensorrt": "TensorRT export",
    }
    restrictions: dict[tuple[str, str], list[str]] = {}
    for variant in card.variants:
        for capability, reason in variant.planned.items():
            if capability != "tensorrt" or "onnx" not in variant.planned:
                restrictions.setdefault((what.get(capability, capability), reason), []).append(f"`{variant.id}`")
    return [
        f"- Public {feature} is unavailable for {', '.join(variants)} ({reason.rstrip('.')})."
        for (feature, reason), variants in restrictions.items()
    ]


def _fail_cell(msg: str) -> str:
    """Render a build time limit, a public API restriction or a recorded failure."""
    if msg == PLANNED:
        return "public API unavailable"
    return "deferred (build >5 min)" if msg.startswith("deferred") else f"fails: {_fail_reason(msg)}"


def _compile_ms(r: dict | None) -> str:
    """The time cell of a compile / tensorrt row: `N ms`, `fails: reason`, or a dash."""
    if r is None:
        return DASH
    if "fails" in r:
        return _fail_cell(r["fails"])
    precision = _ENGINE_PRECISION.get(r.get("engine_dtype", ""))
    suffix = f", {precision} engine" if precision else ""
    return f"{_ms_str(r['ms'])} ms{suffix}{_backend_part(r)}"


def _compile_block() -> str:
    """torch.compile and TensorRT table of docs/benchmarks.md, from docs/data/speed_compile.jsonl (+ speed.jsonl)."""
    latest = _compile_rows()
    speed = _speed_rows()
    tasks = {v.id: t for t in registry.TASKS for _, v in registry.cards(t).values()}
    order = {t: i for i, t in enumerate(registry.TASKS)}
    head = (
        "| model | input | time: portable | compile | TensorRT (fp16 unless shown) | kernels"
        " | preparation: compile (cold first call) | ONNX + engine build"
        " | peak MiB (alloc / reserved): portable | compile | kernels | TensorRT (engine + torch) |"
    )
    out = [f"{_COMPILE_BEGIN} (tools/gen_docs.py, from docs/data/speed_compile.jsonl) -->"]
    if not latest:
        return "\n".join([*out, "not measured yet", _COMPILE_END])
    out += [head, "|" + "---|" * (head.count("|") - 1)]
    for ref in sorted({k[0] for k in latest}, key=lambda i: (order.get(tasks.get(i, ""), 99), i)):
        sizes = dict.fromkeys(
            size for mode in _COMPILE_LABEL for model_id, method, size in latest if model_id == ref and method == mode
        )
        for size in sizes:
            comp, trt = latest.get((ref, "compile", size)), latest.get((ref, "tensorrt", size))
            at = {r["mode"]: r for r in speed.get(ref, []) if r["input"] == size}
            compile_s, engine_setup_s = _setup_seconds(comp), _setup_seconds(trt)
            ms = {m: f"{_ms_str(at[m]['ms'])} ms" if m in at else DASH for m in ("portable", "kernels")}
            cells = [
                ref,
                size,
                ms["portable"],
                _compile_ms(comp),
                _compile_ms(trt),
                ms["kernels"],
                DASH if compile_s is None else f"{_ms_str(compile_s)} s",
                DASH if engine_setup_s is None else f"{_ms_str(engine_setup_s)} s",
                _peak(at.get("portable")),
                _peak(comp) if comp and "fails" not in comp else DASH,
                _peak(at.get("kernels")),
                _trt_peak(trt),
            ]
            out.append("| " + " | ".join(cells) + " |")
    return "\n".join([*out, _COMPILE_END])


_LIBS_BEGIN, _LIBS_END = "<!-- libraries:begin", "<!-- libraries:end -->"


def _libs_block() -> str:
    """Kernel library -> families table of docs/OTHER_GPUS.md, from the cards' `[modes.kernels] kernels`."""
    fams: dict[str, set[str]] = {}
    for task in registry.TASKS:
        for card, _ in registry.cards(task).values():
            for lib in card.kernel_libs:
                fams.setdefault(lib, set()).add(kernel_label(card, lib, card.family))
    rows = [f"| `{lib}` | {', '.join(sorted(f))} |" for lib, f in sorted(fams.items())]
    return "\n".join(
        [
            f"{_LIBS_BEGIN} (tools/gen_docs.py, from the model cards) -->",
            "| library | families |",
            "|---|---|",
            *rows,
            _LIBS_END,
        ]
    )


_CAPS_BEGIN, _CAPS_END = "<!-- capabilities:begin", "<!-- capabilities:end -->"


def _caps_block() -> str:
    """Capability table of docs/OTHER_GPUS.md: families with the same support are one row (from the cards)."""
    short = {"float32": "fp32", "float16": "fp16", "bfloat16": "bf16"}
    groups: dict[tuple[str, ...], list[str]] = {}
    for task in registry.TASKS:
        for card, _ in registry.cards(task).values():
            has = "kernels" in card.modes
            mps_k = bool(card.mps_kernel_libs)
            sig = (
                short[card.portable_cuda_dtype],
                short[card.kernels_dtype] if has else "-",
                "/".join(short[d] for d in card.portable_mps_dtypes) or "-",
                (", ".join(card.mps_kernel_libs) + " " + short[(card.mps_kernels_dtype or card.kernels_dtype)])
                if mps_k
                else "-",
                "/".join(short[d] for d in card.portable_mlx_dtypes) or "-",
                (", ".join(card.mlx_kernel_libs) + " " + "/".join(short[d] for d in card.kernels_mlx_dtypes))
                if card.mlx_kernel_libs
                else "-",
            )
            groups.setdefault(sig, []).append(card.family)
    rows = [
        f"| {', '.join(sorted(set(f)))} | " + " | ".join(sig) + " |"
        for sig, f in sorted(groups.items(), key=lambda kv: (-len(kv[1]), kv[0]))
    ]
    return "\n".join(
        [
            f"{_CAPS_BEGIN} (tools/gen_docs.py, from the model cards) -->",
            (
                "| families | CUDA portable | CUDA kernels | MPS portable (validated) |"
                " MPS kernels (libraries, dtype) | MLX portable | MLX kernels (libraries, dtypes) |"
            ),
            "|---|---|---|---|---|---|---|",
            *rows,
            _CAPS_END,
        ]
    )


# Devices (surveys).
# docs/data/devices.toml: the reference device (docs/benchmarks.md, docs/data/speed.jsonl) and the survey devices
# (docs/devices/<slug>.md, docs/data/speed/<slug>.jsonl). tools/_devices.py reads and checks both.
_OTHER_BEGIN, _OTHER_END = "<!-- devices:begin", "<!-- devices:end -->"
_DEV_BEGIN, _DEV_END = "<!-- device:begin", "<!-- device:end -->"
_SHORT_DTYPE = {"float32": "fp32", "float16": "fp16", "bfloat16": "bf16", "default": ""}
_STATUS_CELL = {"unsupported": "unsupported", "failed": "failed", "oom": "OOM"}
_FAST_MODES = ("portable", "kernels")  # the fastforks modes of the cross-device table


def _other_devices_line(prefix: str) -> str:
    """The one line of the overview and the model pages that points at the other measured devices."""
    others = [d for d in _devices.shown() if not d.reference]
    names = ", ".join(f"[{d.name}]({prefix}{d.page})" for d in others)
    return (
        f"Other devices: {names}; [across devices]({prefix}benchmarks.md#other-devices)."
        if others
        else f"Other devices: none measured yet ([benchmarks]({prefix}benchmarks.md#other-devices))."
    )


def _models_by_id() -> dict[str, tuple[str, str]]:
    """Model id -> (task, family) of every variant."""
    return {
        v.id: (task, card.family)
        for task in registry.TASKS
        for card, _ in registry.cards(task).values()
        for v in card.variants
    }


def _model_link(ref: str, models: dict[str, tuple[str, str]], prefix: str) -> str:
    known = models.get(ref.split("@", 1)[0])
    return f"[`{ref}`]({prefix}models/{known[0]}.md#{known[1]})" if known else f"`{ref}`"


def _col_name(mode: str, dtype: str) -> str:
    """`original fp32`, `portable fp16`, `kernels fp16`: every timing column names its dtype."""
    name = "original" if mode.startswith("upstream") else mode
    return f"{name} {_SHORT_DTYPE.get(dtype, dtype)}".strip()


def _state(rows: list[dict]) -> str:
    """The cell of rows without a time: the most telling status (OOM, then failed, then unsupported)."""
    st = {_devices.status_of(r) for r in rows}
    return next((_STATUS_CELL[s] for s in ("oom", "failed", "unsupported") if s in st), DASH)


def _dev_time(r: dict | None) -> str:
    if r is None:
        return DASH
    if _devices.status_of(r) != "ok":
        return _STATUS_CELL[_devices.status_of(r)]
    return _ms_str(r["ms"]) + (" (golden fail)" if r.get("golden") == "fail" else "")


def _dev_mem(r: dict | None) -> str:
    if r is None or _devices.status_of(r) != "ok" or not r.get("memory_kind"):
        return DASH
    return " / ".join(str(r[k]) for k in _devices.MEMORY_KINDS[r["memory_kind"]][0])


def _fastest(rows: list[dict], modes: tuple[str, ...] = _FAST_MODES) -> dict | None:
    ok = [r for r in rows if r["mode"] in modes and _devices.status_of(r) == "ok" and r.get("golden") != "fail"]
    return min(ok, key=lambda r: r["ms"]) if ok else None


_DEV_MEM_HEAD = {"torch-peak": "allocated / reserved", "process-footprint": "process footprint"}
_ORIG_MODES = ("upstream-default", "upstream")


def _device_group(
    by: dict[str, list[dict]], models: dict[str, tuple[str, str]], *, show_notes: bool = True
) -> list[str]:
    """One table of one (task, input, scene) of a survey device, laid out like the reference's.

    Time per (mode, dtype), then the kernels speed-up against the fastest original and portable row, then the peak
    memory of each mode's fastest row. A column nothing was measured for is left out.
    """
    cols = sorted(
        {(r["mode"], _devices.dtype_of(r)) for rs in by.values() for r in rs},
        key=lambda c: (_devices.MODES.index(c[0]), list(_SHORT_DTYPE).index(c[1]) if c[1] in _SHORT_DTYPE else 9),
    )
    kinds = {r["memory_kind"] for rs in by.values() for r in rs if r.get("memory_kind")}
    if len(kinds) > 1:
        msg = f"one table mixes memory kinds {sorted(kinds)}: {sorted(by)}"
        raise ValueError(msg)
    mem_head = f"peak memory (MiB, {_DEV_MEM_HEAD[next(iter(kinds))]}, fastest dtype): " if kinds else ""
    heads = [("time (ms): ", _col_name(*c)) for c in cols]
    heads += [("kernels speed-up: ", "vs original"), ("kernels speed-up: ", "vs portable")]
    heads += [(mem_head, n) for n in ("original", "portable", "kernels")]
    body, notes = [], []
    for ref, rs in by.items():
        cell = {(r["mode"], _devices.dtype_of(r)): r for r in rs}
        o, p, k = (_fastest(rs, m) for m in (_ORIG_MODES, ("portable",), ("kernels",)))
        row = [_dev_time(cell.get(c)) for c in cols] + [_ratio(o, k), _ratio(p, k)]
        row += [_dev_mem(o), _dev_mem(p), _dev_mem(k)] if kinds else [DASH] * 3
        body.append([_model_link(ref, models, "../"), *row])
        notes += [r["note"] for r in rs if r.get("note") and r["note"] not in notes]
    use = [i for i in range(len(heads)) if any(r[i + 1] != DASH for r in body)]
    head, seen = ["model"], set()
    for i in use:
        group, name = heads[i]
        head.append(name if group in seen else group + name)
        seen.add(group)
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    lines += ["| " + " | ".join([r[0], *(r[i + 1] for i in use)]) + " |" for r in body]
    lines += _host_legend(lines)
    if not show_notes:
        notes = []
    return lines + ([""] if notes else []) + [f"Note: {n}." for n in notes]


def _device_block(dev: _devices.Device) -> str:
    """The generated part of a survey device's page: environment, then tables per task and input."""
    rows, models = _devices.rows(dev), _models_by_id()
    data = dev.data.relative_to(ROOT)
    torches = sorted({str(r["torch"]) for r in rows if r.get("torch")})
    dates = sorted({r["date"] for r in rows})
    out = [
        f"{_DEV_BEGIN} (tools/gen_docs.py, from docs/data/devices.toml and {data}) -->",
        "",
        "| | |",
        "|---|---|",
        f"| device | {dev.name} |",
        f"| backend | {dev.backend} |",
        *([f"| memory | {dev.memory} |"] if dev.memory else []),
        *([f"| hardware | {dev.details} |"] if dev.details else []),
        *([f"| software | {dev.software} |"] if dev.software else []),
        f"| torch (rows) | {', '.join(torches) or DASH} |",
        f"| measured | {dates[0]} to {dates[-1]} |" if dates else f"| measured | {DASH} |",
        f"| rows | {len(rows)} in `{data}` |",
        "",
        (
            "Speed survey: the models and dtypes measured here, as recorded. Cells are median ms; "
            "every column names its dtype. `unsupported` = the card does not offer that mode or dtype on this "
            f"backend, `failed` = it ran and raised, `OOM` = out of memory, {DASH} = not tested; "
            "`(golden fail)` = it ran but its result failed the "
            "golden check on this device (never counted as fastest). Speed-up = kernels "
            "against the fastest original and the fastest `portable` row of the same model (any dtype); memory = the "
            "peak of that mode's fastest row, measured the way the column says (not comparable with another "
            "device's). One input per model, the task's standard one. Each model links to its model page; "
            "[benchmarks](../benchmarks.md) has the method and the reference device."
        ),
        "",
        *(f"Protocol: {p}." for p in sorted({r["protocol"] for r in rows})),
    ]
    tasks = {r["task"] for r in rows}
    for task in [t for t in registry.TASKS if t in tasks]:
        groups: dict[tuple[str, str], dict[str, list[dict]]] = {}
        for r in sorted((r for r in rows if r["task"] == task), key=lambda r: r["ref"]):
            groups.setdefault((r["input"], _scene(r.get("scene", "synthetic"))), {}).setdefault(r["ref"], []).append(r)
        out += ["", f"## {task.capitalize().replace('_', ' ')}"]
        for (size, scene), by in sorted(groups.items(), key=lambda kv: _pixels(kv[0][0])):
            out += ["", f"### {task.capitalize().replace('_', ' ')}, {scene}, {size}", "", *_device_group(by, models)]
    out += _tensorrt_block(dev, models)
    out += _random_block(dev, models)
    out.append(_DEV_END)
    return "\n".join(out)


_TRT_FAILS = (  # (text in the recorded failure, reason shown)
    ("all NaN", "wrong output (NaN)"),
    ("timeout", "export or engine build took over 15 min"),
    ("ScatterND", "this TensorRT version cannot parse ScatterND"),
    ("out of memory", "out of memory"),
    ("NVML_SUCCESS", "out of memory"),
    ("export_onnx is not available", "no ONNX export"),
    ("Failed to convert", "ONNX export failed"),
)


def _tensorrt_block(dev: _devices.Device, models: dict[str, tuple[str, str]]) -> list[str]:
    """TensorRT times of a survey device next to its portable and kernels rows at the same input, then the failures."""
    rows = sorted(_devices.tensorrt_rows(dev), key=lambda r: (registry.TASKS.index(r["task"]), r["ref"]))
    if not rows:
        return []
    own = {(r["ref"], r["mode"], r["input"]): r["ms"] for r in _devices.rows(dev) if r.get("status") == "ok"}
    timed = [r for r in rows if r.get("ms") and not r.get("fails")]
    body, ratios = [], []
    for r in timed:
        size, part = r.get("comparison_input", r["input"]), _backend_part(r)
        base, fast = (own.get((r["ref"], mode, size)) for mode in ("portable", "kernels"))
        if fast and not part:
            ratios.append(fast / r["ms"])
        cells = [f"{_ms_str(v)} ms" if v else DASH for v in (base, fast, r["ms"])]
        cells[2] += part
        body.append([_model_link(r["ref"], models, "../"), size, *cells, f"{_ms_str(r['engine_build_s'])} s"])
    failed: dict[str, list[str]] = {}
    for r in rows:
        if text := r.get("fails"):
            failed.setdefault(next((why for key, why in _TRT_FAILS if key in text), "engine build failed"), []).append(
                r["ref"]
            )
    data = (_devices.DATA / "speed-tensorrt" / f"{dev.slug}.jsonl").relative_to(ROOT)
    when = " to ".join(sorted({min(r["date"] for r in rows), max(r["date"] for r in rows)}))
    return [
        "",
        "## TensorRT",
        "",
        (
            f"TensorRT fp16 engines of {len(rows)} models, measured {when} (`{data}`): {len(timed)} "
            f"ran, {len(rows) - len(timed)} did not. TensorRT is faster than `kernels` on {sum(x > 1 for x in ratios)} "
            f"of the {len(ratios)} models whose engine does the same work as the `kernels` row. Speed only: the task "
            "accuracy of these engines was not checked on this device. The `portable` and `kernels` columns are the "
            "rows above."
        ),
        "",
        "| model | input | portable | kernels | TensorRT fp16 | engine build |",
        "|---|---|---|---|---|---|",
        *("| " + " | ".join(r) + " |" for r in body),
        "",
        "Not running with TensorRT:",
        "",
        *(f"- {why}: {', '.join(refs)}." for why, refs in sorted(failed.items(), key=lambda kv: -len(kv[1]))),
    ]


def _random_block(dev: _devices.Device, models: dict[str, tuple[str, str]]) -> list[str]:
    """Models timed with random stand-in weights only, in their own section (never mixed with the verified rows)."""
    rows = _devices.random_rows(dev)
    if not rows:
        return []
    data = (_devices.DATA / "speed-random" / f"{dev.slug}.jsonl").relative_to(ROOT)
    out = [
        "",
        "## Random-weight estimates",
        "",
        (
            f"{len({r['ref'] for r in rows})} models whose checkpoints were not on this device yet, timed with random "
            "weights of the same architecture, shapes and dtypes (`{data}`). Speed and memory only: no golden check, "
            "and data-dependent steps (detection post-processing, OCR, matching) may take a different time than on "
            "real images with the real weights. A model leaves this section once it is measured with its real "
            "checkpoint."
        ).replace("{data}", str(data)),
    ]
    tasks = {r["task"] for r in rows}
    for task in [t for t in registry.TASKS if t in tasks]:
        groups: dict[tuple[str, str], dict[str, list[dict]]] = {}
        for r in sorted((r for r in rows if r["task"] == task), key=lambda r: r["ref"]):
            groups.setdefault((r["input"], _scene(r.get("scene", "synthetic"))), {}).setdefault(r["ref"], []).append(r)
        for (size, scene), by in sorted(groups.items(), key=lambda kv: _pixels(kv[0][0])):
            name = task.capitalize().replace("_", " ")
            out += [
                "",
                f"### {name}, {scene}, {size}, random weights",
                "",
                *_device_group(by, models, show_notes=False),
            ]
    return out


def device_page(dev: _devices.Device) -> str:
    """A survey device's page: its hand-written text around the generated block (a new page gets a skeleton)."""
    path = ROOT / "docs" / dev.page
    text = path.read_text(encoding="utf-8") if path.is_file() else f"# {dev.name}\n\n{_DEV_BEGIN} -->\n{_DEV_END}\n"
    return _with_block(text, _DEV_BEGIN, _DEV_END, _device_block(dev))


def _cross_cell(rows: list[dict]) -> str:
    """`12.3 ms · kernels fp16`: the fastest validated fastforks row, else the most telling state."""
    best = _fastest(rows)
    if best is None:
        return _state([r for r in rows if r["mode"] in _FAST_MODES]) if rows else DASH
    return f"{_ms_str(best['ms'])} ms · {_col_name(best['mode'], _devices.dtype_of(best))}"


def _other_block() -> str:
    """docs/benchmarks.md: the survey devices and, per task, the fastest mode per device at the standard input."""
    devs = _devices.shown()
    others = [d for d in devs if not d.reference]
    by_dev = {d.slug: _devices.rows(d) for d in devs}
    models = _models_by_id()

    def task_of(r: dict) -> str:
        return r.get("task") or models.get(r["ref"].split("@", 1)[0], ("",))[0]

    out = [f"{_OTHER_BEGIN} (tools/gen_docs.py, from docs/data/devices.toml and docs/data/speed*) -->", ""]
    out += ["## Other devices", ""]
    if not others:
        out += ["None measured yet.", _OTHER_END]
        return "\n".join(out)
    for d in others:
        rs = by_dev[d.slug]
        out.append(
            f"- [{d.name}]({d.page}) ({d.backend}): {len({r['ref'] for r in rs})} models, "
            f"{len(rs)} rows, measured {min(r['date'] for r in rs)} to {max(r['date'] for r in rs)}."
            if rs
            else f"- [{d.name}]({d.page}) ({d.backend}): no rows yet."
        )
    out += [
        "",
        "### Across devices",
        "",
        (
            "Each task at its standard input (the overview's). A cell is the fastest validated fastforks mode on that "
            "device (`portable` or `kernels`, time and dtype), or why there is none; a row needs a survey device "
            "measured at that input. Cells compare only rows of the same input and protocol "
            f"(`warm-median`: {_devices.PROTOCOLS['warm-median']}); no speed-up is derived across devices, as the "
            f"modes and dtypes differ. {DASH} = not measured at this input."
        ),
    ]
    tables = 0
    for task in registry.TASKS:
        size = _std_input(task)
        at: dict[str, dict[str, list[dict]]] = {}  # device -> model id -> its comparable rows at the standard input
        for slug, rs in by_dev.items():
            for r in rs:
                if task_of(r) == task and r["input"] == size and _devices.protocol_id(r) == "warm-median":
                    at.setdefault(slug, {}).setdefault(r["ref"], []).append(r)
        refs = sorted({ref for d in others for ref in at.get(d.slug, {})})
        if not refs:
            continue
        tables += 1
        body = [
            [_model_link(ref, models, ""), *(_cross_cell(at.get(d.slug, {}).get(ref, [])) for d in devs)]
            for ref in refs
        ]
        out += ["", f"#### {task.capitalize().replace('_', ' ')}, {size}", ""]
        out += _md_table(["model", *(d.name for d in devs)], body, keep=1)
    if not tables:
        out += [
            "",
            "No survey device has rows at the standard inputs yet; each device page lists what was measured there.",
        ]
    out.append(_OTHER_END)
    return "\n".join(out)


def _nav_problems() -> list[str]:
    """Survey pages missing from the mkdocs nav, and device pages without a shown registry entry.

    Hidden devices get no page, but their rows are still checked here (`_devices.rows` raises on a bad row).
    """
    nav = (ROOT / "mkdocs.yml").read_text(encoding="utf-8")
    slugs = {d.slug for d in _devices.shown() if not d.reference}
    hidden = {d.slug for d in _devices.devices() if d.hidden}
    for d in _devices.devices():
        if d.hidden:
            _devices.rows(d)
    out = [f"mkdocs.yml: nav lacks devices/{s}.md" for s in sorted(slugs) if f"devices/{s}.md" not in nav]
    out += [f"mkdocs.yml: nav lists hidden device devices/{s}.md" for s in sorted(hidden) if f"devices/{s}.md" in nav]
    pages = {p.stem for p in (ROOT / "docs" / "devices").glob("*.md")}
    out += [f"docs/devices/{s}.md: hidden in docs/data/devices.toml, remove the page" for s in sorted(pages & hidden)]
    return out + [f"docs/devices/{s}.md: not in docs/data/devices.toml" for s in sorted(pages - slugs - hidden)]


SIZES = ROOT / "src" / "fastforks" / "_core" / "sizes.json"
_GAIN_BEGIN, _GAIN_END = "<!-- gain:begin", "<!-- gain:end -->"


def _gain_block() -> str:
    """The README's speed-up sentence: kernels against portable, each model once at its task's standard input."""
    speed, gains = _speed_rows(), []
    for task in registry.TASKS:
        for _, v in registry.cards(task).values():
            rows = speed.get(v.id, [])
            at = {r["mode"]: r for r in rows if r["input"] == _at(rows, _std_input(task))}
            if {"portable", "kernels"} <= at.keys() and _comparison_compatible(at["portable"], at["kernels"]):
                gains.append(at["portable"]["ms"] / at["kernels"]["ms"])
    _, median, upper = statistics.quantiles(gains, n=4)
    return "\n".join(
        [
            f"{_GAIN_BEGIN} (tools/gen_docs.py, from docs/data/speed.jsonl) -->",
            f"  On an RTX 5060 Ti the median of {len(gains)} models is {median:.1f}x faster than portable, a quarter",
            f"  are {upper:.1f}x or more, the best {max(gains):.0f}x ([benchmarks](https://fastforks.dev/benchmarks)).",
            f"  {_GAIN_END}",
        ]
    )


_EXTRAS_BEGIN, _EXTRAS_END = "<!-- extras:begin", "<!-- extras:end -->"


def _extras_block() -> str:
    """The README's table of the models that need an extra, from the cards."""
    need: dict[str, list[str]] = {}
    for task in registry.TASKS:
        variants = registry.cards(task).values()
        for extra, n in sorted(Counter(e for card, _ in variants for e in card.extras).items()):
            count = f"{n} of {len(variants)}" if n < len(variants) else f"all {n}"
            need.setdefault(extra, []).append(f"{task.replace('_', ' ')} ({count})")
    rows = [f"| `[{extra}]` | {', '.join(tasks)} |" for extra, tasks in sorted(need.items())]
    return "\n".join(
        [
            f"{_EXTRAS_BEGIN} (tools/gen_docs.py, from the model cards) -->",
            "| Extra | Models that need it |",
            "| --- | --- |",
            *rows,
            _EXTRAS_END,
        ]
    )


_ENGINE_BEGIN, _ENGINE_END = "<!-- engine:begin", "<!-- engine:end -->"


def _engine_block() -> str:
    """Per task: the time of a kernels call over the time of the TensorRT engine (docs/export.md)."""
    speed = _speed_rows()
    tasks = {v.id: t for t in registry.TASKS for _, v in registry.cards(t).values()}
    ratios: dict[str, list[float]] = {}
    for (model_id, method, size), row in _compile_rows().items():
        ours = [r for r in speed.get(model_id, []) if r["mode"] == "kernels" and r["input"] == size]
        whole = method == "tensorrt" and "fails" not in row and not _backend_part(row)  # not one part of the model
        if whole and ours and model_id in tasks:
            ratios.setdefault(tasks[model_id], []).append(ours[-1]["ms"] / row["ms"])
    enough = 5  # pairs of a task
    rows = sorted((r for r in ratios.items() if len(r[1]) >= enough), key=lambda r: -statistics.median(r[1]))
    return "\n".join(
        [
            f"{_ENGINE_BEGIN} (tools/gen_docs.py, from docs/data/speed*.jsonl) -->",
            "| task | measured pairs | kernels call / TensorRT engine (median) |",
            "|---|---|---|",
            *(f"| {t.replace('_', ' ')} | {len(x)} | {statistics.median(x):.2f} |" for t, x in rows),
            _ENGINE_END,
        ]
    )


def _sizes_json() -> str:
    """`_core/sizes.json` with the GPU memory of the kernels at each model's standard input, from speed.jsonl."""
    speed, ours = _speed_rows(), {}
    for task in registry.TASKS:
        for _, v in registry.cards(task).values():
            rows = [r for r in speed.get(v.id, []) if r["mode"] == "kernels" and r.get("peak_reserved_mb")]
            at = _at(rows, _std_input(task))
            for r in rows:  # the newest is the last
                if r["input"] == at:
                    ours[v.ref] = [at, r["peak_alloc_mb"], r["peak_reserved_mb"]]
    old = json.loads(SIZES.read_text(encoding="utf-8"))
    return json.dumps({**old, "kernels": ours}, sort_keys=True, separators=(",", ":")) + "\n"


def _with_block(text: str, begin: str, end: str, block: str) -> str:
    head, rest = text.split(begin, 1)
    return head + block + rest.split(end, 1)[1]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--gaps", action="store_true", help="print the family x missing-item table and exit")
    args = ap.parse_args()
    check = args.check
    if args.gaps:
        rows = [g for t in registry.TASKS for g in _gaps(t)]
        cols = list(rows[0])
        print("| " + " | ".join(cols) + " |\n|" + "---|" * len(cols))
        print("\n".join("| " + " | ".join(r[c] for c in cols) + " |" for r in rows))
        return
    cold_rows = _cold_rows()
    bench, gpus = ROOT / "docs" / "benchmarks.md", ROOT / "docs" / "OTHER_GPUS.md"
    readme, export = ROOT / "README.md", ROOT / "docs" / "export.md"
    outputs = {
        readme: _with_block(
            _with_block(readme.read_text(encoding="utf-8"), _GAIN_BEGIN, _GAIN_END, _gain_block()),
            _EXTRAS_BEGIN,
            _EXTRAS_END,
            _extras_block(),
        ),
        SIZES: _sizes_json(),
        export: _with_block(export.read_text(encoding="utf-8"), _ENGINE_BEGIN, _ENGINE_END, _engine_block()),
        bench: _with_block(
            _with_block(
                _with_block(bench.read_text(encoding="utf-8"), _OTHER_BEGIN, _OTHER_END, _other_block()),
                _TABLE_BEGIN,
                _TABLE_END,
                _bench_block(),
            ),
            _COMPILE_BEGIN,
            _COMPILE_END,
            _compile_block(),
        ),
        OVERVIEW: overview(),
        gpus: _with_block(
            _with_block(gpus.read_text(encoding="utf-8"), _LIBS_BEGIN, _LIBS_END, _libs_block()),
            _CAPS_BEGIN,
            _CAPS_END,
            _caps_block(),
        ),
    }
    for dev in _devices.shown():
        if not dev.reference:
            outputs[ROOT / "docs" / dev.page] = device_page(dev)
    for task in registry.TASKS:
        outputs[ROOT / "docs" / "models" / f"{task}.md"] = render(task, cold_rows=cold_rows)
        outputs[ROOT / "src" / "fastforks" / task / "known_models.toml"] = known_models(task)
    stale = []
    for path, text in outputs.items():
        if not check:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text, encoding="utf-8")
        elif not path.is_file() or path.read_text(encoding="utf-8") != text:
            stale.append(str(path.relative_to(ROOT)))
    if stale:
        sys.exit(f"out of date (run tools/gen_docs.py): {', '.join(stale)}")
    if problems := _nav_problems():
        sys.exit("\n".join(problems))


if __name__ == "__main__":
    main()
