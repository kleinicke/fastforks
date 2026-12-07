# MLX coverage gaps (M1 Pro 16 GB)

Every ref whose model card declares an MLX port (`portable` or `kernels` dtypes) and that had no `ok` row in
`docs/data/speed/apple-m1-pro-mlx-16gb.jsonl` on 2026-11-23, before this pass. Built from the registry
(`registry.cards`) and the survey files. s2m2-m / l / xl were measured in the same session and are no longer gaps.

**Kinds**

- **no-family-row**: no ref of the family has an MLX row. One representative per family gives the first number.
- **size-sibling**: another ref of the family is measured, but this one differs in its parameters or weight size
  (another size, input resolution or head). It needs its own row before auto routing can use it.
- **checkpoint-sibling**: same parameters and weight size (within 2 %) as a measured ref, only different weights
  (dataset fine-tunes). Speed carries over from the named twin, so these were not measured.

**This pass** (column "this pass"): `speed_survey.py run --device apple-m1-pro-mlx-16gb --modes portable`, one job
at a time, offline (cached weights only), 150 s per job. Times are warm medians at the survey size, with goldens
checked. "open" means not measured in this pass; the reason is in the list below the table.

The auto routes from these rows are in `src/fastforks/_core/apple_mlx.json` (`tools/gen_auto_mode.py`). A row only
yields an `auto` entry where an MPS `ok` row exists to compare against.

| task | family | ref | kind | portable dtypes | weights MB | MPS ok rows | this pass |
|---|---|---|---|---|---|---|---|
| classification | AlexNet | `alexnet.tv_in1k` | no-family-row | float32/float16 | 233 | 3 | fp16 3 ms, fp32 4 ms |
| classification | CoAtNet | `coatnet_0_rw_224.sw_in1k` | no-family-row | float32 | 105 | 3 | fp32 11 ms |
| classification | CoAtNet | `coatnet_1_rw_224.sw_in1k` | no-family-row | float32 | 159 | 3 | fp32 20 ms |
| classification | CoAtNet | `coatnet_2_rw_224.sw_in12k_ft_in1k` | no-family-row | float32 | 282 | 3 | fp32 30 ms |
| classification | CoAtNet | `coatnet_nano_rw_224.sw_in1k` | no-family-row | float32 | 58 | 3 | fp32 9 ms |
| classification | CoAtNet | `coatnet_rmlp_1_rw2_224.sw_in12k_ft_in1k` | no-family-row | float32 | 159 | 3 | fp32 20 ms |
| classification | CoAtNet | `coatnet_rmlp_1_rw_224.sw_in1k` | no-family-row | float32 | 159 | 3 | fp32 19 ms |
| classification | CoAtNet | `coatnet_rmlp_2_rw_224.sw_in12k_ft_in1k` | no-family-row | float32 | 282 | 3 | fp32 30 ms |
| classification | CoAtNet | `coatnet_rmlp_2_rw_224.sw_in1k` | no-family-row | float32 | 282 | 3 | fp32 30 ms |
| classification | CoAtNet | `coatnet_rmlp_2_rw_384.sw_in12k_ft_in1k` | no-family-row | float32 | 282 | 3 | fp32 85 ms |
| classification | CoAtNet | `coatnet_rmlp_nano_rw_224.sw_in1k` | no-family-row | float32 | 58 | 3 | fp32 10 ms |
| classification | DaViT | `davit_base.msft_in1k` | no-family-row | float32/float16 | 336 | 3 | fp16 19 ms, fp32 23 ms |
| classification | DaViT | `davit_small.msft_in1k` | no-family-row | float32/float16 | 190 | 3 | fp16 14 ms, fp32 17 ms |
| classification | DaViT | `davit_tiny.msft_in1k` | no-family-row | float32/float16 | 108 | 3 | fp16 8 ms, fp32 10 ms |
| classification | DeiT | `deit_base_patch16_224.fb_in1k` | no-family-row | float32/float16 | 330 | 3 | fp16 14 ms, fp32 17 ms |
| classification | DenseNet | `densenet121.tv_in1k` | no-family-row | float32/float16 | 31 | 3 | fp16 10 ms, fp32 12 ms |
| classification | EVA-02 | `eva02_large_patch14_448.mim_m38m_ft_in22k_in1k` | no-family-row | float32/float16 | 1164 | 3 | fp16 199 ms, fp32 245 ms |
| classification | EfficientFormer | `efficientformer_l1.snap_dist_in1k` | no-family-row | float32/float16 | 47 | 3 | fp16 5 ms, fp32 6 ms |
| classification | EfficientFormer | `efficientformer_l3.snap_dist_in1k` | no-family-row | float32/float16 | 120 | 3 | fp16 9 ms, fp32 10 ms |
| classification | EfficientFormer | `efficientformer_l7.snap_dist_in1k` | no-family-row | float32/float16 | 314 | 3 | fp16 17 ms, fp32 19 ms |
| classification | EfficientFormerV2 | `efficientformerv2_l.snap_dist_in1k` | no-family-row | float32/float16 | 101 | 3 | fp16 12 ms, fp32 14 ms |
| classification | EfficientFormerV2 | `efficientformerv2_s0.snap_dist_in1k` | no-family-row | float32/float16 | 14 | 3 | fp16 4 ms, fp32 5 ms |
| classification | EfficientFormerV2 | `efficientformerv2_s1.snap_dist_in1k` | no-family-row | float32/float16 | 24 | 3 | fp16 6 ms, fp32 6 ms |
| classification | EfficientFormerV2 | `efficientformerv2_s2.snap_dist_in1k` | no-family-row | float32/float16 | 49 | 3 | fp16 9 ms, fp32 9 ms |
| classification | EfficientViT (MIT) | `efficientvit_b2.r288_in1k` | no-family-row | float32/float16 | 93 | 3 | fp16 10 ms, fp32 14 ms |
| classification | Falconsai NSFW ViT | `falconsai-nsfw-vit` | no-family-row | float32/float16 | 327 | 3 | fp16 14 ms, fp32 16 ms |
| classification | FastViT | `fastvit_sa24.apple_dist_in1k` | no-family-row | float32 | 83 | 3 | fp32 13 ms |
| classification | FastViT | `fastvit_t12.apple_dist_in1k` | no-family-row | float32 | 29 | 3 | fp32 7 ms |
| classification | FastViT | `fastvit_t8.apple_dist_in1k` | no-family-row | float32 | 16 | 3 | fp32 5 ms |
| classification | FocalNet | `focalnet_base_lrf.ms_in1k` | no-family-row | float32/float16 | 339 | 3 | fp16 23 ms, fp32 31 ms |
| classification | FocalNet | `focalnet_base_srf.ms_in1k` | no-family-row | float32/float16 | 336 | 3 | fp16 22 ms, fp32 28 ms |
| classification | FocalNet | `focalnet_small_lrf.ms_in1k` | no-family-row | float32/float16 | 192 | 3 | fp16 18 ms, fp32 21 ms |
| classification | FocalNet | `focalnet_small_srf.ms_in1k` | no-family-row | float32/float16 | 190 | 3 | fp16 17 ms, fp32 20 ms |
| classification | FocalNet | `focalnet_tiny_lrf.ms_in1k` | no-family-row | float32/float16 | 109 | 3 | fp16 10 ms, fp32 12 ms |
| classification | FocalNet | `focalnet_tiny_srf.ms_in1k` | no-family-row | float32/float16 | 108 | 3 | fp16 10 ms, fp32 11 ms |
| classification | HGNetV2 | `hgnetv2_b0.ssld_stage2_ft_in1k` | no-family-row | float32/float16 | 23 | 3 | fp16 3 ms, fp32 3 ms |
| classification | HGNetV2 | `hgnetv2_b1.ssld_stage2_ft_in1k` | no-family-row | float32/float16 | 24 | 3 | fp16 3 ms, fp32 4 ms |
| classification | HGNetV2 | `hgnetv2_b2.ssld_stage2_ft_in1k` | no-family-row | float32/float16 | 43 | 3 | fp16 5 ms, fp32 5 ms |
| classification | HGNetV2 | `hgnetv2_b3.ssld_stage2_ft_in1k` | no-family-row | float32/float16 | 62 | 3 | fp16 8 ms, fp32 7 ms |
| classification | HGNetV2 | `hgnetv2_b4.ssld_stage2_ft_in1k` | no-family-row | float32/float16 | 76 | 3 | fp16 6 ms, fp32 8 ms |
| classification | HGNetV2 | `hgnetv2_b5.ssld_stage2_ft_in1k` | no-family-row | float32/float16 | 151 | 3 | fp16 11 ms, fp32 13 ms |
| classification | HGNetV2 | `hgnetv2_b6.ssld_stage2_ft_in1k` | no-family-row | float32/float16 | 288 | 3 | fp16 22 ms, fp32 27 ms |
| classification | Inception-v3 | `inception_v3.tv_in1k` | no-family-row | float32/float16 | 104 | 3 | fp16 11 ms, fp32 13 ms |
| classification | MobileNetV4 | `mobilenetv4_conv_medium.e500_r256_in1k` | no-family-row | float32/float16 | 37 | 3 | fp16 5 ms, fp32 6 ms |
| classification | SHViT | `shvit_s1.in1k` | no-family-row | float32/float16 | 24 | 3 | fp16 4 ms, fp32 5 ms |
| classification | SHViT | `shvit_s2.in1k` | no-family-row | float32/float16 | 44 | 3 | fp16 5 ms, fp32 6 ms |
| classification | SHViT | `shvit_s3.in1k` | no-family-row | float32/float16 | 55 | 3 | fp16 6 ms, fp32 7 ms |
| classification | SHViT | `shvit_s4.in1k` | no-family-row | float32/float16 | 64 | 3 | fp16 8 ms, fp32 8 ms |
| classification | ShuffleNetV2 | `shufflenet_v2_x1_0.tv_in1k` | no-family-row | float32/float16 | 9 | 3 | fp16 3 ms, fp32 3 ms |
| classification | SigLIP (fine-tuned) | `vit_so400m_patch14_siglip_378.webli_ft_in1k` | no-family-row | float32/float16 | 1638 | 3 | open: 1638 MB weights, skipped (download and memory cost on the shared Mac) |
| classification | SqueezeNet | `squeezenet1_1.tv_in1k` | no-family-row | float32/float16 | 5 | 3 | fp16 2 ms, fp32 2 ms |
| classification | Swin Transformer | `swin_base_patch4_window7_224.ms_in22k_ft_in1k` | no-family-row | float32/float16 | 336 | 3 | fp16 19 ms, fp32 22 ms |
| classification | TinyViT | `tiny_vit_11m_224.dist_in22k_ft_in1k` | no-family-row | float32/float16 | 42 | 3 | fp16 5 ms, fp32 6 ms |
| classification | TinyViT | `tiny_vit_21m_224.dist_in22k_ft_in1k` | no-family-row | float32/float16 | 81 | 3 | fp16 7 ms, fp32 9 ms |
| classification | TinyViT | `tiny_vit_21m_384.dist_in22k_ft_in1k` | no-family-row | float32/float16 | 81 | 3 | fp16 15 ms, fp32 20 ms |
| classification | TinyViT | `tiny_vit_21m_512.dist_in22k_ft_in1k` | no-family-row | float32/float16 | 81 | 3 | fp16 27 ms, fp32 40 ms |
| classification | TinyViT | `tiny_vit_5m_224.dist_in22k_ft_in1k` | no-family-row | float32/float16 | 21 | 3 | fp16 5 ms, fp32 5 ms |
| classification | VGG | `vgg16.tv_in1k` | no-family-row | float32/float16 | 528 | 3 | fp16 14 ms, fp32 17 ms |
| classification | Vision Transformer | `vit_base_patch16_224.augreg2_in21k_ft_in1k` | no-family-row | float32/float16 | 330 | 3 | fp16 14 ms, fp32 17 ms |
| classification | WD Tagger v3 | `wd-convnext-tagger-v3` | no-family-row | float32 | 377 | 3 | fp32 55 ms |
| classification | WD Tagger v3 | `wd-eva02-large-tagger-v3` | no-family-row | float32 | 1202 | 3 | fp32 244 ms |
| classification | WD Tagger v3 | `wd-vit-large-tagger-v3` | no-family-row | float32 | 1202 | 3 | fp32 200 ms |
| classification | WD Tagger v3 | `wd-vit-tagger-v3` | no-family-row | float32 | 361 | 3 | fp32 54 ms |
| depth | DepthFM | `depthfm-v1` | no-family-row | float32/float16 | 3623 | 0 | fp16 failed, fp32 failed; open: earlier MLX rows fail, a 71 GB buffer at the survey size (MPS OOM too) |
| detection | D-FINE (HGNetV2, N / S / M / L / X) | `deim-l-coco` | size-sibling | float32/float16 | 120 | 3 | fp16 60 ms, fp32 74 ms |
| detection | D-FINE (HGNetV2, N / S / M / L / X) | `deim-m-coco` | size-sibling | float32/float16 | 75 | 3 | fp16 47 ms, fp32 58 ms |
| detection | D-FINE (HGNetV2, N / S / M / L / X) | `deim-n-coco` | size-sibling | float32/float16 | 15 | 3 | fp16 21 ms, fp32 23 ms |
| detection | D-FINE (HGNetV2, N / S / M / L / X) | `deim-s-coco` | size-sibling | float32/float16 | 40 | 3 | fp16 31 ms, fp32 36 ms |
| detection | D-FINE (HGNetV2, N / S / M / L / X) | `deim-x-coco` | size-sibling | float32/float16 | 241 | 3 | fp16 95 ms, fp32 120 ms |
| detection | D-FINE (HGNetV2, N / S / M / L / X) | `dfine-l-coco` | size-sibling | float32/float16 | 120 | 3 | fp16 60 ms, fp32 74 ms |
| detection | D-FINE (HGNetV2, N / S / M / L / X) | `dfine-m-coco` | size-sibling | float32/float16 | 75 | 3 | fp16 47 ms, fp32 58 ms |
| detection | D-FINE (HGNetV2, N / S / M / L / X) | `dfine-s-coco` | size-sibling | float32/float16 | 40 | 3 | fp16 30 ms, fp32 37 ms |
| detection | D-FINE (HGNetV2, N / S / M / L / X) | `dfine-x-coco` | size-sibling | float32/float16 | 240 | 3 | fp16 95 ms, fp32 120 ms |
| detection | DETR (ResNet-50 / ResNet-101) | `detr-r101-coco` | size-sibling | float32/float16 | 232 | 3 | fp16 144 ms, fp32 181 ms |
| detection | LW-DETR (ViT, tiny / small / medium / large / xlarge) | `lw-detr-large-coco` | size-sibling | float32/float16 | 179 | 3 | fp16 65 ms, fp32 71 ms |
| detection | LW-DETR (ViT, tiny / small / medium / large / xlarge) | `lw-detr-medium-coco` | size-sibling | float32/float16 | 108 | 3 | fp16 48 ms, fp32 47 ms |
| detection | LW-DETR (ViT, tiny / small / medium / large / xlarge) | `lw-detr-small-coco` | size-sibling | float32/float16 | 56 | 3 | fp16 34 ms, fp32 33 ms |
| detection | LW-DETR (ViT, tiny / small / medium / large / xlarge) | `lw-detr-xlarge-coco` | size-sibling | float32/float16 | 450 | 3 | fp16 117 ms, fp32 123 ms |
| detection | OWLv2 (open-vocabulary, CLIP B/16 and L/14) | `owlv2-l14` | size-sibling | float32/float16 | 1671 | 2 | open: 1671 MB weights, skipped (download and memory cost on the shared Mac) |
| detection | RF-DETR (N / S / M / L detection, Seg N to 2XL) | `rf-detr-l-coco` | size-sibling | float32 | 130 | 3 | fp32 56 ms |
| detection | RF-DETR (N / S / M / L detection, Seg N to 2XL) | `rf-detr-m-coco` | size-sibling | float32 | 386 | 3 | fp32 40 ms |
| detection | RF-DETR (N / S / M / L detection, Seg N to 2XL) | `rf-detr-s-coco` | size-sibling | float32 | 368 | 3 | fp32 33 ms |
| detection | RF-DETR (N / S / M / L detection, Seg N to 2XL) | `rf-detr-seg-2xl-coco` | size-sibling | float32 | 148 | 3 | fp32 186 ms |
| detection | RF-DETR (N / S / M / L detection, Seg N to 2XL) | `rf-detr-seg-l-coco` | size-sibling | float32 | 138 | 3 | fp32 65 ms |
| detection | RF-DETR (N / S / M / L detection, Seg N to 2XL) | `rf-detr-seg-m-coco` | size-sibling | float32 | 136 | 3 | fp32 52 ms |
| detection | RF-DETR (N / S / M / L detection, Seg N to 2XL) | `rf-detr-seg-n-coco` | size-sibling | float32 | 128 | 3 | fp32 28 ms |
| detection | RF-DETR (N / S / M / L detection, Seg N to 2XL) | `rf-detr-seg-s-coco` | size-sibling | float32 | 129 | 3 | fp32 39 ms |
| detection | RF-DETR (N / S / M / L detection, Seg N to 2XL) | `rf-detr-seg-xl-coco` | size-sibling | float32 | 146 | 3 | fp32 115 ms |
| detection | RT-DETRv2 (ResNet-vd, S / M / M* / L / X) | `rtdetrv2-l-coco` | size-sibling | float32/float16 | 165 | 3 | fp16 68 ms, fp32 89 ms |
| detection | RT-DETRv2 (ResNet-vd, S / M / M* / L / X) | `rtdetrv2-m-coco` | size-sibling | float32/float16 | 120 | 3 | fp16 50 ms, fp32 65 ms |
| detection | RT-DETRv2 (ResNet-vd, S / M / M* / L / X) | `rtdetrv2-ms-coco` | size-sibling | float32/float16 | 140 | 3 | fp16 57 ms, fp32 72 ms |
| detection | RT-DETRv2 (ResNet-vd, S / M / M* / L / X) | `rtdetrv2-x-coco` | size-sibling | float32/float16 | 293 | 3 | fp16 118 ms, fp32 139 ms |
| detection | RTMDet (CSPNeXt, tiny / S / M / L / X; nano and M person detectors) | `rtmdet-l-coco` | size-sibling | float32/float16 | 433 | 3 | fp16 75 ms, fp32 99 ms |
| detection | RTMDet (CSPNeXt, tiny / S / M / L / X; nano and M person detectors) | `rtmdet-m-coco` | size-sibling | float32/float16 | 214 | 3 | fp16 50 ms, fp32 60 ms |
| detection | RTMDet (CSPNeXt, tiny / S / M / L / X; nano and M person detectors) | `rtmdet-m-person` | size-sibling | float32/float16 | 94 | 3 | fp16 48 ms, fp32 60 ms |
| detection | RTMDet (CSPNeXt, tiny / S / M / L / X; nano and M person detectors) | `rtmdet-nano-person` | size-sibling | float32/float16 | 4 | 3 | fp16 9 ms, fp32 9 ms |
| detection | RTMDet (CSPNeXt, tiny / S / M / L / X; nano and M person detectors) | `rtmdet-s-coco` | size-sibling | float32/float16 | 87 | 3 | fp16 26 ms, fp32 34 ms |
| detection | RTMDet (CSPNeXt, tiny / S / M / L / X; nano and M person detectors) | `rtmdet-x-coco` | size-sibling | float32/float16 | 377 | 3 | fp16 126 ms, fp32 163 ms |
| detection | YOLOX (tiny / S / M / L / X) | `yolox-l` | size-sibling | float32/float16 | 414 | 3 | fp16 70 ms, fp32 93 ms |
| detection | YOLOX (tiny / S / M / L / X) | `yolox-m` | size-sibling | float32/float16 | 194 | 3 | fp16 45 ms, fp32 52 ms |
| detection | YOLOX (tiny / S / M / L / X) | `yolox-s` | size-sibling | float32/float16 | 69 | 3 | fp16 23 ms, fp32 29 ms |
| detection | YOLOX (tiny / S / M / L / X) | `yolox-x` | size-sibling | float32/float16 | 757 | 3 | fp16 121 ms, fp32 152 ms |
| detection | detectron2 Mask / Faster R-CNN (R50-FPN) | `faster-rcnn-r50-fpn-3x-coco` | size-sibling | float32/float16 | 160 | 3 | fp16 367 ms, fp32 410 ms (hand-written since: 126 / 156 ms, "Done: Mask / Faster R-CNN" below) |
| edges | Line art (informative-drawings) | `lineart-coarse` | checkpoint-sibling | float32/float16 | 16 | 3 | skip: checkpoint of `lineart` |
| features | C-RADIOv3 / v4 | `c-radio-v4-h` | size-sibling | float32/float16 | 2486 | 3 | open: 2486 MB weights, skipped (download and memory cost on the shared Mac) |
| features | C-RADIOv3 / v4 | `c-radio-v4-so400m` | size-sibling | float32/float16 | 1645 | 3 | open: 1645 MB weights, skipped (download and memory cost on the shared Mac) |
| features | CLIP | `clip-b16-laion2b` | size-sibling | float32/float16 | 329 | 3 | fp16 14 ms, fp32 16 ms |
| features | CLIP | `clip-h14-378-dfn5b` | size-sibling | float32/float16 | 2414 | 3 | open: 2414 MB weights, skipped (download and memory cost on the shared Mac) |
| features | CLIP | `clip-h14-dfn5b` | size-sibling | float32/float16 | 2411 | 3 | open: 2411 MB weights, skipped (download and memory cost on the shared Mac) |
| features | CLIP | `clip-h14-laion2b` | size-sibling | float32/float16 | 2411 | 3 | open: 2411 MB weights, skipped (download and memory cost on the shared Mac) |
| features | CLIP | `clip-l14-336-openai` | size-sibling | float32/float16 | 1161 | 3 | fp16 54 ms, fp32 63 ms |
| features | CLIP | `clip-l14-datacompxl` | size-sibling | float32/float16 | 1160 | 3 | fp16 55 ms, fp32 63 ms |
| features | CLIP | `clip-l14-dfn2b` | size-sibling | float32/float16 | 1160 | 3 | fp16 54 ms, fp32 63 ms |
| features | CLIP | `clip-l14-openai` | size-sibling | float32/float16 | 1631 | 3 | open: 1631 MB weights, skipped (download and memory cost on the shared Mac) |
| features | Perception Encoder | `pe-core-b16-224` | size-sibling | float32/float16 | 357 | 4 | fp16 23 ms, fp32 18 ms |
| features | Perception Encoder | `pe-core-g14-448` | size-sibling | float32/float16 | 7179 | 4 | open: 7179 MB weights, too big for 16 GB |
| features | Perception Encoder | `pe-core-s16-384` | size-sibling | float32/float16 | 91 | 4 | fp16 10 ms, fp32 8 ms |
| features | Perception Encoder | `pe-spatial-b16-512` | size-sibling | float32/float16 | 330 | 4 | fp16 22 ms, fp32 18 ms |
| features | Perception Encoder | `pe-spatial-g14-448` | size-sibling | float32/float16 | 7064 | 4 | open: 7064 MB weights, too big for 16 GB |
| features | Perception Encoder | `pe-spatial-l14-448` | size-sibling | float32/float16 | 1160 | 4 | fp16 80 ms, fp32 66 ms |
| features | Perception Encoder | `pe-spatial-s16-512` | size-sibling | float32/float16 | 84 | 4 | fp16 8 ms, fp32 7 ms |
| features | Perception Encoder | `pe-spatial-t16-512` | size-sibling | float32/float16 | 22 | 4 | fp16 4 ms, fp32 4 ms |
| features | SigLIP 2 | `siglip2-b16-512` | size-sibling | float32/float16 | 357 | 3 | fp16 15 ms, fp32 17 ms |
| features | SigLIP 2 | `siglip2-g16-256` | size-sibling | float32/float16 | 4437 | 3 | open: 4437 MB weights, skipped (download and memory cost on the shared Mac) |
| features | SigLIP 2 | `siglip2-g16-384` | size-sibling | float32/float16 | 4439 | 3 | open: 4439 MB weights, skipped (download and memory cost on the shared Mac) |
| features | SigLIP 2 | `siglip2-l16-256` | size-sibling | float32/float16 | 1205 | 3 | fp16 44 ms, fp32 52 ms |
| features | SigLIP 2 | `siglip2-l16-512` | size-sibling | float32/float16 | 1208 | 3 | fp16 45 ms, fp32 52 ms |
| features | SigLIP 2 | `siglip2-so400m14-224` | size-sibling | float32/float16 | 1632 | 3 | open: 1632 MB weights, skipped (download and memory cost on the shared Mac) |
| features | SigLIP 2 | `siglip2-so400m16-256` | size-sibling | float32/float16 | 1632 | 3 | open: 1632 MB weights, skipped (download and memory cost on the shared Mac) |
| features | SigLIP 2 | `siglip2-so400m16-512` | size-sibling | float32/float16 | 1636 | 3 | open: 1636 MB weights, skipped (download and memory cost on the shared Mac) |
| flow | FlowFormer Small | `flowformer-small-chairs` | no-family-row | float32/float16 | 24 | 0 | fp16 13.0 s, fp32 19.8 s (re-run 2026-11-23 after the memory-lean MLX port, peak about 1.9 GB, goldens pass) |
| flow | FlowFormer Small | `flowformer-small-sintel` | no-family-row | float32/float16 | 24 | 0 | fp16 13.0 s, fp32 19.8 s (memory-lean MLX port, peak about 1.9 GB, goldens pass) |
| flow | FlowFormer Small | `flowformer-small-things` | no-family-row | float32/float16 | 24 | 0 | fp16 13.0 s, fp32 19.9 s (memory-lean MLX port, peak about 1.9 GB, goldens pass) |
| flow | FlowSeek | `flowseek-t-things` | checkpoint-sibling | float32/float16 | 163 | 0 | skip: checkpoint of `flowseek-t` |
| flow | FlowSeek | `flowseek-t-things-notartan` | checkpoint-sibling | float32/float16 | 163 | 1 | skip: checkpoint of `flowseek-t` |
| flow | GMFlow | `gmflow-scale1-mixdata` | checkpoint-sibling | float32/float16 | 18 | 3 | skip: checkpoint of `gmflow-scale1-things` |
| flow | GMFlow | `gmflow-scale2-mixdata` | size-sibling | float32/float16 | 18 | 0 | fp16 8276 ms, fp32 12373 ms |
| flow | GMFlow | `gmflow-scale2-regrefine6-kitti` | size-sibling | float32/float16 | 28 | 0 | fp16 11260 ms; fp32 re-run 2026-11-23: ~16.7 s, golden pass (MPS runs out of memory in both dtypes, so auto takes MLX) |
| flow | GMFlow | `gmflow-scale2-regrefine6-mixdata` | size-sibling | float32/float16 | 28 | 0 | fp16 11199 ms; fp32 re-run 2026-11-23: ~16.7 s, golden pass (MPS runs out of memory in both dtypes, so auto takes MLX) |
| flow | GMFlow | `gmflow-scale2-regrefine6-sintelft` | size-sibling | float32/float16 | 28 | 0 | fp16 11340 ms; fp32 re-run 2026-11-23: ~16.7 s, golden pass (MPS runs out of memory in both dtypes, so auto takes MLX) |
| flow | GMFlow | `gmflow-scale2-regrefine6-things` | size-sibling | float32/float16 | 28 | 0 | fp16 11121 ms; fp32 re-run 2026-11-23: ~16.7 s, golden pass (MPS runs out of memory in both dtypes, so auto takes MLX) |
| flow | GMFlow | `gmflow-scale2-sintel` | size-sibling | float32/float16 | 18 | 0 | fp16 8283 ms, fp32 13073 ms |
| flow | GMFlow | `gmflow-scale2-things` | size-sibling | float32/float16 | 18 | 0 | fp16 8261 ms, fp32 13356 ms |
| flow | MEMFOF | `memfof-kitti` | size-sibling | float32/float16 | 289 | 2 | fp16 16.1 s, fp32 19.7 s (memory-lean MLX port, peak 3.7 / 4.1 GB, goldens pass) |
| flow | MEMFOF | `memfof-sintel` | size-sibling | float32/float16 | 289 | 0 | fp16 16.0 s, fp32 19.9 s (memory-lean MLX port, peak 3.6 / 4.0 GB, goldens pass) |
| flow | MEMFOF | `memfof-spring` | checkpoint-sibling | float32/float16 | 289 | 1 | skip: checkpoint of `memfof` |
| flow | MemFlow | `memflow-kitti` | size-sibling | float32/float16 | 24 | 1 | fp16 6988 ms, fp32 9851 ms |
| flow | MemFlow | `memflow-sintel` | size-sibling | float32/float16 | 24 | 1 | fp16 6990 ms, fp32 9860 ms |
| flow | NeuFlow v2 | `neuflow-v2-sintel` | checkpoint-sibling | float32 | 35 | 2 | skip: checkpoint of `neuflow-v2` |
| flow | NeuFlow v2 | `neuflow-v2-things` | checkpoint-sibling | float32 | 35 | 2 | skip: checkpoint of `neuflow-v2` |
| flow | RAFT | `raft-large-kitti` | checkpoint-sibling | float32/float16 | 20 | 3 | skip: checkpoint of `raft-large` |
| flow | RAFT | `raft-large-things` | checkpoint-sibling | float32/float16 | 20 | 3 | skip: checkpoint of `raft-large` |
| flow | RAFT | `raft-small` | size-sibling | float32/float16 | 4 | 3 | fp16 927 ms, fp32 1020 ms |
| flow | ReCoVEr | `recover-mn` | size-sibling | float32 | 56 | 3 | fp32 467 ms |
| flow | ReCoVEr | `recover-rn` | size-sibling | float32 | 75 | 3 | fp32 637 ms |
| flow | SEA-RAFT | `sea-raft-m-kitti` | checkpoint-sibling | float32/float16 | 75 | 3 | skip: checkpoint of `sea-raft-m` |
| flow | SEA-RAFT | `sea-raft-m-spring` | size-sibling | float32/float16 | 75 | 4 | fp16 298 ms, fp32 369 ms |
| flow | SEA-RAFT | `sea-raft-m-things` | checkpoint-sibling | float32/float16 | 75 | 4 | skip: checkpoint of `sea-raft-m` |
| flow | SEA-RAFT | `sea-raft-s` | size-sibling | float32/float16 | 34 | 4 | fp16 1069 ms, fp32 1584 ms |
| flow | SEA-RAFT | `sea-raft-s-kitti` | size-sibling | float32/float16 | 34 | 4 | fp16 1083 ms, fp32 1585 ms |
| flow | SEA-RAFT | `sea-raft-s-spring` | size-sibling | float32/float16 | 34 | 4 | fp16 198 ms, fp32 251 ms |
| flow | WAFT | `waft-a1-kitti` | checkpoint-sibling | float32/float16 | 245 | 2 | skip: checkpoint of `waft-a1` |
| flow | WAFT | `waft-a1-sintel` | checkpoint-sibling | float32/float16 | 245 | 2 | skip: checkpoint of `waft-a1` |
| interpolation | EMA-VFI | `ema-vfi` | size-sibling | float32/float16 | 252 | 3 | fp16 2255 ms, fp32 3362 ms |
| interpolation | EMA-VFI | `ema-vfi-small` | checkpoint-sibling | float32/float16 | 56 | 3 | skip: checkpoint of `ema-vfi-small-t` |
| interpolation | EMA-VFI | `ema-vfi-t` | size-sibling | float32/float16 | 252 | 3 | fp16 2222 ms, fp32 3305 ms |
| interpolation | GIMM-VFI | `gimm-vfi-r-p` | checkpoint-sibling | float32/float16 | 76 | 0 | skip: checkpoint of `gimm-vfi-r` |
| interpolation | RIFE | `rife-4.26` | checkpoint-sibling | float32/float16 | 23 | 3 | skip: checkpoint of `rife-4.25` |
| matching | LoFTR | `loftr-indoor` | size-sibling | float32 | 44 | 3 | fp32 1792 ms |
| matching | LoMa | `loma-b128` | size-sibling | float32/float16 | 122 | 0 | fp16 1085 ms, fp32 1546 ms |
| matching | LoMa | `loma-b64` | size-sibling | float32/float16 | 49 | 0 | fp16 828 ms, fp32 1228 ms |
| matching | LoMa | `loma-g` | size-sibling | float32/float16 | 1399 | 0 | open: 1399 MB weights, skipped (download and memory cost on the shared Mac) |
| matching | LoMa | `loma-l` | size-sibling | float32/float16 | 858 | 0 | fp16 2810 ms, fp32 3706 ms |
| matching | LoMa | `loma-r` | checkpoint-sibling | float32/float16 | 723 | 0 | skip: checkpoint of `loma-b` |
| matching | XFeat | `xfeat-lighterglue` | size-sibling | float32 | 16 | 2 | fp32 524 ms |
| matting | BiRefNet | `birefnet-lite` | size-sibling | float32/float16 | 169 | 3 | fp16 392 ms, fp32 640 ms |
| matting | BiRefNet | `rmbg-2.0` | size-sibling | float32/float16 | 844 | 2 | fp16 1050 ms, fp32 1643 ms |
| matting | IS-Net | `isnet` | checkpoint-sibling | float32/float16 | 168 | 3 | skip: checkpoint of `isnet-general-use` |
| matting | U²-Net | `u2net-human-seg` | checkpoint-sibling | float32/float16 | 168 | 3 | skip: checkpoint of `u2net` |
| matting | U²-Net | `u2netp` | size-sibling | float32/float16 | 4 | 3 | fp16 28 ms, fp32 35 ms |
| multiview | ReSplat | `resplat-small-dl3dv` | size-sibling | float32/float16 | 293 | 1 | fp16 2113 ms, fp32 2804 ms |
| ocr | PARSeq (scene text recognition) | `parseq-tiny` | size-sibling | float32/float16 | 23 | 2 | fp16 7 ms, fp32 8 ms |
| pose | HRNet | `hrnet-w32-384` | size-sibling | float32/float16 | 116 | 3 | fp16 237 ms, fp32 327 ms |
| pose | HRNet | `hrnet-w48` | size-sibling | float32/float16 | 257 | 3 | fp16 222 ms, fp32 285 ms |
| pose | HRNet | `hrnet-w48-384` | size-sibling | float32/float16 | 255 | 3 | fp16 449 ms, fp32 597 ms |
| pose | RTMO | `rtmo-l` | size-sibling | float32 | 171 | 3 | fp32 84 ms |
| pose | RTMO | `rtmo-m` | size-sibling | float32 | 86 | 3 | fp32 51 ms |
| pose | RTMO | `rtmo-s` | size-sibling | float32 | 38 | 3 | fp32 30 ms |
| pose | RTMPose | `dwpose-l` | size-sibling | float32/float16 | 128 | 4 | fp16 81 ms, fp32 105 ms |
| pose | RTMPose | `dwpose-l-384` | size-sibling | float32/float16 | 128 | 4 | fp16 165 ms, fp32 217 ms |
| pose | RTMPose | `dwpose-m` | size-sibling | float32/float16 | 69 | 4 | fp16 54 ms, fp32 70 ms |
| pose | RTMPose | `dwpose-s` | size-sibling | float32/float16 | 32 | 4 | fp16 34 ms, fp32 40 ms |
| pose | RTMPose | `dwpose-t` | size-sibling | float32/float16 | 21 | 4 | fp16 29 ms, fp32 39 ms |
| pose | RTMPose | `rtmpose-l` | size-sibling | float32/float16 | 106 | 4 | fp16 75 ms, fp32 98 ms |
| pose | RTMPose | `rtmpose-l-384` | size-sibling | float32/float16 | 106 | 4 | fp16 150 ms, fp32 205 ms |
| pose | RTMPose | `rtmpose-l-halpe26` | size-sibling | float32/float16 | 108 | 4 | fp16 75 ms, fp32 99 ms |
| pose | RTMPose | `rtmpose-l-halpe26-384` | size-sibling | float32/float16 | 108 | 4 | fp16 151 ms, fp32 205 ms |
| pose | RTMPose | `rtmpose-m` | size-sibling | float32/float16 | 52 | 4 | fp16 51 ms, fp32 64 ms |
| pose | RTMPose | `rtmpose-m-384` | size-sibling | float32/float16 | 53 | 4 | fp16 108 ms, fp32 142 ms |
| pose | RTMPose | `rtmpose-m-ap10k` | size-sibling | float32/float16 | 52 | 4 | fp16 65 ms, fp32 85 ms |
| pose | RTMPose | `rtmpose-m-face6` | size-sibling | float32/float16 | 65 | 4 | fp16 68 ms, fp32 88 ms |
| pose | RTMPose | `rtmpose-m-halpe26` | size-sibling | float32/float16 | 53 | 4 | fp16 51 ms, fp32 65 ms |
| pose | RTMPose | `rtmpose-m-halpe26-384` | size-sibling | float32/float16 | 54 | 4 | fp16 106 ms, fp32 143 ms |
| pose | RTMPose | `rtmpose-m-hand5` | size-sibling | float32/float16 | 53 | 4 | fp16 65 ms, fp32 85 ms |
| pose | RTMPose | `rtmpose-s` | size-sibling | float32/float16 | 21 | 4 | fp16 30 ms, fp32 34 ms |
| pose | RTMPose | `rtmpose-s-face6` | size-sibling | float32/float16 | 30 | 4 | fp16 40 ms, fp32 45 ms |
| pose | RTMPose | `rtmpose-s-halpe26` | size-sibling | float32/float16 | 22 | 4 | fp16 31 ms, fp32 41 ms |
| pose | RTMPose | `rtmpose-t-face6` | size-sibling | float32/float16 | 19 | 4 | fp16 33 ms, fp32 38 ms |
| pose | RTMPose | `rtmpose-t-halpe26` | size-sibling | float32/float16 | 13 | 4 | fp16 25 ms, fp32 34 ms |
| pose | RTMPose | `rtmpose-x-halpe26-384` | size-sibling | float32/float16 | 191 | 4 | fp16 257 ms, fp32 367 ms |
| pose | RTMPose | `rtmw-l` | size-sibling | float32/float16 | 219 | 4 | fp16 128 ms, fp32 157 ms |
| pose | RTMPose | `rtmw-l-384` | size-sibling | float32/float16 | 220 | 4 | fp16 280 ms, fp32 348 ms |
| pose | RTMPose | `rtmw-m` | size-sibling | float32/float16 | 124 | 4 | fp16 87 ms, fp32 110 ms |
| pose | RTMPose | `rtmw-x` | size-sibling | float32/float16 | 352 | 4 | fp16 236 ms, fp32 293 ms |
| pose | RTMPose | `rtmw-x-384` | size-sibling | float32/float16 | 353 | 4 | fp16 472 ms, fp32 613 ms |
| pose | RetinaFace | `retinaface-mobilenet0.25` | size-sibling | float32/float16 | 2 | 3 | fp16 20 ms, fp32 24 ms |
| pose | ViTPose / ViTPose++ | `vitpose-base` | size-sibling | float32/float16 | 343 | 4 | fp16 158 ms, fp32 178 ms |
| pose | ViTPose / ViTPose++ | `vitpose-plus-base` | size-sibling | float32/float16 | 478 | 4 | fp16 158 ms, fp32 179 ms |
| pose | ViTPose / ViTPose++ | `vitpose-plus-huge` | size-sibling | float32/float16 | 3431 | 4 | open: 3431 MB weights, skipped (download and memory cost on the shared Mac) |
| pose | ViTPose / ViTPose++ | `vitpose-plus-large` | size-sibling | float32/float16 | 1657 | 4 | open: 1657 MB weights, skipped (download and memory cost on the shared Mac) |
| pose | ViTPose / ViTPose++ | `vitpose-plus-small` | size-sibling | float32/float16 | 126 | 4 | fp16 72 ms, fp32 85 ms |
| pose | YuNet | `yunet-s` | size-sibling | float32/float16 | 1 | 3 | fp16 18 ms, fp32 22 ms |
| promptable_segmentation | EfficientViT-SAM | `efficientvit-sam-l1` | size-sibling | float32 | 182 | 2 | fp32 101 ms |
| promptable_segmentation | EfficientViT-SAM | `efficientvit-sam-l2` | size-sibling | float32 | 234 | 2 | fp32 120 ms |
| promptable_segmentation | EfficientViT-SAM | `efficientvit-sam-xl0` | size-sibling | float32 | 447 | 2 | fp32 268 ms |
| promptable_segmentation | EfficientViT-SAM | `efficientvit-sam-xl1` | size-sibling | float32 | 776 | 2 | fp32 435 ms |
| promptable_segmentation | HQ-SAM | `sam-hq-vit-h` | size-sibling | float32/float16 | 2452 | 3 | open: 2452 MB weights, skipped (download and memory cost on the shared Mac) |
| promptable_segmentation | HQ-SAM | `sam-hq-vit-l` | size-sibling | float32/float16 | 1197 | 3 | fp16 1051 ms, fp32 1350 ms |
| promptable_segmentation | Segment Anything (SAM) | `sam-vit-h` | size-sibling | float32/float16 | 2446 | 3 | open: 2446 MB weights, skipped (download and memory cost on the shared Mac) |
| promptable_segmentation | Segment Anything (SAM) | `sam-vit-l` | size-sibling | float32/float16 | 1192 | 3 | fp16 1010 ms, fp32 1282 ms |
| restoration | NAFNet | `nafnet-sidd` | size-sibling | float32/float16 | 443 | 3 | fp16 277 ms, fp32 457 ms |
| restoration | SwinIR | `swinir-m-x4` | size-sibling | float32/float16 | 65 | 3 | fp16 4339 ms, fp32 6887 ms |
| restoration | SwinIR | `swinir-m-x4-real` | size-sibling | float32/float16 | 64 | 3 | fp16 4668 ms, fp32 7297 ms |
| stereo | AANet | `aanet-plus-sceneflow` | size-sibling | float32/float16 | 33 | 4 | fp16 1367 ms, fp32 1898 ms |
| stereo | BridgeDepth | `bridgedepth-rvc-pretrain` | size-sibling | float32/float16 | 1373 | 4 | open: 1373 MB weights, skipped (download and memory cost on the shared Mac) |
| stereo | C-FoundationStereo | `fast-foundationstereo` | checkpoint-sibling | float32/float16 | 68 | 3 | skip: checkpoint of `c-fast-foundationstereo` |
| stereo | Cas-GwcNet | `cas-gwcnet-c-sceneflow` | size-sibling | float32/float16 | 121 | 3 | fp16 2934 ms, fp32 6066 ms |
| stereo | DLNR | `dlnr-middlebury` | checkpoint-sibling | float32/float16 | 219 | 3 | skip: checkpoint of `dlnr-sceneflow` |
| stereo | Fast-ACVNet | `fast-acvnet-kitti12` | checkpoint-sibling | float32 | 12 | 3 | skip: checkpoint of `fast-acvnet-generalization` |
| stereo | Fast-ACVNet | `fast-acvnet-kitti15` | checkpoint-sibling | float32 | 12 | 3 | skip: checkpoint of `fast-acvnet-generalization` |
| stereo | Fast-ACVNet | `fast-acvnet-plus-generalization` | size-sibling | float32 | 13 | 3 | fp32 601 ms |
| stereo | Fast-ACVNet | `fast-acvnet-plus-kitti12` | size-sibling | float32 | 13 | 3 | fp32 580 ms |
| stereo | Fast-ACVNet | `fast-acvnet-plus-kitti15` | size-sibling | float32 | 13 | 3 | fp32 583 ms |
| stereo | Fast-ACVNet | `fast-acvnet-plus-sceneflow` | size-sibling | float32 | 13 | 3 | fp32 583 ms |
| stereo | Fast-ACVNet | `fast-acvnet-sceneflow` | checkpoint-sibling | float32 | 12 | 3 | skip: checkpoint of `fast-acvnet-generalization` |
| stereo | GREAT-IGEV | `great-igev-eth3d` | checkpoint-sibling | float32/float16 | 56 | 2 | skip: checkpoint of `great-igev-sceneflow` |
| stereo | GREAT-IGEV | `great-igev-kitti` | checkpoint-sibling | float32/float16 | 56 | 3 | skip: checkpoint of `great-igev-sceneflow` |
| stereo | GREAT-IGEV | `great-igev-middlebury` | size-sibling | float32/float16 | 56 | 2 | re-run 2026-11-23: fp32 23063 ms, fp16 14680 ms, golden pass (MPS fp16 26930 ms, fp32 out of memory) |
| stereo | GwcNet | `gwcnet-g-sceneflow` | size-sibling | float32/float16 | 75 | 3 | fp16 2450 ms, fp32 3676 ms |
| stereo | HITNet | `hitnet-middlebury-d400` | size-sibling | float32/float16 | 7 | 3 | fp16 686 ms, fp32 1616 ms (cost volumes as Metal kernels) |
| stereo | IGEV++ | `igev-plusplus-eth3d` | checkpoint-sibling | float32/float16 | 56 | 4 | skip: checkpoint of `igev-plusplus-sceneflow` |
| stereo | IGEV++ | `igev-plusplus-kitti12` | checkpoint-sibling | float32/float16 | 56 | 4 | skip: checkpoint of `igev-plusplus-sceneflow` |
| stereo | IGEV++ | `igev-plusplus-kitti15` | checkpoint-sibling | float32/float16 | 56 | 4 | skip: checkpoint of `igev-plusplus-sceneflow` |
| stereo | IGEV++ | `igev-plusplus-middlebury` | checkpoint-sibling | float32/float16 | 56 | 4 | skip: checkpoint of `igev-plusplus-sceneflow` |
| stereo | IGEV-Stereo | `igev-stereo-eth3d` | checkpoint-sibling | float32/float16 | 48 | 4 | skip: checkpoint of `igev-stereo-sceneflow` |
| stereo | IGEV-Stereo | `igev-stereo-kitti12` | checkpoint-sibling | float32/float16 | 48 | 4 | skip: checkpoint of `igev-stereo-sceneflow` |
| stereo | IGEV-Stereo | `igev-stereo-kitti15` | checkpoint-sibling | float32/float16 | 48 | 4 | skip: checkpoint of `igev-stereo-sceneflow` |
| stereo | IGEV-Stereo | `igev-stereo-middlebury` | checkpoint-sibling | float32/float16 | 48 | 4 | skip: checkpoint of `igev-stereo-sceneflow` |
| stereo | LiteAnyStereo V2 | `las2-h` | size-sibling | float32/float16 | 45 | 4 | fp16 537 ms, fp32 888 ms |
| stereo | LiteAnyStereo V2 | `las2-l` | size-sibling | float32/float16 | 104 | 4 | fp16 355 ms, fp32 477 ms |
| stereo | LiteAnyStereo V2 | `las2-m` | size-sibling | float32/float16 | 40 | 4 | fp16 190 ms, fp32 252 ms |
| stereo | MonSter | `monster-mix-all` | checkpoint-sibling | float32/float16 | 1483 | 4 | skip: checkpoint of `monster-sceneflow` |
| stereo | RAFT-Stereo | `raft-stereo-eth3d` | checkpoint-sibling | float32/float16 | 43 | 4 | skip: checkpoint of `raft-stereo-middlebury` |
| stereo | Selective-IGEV | `selective-igev-eth3d-finetune` | checkpoint-sibling | float32/float16 | 51 | 4 | skip: checkpoint of `selective-igev-sceneflow` |
| stereo | Selective-IGEV | `selective-igev-eth3d-train` | checkpoint-sibling | float32/float16 | 51 | 4 | skip: checkpoint of `selective-igev-sceneflow` |
| stereo | Selective-IGEV | `selective-igev-kitti12` | checkpoint-sibling | float32/float16 | 51 | 4 | skip: checkpoint of `selective-igev-sceneflow` |
| stereo | Selective-IGEV | `selective-igev-kitti15` | checkpoint-sibling | float32/float16 | 51 | 4 | skip: checkpoint of `selective-igev-sceneflow` |
| stereo | Selective-IGEV | `selective-igev-middlebury-finetune` | checkpoint-sibling | float32/float16 | 51 | 4 | skip: checkpoint of `selective-igev-sceneflow` |
| stereo | Selective-IGEV | `selective-igev-middlebury-train` | checkpoint-sibling | float32/float16 | 51 | 4 | skip: checkpoint of `selective-igev-sceneflow` |
| stereo | WAFT-Stereo | `waft-stereo-b` | size-sibling | float32/float16 | 1075 | 1 | fp16 5040 ms, fp32 7982 ms |
| tracking | TAPIR | `bootstapir` | size-sibling | float32 | 209 | 3 | fp32 1881 ms |
| tracking | Track-On2 | `track-on-r` | checkpoint-sibling | float32/float16 | 199 | 2 | skip: checkpoint of `track-on2` |

## Summary

| kind | gaps | measured now | open | skipped |
|---|---|---|---|---|
| no-family-row | 67 | 62 | 5 | 0 |
| size-sibling | 162 | 139 | 23 | 0 |
| checkpoint-sibling | 43 | 0 | 0 | 43 |

All measured rows have status `ok`, and every golden checked passed. 356 rows were added to the MLX survey file.

**Open, by reason**

- **Weights of 1.3 GB or more** (19 refs): the so400m, H/14 and g/14 encoders (CLIP, SigLIP 2, C-RADIO, PE), the H-size SAMs,
  vitpose-plus-large/huge, owlv2-l14, loma-g and bridgedepth-rvc-pretrain. The shared 16 GB Mac swaps heavily, so they were
  skipped. pe-*-g14 (7 GB) do not fit at all.
- **Out of memory on both backends at the survey size** (4 refs): depthfm-v1 (asks for a 71 GB buffer) and the three
  flowformer-small checkpoints (Metal out of memory).
- **Hit the 150 s cap of this pass** (3 refs and 4 fp32 rows): memfof-kitti, memfof-sintel and great-igev-middlebury in
  both dtypes, and gmflow-scale2-regrefine6-* in fp32. Re-run 2026-11-23 on a quiet Mac: great-igev-middlebury and the
  gmflow fp32 rows now pass (goldens checked); memfof-kitti / -sintel still time out at 900 s (2x upsampled frames). The Mac was swapping 4 GB of 5 GB, so the timeouts were dropped
  from the survey file. They need a re-run with the default timeout on a quiet machine.

## Auto routes from this pass

`tools/gen_auto_mode.py` now has 121 `auto` entries, up from 105; none were lost. The new MLX auto routes are alexnet,
densenet121, squeezenet1_1, shufflenet_v2, ema-vfi-t, memflow-kitti/sintel, rtmdet-nano-person/s/m/l, sam-vit-l,
waft-stereo-b and yolox-s/l/x. Most of the newly measured refs give no route because their family has no MPS `ok` row
to compare against, or because MPS is faster.

**Policy gap**: s2m2-xl fp32 runs on MLX (13.0 s warm) but runs out of memory on MPS. With no MPS row to compare against,
gen_auto_mode emits no route, so `auto` never picks MLX for it, even though MLX works. A rule of "MLX when MPS has
no `ok` row" would fix this and the same case for other models.

## Unmeasured refs surveyed (2026-11-23)

66 MLX-capable refs had no MLX row (mostly sibling checkpoints and larger sizes). All surveyed, portable + kernels:
151 runs ok, 147 golden pass. Open:

- flowformer-small-sintel / -things: MLX out of memory at 1080x1920 (fp32 and fp16); MPS also OOM. Fixed since: see
  the next section.
- loma-g / loma-r: run fine on MLX, but no golden and no MPS row yet.

24 refs gained an `auto` MLX route, all siblings of nets already routed (igev-stereo, igev-plusplus, selective-igev,
great-igev, raft-stereo, waft-a1) plus sam-vit-h, vitpose-plus-huge, owlv2-l14, track-on-r, flowseek-t-notartan.

## Memory-lean MLX ports of MEMFOF scale 1 and FlowFormer Small (2026-11-23)

memfof-kitti / -sintel (frames doubled to 2160x3840, 32400 tokens at 1/16) and flowformer-small-* (32400 tokens at
1/8) built O(N^2) tensors: the all-pairs volumes (4.2 GB float32 each), GMA's attention matrix (4.2 GB), FlowFormer's
patch embeddings of all cost maps (8.5 GB) and its sub-sampled cost-encoder attention scores (8 GB). The MLX runners
(`_Mlx` in each `model.py`) now avoid all of them:

- `fastforks::corr_windows` (`_core/volume_ops.py`, Metal kernel in `kernels/graph_mlx/ops.py`): RAFT's windows from
  the pooled f2 pyramid, one SIMD group per (pixel, level), fp32 accumulation; no volume.
- GMA: above 1 GiB of float32 matrix, (q, k) instead of the matrix; the aggregation is one SDPA (MEMFOF's head size
  512 runs in query blocks, FlowFormer's 128 fused). MEMFOF fp16 at 2160x3840: keeping the fp16 matrix was 15 s and
  4.6 GB peak, against 17 s and 2.9 GB recomputed.
- FlowFormer: deferred volume, cost maps made, embedded and projected 512 at a time; fused cost-encoder attention.

Survey at 1080x1920 (warm median, peak footprint): memfof-kitti fp16 16.1 s / 3652 MB, fp32 19.7 s / 4087 MB;
memfof-sintel 16.0 s / 3643 MB, 19.9 s / 3959 MB; flowformer-small-sintel / -things / -chairs fp16 13.0 s / about
1.9 GB, fp32 19.8 s / about 1.9 GB. All goldens pass. MPS has no `ok` row for these at 1080x1920 (out of memory), so
no `auto` route follows (the policy gap above). memfof / memfof-spring (scale 0) use the windows kernel too: peak
2380 -> 1986 MB fp16 and 2980 -> 2293 MB fp32, time +1 % fp16 and +4-6 % fp32, goldens pass.

## Float16 MLX: families that stay float32 (2026-11-23)

- **efficientvit-sam (hand-written port, re-checked 2026-12-08)**: all five goldens pass in float16 (worst error /
  limit 0.86, l0 pred_masks) with every 1x1 convolution to 1024 channels or more, grouped ones too, in float32; l0
  42 ms against 54 ms float32. Without that, l0 and xl1 fail. Still not declared: `auto` would take it, and on five
  real photos with three points each the best mask of l1 / l2 / l0 agrees with float32 only down to IoU 0.67 / 0.75 /
  0.85 (float32 with +-1 level input noise: 0.94 or more; xl0 / xl1 0.99). The findings below are of the old replay.
- **efficientvit-sam (l0 .. xl1)**: not declared; no single op found that brings all five within limits (2026-11-24). Three causes of the
  gross float16 errors are fixed in the code: the LiteMLA linear attention's sums over H * W overflow float16 (now a
  `to_float32` island, back to the run dtype after it); `fast.tensor_eps` turns each 1e-15 epsilon into a tensor
  constant, which GraphNet casts to float16 = 0, so 0 / 0 wherever a ReLU'd query is all zero (the twin of an MLX
  runner keeps the Python float); and the final `LayerNorm2d` (mean and variance over 256 channels) ran in float16
  on the replay, where PyTorch runs it in float32 (xl0 pred_masks mean |diff| 0.022 of the golden's median, 0.0044
  with the norm in float32, limit 0.0081; xl1 0.037 -> 0.0051, limit 0.0052). With these, every output of every
  variant is within about 0.5-1.4x of its limit, and which single-scalar score crosses it changes with each further
  float32 island (worst error / limit per variant, `ok` = golden passes):

  | float16 replay plus | l0 | l1 | l2 | xl0 | xl1 |
  |---|---|---|---|---|---|
  | nothing | 1.04 iou | ok (0.99) | ok | ok | 1.38 iou |
  | 1x1 convs from >= 1024 channels in float32 (as `fast.wide_points` on CUDA) | ok | 1.13 box iou | ok | ok | 1.14 iou |
  | 1x1 convs from >= 256 channels in float32 | ok | 1.10 box iou | ok | ok | 1.03 iou |
  | all ungrouped 1x1 convs in float32 | ok | 1.00 box iou (over) | ok | ok | 1.03 iou |
  | Winograd 3x3 convs in float32 (`half_wino_f32`) | 1.27 iou p99 | 1.05 box iou | - | - | 1.15 iou |
  | Winograd 3x3 + 1x1 from >= 256 in float32 | ok | 1.20 box iou | - | - | 1.06 iou |

  No row passes all five, and the family has one card. The limits were set on CUDA float16 (float32 accumulation in
  cuDNN) with little headroom; what is left on MLX looks like the rounding of float16 activations through the whole
  trunk rather than one operation. Also without effect: the neck's bicubic upsampling in float32. Not isolated: the depthwise and the
  non-Winograd 3x3 convs (the switch tried for them did not reach them). Float16 would need either wider
  limits for this family or a float32 last stage, which gives up the speed. MLX float32 is unchanged (l0 pred_masks
  6e-06 of the median). MPS float16 is not declared either.
- **ben2**: fixed and declared (2026-11-24). MLX float32 failed its golden (`test_mlx[ben2@1]`: alpha mean |diff|
  0.1009; MPS passed) since the instance norm became a channels-last op (6ba44738): `mlx_band.band_tail` takes every
  such op for row-local, so the last block (nearest 2x, conv, InstanceNorm, GELU, output conv at 1024x1024, 512 MB a
  map) ran per row band with each band's own statistics. The 2026-11-19 row was a real pass (older code; its
  golden_mean 0.0 is rounding). An instance norm now ends the banded chain. Survey at 1080x1920: float32 1524 ms /
  4658 MB (golden 0.0), float16 850 ms / 2863 MB (golden mean 1e-05, limit 2.4e-05); float16 is the MLX default.

## MLX float16 for the geometry families (2026-11-23)

MLX float16 added (golden pass, no slower than MLX float32, peak footprint no higher beyond run-to-run noise), warm
median ms / peak MB on M1 Pro from the survey rows, fp16 vs fp32:

- recover-cx / -mn / -rn: 758 / 1297 vs 1064 / 1713, 316 / 1181 vs 471 / 1240, 429 / 1224 vs 624 / 1430. The delta
  flow, the accumulated flow and the upsampling mask stay float32.
- cfnet-sceneflow: 3178 / 3669 vs 4485 / 4664. The cost volumes and the disparity regression stay float32
  (`_core/mlx_cast.float32_call`: float32 inputs and weights in the MLX export).
- romav2, portable: 6078 / 2849 vs 6727 / 4449. Kernels: 3633 / 3120 vs 3669 / 3170. The DPT convs run in float16;
  the matcher and the refiners stay float32. This is an MLX-engine-only fix, so MPS stays float32.
- neuflow-v2 / -sintel / -things: 949 / 9200 vs 951 / 9257, 952 / 9201 vs 1021 / 9268, 946 / 9170 vs 975 / 9255.
  The backbone and the two s8 merge convs stay float32 (`float32_call`). With everything else in half, the golden
  failed at mean 0.0024 vs the 0.0014 tolerance. No single float32 island passed (backbone 0.0018, merges 0.0018,
  cross-attention / refinement / upsampling 0.0023-0.0024). Backbone plus merges together: mean 0.0007. The gain is
  small since the float32 backbone is most of the time.
- loftr-indoor / -outdoor: 1549 / 3675 vs 1806 / 4296, 1526 / 3703 vs 1788 / 4095. Plain float16 passed the golden
  but was slower (2354 vs 1792 ms): portable float16 keeps ragged 3x3 convs out of MLX's Winograd, so the ResNet-FPN's
  196-channel convs ran on the GEMM path (backbone 854 vs 509 ms). `half_wino_pad=True` (new `mlx_wrap.port` option)
  pads them into Winograd as float32 does. The golden error is the same either way (outdoor mean 0.0023 vs the
  0.0025 tolerance, indoor 0.0018). Fine matching runs in PyTorch on the CPU (about 1 s of the call).
- disk-lightglue: 786 / 2058 vs 886 / 2182 (float32 was 1178 / 2333 before the split head). The U-Net stays float32
  up to the heatmap; the last 5x5 conv (80 -> 129 at full resolution, most of the arithmetic) is split into a
  float32 1-channel heatmap conv and a 128-channel descriptor conv in the run dtype, which also drops the GEMM's
  padding of 129 outputs to 192 in float32. The whole U-Net in half failed (recall 0.9917, agree 0.9879, mean
  0.0092 vs 0.9971 / 0.9913 / 0.0052): it shifts integer-grid keypoint maxima, as CUDA's fp16 kernels path does.
- aliked-lightglue: 455 / 2407 vs 448 / 2407, the same arithmetic: all of ALIKED's convs are float32 islands (in
  half: recall 0.9963, agree 0.9903, also with only the score head in float32), so float16 is float32 here within
  run-to-run noise. Declared because the card's dtype list is per family and DISK gains.
- fast-acvnet (base, sceneflow / kitti12 / kitti15 / generalization): 459 / 1934 vs 523 / 1931, 457 / 1808 vs
  521 / 1939, 455 / 1831 vs 506 / 1933, 475 / 1918 vs 505 / 1935. Plus: 540 / 1813 vs 584 / 1928, 564 / 1814 vs
  582 / 1955, 562 / 1810 vs 580 / 1928, 541 / 1812 vs 587 / 1928. Everything before the top-k (features,
  correlation, attention hourglass) is a float32 island, the stages after it run in half. With those in half,
  fast-acvnet-plus-sceneflow failed (mean 0.0753, p99 0.155 vs 0.02 / 0.25: a quarter-resolution top-k flip) and
  float16 was slower (549 vs 487 ms).

Engine changes behind these (MLX only):

- `to_float32` of a parameter (`float32_call`) is the parameter itself, stored in float32: a float32 replay sees a
  plain parameter again (batch norms fold into their convs, siblings merge), a half replay folds the batch norms in
  float32 and keeps no half-rounded copy. Before, `float32_call` stages lost the batch-norm fold in both dtypes:
  float32 cfnet-sceneflow 4683 -> 4485 ms, neuflow-v2 1072 -> 951 ms, fast-acvnet with the islands 600-750 ->
  505-590 ms.
- A half replay with `float32_call` stages counts the activations downstream of them at 4 bytes when it paces its
  checkpoints. Counted at 2, the segments were twice as long: aliked-lightglue float16 393 ms / 2722 MB (float32
  446 / 2407), disk-lightglue 776 / 2492 (884 / 2188), fast-acvnet about 130 MB above float32.

No MLX float16, because the golden fails (tolerances unchanged):

- xfeat / xfeat-lighterglue: recall 0.9983 vs 0.999. It was also no faster (158 vs 164 ms, 521 vs 524 ms): the
  network is about a third of the call (64 of 190 ms profiled), the rest is CPU-side, and the float32 islands a fix
  needs would take the small gain away.

## Where MLX trails MPS: the next optimization queue (2026-11-24)

From the two M1 Pro survey files (best passing row per ref and backend, warm ms): 541 refs have both, geomean MLX/MPS
0.895, and 176 run more than 5% slower on MLX. `matting/matanyone` has had an MLX port since 2026-11-24; the two local TotalSegmentator
refs were surveyed on MLX on 2026-11-25 ("Done: TotalSegmentator" below). Rows the running agents are re-measuring (ben2, EfficientViT-SAM, the Conv3d and
fp16 re-surveys) may already be better than below.

Work them one family at a time, at most two or three GPU agents at once (they share `gpu.sh`). Each: profile the
MLX graph (`FF_MLX_PROFILE=1`, the per-op timing of `mlx_graph`), fix the slowest ops in the translator or a
family `mlx.py`, re-survey the family's refs, regenerate `apple_mlx.json`.

| MLX/MPS | refs | lead |
|---|---|---|
| 2.1, 1.6 (were 4.2, 3.1) | hitnet-eth3d, hitnet-middlebury-d400 | cost volumes and warp SADs are Metal kernels now (289 / 686 ms fp16, faster than MPS portable, behind MPS kernels 136 / 440 ms). Left: 32-channel 3x3 convs are 1.4x slower than MPSGraph, and activations after the 1x1, 4x4 stride-2 and residual convs are not fused; `conv_mlx` gave no steady gain, so no kernels mode |
| 0.72, 0.76 (were 3.9, 2.9) | xfeat, xfeat-lighterglue | done, both auto-routed to MLX: hand-written network, keypoint selection and matchers in MLX operations ("Done: XFeat" below) |
| 0.75, 0.71, 0.75 (were 2.9, 2.2, 1.5) | restormer-derain/sidd/deblur | done, see "Restormer and RealPLKSR on MLX" below: 737 / 794 / 737 ms fp16, 3.7-4.0 s first call, peak below MPS |
| 0.78, 0.84 (were 2.7, 1.7) | aanet-sceneflow, aanet-plus | done, both auto-routed to MLX: hand-written network, grouped offset convolutions split per group ("Done: AANet and CoEx" below) |
| 0.89 (was 2.5) | coex-sceneflow | done, auto-routed to MLX: hand-written network, a quarter of the MPS peak ("Done: AANet and CoEx" below) |
| 0.79, 0.74 (were 2.5, 1.7) | rife-4.25-lite, rife-4.25 | done, all three RIFE refs auto-routed to MLX: hand-written network, the warps and resizes as Metal kernels ("Done: RIFE 4.25 and EMA-VFI" below) |
| 0.63, 0.67 (were 2.2) | loftr-indoor/outdoor | done, both auto-routed to MLX: hand-written matcher, fine matching on the GPU, window attention and layer norm as Metal kernels ("Done: LoFTR" below) |
| 0.49 (was 2.2) | aliked-lightglue | done, auto-routed to MLX: ALIKED in MLX operations without the full-resolution descriptor map, `MlxLightGlue` ("Done: the LightGlue family" below) |
| 2.2, 1.8, 1.7 | efficientvit-sam-l0/xl1/xl0 | the ben2/EfficientViT-SAM agent is on it |
| 0.71, 0.66 (were 2.0, 1.9) | mask-rcnn, faster-rcnn r50-fpn | done, both auto-routed to MLX: hand-written network, RoIAlign as one Metal kernel over all levels ("Done: Mask / Faster R-CNN" below) |
| 0.94 (was 1.8) | realplksr-nomoswebphoto-x4 | kernels fp16 1029 ms vs MPS 1092, but 1919 MB against 1368 MB; portable fp16 is the lean mode (1529 ms, 1198 MB). Left: the 862 MB active peak of the Winograd convs, group norm (3 ms x 28) |
| 0.76, 0.65 (were 1.7) | dlnr-sceneflow, raft-stereo-middlebury | done, all five refs of the two families auto-routed to MLX: hand-written networks, first calls 1.7 / 2.7 s ("Done: DLNR and RAFT-Stereo" below) |
| 0.83 (was 1.7) | ema-vfi-small-t | done, all four EMA-VFI refs auto-routed to MLX: hand-written network, 0.47 s first call ("Done: RIFE 4.25 and EMA-VFI" below) |
| 0.78, 0.34, 0.65, 0.67 (were 1.6, 1.6, 1.4, 1.6) | lineart, anyline, segnext-mscan-b/l | done, all seven refs of the three families auto-routed to MLX: hand-written networks, 0.07-0.22 s first calls ("Done: line art, AnyLine and SegNeXt" below) |
| 0.80, 0.70, 0.70 (were 1.5-1.6) | sapiens-seg-0.3b, oneformer-swinl, gmflow-scale1 | done: all auto-routed to MLX; oneformer and mask2former share a hand-written network (0.9 s first call), gmflow-scale2* and sapiens-seg-1b re-surveyed ("Done: Sapiens, OneFormer, GMFlow" below) |
| 0.87, 0.95 (were 1.47, 1.42) | totalsegmentator-total, -total-3mm | `total` done, auto-routed to MLX fp16 (20.0 s vs 23.1 s); 3mm faster warm but its 2.3 s first call misses the rule ("Done: TotalSegmentator" below) |

Also: the other TotalSegmentator refs (total-6mm and the v3 tasks) have no local weights or goldens, so no MLX
row; they share `volume/mlx_net.py` once surveyed.

## Restormer and RealPLKSR on MLX (2026-11-24)

M1 Pro, 512 x 512, warm median, first call, peak process footprint; best row per backend. All MLX goldens pass.

| ref | MPS best | MLX before | MLX now | MLX/MPS |
|---|---|---|---|---|
| restormer-deblur | 989 ms, 1.10 s, 3651 MB | 1467 ms, 4.9 s, 1317 MB | fp16 737 ms, 3.66 s, 2046 MB | 0.75 |
| restormer-derain | 988 ms, 1.10 s, 3653 MB | 2815 ms, 17.1 s, 2668 MB | fp16 737 ms, 4.03 s, 2048 MB | 0.75 |
| restormer-sidd | 1112 ms, 1.24 s, 3675 MB | 2427 ms, 17.8 s, 2672 MB | fp16 794 ms, 3.66 s, 2137 MB | 0.71 |
| realplksr-nomoswebphoto-x4 | 1092 ms, 1.30 s, 1368 MB | portable fp16 1991 ms, 9.7 s, 953 MB | kernels fp16 1029 ms, 2.85 s, 1919 MB | 0.94 |

Other rows now: Restormer float32 1545 / 1548 / 1567 ms (2654 / 2658 / 2632 MB); RealPLKSR portable fp16 1529 ms,
3.00 s, 1198 MB; portable fp32 2230 ms, 1850 MB; kernels fp32 (runs as portable) 2131 ms, 2070 MB.

Restormer (`restoration/models/restormer/mlx_ops.py`):

- The transposed attention's `q @ k^T` over `H * W` tokens is one Metal kernel (`graph_mlx.ops.token_gram`), and the
  gated depthwise feed-forward (depthwise 3x3, chunk, GELU, multiply) another (`dw_gate`): both read the
  channels-last data, so nothing is copied.
- The MLX buffer cache limit is 1024 MB: the transients are larger than the default 128 MB, so every one was a fresh
  zero-filled allocation. Deblur fp16: 1062 ms at the default, 858 at 512 MB, 732 at 1024 MB, 699 at 2048 MB. The
  cache is resident memory, which is why the footprint went up (1317 to 2046 MB for deblur) while staying below MPS.
- First call 3.7-4.0 s, of which `torch.export` is 2.56 s and the translation 0.26 s: nothing cheap is left there.
- Left: the 1x1 convs are about 435 of 1001 ms in the eager profile. A 1x1 conv as `mx.matmul` on the channels-last
  data is 20-25% faster than `mx.conv2d` (96 to 512 channels at 512 x 512: 6.44 vs 8.43 ms; 96 to 288: 4.17 vs 5.32;
  256 to 96: 4.29 vs 5.11). Done since as a translator rule: see "1x1 convs as a GEMM" below (deblur fp16 726 to
  599 ms).

RealPLKSR (`restoration/models/realplksr/mlx_ops.py`):

- The 17 x 17 conv of 16 channels as row GEMMs: 15.2 ms against `mx.conv2d`'s 26.3 ms in float16 (20.5 vs 31.2 ms
  float32), 16.8 ms inside the network; 28 of them. Computed in bands of output rows (64 MB of row products, 3 bands
  at 512 x 512): same speed, 220 MB less peak.
- Not adopted: `conv_mlx.direct` on the 17 x 17 kernel, 26.5 ms at its best block size, no faster than `mx.conv2d`.
- Mish as one Metal kernel (`graph_mlx.ops.mish`, `tanh(log1p(e)) = (e^2 + 2e) / (e^2 + 2e + 2)`): 1.2 ms against
  3.1 ms for the compiled chain on float16 [1, 512, 512, 128], 28 times.
- A kernels mode on MLX (`conv_mlx`, the Winograd 3x3 convs, float16 only), with a 1024 MB buffer cache: 1582 ms at
  the default 128 MB, 1162 at 512 MB, 1126 at 768 MB, 1023 at 1024 MB, 945 at 2048 MB. Portable keeps the default
  cache (1526 ms, 1192 MB; 1395 ms and 1390 MB at 1024 MB).
- MPS's time and MPS's peak are not both reachable. Kernels fp16, PLK band MB / cache MB (/ chunk MB) to warm ms and
  footprint MB: 0 / 1024: 1022, 1896; 64 / 1024: 1030, 1917; 64 / 512: 1162, 1790; 32 / 512: 1317, 1711;
  32 / 384: 1307, 1577; 32 / 256: 1397, 1486; 16 / 256: 1591, 1356; 32 / 384 / 128: 1355, 1559;
  32 / 256 / 128: 1484, 1496; 32 / 512 / 512: 1235, 1751. The warm active MLX peak is 862 MB (789 MB with
  `FF_BAND_MB=48` and a 64 MB chunk, at 1078 ms), so the footprint is the base, that peak and the cache.
- Left: lower the active peak of the Winograd convs at 4x-upsampled width (re-swept 2026-11-25 with smaller PLK bands
  and graph chunks, nothing on both axes: "Done: MLX memory peaks" below), group norm (about 3 ms x 28). The
  1x1-as-GEMM rule is off for the kernels port (`gemm1x1=False`): its float16 golden sits on its limit (p99 0.00180
  of 0.0018) and the GEMM's differently rounded result lands at 0.00181, for 1034 to 991 ms.

## TAPIR / BootsTAPIR float16 on MLX (2026-11-23): not declared

Resolved (2026-11-29): the hand-written MLX network (`tracking/models/tapir/mlx_net.py`) declares float16 for both
refs. tapir@1 keeps its whole ResNet (stem, four groups, instance-norm parameters), the cost volume and the mixer's
residual stream in float32 (float16 convolutions are no faster on this GPU): golden tracks mean 0.0011 of 0.0075
(stem and group 0 only: 0.0073, no margin; two groups: 0.0044). bootstapir@1 keeps the stem and group 0 in float32 and
runs the extra convs in float16 (golden 0.0024 of 0.0079; a float32 backbone there costs 20 % time and 2x the peak).
The analysis below is the graph port's history.

The tracking fp16 pass (tapnext, cotracker, locotrack gained MLX float16) left the `tapir` card at MLX float32: one
card holds both variants, and tapir@1 misses its golden in every mixed-precision variant tried, while bootstapir@1
passes all of them (tracks mean ~0.0027-0.0034, p99 ~0.012-0.017, visibility mean <= 0.0001). Tolerances: tracks
mean 0.0075 / p99 0.027, visibility mean 0.0011 / p99 0.0063. MPS fp16 (autocast) passes for both (tapir mean 0.0039).

| tapir@1 MLX fp16 variant | tracks mean / p99 | visibility mean / p99 |
|---|---|---|
| fp32 queries, coordinates, logits, unit features, mixer residual stream, cost volume | 0.0086 / 0.061 | 0.0030 / 0.022 |
| + backbone input fp32, or + hid convs fp32 | unchanged | unchanged |
| + whole PIPs mixer fp32 | 0.0091 / 0.058 | 0.0031 / 0.023 |
| + antialiased resize in fp32 | 0.0066 / 0.032 | 0.0007 / 0.004 |
| + video entering as fp32 too | 0.0067 / 0.025 | 0.0022 / 0.011 |
| + MLX half Winograd 3x3 convs in fp32 (`half_wino_f32`) | 0.0038 / 0.022 | 0.0014 / 0.007 |
| + Winograd fp32 and fp32 resize | 0.0047 / 0.039 | 0.0020 / 0.013 |
| + Winograd fp32 and fp32 ResNet residual stream | 0.0051 / 0.032 | 0.0022 / 0.015 |
| + all three | 0.0034 / 0.017 | 0.0017 / 0.009 |

The error does not fall monotonically with more fp32: a few ambiguous tracks flip between candidate positions (and
their visibility flips with them), so each variant misses a different limit. Everything was reverted; tapir keeps
the fp32 port. Revisit with a tighter fp16 backbone (direct instead of Winograd convs throughout, fp32 instance-norm
outputs) or a golden with fewer ambiguous query points.

### Where the tapir@1 budget goes (2026-11-23, second pass): the fp16 weights

A second pass asked which op breaks the golden. No single op does. Two measurements on the M1 Pro (480 x 854 call
for time and peak; the golden clip for the errors; limits as above):

Weights rounded to fp16 with all arithmetic in fp32 (CPU, PyTorch; nothing else differs from the reference):

| tapir@1 weights rounded to fp16 | tracks mean / p99 | visibility mean / p99 |
|---|---|---|
| all | 0.00123 / 0.00848 | 0.00098 / 0.00466 |
| ResNet `initial_conv` only | | 0.00044 |
| ResNet stage 1 only | | 0.00041 |
| ResNet stage 2 / 3 / 4 only | | 0.00009 / 0.00005 / 0.00001 |
| whole ResNet | | 0.00100 |
| cost-volume convs only | | 0.00004 |
| PIPs mixer only | | 0.00003 |
| bootstapir@1, all | 0.00048 / 0.00191 | 0.00001 / 0.00011 |

So for tapir@1 the fp16 rounding of the first convolution and the first ResNet stage alone uses 0.9 of the
visibility-mean limit (0.0011) before any fp16 arithmetic happens. A float16 replay casts every constant to the run
dtype (also the weights of convolutions kept in fp32), so every MLX fp16 variant starts there. bootstapir@1 is not
sensitive to its weights, which is why it passes everything.

fp32 islands on top of the fp16 replay (W: half Winograd convs in fp32; V: video enters as fp32; Bk: ResNet stages
below k compute in fp32; H: cost-volume convs fp32; M: mixer fp32):

| tapir@1 MLX | tracks mean / p99 | visibility mean / p99 | warm ms | peak MB | golden |
|---|---|---|---|---|---|
| fp32 | 0.00001 / 0.00004 | 0 / 0 | 1299 | 1672 | pass |
| fp16 plain | 0.01195 / 0.05409 | 0.00324 / 0.02362 | 1079 | 1687 | fail |
| V, W | 0.00568 / 0.02217 | 0.00125 / 0.00570 | 1092 | 1680 | fail (visibility mean) |
| B1, V, W | 0.00811 / 0.03161 | 0.00073 / 0.00487 | 1157 | 1681 | fail (tracks) |
| B2, V, W | 0.00757 / 0.02325 | 0.00156 / 0.00927 | 1198 | 1689 | fail |
| B5, V | 0.00512 / 0.02368 | 0.00124 / 0.00570 | 1125 | 1737 | fail (visibility mean) |
| H, V, W | 0.00505 / 0.01592 | 0.00135 / 0.00672 | 1133 | 1680 | fail |
| M, V, W | 0.00548 / 0.02087 | 0.00122 / 0.00624 | 1398 | 1690 | fail |
| H, M, V, W | 0.00634 / 0.02865 | 0.00125 / 0.00642 | 1387 | 1681 | fail |
| B5, H, M, V (nearly all arithmetic fp32) | 0.00505 / 0.02417 | 0.00108 / 0.00510 | 1273 | 1695 | pass, at 98 % of the limit |

The one passing variant computes almost everything in fp32 on fp16-rounded weights: no faster than fp32 (1273 against
1299 ms) and its peak is above fp32's, so it fails the float16 gates (no slower, no more memory) by itself and passes
the golden with no margin. The golden has 36 track values, so a single track that moves between two candidate
positions shifts the mean by more than the remaining budget; that is the non-monotonic pattern in both tables.

A real fix needs fp32 weights for `initial_conv` and stage 1 inside an fp16 replay (a per-parameter fp32 mechanism
in `mlx_graph`'s constant and conv-fold paths, which does not exist) plus fp32 Winograd convs for the rest. The best
case is the V, W row's speed with stage 1 in fp32: about 1160-1200 ms against 1299 ms (8-10 %) with the peak a few
MB above fp32. Not built: the gain is small, the memory gate would likely fail, and it would be a mechanism for one
variant of one card. tapir stays fp32 on MLX. MPS fp16 (autocast, which also rounds the conv weights) passes with
tracks 0.0043 / 0.018: its arithmetic noise happens to land on the passing side of the same narrow margin.

### Done: DINOv2 linear segmentation and MoGe (2026-11-24)

Best passing row per backend, M1 Pro 16 GB, warm ms / first call s / peak MB (MPS best is fp16 portable, except
`moge-3-vitl`: kernels float32; MLX is fp16 portable):

| ref | MPS | MLX before | MLX now | MLX/MPS | auto |
|---|---|---|---|---|---|
| dinov2-s-linear-ade20k | 195 / 0.26 / 1532 | 600 / 0.76 / 1232 | 112 / 0.13 / 1002 | 0.57 | MLX |
| dinov2-b-linear-ade20k | 361 / 0.45 / 2174 | 761 / 0.80 / 1611 | 256 / 0.28 / 1372 | 0.71 | MLX |
| dinov2-l-linear-ade20k | 927 / 1.00 / 3167 | 1278 / 1.38 / 2388 | 761 / 0.78 / 2223 | 0.82 | MLX |
| moge-2-vits-normal | 303 / 0.40 / 1679 | 886 / 3.76 / 2024 | 271 / 1.96 / 1449 | 0.89 | MPS (first call) |
| moge-2-vitb-normal | 494 / 0.62 / 2263 | 1144 / 4.02 / 2183 | 449 / 2.14 / 1731 | 0.91 | MPS (first call) |
| moge-2-vitl-normal | 1176 / 1.25 / 3258 | 2081 / 6.36 / 3009 | 1027 / 3.21 / 2482 | 0.87 | MLX |
| moge-3-vitl | 2415 / 2.61 / 6121 | 3257 / 9.71 / 3170 | 2573 / 4.85 / 3084 | 1.07 | MPS |

**DINOv2 linear.** The leads in the queue were wrong: the ViT took 90 of dinov2-s's 660 ms. The hand-built `Mlx`
runner never set `mlx_wrap.POST_ON_MLX`, so the per-window bilinear resize, the window average (~40 ms) and the
image-size `upsample_argmax` (~525 ms) ran in PyTorch on the CPU. Now the patch logits stay on MLX
(`DinoLinearProbe.logits`), one Metal kernel resizes and averages the windows at the network size
(`mlx_seg.slide_scores`) and the existing argmax kernel takes that array (`mlx_seg.resize_argmax`). Labels agree
with MPS fp16 on 99.2% of the pixels of a smooth 1024x2048 test image (both pass the golden). What is left is the
ViT itself.

**MoGe.** The survey call computes no normals (`normals` is off by default), so the normal head was not the cause:
the cost was the full-resolution last level of the neck and of every head (bilinear 2x resize, replicate-padded
3x3 convs at 784x1168, the uv concat), and replicate pads that were gathered out of the channels-last layout.
Three changes, 886 -> 271 ms for vits fp16 (the first step is measured from this branch's base, ~420 ms: the fp16
work of 2026-11-23 had already landed after the 886 ms row):

- The last ConvStack level is linear from the level below to the output (resampler + uv 1x1 in the neck; resampler,
  1x1 in, sum, 1x1 out in the head). `_FoldedTop` folds it into two 3x3 convs to 4 x C_out phase channels at half
  resolution plus a pixel shuffle and a separable uv term, in float32 (weights folded in float64; equal to the
  plain stack to ~5e-7, `test_moge_folded_top_level_matches_the_conv_stack`). ~420 -> 331 ms. The same fold would
  help the MPS and CUDA portable runners (not done here: it needs their fp16 golden margins checked).
- Replicate and reflect padding run on the channels-last view (`mlx_graph` `CL_OPS`), so the conv after a pad no
  longer copies its input back: 331 -> 303 ms (the 64-channel convs 9.2 -> 5.3 ms each).
- `pipeline=True` on the port (the graph replays lazily in 256 MB checkpoints): 303 -> 272 ms.

Still open for MoGe:

- First call: done, see "MoGe trunk without an export" below.
- Warm, vits fp16 per call (eager per-op times): ViT ~135 ms (SDPA 64, linears 46), decoder 3x3 convs ~120,
  replicate pads ~47, relu/add ~29, antialiased input resize 14. A replicate pad (2.4 ms at 64 x 392 x 584) costs
  half its conv.
- `moge-3-vitl` (2573 ms vs 2415 ms for MPS kernels float32; MPS portable fp16 is 3333): the ViT-L encoder at 3578
  tokens dominates.

### MoGe trunk without an export (2026-11-24)

The first call of an exported port pays for `torch.export` itself: in a fresh process ~0.6 s of imports the first
time anything is exported, ~0.9 s to trace MoGe ViT-S's `_trunk` (more for B / L), 0.13-0.26 s to translate. Caching
the translated plan across processes would still leave the trace, and exporting only the decoder still pays the
0.6 s of imports, so the whole trunk is now hand-written on MLX (`moge/mlx_net.py`): the antialiased input resize
as two matrices, the shared DINOv2 encoder (`mlx_vit.dinov2_layers` / `dinov2_table`, which Depth Anything V2's
engine now uses too), and the decoder channels-last (3x3 replicate-padded convs, the stride-2 transposed convs as
one GEMM plus a depth-to-space, the uv 1x1 convs as a separable sum, the folded top level in float32 with the
neck's part of every head in one conv). Nothing is exported and the weights convert at load (as on MPS), so load
time rises by what the first call used to hide (survey loads are disk-bound and noisy: vits 0.2 -> 0.3 s, vitl
0.3 -> ~1.5 s, moge-3 0.3 -> 1.5-4 s; MPS loads 0.3 / 0.7 / 3.4 s).

MLX fp16 portable, 994x1482, survey rows (warm ms / first call s / peak MB), MPS best as in the table above:

| ref | MPS | MLX before | MLX now | first-call budget | auto |
|---|---|---|---|---|---|
| moge-2-vits-normal | 303 / 0.40 / 1679 | 271 / 1.96 / 1449 | 282 / 0.31 / 1250 | 1.00 | MLX (was MPS) |
| moge-2-vitb-normal | 494 / 0.62 / 2263 | 449 / 2.14 / 1731 | 443 / 0.46 / 1389 | 1.61 | MLX (was MPS) |
| moge-2-vitl-normal | 1176 / 1.25 / 3258 | 1027 / 3.21 / 2482 | 1033 / 1.06 / 1927 | 3.60 | MLX |
| moge-3-vitl | 2415 / 2.61 / 6121 | 2573 / 4.85 / 3084 | 2543 / 3.05 / 2566 | 7.44 | MPS (warm) |

Float32 rows: vits 372 -> 372 ms (first 2.20 -> 0.41 s, peak 1874 -> 1790 MB), vitb 595 -> 579 (2.33 -> 0.61,
2082 -> 2036), vitl 1350 -> 1349 (3.64 -> 1.44, 3520 -> 3004), moge-3 2867 -> 2879 (5.31 -> 4.71, 3873 -> 3207).
A second input shape costs one call now (vits 1.15 -> 0.28 s). The Depth Anything V2 rows did not move.

Warm speed is equal within noise except vits fp16, 271 -> 282 ms (+4%; in-process A/B 277-282 against 271-272).
What was tried on that gap, vits fp16:

- GELU as one compiled float32 kernel, as the translator has it (`mlx_vit.gelu`, every `mlx_vit` family): 282 ->
  277 ms. Kept.
- `row_layer_norm` for the 384-wide norms (the translator's choice below 512): 0-3 ms, inside the noise. Not taken
  (it would bring a kernels op into the shared portable encoder for one ViT size).
- `mx.pad(mode="edge")` instead of slice + concatenate: 282 -> 308 ms. Reverted.
- The translator's `_conv2d` channel padding rules on the decoder convs: no change (none of them applies: 256 / 128
  / 64 channel convs and 16 / 12 / 4 output float32 top convs).
- 1x1 convs as 2-D instead of 4-D matmuls: no change. Reverted.
- `mx.async_eval` checkpoints: none 281, synchronous 285, every 2 or 4 ViT blocks 279-281 against 282. No lead.
- Stage times: resize 8 ms, ViT 109-114 ms, whole trunk ~272 ms, call ~279 ms.

Still open:

- The other DINOv2-backbone ports that exported: done, see "Depth Anything 3 and Depth Pro without an export"
  below.
- vits fp16's 4% warm gap against the replayed graph: cause not found (none of the single ops above).
- `moge-3-vitl` stays on MPS kernels float32 (2543 against 2415 ms warm).

### Depth Anything 3 and Depth Pro without an export (2026-11-24)

Both families are hand-written on MLX now (`depth_anything_3/mlx_net.py`, `depth_pro/mlx_net.py`), on the shared ViT
blocks of `mlx_vit`; nothing is exported, the weights convert once into the conversion cache. MLX fp16 portable,
994x1482, survey rows (warm ms / first call s / peak MB), MPS = its fp16 portable row:

| ref | MPS | MLX before | MLX now | first-call budget | auto |
|---|---|---|---|---|---|
| da3mono-large | 280 / 0.45 / 2499 | 231 / 2.09 / 1557 | 227 / 0.26 / 1563 | 1.01 | MLX (was MPS) |
| da3metric-large | 280 / 0.44 / 2499 | 231 / 2.02 / 1555 | 227 / 0.26 / 1561 | 1.00 | MLX (was MPS) |
| da3-large-1.1 | 318 / 0.58 / 2520 | 268 / 3.44 / 1763 | 226 / 0.26 / 1594 | 1.22 | MLX (was MPS) |
| da3-giant-1.1 | 759 / 0.91 / 7243 | 647 / 31.7 / 3454 | 606 / 0.68 / 3231 | 2.43 | MLX (was MPS) |
| da3nested-giant-large-1.1 | 1184 / 2.03 / 8136 | 878 / 43.7 / 4123 | 840 / 0.91 / 3895 | 4.40 | MLX (was MPS) |
| depth-pro | 5011 / 5.16 / 7169 | 4653 / 30.9 / 5490 | 4271 / 4.31 / 4905 | 15.2 | MLX (was MPS) |

Float32 rows: mono 288 -> 275 ms (first 2.09 -> 0.31 s, peak 2730 -> 2425 MB), metric 286 -> 275 (2.02 -> 0.32,
2729 -> 2416), large 317 -> 273 (3.42 -> 0.33, 2720 -> 2503), giant 827 -> 751 (34.0 -> 0.95, 5876 -> 5770), nested
1138 -> 1037 (40.6 -> 1.52, 7272 -> 7076), depth-pro 7541 -> 5310 (22.3 -> 5.97, 10529 -> 8712). A second input
shape costs one warm call. Load time rises by the conversion's read (giant fp16 ~4 s, nested ~8 s, depth-pro ~5 s
from the cache on the external disk; the first load of a checkpoint converts and writes the float32 cache file:
nested peaked at 6.7 GB there, depth-pro at 6.9 GB).

Depth Anything 3 (one module for the mono, metric, any-view and nested variants):

- The DPT head is Depth Anything V2's (`_conv`, `_fuse`, `resize` of its `mlx_net`); the any-view backbone adds the
  camera token, the local / global alternation, RoPE and the q/k norm to `mlx_vit.attention` / `block`.
- LayerNorm eps: the blocks' norms are 1e-6, the final, q/k and head norms 1e-5 (`dinov2_layers(norm_eps=)`).
- The q/k norm (64 wide, on every token of every head) through `mx.fast.layer_norm` was the slowest op of the giant:
  written out in float32 (mean, variance, rsqrt) it is faster and the giant's warm time drops below the export's.
- Load peak of the giant: casting the float32 cache to float16 left the originals in MLX's buffer cache; emptying it
  every 64 MB of cast weights keeps the load under the run's peak (2555 MB against 3231 MB).

Depth Pro:

- The 35 windows of the patch encoder are one batch gathered from the three pyramid levels' patch embeddings
  (`net.tables`), the two other ViTs single images; every 1x1 convolution + 2x2 transposed convolution chain is one
  matmul and a depth-to-space. Encoders 3.3 s of the 4.3 s call (ViT-L on 35 x 577 tokens), decoder levels 4-1
  0.2 s, level 0 and head 0.75 s.
- Memory decides the structure of the last stage (768x768 maps, 300 MB each in float16). As one compiled function
  nothing is freed before the end: 7.5 GB over the weights, 7.5 GB footprint. Evaluated map by map with one queued
  ahead (`mx.async_eval`): 6.6 GB MLX peak, because MLX's Winograd holds ~2.4 GB while a 256 -> 256 conv runs and
  two are in flight. One at a time: 5.0 GB, but 4.6 s instead of 4.35 s. The 3x3 convs in bands of rows, two bands
  in flight (fp16, warm ms / footprint MB): 1 band 4340 / 7348, 2: 4250 / 6066, 3: 4200 / 5438, 4: 4240 / 5228,
  6: 4230 / 4994, 8: 4230 / 4940. Six taken (fp32: 4 bands 5310 ms / 9528 MB, 8 bands noisier at 8912 MB).
- The composed head has 136 channels between its two 3x3 convs (128, a constant one, 7 of zeros). At 768x768 fp16
  a 256 -> 136 conv takes 199 ms (144 outputs, what the translator padded to: 143 ms), 256 -> 160 73 ms (Winograd),
  136 -> 128 54 ms, 160 -> 128 44 ms: the weights are zero-padded to 160 at conversion. Goldens pass in both dtypes.

## Ragged 3x3 convs and MLX's fast path: what the translator pads (2026-11-24)

From the RAFT and SEA-RAFT MLX ports: MLX's implicit GEMM is erratic on 3x3 output counts that are not a multiple of
64, and its Winograd (dense 3x3, stride 1, channels in multiples of 32, inputs + outputs >= 256, >= 4096 positions)
is the fast path. `_conv2d` in `shared/mlx_graph.py` already padded most ragged shapes; the question was a general
output-padding rule for the rest.

**Float32: added** (`FF_MLX_NO_WINO64=1` turns it off). The shapes no earlier rule caught are convs under the
Winograd width whose next multiple of 64 outputs is in it: 128 -> 80, 128 -> 96, 112 -> 96, 64 -> 144. They are now
padded to that multiple (zero weights, output sliced), within the existing 512 MB per-sample transient bound, in
portable mode only. `mx.conv2d` alone, M1 Pro, float32, ms as it is -> padded (peak MB of the bare conv):

| shape | 128 -> 80 | 128 -> 96 | 64 -> 144 |
|---|---|---|---|
| 64 x 64 | 0.64 -> 0.55 (5 -> 34) | 0.72 -> 0.56 (5 -> 34) | |
| 135 x 240 | 3.3 -> 2.2 (36 -> 204) | 5.4 -> 2.2 (40 -> 204) | 7.3 -> 1.9 (44 -> 193) |
| 8 x 96 x 128 | 63 -> 6.0 (108 -> 607) | 9.5 -> 6.0 (120 -> 607) | |
| 270 x 480 (over the bound: not padded) | 12.4 -> 7.7 (143 -> 776) | 21.5 -> 7.7 (159 -> 776) | 29.2 -> 6.5 (174 -> 742) |
| 540 x 960 (over the bound: not padded) | | 347 -> 28.5 (633 -> 3077) | |

Padding 128 -> 80 only to 96 (still the GEMM) is slower: 3.3 -> 14.2 ms. 64 -> 160 into 192 gains little
(2.7 -> 1.9 ms) and stays as it is (the existing rule leaves 160 / 224 / 288 outputs alone).

Families with such convs (scan of the cached checkpoints for 3x3 weights in the gap, then the `mx.conv2d` calls the
rule changes at the survey input) and the regression set, survey protocol, float32 portable, rule off -> on:

| ref | convs changed | warm ms | peak MB |
|---|---|---|---|
| igev-plusplus-sceneflow | 128 of 758 (GRU 128 -> 96, 256 x 376) | 15700 -> 11507 | 4721 -> 4675 |
| neuflow-v2 | 9 of 97 (128 -> 96 / 66) | 1016 -> 835 (noise, see below) | 9230 -> 9253 |
| rt-monster-plusplus-mix-all | 1 of 157 | 845 -> 843 | 2142 -> 2142 |
| dfine-l-coco | 1 of 108 | 73.1 -> 72.8 | 997 -> 974 |
| hgnetv2_b4, efficientformerv2_s2 | 0 (under 4096 positions) | 7.3 -> 7.5, 9.6 -> 9.4 | 757 -> 756, 642 -> 645 |
| hitnet-eth3d | 0 of 116 | 394 -> 389 | 1636 -> 1769 |
| loftr-outdoor | 0 | 1765 -> 1755 | 4103 -> 4107 |
| disk-lightglue | 0 | 892 -> 896 | 2199 -> 2189 |
| recover-cx | 0 | 1050 -> 1064 | 1576 -> 1551 |
| raft-stereo-middlebury | 0 | 5118 -> 5081 | 4278 -> 4232 |

The rows with no conv changed are the noise of the protocol: a few percent in time and up to ~130 MB in the peak
footprint (hitnet-eth3d runs the same graph both times). neuflow-v2 is noise too: its median swings between 830 and
1020 ms run to run (float16, where the rule cannot fire, gave 951 -> 828 ms in the same A/B), and the re-survey
below shows no gain. IGEV++ is the one family that gains.

Re-survey with goldens (float32 portable, all pass at mean 0.0; warm ms / first call s / peak MB, before -> after):

| ref | warm ms | first call s | peak MB |
|---|---|---|---|
| igev-plusplus-sceneflow | 14770 -> 11310 | 44.7 -> 18.3 | 4834 -> 4707 |
| igev-plusplus-eth3d | 14411 -> 11268 | 25.0 -> 18.3 | 4683 -> 4667 |
| igev-plusplus-kitti12 | 15055 -> 11383 | 22.5 -> 18.4 | 4456 -> 4744 |
| igev-plusplus-kitti15 | 15502 -> 11467 | 22.1 -> 18.5 | 4685 -> 4728 |
| igev-plusplus-middlebury | 15680 -> 11338 | 23.2 -> 18.4 | 4665 -> 4705 |
| neuflow-v2 | 951 -> 967 | 3.31 -> 2.77 | 9257 -> 9211 |
| neuflow-v2-sintel | 1021 -> 979 | 3.05 -> 2.75 | 9268 -> 9226 |
| neuflow-v2-things | 975 -> 941 | 2.99 -> 2.76 | 9255 -> 9267 |

The IGEV++ peaks are the same graph's footprint within the noise above (the five refs share one architecture; the
A/B in one process gave 4721 -> 4675 MB), kitti12's earlier 4456 MB being the outlier. The float32 rows stay behind
MLX kernels float16 (igev-plusplus-sceneflow 6039 ms / 2957 MB). neuflow-v2's two dtypes tie within that noise
(things: float32 941 ms against float16 951), which is all that moved its generated MLX default to float32.

**Kernels mode: not applied.** igev-plusplus-sceneflow kernels float32 10.35 -> 10.33 s (peak 4585 -> 4750 MB),
float16 5.38 -> 5.58 s; rt-monster-plusplus-mix-all kernels float16 512 -> 511 ms (peak 1522 -> 1596 MB).

**Float16 portable: no general rule.** Every padded float16 shape that is faster is faster because it lands in
MLX's Winograd (128 -> 80 3.6 -> 2.1 ms padded to 128; 242 -> 96 17.5 -> 5.6 ms; 256 -> 126 at 135 x 240
7.7 -> 3.0 ms), whose half-precision error is ~17x the direct conv's. That is the reason portable float16 stays out
of it by default (hat-x4 went over its golden), and SEA-RAFT confirmed it again: its encoders' 128 -> 128 convs in
half Winograd are 9 % faster (1029 -> 936 ms) but put sea-raft-s-spring at mean 0.0023 against a 0.002 tolerance.
Float16 padding that stays on the GEMM is never faster (128 -> 64 into 128: 1.6 -> 1.9 ms; 256 -> 6 into 16 / 32:
0.95 -> 1.7 / 2.2 ms; 64 -> 64 at 540 x 960 into 128 -> 128: 10.5 -> 26.5 ms). So it stays an opt-in per net
(`half_wino_pad=True` or a tuple of `(cin, cout)` pairs, checked against the family's golden): LoFTR, RAFT's local
padding, SEA-RAFT's 256 -> 126.

**Left, not built:** a 7x7 stride-2 stem on 6 input channels is ~9x slower than on 3 (float16 1080 x 1920: 46 ms
against 5.3 ms; float32 53 against 6.2; padding the input to 16 channels: 17 ms). SEA-RAFT's port splits it into
two 3-channel convs by hand. A translator rule (split a few-channel conv by input halves) would catch other
stacked-pair stems, but no other family was profiled for it.

### Done: AANet and CoEx (2026-11-24)

M1 Pro, 994x1482, all six MLX goldens pass (`tools/speed_survey.py`; MLX/MPS above is against the best MPS row):

| ref | | warm ms | first call s | peak MB | auto |
|---|---|---|---|---|---|
| aanet-sceneflow | MLX before, fp16 / fp32 | 1695 / 1724 | 19.8 / 18.3 | 2131 / 1777 | – |
| | MLX now, fp16 / fp32 | 492 / 692 | 0.51 / 0.71 | 1362 / 2140 | MLX |
| | MPS portable, fp16 / fp32 | 723 / 880 | 1.09 / 1.25 | 2594 / 3622 | |
| | MPS kernels fp16 (best MPS row) | 631 | 1.23 | 2606 | |
| aanet-plus-sceneflow | MLX before, fp16 / fp32 | 1367 / 1898 | 10.4 / 13.4 | 2989 / 5038 | – |
| | MLX now, fp16 / fp32 | 687 / 925 | 0.72 / 0.96 | 2259 / 3104 | MLX |
| | MPS portable, fp16 / fp32 | 936 / 992 | 1.47 / 1.50 | 3836 / 5109 | |
| | MPS kernels fp16 (best MPS row) | 818 | 1.64 | 3754 | |
| coex-sceneflow | MLX before, fp16 / fp32 | 608 / 765 | 5.69 / 5.87 | 3187 / 2682 | – |
| | MLX now, fp16 / fp32 | 215 / 282 | 0.25 / 0.30 | 947 / 1351 | MLX |
| | MPS portable, fp16 / fp32 (best MPS row) | 241 / 323 | 0.78 / 1.49 | 3631 / 6428 | |

Both families replayed an exported graph before: the export was 5-20 s of the first call, and the graph kept
upstream's layouts. Now each network is written out in `mlx.core`, channels last, batch norms folded, one compiled
function (`aanet/mlx_net.py`, `coex/mlx_net.py`), built from the shared kernels (`gwc_volume`, `grid_sample`,
`bilinear_nhwc`, `depthwise`, `mlx_graph`'s phased transposed 3-D convolution):

- both images go through the feature extractor as one batch of two; the correlation is `gwc_volume` with one group.
- AANet's disparities are the channels of the aggregation, so nothing is transposed between its 2-D convolutions. A
  modulated deformable convolution is `grid_sample` on a `[pixels, 9 taps]` grid per offset group, the mask, and one
  matrix product per group (no concatenated column matrix: at full resolution in AANet+'s refinement that copy was
  0.9 GB; 758 -> 687 ms, AANet 520 -> 492 ms).
- MLX's grouped convolution is several times slower than one convolution per group, and its first call costs
  seconds. The offset convolutions of the deformable layers have 2 groups (64 -> 54 channels at 336x496: 23 ms
  grouped, 2 x 4 ms split; 32 -> 54 at 1056x1536 in AANet+'s refinement: 115 ms against 2 x 15 ms). Splitting them
  took AANet from 576 to 520 ms and AANet+ from 930 to 758 ms, and the first calls from 3.5 / 5.4 s to 0.5 / 0.8 s.
- CoEx: the 3-D stem (1 -> 8 channels) is one 2-D convolution with its depth taps as channels, the top-2
  regression two arg-max passes over the last axis, the superpixel upsampling a broadcast over the 4 x 4 cells.
  MobileNetV2's depthwise layers as the `depthwise` kernel or as `mx.conv2d(groups=C)` measured the same (214
  against 218 ms).

Where AANet's 492 ms go (staged, uncompiled 680 ms): features 180, correlation 35, the six aggregation modules 205
(the three with deformable convolutions 55 each), the 1/2 refinement 54, the full-resolution refinement 204 (twelve
32 -> 32 3 x 3 convolutions at 1008x1488, 11 ms each). AANet+: features 135, aggregation 225, refinements 125 and
420 (the hourglass at full resolution).

Tried, no gain: without `mx.compile` (AANet 676 ms, AANet+ 986 ms, CoEx 249 ms; the compile itself costs nothing
measurable on the first call once the grouped convolutions are gone).

Left: both AANets are bound by plain 3 x 3 convolutions at full resolution (MLX's are at MPSGraph's speed there);
no kernels mode on MLX for either family.

### Done: DLNR and RAFT-Stereo (2026-11-24)

M1 Pro, 994x1482, all five MLX goldens pass in every mode and dtype (`tools/speed_survey.py`; "before" is the exported
graph, re-measured the same day):

| ref | | warm ms | first call s | peak MB | auto |
|---|---|---|---|---|---|
| dlnr-sceneflow | MLX before, fp16 / fp32 | 2039 / 3341 | 18.7 / 25.1 | 2613 / 3752 | – |
| | MLX now, fp16 / fp32 | 1662 / 2276 | 1.75 / 2.33 | 2844 / 3849 | MLX fp16 |
| | MPS portable, fp16 (best MPS row) / fp32 | 2195 / 2751 | 2.65 / 2.88 | 4146 / 5170 | |
| dlnr-middlebury | MLX before, fp16 / fp32 | 2052 / 3213 | 16.8 / 21.2 | 2609 / 3766 | – |
| | MLX now, fp16 / fp32 | 1711 / 2234 | 1.74 / 2.31 | 2841 / 3856 | MLX fp16 |
| | MPS portable, fp16 (best MPS row) / fp32 | 2143 / 2693 | 2.55 / 2.87 | 4149 / 5169 | |
| raft-stereo-middlebury | MLX before, portable fp16 / fp32 | 4076 / 5040 | 8.59 / 9.71 | 3724 / 4269 | – |
| | MLX before, kernels fp16 / fp32 | 2579 / 4367 | 7.33 / 8.97 | 4242 / 5224 | |
| | MLX now, portable fp16 / fp32 | 3249 / 4944 | 3.28 / 4.96 | 3286 / 4165 | |
| | MLX now, kernels fp16 / fp32 | 2370 / 4193 | 2.72 / 4.65 | 3898 / 5361 | MLX kernels fp16 |
| | MPS portable, fp16 / fp32 | 3940 / 4396 | 3.98 / 4.43 | 4695 / 4712 | |
| | MPS kernels fp16 (best MPS row) | 3634 | 3.73 | 4720 | |
| raft-stereo-sceneflow | MLX before, kernels fp16 / fp32 | 2798 / 4662 | 8.01 / 11.7 | 4613 / 5837 | MLX kernels fp16 |
| | MLX now, portable fp16 / fp32 | 3250 / 4958 | 3.27 / 4.97 | 3284 / 4168 | |
| | MLX now, kernels fp16 / fp32 | 2361 / 4162 | 2.73 / 4.62 | 3874 / 5357 | MLX kernels fp16 |
| raft-stereo-eth3d | MLX before, kernels fp16 / fp32 | 2772 / 4521 | 8.94 / 9.74 | 4233 / 5318 | MLX kernels fp16 |
| | MLX now, portable fp16 / fp32 | 3239 / 4966 | 3.30 / 5.00 | 3296 / 4163 | |
| | MLX now, kernels fp16 / fp32 | 2361 / 4194 | 2.77 / 4.74 | 3875 / 5358 | MLX kernels fp16 |

The MPS rows of the two RAFT-Stereo siblings equal middlebury's (kernels fp16 3637 / 3638 ms). Both families replayed
an exported graph before; the export was most of the first call. Now each is written out in `mlx.core`, channels
last (`dlnr/mlx_net.py`, `raft_stereo/mlx_net.py`), built from the shared `graph_mlx` kernels, and the update step
is one compiled function:

- the 1-D correlation volume is one float32 matrix product per row, its pyramid lookup the `linear_sample` kernel.
- the gates of a recurrent cell are one convolution (DLNR's LSTM as `prepare` merges them; RAFT-Stereo's z and r),
  and the gate biases are added into the context once, before the loop. The motion encoder's last convolution has
  128 outputs instead of 126 (two zero filters, the flow added into their place), the flow head only its x output,
  and the upsampling mask is computed once, after the last step.
- DLNR's Restormer blocks: `row_layer_norm`, the 1x1 convolutions as matrix products, `depthwise`, `token_gram`
  for the channel attention, `dw_gate` for the feed-forward. The normalization refinement stays float32.
- RAFT-Stereo's feature encoder runs one image at a time with `channel_stats` instance norms (convolution biases
  before a norm dropped); the context encoder's batch norms are folded. In kernels mode the stride-1 3x3
  convolutions are `conv_mlx` with bias and ReLU fused.
- RAFT-Stereo memory: evaluating after every residual block and a 1.5 GB buffer cache instead of 2 GB took kernels
  fp16 from 4516 to 3873 MB at 2278 -> 2371 ms; a 1 GB cache gave 3483 MB but 2499 ms (portable fp32 5409 ms).

Where DLNR's 1679 ms go (fp16, staged): the extractor 486 (both images), the volume features 71, the ten update
steps 708, the upsampling 27, the refinement 333 (float32, full resolution). fp32: 665 / 111 / 1069 / 35 / 385.

Left:

- RAFT-Stereo kernels fp32 peaks at 5360 MB, above MPS (4712 MB); the Winograd buffers of the full-resolution
  64-channel layers. fp32 warm is behind MPS portable fp32 in portable mode (4944 against 4396 ms).
- DLNR has no kernels mode on MLX; its refinement could be tried in float16.
- RAFT-Stereo's stages were not profiled; padding the 96-channel layers to 128 for MLX's own Winograd in portable
  mode was not tried.
- `tests/test_policy.py --slow` (`test_card_kernels_match_imports[stereo]`) already fails on AANet's undeclared
  `graph_mlx` import; both new modules import `graph_mlx` the same way.

### Done: XFeat (2026-11-24)

M1 Pro, 768x1024, float32, both goldens pass (`tools/speed_survey.py`):

| ref | | warm ms | first call s | peak MB | auto |
|---|---|---|---|---|---|
| xfeat | MLX before | 164 | 2.35 | 538 | – |
| | MLX now | 29.9 | 0.07 | 642 | MLX |
| | MPS portable (best MPS row) | 41.7 | 0.81 | 1471 | |
| xfeat-lighterglue | MLX before | 524 | 2.47 | 1002 | – |
| | MLX now | 135 | 0.16 | 816 | MLX |
| | MPS portable (best MPS row) | 179 | 1.08 | 1499 | |

The old port replayed only the CNN from an exported graph and ran everything after it in PyTorch on the CPU (NMS,
top-k, two `grid_sample`s, the 4096 x 4096 nearest neighbours, all of LighterGlue): the network was a third of a
call, and the export ~1 s of the first one. Now nothing but index decisions runs on the host:

- `xfeat/mlx_net.py`: the network written out in `mlx.core` (26 convolutions, batch norm folded, channels last) with
  the resize, normalisation, heatmap and score map in one compiled function. No export, so the first call is the
  Metal shader builds only. 8.4 ms per image (conv1 at full resolution 1.4, block 1 to 3 3.7, fusion 1.5, keypoint
  head and heatmap 1.1, score map 1.0).
- `xfeat/mlx_post.py`: upstream's NMS, threshold and the two `grid_sample` reads at integer pixels are fixed gathers,
  so the score of every pixel is one map and the keypoints are its positive entries. One host read per image
  (`np.partition` + a stable sort of the candidates), bicubic descriptor sampling as a 16-tap gather on MLX: 3.9 ms
  per image. Both images' networks are queued (`mx.async_eval`) before the host ranks the first one.
- `shared/lightglue/mlx.py` (`MlxLightGlue`): LightGlue's forward, eager, with the CPU branch's point pruning; one
  host read per layer (the pruning masks) and one for the assignment. 6 layers at 4096 points: ~19 ms each before
  pruning shrinks them (self attention 4.0, cross attention 12.6, measured before the next point's change).
- MLX reduces along the last axis several times faster than along any other (4096 x 4096: softmax 0.95 against
  5.3 ms, argmax likewise). Every "other direction" (the cross attention's second softmax, the assignment's column
  normalisation and argmax, the mutual nearest neighbour) recomputes the transposed product instead:
  `softmax(b @ a.T, -1) @ v` 2.9 ms against `softmax(a @ b.T, -2).T @ v` 6.4 ms. xfeat-lighterglue 153 -> 135 ms,
  the nearest neighbours 6.8 -> 4.3 ms.

The results equal the CPU portable runner's on the survey pair (the same 4096 keypoints per image, the same 3715 /
3710 matches, scores within 7e-7 / 1.2e-5); keypoints of equal score can be ranked differently.

Tried, no gain: zero-padding the 24-channel layers to 32 (9.1 against 9.5 ms, kept at 16-aligned), `mx.compile` of
a LightGlue layer (18.0 against 18.8 ms), descriptors padded from 96 to 128 for `scaled_dot_product_attention`
(3.8 against 2.8 ms), one exp shared by both softmax directions (8.3 ms), both images as one batch of two.

Left:

- ~~`MlxLightGlue` is not used by the `lightglue` family~~ It is since "Done: the LightGlue family" below.
- float16: the attention is 2.0 against 2.8 ms in fp16 and the card is float32 only on MLX (the old port's fp16
  failed the golden at recall 0.9983 against 0.999; not re-tried, the network is no longer the larger part).
- xfeat's peak is 100 MB above the old port's (two 4096 x 4096 products for the nearest neighbours, both networks
  queued at once); still less than half of MPS.
- MPS portable was not looked at (41.7 / 179 ms); the score map as fixed gathers and the pruned LightGlue are
  plain tensor code and could be tried there.

### Done: the LightGlue family (2026-11-24)

M1 Pro, 768x1024, all goldens pass (`tools/speed_survey.py`; MPS rows of 2026-11-13 / 17):

| ref | | warm ms | first call s | peak MB | auto |
|---|---|---|---|---|---|
| aliked-lightglue | MLX before (fp32) | 448 | 1.91 | 2407 | – |
| | MLX now (fp32) | 101 | 0.13 | 1105 | MLX |
| | MPS portable fp32 (best MPS row) | 206 | 0.73 | 2586 | |
| disk-lightglue | MLX before (fp16 / fp32) | 786 / 886 | 1.84 / 2.02 | 2058 / 2182 | MLX fp16 |
| | MLX now (fp16 / fp32) | 697 / 775 | 1.72 / 1.80 | 1729 / 1949 | MLX fp16 |
| | MPS portable fp32 (best MPS row) | 1994 | 2.22 | 3531 | |
| aliked-flexglue | MLX before (fp16 / fp32) | 1100 / 1224 | 8.50 / 8.79 | 1387 / 2054 | – |
| | MLX now (fp16 / fp32) | 992 / 938 | 4.22 / 4.23 | 1387 / 1644 | – |
| | MPS portable fp16 (best MPS row) | 1069 | 1.38 | 3088 | |

The card has no other refs: no superpoint / sift / doghardnet LightGlue and no standalone aliked / disk /
superpoint feature refs exist, so nothing was done for them (`MlxLightGlue` would also refuse the scale /
orientation inputs of sift and doghardnet).

The old port exported each extractor's dense network and ran the rest in PyTorch on the CPU. For ALIKED that
network ended in the full-resolution 128-channel descriptor map (four upsamplings, the concatenation, an L2 norm:
most of the 2 x 150 ms), which was then copied to the host for SDDH. Now:

- `shared/aliked/mlx.py` (`MlxAliked`): the encoder, the score head and DKD's threshold mode in `mlx.core`, batch
  norm folded, channels last, one compiled function, no export (first call 1.91 -> 0.13 s). The descriptor map is
  never formed, as in `shared/aliked/lazy.py`: the score head's first 1x1 conv is split per pyramid level and
  applied before the upsampling (8 channels instead of 128), and SDDH reads the four levels only at the pixels
  its sample points touch. The deformable convs are `graph_mlx.ops.grid_sample` plus a matmul, a few ms: no Metal
  kernel was needed. 28 ms per image for the maps, 1.2 ms for the keypoints (one host read), 9 ms for SDDH.
  Against PyTorch on the CPU at 768 x 1024 and 700 x 1001: the same keypoints (within 6e-5 px), descriptors
  within 4e-6. Top-k mode, a masked DCN and SDDH variants other than the released ones raise.
- `lightglue/mlx_post.py`: DISK's NMS (strict window maxima) on MLX, one host read of the candidates, upstream's
  top-n rule, the descriptors gathered from the dense map on MLX. The keypoints are the CPU's exactly.
- Both extractors feed `MlxLightGlue`; `describe` / `match` (the lazy stages) hand CPU tensors across, `match_many`
  stays `Portable`'s packed forward. aliked-lightglue on the survey pair: the CPU runner's 958 pairs, scores
  within 9e-6; disk-lightglue fp16: the same 1793 pairs, scores within 5e-4.
- ALIKED queues both images' networks (`mx.async_eval`) before the host selects the first one's keypoints. DISK
  does not: its U-Net is all of an image's time, and both sets of dense maps at once cost 2725 MB against 1729
  (fp16; 689 against 697 ms).
- aliked-flexglue: the keypoints come from `MlxAliked` (the old port exported ALIKED's maps for them): fp32
  1224 -> 938 ms, first call 8.8 -> 4.2 s, and float32 is now its faster MLX dtype.

Left:

- disk-lightglue is the U-Net: ~320 ms per image of 3x3 / 5x5 convs at full resolution (conv bound), and its
  export is the first call (1.7 s, already below MPS's 2.2 s). A hand-written U-Net would move the first call
  only; not built.
- aliked-flexglue is not routed to MLX: the first call (4.2 s, the export of FlexGlue's descriptor network and
  decoder) is above the budget of 1.38 + 2 x 1.07 = 3.5 s. Warm it is the descriptor network (not profiled here);
  a hand-written port of it would decide the routing.
- aliked-lightglue float16 equals float32 (ALIKED and `MlxLightGlue` are float32 in either dtype): 102 ms.
- The remaining 100 ms of aliked-lightglue is the two encoders (56 ms), SDDH (18 ms) and LightGlue (the rest,
  ~25 ms); MPS portable was not looked at.

### Done: RIFE 4.25 and EMA-VFI (2026-11-24)

M1 Pro, 1080x1920, float16 / float32, all 14 goldens pass (`tools/speed_survey.py`; MPS rows are the portable ones,
the best MPS row of every ref):

| ref | | warm ms | first call s | peak MB | auto |
|---|---|---|---|---|---|
| rife-4.25 | MLX before (kernels) | 180 / 223 | 3.45 / 4.54 | 1655 / 1743 | – |
| | MLX now | 78.5 / 91.8 | 0.09 / 0.11 | 921 / 1336 | MLX fp16 |
| | MPS | 106 / 119 | 0.61 / 0.39 | 2482 / 2481 | |
| rife-4.26 | MLX before (kernels) | 137 / 226 | 3.08 / 3.13 | 1379 / 1794 | – |
| | MLX now | 78.3 / 92.2 | 0.09 / 0.11 | 923 / 1337 | MLX fp16 |
| | MPS | 103 / 118 | 0.31 / 0.31 | 2479 / 2478 | |
| rife-4.25-lite | MLX before | 202 / 200 | 3.27 / 4.33 | 1636 / 1590 | – |
| | MLX now | 63.3 / 73.3 | 0.08 / 0.10 | 935 / 1294 | MLX fp16 |
| | MPS | 80.0 / 91.0 | 0.46 / 0.29 | 2447 / 2477 | |
| ema-vfi | MLX before | 2255 / 3362 | 7.74 / 9.28 | 2770 / 4128 | MLX for fp32 only |
| | MLX now | 1320 / 1741 | 4.24 / 1.86 | 3386 / 4648 | MLX fp16 |
| | MPS | 1981 / 19632 | 2.47 / 3.99 | 6883 / 11607 | |
| ema-vfi-t | MLX before | 2222 / 3305 | 5.48 / 8.61 | 2700 / 4129 | MLX fp16 |
| | MLX now | 1325 / 1713 | 1.37 / 1.83 | 3463 / 4922 | MLX fp16 |
| | MPS | 2272 / 28800 | 2.38 / 5.09 | 6882 / 10777 | |
| ema-vfi-small | MLX before | 666 / 980 | 8.32 / 6.36 | 1587 / 2034 | – |
| | MLX now | 426 / 538 | 0.47 / 0.57 | 1930 / 2881 | MLX fp16 |
| | MPS | 556 / 736 | 1.57 / 2.31 | 3587 / 6667 | |
| ema-vfi-small-t | MLX before | 876 / 1019 | 10.3 / 12.7 | 2460 / 2396 | – |
| | MLX now | 427 / 539 | 0.47 / 0.57 | 1932 / 3007 | MLX fp16 |
| | MPS | 513 / 792 | 1.02 / 2.03 | 3583 / 6499 | |

ema-vfi's 4.24 s is the first row of the survey run (it converted the weights into the cache); ema-vfi-t, the same
network, shows the first call with the cache filled.

Both families replayed an exported graph (`mlx_wrap`); RIFE also had a `kernels` mode on MLX (`conv_mlx`
convolutions in that graph). Both are hand-written now (`rife/mlx_net.py`, `ema_vfi/mlx_net.py`): no export, the
weights converted once into the conversion cache, one compiled function per shape. RIFE's MLX `kernels` mode is gone
(the card declares portable only, its four survey rows are dropped); the export-only branches of `rife/model.py`
(`EXPORTING_FOR_MLX`, the `cat` instead of in-place writes) went with it.

- A transposed convolution (4x4, stride 2, padding 1) is one 2x2 convolution with four times the outputs: phase `a`
  of the output is the 2x2 convolution's result at `j + a`. `mx.conv_transpose2d` is 3-4x slower (EMA-VFI's U-Net
  at 1088 x 1920 fp16: 76 against 106 to 156 ms each). The result is never interleaved by MLX operations: a Metal
  kernel reads the phase layout.
- RIFE (`_block_input`, `_blend`): one kernel writes an IFBlock's whole input at the block's resolution (both
  warped images and feature maps as the 2x2 means a bilinear 1/s downscale reads, the last block's mask and
  features, the flow). The flow at a pixel is the sum of the earlier blocks' low-resolution outputs, upsampled in
  the kernel in float32: no full-resolution flow field, warped frame or resized copy is stored between the blocks,
  which is where the memory went (921 MB against 1655). Ragged widths are zero-padded (15 / 28 input channels to
  16 / 32: a stride-2 convolution of 28 channels at 1152 x 1920 takes 7.8 ms, of 32 4.2 ms).
- EMA-VFI (`_stack`, `_up`): `_stack` writes a U-Net block's whole input (both frames' backbone features warped by
  the block mean of the flow, the block before it, zeros up to a width MLX's convolution is fast at: 81 -> 96
  channels 50 -> 31 ms for the first one) and warps the two images; `_up` interleaves the phases of a transposed
  convolution, adds the bias, applies the PReLU and appends the skip connection. The window attention is plain
  matmuls on `[windows, heads, 49, .]`, mask and position windows constants of the compiled function. `tta` runs
  its two passes one after the other.
- A Metal kernel thread per pixel that loops over the channels is 3-10x slower than a thread per four channels
  writing one `packed_vec<T, 4>` (grid z = channels / 4, thread group 8 x 8 x 4). The `_up` interleave of
  1088 x 1920 x 32 fp16: 30.7 ms with the scalar loop, 8.9 ms with a `vec4` loop per pixel, 2.8 ms with a thread
  per four channels. ema-vfi-small fp16: 666 ms exported, 554 ms hand-written with per-pixel kernels, 426 ms with
  these (ema-vfi 2255 -> 1578 -> 1320).
- Kernel inputs of fewer than 8 elements are bound in Metal's `constant` address space, so the size vector and the
  placeholders for absent inputs have at least 8.

Against the CPU portable runner at 1080x1920: float32 within 3e-5 to 9e-5 (max), float16 mean 2e-5 to 9e-5; `t`
other than 0.5 on the `-t` refs and rife-4.26, odd sizes (270x500) and `tta` (480x640) were compared too.

Where ema-vfi-small's time goes (fp16, the pieces timed one by one, 414 ms in all): the backbone's first
convolutions 48, its blocks 77, the first flow head 43, the U-Net's stride-2 convolutions ~86, its four 2x2 phase
convolutions 4 x 18.5, the `_stack` kernels ~31, the `_up` kernels ~8 (were 81), the last convolution 8.

Left:

- EMA-VFI's peak is above the exported graph's (ema-vfi fp16 3386 against 2770 MB, small 1930 against 1587; half
  of MPS). Profiled since: it is the single `mx.compile` evaluated in one piece, not the phase layout ("Done: MLX
  memory peaks" below); kept, since splitting it costs 3.5-6% warm time.
- EMA-VFI is convolution bound now. The 2x2 phase convolutions and the stride-2 ones are not
  MLX's Winograd path; `conv_mlx` was not tried on them.
- RIFE's two kernels are still a thread per pixel (the work there is the flow accumulation, not the channel
  writes); the thread-per-four-channels layout was not tried on them.
- The MPS runners were not touched. The 2x2 phase form of the transposed convolutions and the zero-padded widths
  are plain tensor code and could be tried there; ema-vfi / ema-vfi-t fp32 on MPS (19.6 / 28.8 s, 11 GB) swap on
  16 GB.

### Done: Mask / Faster R-CNN (2026-11-24)

M1 Pro, 800x1344, float16 / float32, both goldens pass in both dtypes (`tools/speed_survey.py`, synthetic input; MPS
rows are the portable ones). `detection/rcnn` is the family this covers:

| ref | | warm ms | first call s | peak MB | auto |
|---|---|---|---|---|---|
| faster-rcnn-r50-fpn-3x-coco | MLX before | 367 / 410 | 0.94 / 0.96 | 1694 / 1919 | – |
| | MLX now | 126 / 156 | 0.14 / 0.19 | 1156 / 1576 | MLX fp16 |
| | MPS | 192 / 214 | 0.44 / 0.42 | 1932 / 1930 | |
| mask-rcnn-r50-fpn-3x-coco | MLX before | 411 / 462 | 1.50 / 1.83 | 1533 / 2012 | – |
| | MLX now | 144 / 181 | 0.16 / 0.20 | 1174 / 1600 | MLX fp16 |
| | MPS | 203 / 222 | 0.53 / 0.54 | 1931 / 1930 | |

The MLX runner replayed an exported graph of the dense half (`mlx_wrap`) and ran the proposals, both RoIAligns and
the heads in torch. It is hand-written now (`rcnn/mlx_net.py`, `MlxPortable` in `rcnn/model.py`): no export, the
weights converted once into the conversion cache, one compiled function per shape for backbone, FPN and RPN.

- RoIAlign (`roi_align`) is one Metal kernel over all four levels: a thread writes four channels of one bin of one
  box and reads the box's level in place (grid: channels / 4, bins, boxes), so there is no per-level gather,
  scatter or sort. torchvision's `aligned=True`, adaptive sampling ratio; the sum is accumulated in float32.
  Against `torchvision.ops.roi_align` on 500 boxes over the four levels: 2.4e-7 max in float32, 2e-3 in float16.
  The 1000 x 7 x 7 x 256 box pooling with both linear layers takes 11 ms, the mask pooling and head 6 ms.
- The dense half is MLX operations: 1x1 convolutions as `mx.addmm`, the max pool as a strided view, the mask
  head's 2x2 stride-2 transposed convolution as a GEMM to four phases; `fc1`'s columns are reordered at conversion
  so the pooled `[R, 7, 7, C]` is flattened as it is. The mask predictor runs for the predicted class only.
- Top-k per level, the box decoding and both NMS stay on the CPU with torchvision (`_Select`, shared with the torch
  runners so the selection is the same code): 9 ms. The compiled function returns the objectness and deltas of all
  levels as two float32 arrays, so that is two reads.
- Kernel inputs of fewer than 8 elements are bound in Metal's `constant` address space; the per-level size table
  is padded.

Against the CPU portable runner on the golden image (400x600, 4 detections): mask-rcnn float32 boxes 1e-4 px,
scores 2e-6, no mask pixel differs; float16 boxes 0.5 px, scores 4e-3, 95 of 284658 mask pixels; faster-rcnn
float16 boxes 3.0 px, scores 0.024; labels equal everywhere.

Where mask-rcnn's time goes (fp16, 800x1344, 16 detections, 149 ms in all): the dense function 90, top-k and RPN
NMS 6, box pooling and head 11, the class NMS 3, mask pooling and head 6, pasting the masks into the image on the
CPU 22. float32: 182 ms, 118 of them dense.

Left:

- The network is convolution bound (60% is ResNet-50 + FPN + RPN); `conv_mlx` and a `kernels` mode were not tried,
  the card declares portable only.
- Pasting the masks (`_output`, 22 ms for 16 detections, on the CPU) is the next piece; a Metal kernel that writes
  all masks would take it. It grows with the detection count.
- Top-k and NMS on the CPU cost 9 ms and two syncs; not ported.
- The channels per RoIAlign thread (4) and the thread group (8 x 8 x 1) were not tuned.
- The MPS runner was not touched.
- RoIAlign inside other families (sam3) was not examined.

### Done: line art, AnyLine and SegNeXt (2026-11-24)

M1 Pro, float16, 1024x1024 (edges) and 1024x2048 (SegNeXt), all 28 goldens pass (`tools/speed_survey.py`, 7 refs x
2 modes x 2 dtypes; "MLX now" is the routed row):

| ref | | warm ms | first call s | peak MB | auto |
|---|---|---|---|---|---|
| lineart | MLX before | 108.2 | 2.27 | 1099 | – |
| | MLX now | 51.5 | 0.11 | 883 | MLX |
| | MPS portable (best MPS row) | 66.5 | 0.24 | 1362 | |
| lineart-coarse | MLX before | 78.9 | 1.93 | 933 | – |
| | MLX now | 51.8 | 0.07 | 867 | MLX |
| | MPS portable (best MPS row) | 68.2 | 0.30 | 1364 | |
| anyline | MLX before | 181.2 | 2.16 | 1604 | – |
| | MLX now | 39.8 | 0.07 | 731 | MLX |
| | MPS portable (best MPS row) | 116.8 | 0.34 | 1319 | |
| segnext-mscan-b-ade20k | MLX before | 263.7 | 3.95 | 894 | – |
| | MLX now | 118.9 | 0.15 | 940 | MLX |
| | MPS portable (best MPS row) | 184.1 | 0.42 | 1659 | |
| segnext-mscan-l-ade20k | MLX before | 424.1 | 5.05 | 974 | – |
| | MLX now | 180.8 | 0.22 | 1140 | MLX |
| | MPS portable (best MPS row) | 268.2 | 0.48 | 1840 | |
| segnext-mscan-s-ade20k | MLX before | 74.9 | 1.66 | 786 | – |
| | MLX now | 81.4 | 0.11 | 828 | MLX |
| | MPS portable (best MPS row) | 134.4 | 0.34 | 1556 | |
| segnext-mscan-t-ade20k | MLX before | 67.7 | 2.35 | 754 | – |
| | MLX now | 69.7 | 0.10 | 745 | MLX |
| | MPS portable (best MPS row) | 117.5 | 0.88 | 1445 | |

float32 now: lineart 77.5 ms / 952 MB (was 134.0 / 1244; MPS 95.8 / 1361), anyline 55.4 / 888 (was 218.5 / 1997;
MPS 129.7 / 2346), segnext-b 126.1 / 1087 (was 300.6 / 1048; MPS 206.5 / 1733), segnext-l 196.2 / 1248 (was
488.9 / 1203; MPS 298.9 / 1943), first calls 0.08 to 0.26 s.

The "before" rows of lineart and SegNeXt b / l were stale: re-surveyed at the start of this pass, the exported
graphs already ran at 71.7 (lineart), 174.8 (anyline), 111.5 (segnext-b) and 169.6 ms (segnext-l) with 836 to
1396 MB, and all that kept them off MLX was the first call (1.0 to 3.0 s against budgets of 0.38 to 1.0 s). So the
three families got hand-written networks: no export, and the first call is the Metal shader builds only.

- `segnext/mlx_net.py`: the folded network in `mlx.core`. Every depthwise convolution is a Metal kernel (the 5x5
  and the MLP's 3x3 with its GELU fused, the 1x7 / 7x1 to 1x21 / 21x1 strips as row and column passes), the 1x1
  convolutions GEMMs with the bias (`mlx_graph.conv1x1`), GELU, layer norm and the head's matrix factorisation in
  float32. float32 is 8 to 13% faster than the re-surveyed exported graph on b / l (126.1 against 136.5 ms, 196.2
  against 220.8); float16 is 3% behind it on t (69.7 against 67.7 ms) and 7 to 9% on s, b and l (see "Left").
- `lineart/mlx_net.py`: the two stride-2 transposed convolutions as four phase convolutions (1x1, 1x2, 2x1, 2x2)
  interleaved; instance norm statistics in one float32 pass (`graph_mlx.channel_stats`) with the normalisation, ReLU
  and cast in one expression; the biases in front of a norm dropped; the 7x7 head (64 -> 1 channel) as a 1x7
  convolution to seven channels plus the sum of seven shifted rows (8.2 -> 1.6 ms, the call 59.8 -> 51.5 ms).
- `shared/teed/mlx_net.py` + `anyline/mlx_net.py`: MTEED is 58 K weights and almost all element-wise work at
  1280 px. Smish is one exponential per element in a kernel; `DoubleFusion` (24 channels at full size) is two
  kernels that never store the 24-channel maps. The line art, which was 85 of 165 ms on the CPU twin, is three
  kernels: the separable blur, `min_c(blur - x)`, and threshold + speck removal + blend in one pass (every drawn
  pixel walks its component until it has 12 pixels), with the median as `np.partition` on the host. The network and
  line art take 25 ms of the 40; the rest is the cubic resize to the detect size on the CPU (9 ms) and transfers.
  The float32 result equals the CPU portable runner's map.
- lineart gained a kernels mode on MLX (the same runner; it uses `graph_mlx`), SegNeXt b / l lost their
  `kernels float16/float32` waivers: both modes of all seven refs have passing rows.

First calls depend on the system's Metal shader cache: the very first run of a new kernel source on a machine costs
about 1 s per family and dtype (anyline 1.1 s, lineart float32 1.1 s, segnext-b float16 2.5 s); every later
process, as surveyed above, starts in 0.07 to 0.26 s. The survey was run twice and the second run recorded.

Tried, no gain: an own Winograd F(4,3) kernel for the 64- to 256-channel 3x3s of lineart (within 0.4 ms per
convolution of `mx.conv2d`); a transposed convolution as one 2x2 convolution to 4x the channels plus depth-to-space
(slower than the four phase convolutions); the lineart head with its output zero-padded to 4 or 8 channels (8.3
against 8.2 ms; 16: 16.2 ms) or in float32 (9.2 ms).

Left:

- SegNeXt float16 on s / b / l is 7 to 9% slower and 40 to 230 MB higher than the exported graph was (81.4
  against 75.0 ms, 118.9 against 111.5, 180.8 against 169.6). The export paid 1.6 to 3.0 s of first call for it,
  which the auto budget does not allow; where the hand-written float16 path loses the time was not profiled.
- lineart: the eleven instance norms and the 256-channel 3x3s of the residual blocks are what is left in the
  network; `to_detect` is 5.5 ms on the CPU.
- anyline: the cubic resize to the detect size on the CPU (9 ms) is the largest single step now.
- sapiens-seg-0.3b, oneformer-swinl and gmflow-scale1 of the same queue row: see the next section.

### Done: Sapiens, OneFormer, GMFlow (2026-11-25)

M1 Pro, `tools/speed_survey.py` run twice and the second run recorded, all goldens pass. "MLX now" is the routed
row; best MPS is the fastest MPS row of either mode:

| ref | dtype | | warm ms | first call s | peak MB | auto |
|---|---|---|---|---|---|---|
| sapiens-seg-0.3b-goliath | float16 | MLX before | 2392 | 7.32 | 3921 | – |
| | | MLX now | 1214 | 1.29 | 2967 | MLX |
| | | best MPS | 1517 | 1.59 | 3748 | |
| | float32 | MLX before | 2664 | 13.26 | 5271 | – |
| | | MLX now | 1485 | 1.98 | 4545 | MLX |
| | | best MPS | 2988 | 3.06 | 4766 | |
| oneformer-swinl-ade20k | float16 | MLX before | 1441 | 6.62 | 5416 | – |
| | | MLX export | 961 | 8.12 | 2265 | MPS (first call) |
| | | MLX now | 812 | 0.88 | 3354 | MLX |
| | | best MPS | 1161 | 1.38 | 5559 | |
| | float32 | MLX before | 1588 | 7.56 | 6397 | – |
| | | MLX export | 1109 | 7.49 | 2802 | MPS (first call) |
| | | MLX now | 919 | 1.01 | 3838 | MLX |
| | | best MPS | 1127 | 1.49 | 9492 | |
| mask2former-swinl-ade20k | float16 | MLX before | 850 | 6.12 | 3614 | MPS (first call) |
| | | MLX now | 596 | 0.65 | 2907 | MLX |
| | | best MPS | 964 | 1.17 | 4503 | |
| | float32 | MLX before | 1033 | 6.50 | 4310 | MPS (first call) |
| | | MLX now | 672 | 0.72 | 3451 | MLX |
| | | best MPS | 909 | 1.21 | 6661 | |
| gmflow-scale1-things | float16 | MLX before | 3871 | 6.06 | 9100 | – |
| | | MLX now | 1934 | 3.51 | 1698 | MLX |
| | | best MPS | 2756 | 2.90 | 7112 | |
| | float32 | MLX before | 5909 | 8.08 | 8885 | – |
| | | MLX now | 2627 | 4.53 | 1706 | MLX |
| | | best MPS | 3780 | 4.05 | 8183 | |
| gmflow-scale2-mixdata | float16 | MLX before | 8276 | 12.78 | 11508 | – |
| | | MLX now | 4097 | 6.57 | 6369 | MLX |
| | | best MPS | 6039 | 5.90 | 9667 | |
| | float32 | MLX before | 12373 | 18.85 | 11132 | – |
| | | MLX now | 5903 | 8.84 | 6408 | MLX |
| | | best MPS | 8494 | 8.34 | 10716 | |
| gmflow-scale2-sintel | float16 | MLX before | 8283 | 12.25 | 11046 | – |
| | | MLX now | 4115 | 6.51 | 6357 | MLX |
| | | best MPS | 5725 | 5.89 | 9669 | |
| | float32 | MLX before | 13073 | 17.52 | 11100 | – |
| | | MLX now | 5917 | 8.64 | 6446 | MLX |
| | | best MPS | 8697 | 8.28 | 11737 | |
| gmflow-scale2-things | float16 | MLX before | 8261 | 12.74 | 11819 | – |
| | | MLX now | 4146 | 6.66 | 6363 | MLX |
| | | best MPS | 5982 | 6.28 | 9577 | |
| | float32 | MLX before | 13356 | 18.19 | 11126 | – |
| | | MLX now | 5932 | 8.44 | 6408 | MLX |
| | | best MPS | 8489 | 8.25 | 10738 | |
| gmflow-scale2-regrefine6-kitti | float16 | MLX before | 11251 | 16.38 | 11324 | – |
| | | MLX now | 7413 | 10.92 | 6732 | MLX |
| | | best MPS | 10998 | 10.95 | 9696 | |
| | float32 | MLX before | 16667 | 23.48 | 11033 | – |
| | | MLX now | 9992 | 13.30 | 6724 | MLX |
| | | best MPS | 14645 | 14.19 | 11791 | |
| gmflow-scale2-regrefine6-mixdata | float16 | MLX before | 11296 | 16.11 | 10699 | – |
| | | MLX now | 7455 | 10.73 | 6636 | MLX |
| | | best MPS | 11156 | 11.01 | 9694 | |
| | float32 | MLX before | 16974 | 22.77 | 11313 | – |
| | | MLX now | 10070 | 13.20 | 6754 | MLX |
| | | best MPS | 14901 | 14.09 | 10778 | |
| gmflow-scale2-regrefine6-sintelft | float16 | MLX before | 10975 | 15.59 | 12341 | – |
| | | MLX now | 7371 | 10.48 | 6700 | MLX |
| | | best MPS | 10867 | 10.99 | 9689 | |
| | float32 | MLX before | 16766 | 22.10 | 10885 | – |
| | | MLX now | 9905 | 13.06 | 6777 | MLX |
| | | best MPS | 14622 | 14.16 | 10775 | |
| gmflow-scale2-regrefine6-things | float16 | MLX before | 11280 | 15.47 | 10551 | – |
| | | MLX now | 7460 | 11.10 | 6663 | MLX |
| | | best MPS | 11300 | 11.28 | 9692 | |
| | float32 | MLX before | 16556 | 21.87 | 10591 | – |
| | | MLX now | 10122 | 13.19 | 6770 | MLX |
| | | best MPS | 14869 | 14.11 | 11645 | |
| sapiens-seg-1b-goliath | float16 | MLX before | 4110 | 36.67 | 6692 | – |
| | | MLX now | 2679 | 2.81 | 4541 | MLX |
| | | best MPS | 3113 | 3.24 | 6340 | |
| | float32 | MLX before | 5247 | 45.76 | 8762 | – |
| | | MLX now | 3594 | 3.76 | 7747 | MLX |
| | | best MPS | 5099 | 5.25 | 9794 | |

"MLX export" is the exported graph with the deformable-attention custom op (an intermediate state of this work);
"MLX now" for OneFormer / Mask2Former is the hand-written network. The gmflow-scale2 and sapiens-seg-1b "MLX now"
rows need no code change beyond the region-order twin and the hand-written Sapiens network below.

- Sapiens (`sapiens/mlx_net.py`): a hand-written network, so nothing is exported and the first call is the shader
  builds only. The ViT is `mlx_vit.patches` + `mlx_vit.block` compiled as one function. The decoder's 4x4
  stride-2 transposed convolutions are four phase GEMMs, interleaved. InstanceNorm + SiLU is one Metal kernel on the
  `channel_stats` statistics, and the 1x1 convolutions are `mx.addmm`. The labels come from
  `mlx_seg.resize_argmax`. sapiens-seg-1b shares the runner.
- OneFormer / Mask2Former (`shared/mlx_maskformer.py`, `MlxMaskFormer`): one hand-written network for both,
  so nothing is exported and the first call is the shader builds only (0.65-1.0 s against 6-8 s exported). Swin-L:
  each layer is one Metal kernel for LayerNorm + the gather into (shifted) windows by a cached index table, the
  window attention (`ops.window_attention` on the fused qkv in float16: the relative-position bias for all windows,
  the shift mask added only for the border windows, which come last; SDPA with an additive bias in float32), one Metal kernel
  for the inverse gather + residual + LayerNorm, and the GELU MLP. The pixel decoder's six deformable-attention
  layers use one GEMM for the offsets and weights, the softmax and sampling locations in float32 and `ops.msda`;
  GroupNorm is `ops.channel_stats` with a float32 affine. The transformer decoder computes the attention masks per
  level from the bilinearly resized mask features and passes a boolean mask to SDPA. OneFormer's task token (once) and
  query transformer run in float32 (the float32-stage trap does not apply: nothing is replayed).
  Inference stays `mlx_seg.mask_sigmoid_rows` + a GEMM with the class probabilities, the labels
  `mlx_seg.resize_argmax`. The custom op `fastforks::msda` and `shared/maskformer/mlx_ops.py` are gone (`mlx_net` is now `shared/mlx_maskformer.py`).
- GMFlow (`_MlxTwin`, used by every GMFlow ref on MLX): the shifted-window Swin layers run in region order. The
  token permutations into plain and shifted windows are constants, built outside the export's fake mode
  (`unset_fake_temporarily`, because the lru cache would otherwise keep fake tensors). Each layer is one
  `scaled_dot_product_attention` per window group instead of a masked attention over all windows. The global
  matching attention pads the value to the query width so it also is one SDPA. Peak memory is 1.7 GB against 7-8 GB
  on MPS.

Left:

- OneFormer / Mask2Former: done, the buffer cache is 256 MB (float16) / 512 MB (float32) instead of 1 GB, 0.4-0.8 GB
  less peak ("Done: MLX memory peaks" below).
- gmflow-scale2 / regrefine6: done, the peak was not the global matching volume but the scale-2 local lookup, which
  the MLX export now records in chunks (6.4-6.8 GB to 2.6-2.9 GB, "Done: MLX memory peaks" below). The first call is
  0.5-1.3 s above MPS's (well inside the auto budget).

### Done: LoFTR (2026-11-25)

M1 Pro, 768x1024 (matched at long side 840), all four MLX goldens pass (`tools/speed_survey.py`; MLX/MPS above is
the float16 row against the best MPS row):

| ref | | warm ms | first call s | peak MB | auto |
|---|---|---|---|---|---|
| loftr-indoor | MLX before, fp16 / fp32 | 1549 / 1806 | 3.60 / 3.98 | 3675 / 4296 | – |
| | MLX now, fp16 / fp32 | 442 / 1101 | 0.50 / 0.70 | 2129 / 3312 | MLX fp16 |
| | MPS portable, fp16 / fp32 (best MPS row fp16) | 701 / 877 | 0.83 / 1.03 | 3613 / 5768 | |
| loftr-outdoor | MLX before, fp16 / fp32 | 1526 / 1788 | 3.58 / 4.71 | 3703 / 4095 | – |
| | MLX now, fp16 / fp32 | 483 / 997 | 0.56 / 0.91 | 2228 / 2809 | MLX fp16 |
| | MPS portable, fp16 / fp32 (best MPS row fp16) | 723 / 875 | 0.86 / 1.04 | 3614 / 5767 | |

The machine was on 6 % battery while charging and swapping during these surveys: the same row came out anywhere
from 430 to 950 ms (fp16) and 620 to 1270 ms (fp32) between runs, so the recorded rows are a fast reading for fp16 and
a slow one for fp32 (fp32 measured 619 / 632 / 641 ms in the fast runs, which would beat MPS too). A same-process
control (MPS portable fp16 and MLX fp16 loaded together, alternating) gave MPS 1216-1381 ms against MLX 570-597 ms.
Re-survey both on a quiet, charged machine; only fp16 is auto-routed until then.

Before, `auto` stayed on MPS: the MLX port replayed an exported graph (3.6 s first call) and the fine matching ran in
PyTorch on the CPU (about 1 s of the call). Now the whole matcher is written in `mlx.core` (`loftr/mlx_net.py`),
nothing exported:

- `_dense`, compiled per pair of image sizes: the ResNet-FPN (batch norm folded, channels last, the 196-channel maps
  widened to 224 so MLX's Winograd 3x3 takes them), the coarse transformer, and the dual-softmax as
  `exp(2 s - logsumexp_rows - logsumexp_columns)` with every reduction along the last axis (the column statistics
  come from the transposed product); "mutual maximum" is the two argmaxes agreeing.
- one host read per call (which cells matched), then `_refine`, compiled per bucket of 512 matches (ids padded,
  the padding's offsets dropped, so the match count does not recompile): window gather, `FinePreprocess`, the fine
  transformer with both images' windows as one batch in the self layers, the expected offset.
- the fine attention over 25-token windows is one Metal kernel (`window_attention`, a threadgroup per window and
  head): the coarse stage's block-diagonal head-mask GEMMs were mostly zeros there (64 -> 12 ms per layer at 7400
  matches). The layer norms are one Metal kernel with the residual fused (`layer_norm`, a simdgroup per row, float32
  statistics, float16 in and out): `mx.fast.layer_norm` with float32 weights returns float32 and took 23 ms against
  2.4 ms on a `[185k, 128]` float16 input. Refine went 380 -> 264 ms (both under contention).
- float16: the convolutions and the transformers' GEMMs. Float32: the attention sums and normalisers, layer-norm
  statistics and weights, the position encoding's sum, the similarities, dual-softmax and outputs. Golden at float16:
  indoor recall 0.9984 (needs 0.998), mean 0.0018; outdoor 0.9994, mean 0.0022 (tolerance 0.0025). A float32 backbone
  cuts the error by 3-6x (indoor recall unchanged at 0.9985); not needed.

Left: the warm fp32 rows (and the fp16 ones, for a clean reading) on a quiet machine; the coarse attention still uses
the head-mask GEMMs (two `[L, 256] x [256, 256]` products per layer, cheap at 15k tokens).

## First calls over the auto budget (2026-11-25)

`auto` takes MLX only when its first call is at most the MPS first call plus twice the MPS warm time
(`tools/gen_auto_mode.py`, `cold=True`). 203 refs had an MLX row that wins warm (and on memory) against the MPS path
`auto` would replace, but miss that budget (2026-11-25 rows, M1 Pro 16 GB). Per family: refs, the MLX / MPS warm ratio,
the MLX first call, and how far over the budget it is (132 left: coatnet, efficientformerv2 and starnet are
now in, and so are the families under "Done" below):

| family | refs | warm MLX / MPS | first call s | over budget s |
|---|---|---|---|---|
| dfine | 10 | 0.72-0.97 | 1.52-9.11 | 1.17-8.68 |
| lwdetr | 5 | 0.61-1.01 | 1.89-2.71 | 1.63-2.23 |
| rtdetrv2 | 5 | 0.84-1.03 | 1.54-2.12 | 1.18-1.58 |
| tinyvit | 5 | 0.54-0.78 | 0.97-1.18 | 0.83-1.09 |
| grounding_dino | 4 | 0.69-0.89 | 5.64-9.16 | 2.08-5.45 |
| mmseg | 4 | 0.77-0.97 | 1.61-3.64 | 0.04-2.84 |
| segformer | 4 | 0.54-0.91 | 1.05-5.57 | 0.33-5.10 |
| shvit | 4 | 0.43-0.54 | 1.19-1.46 | 0.89-1.29 |
| wd_tagger | 4 | 0.85-0.89 | 0.68-2.24 | 0.48-1.49 |
| davit | 3 | 0.56-0.59 | 1.10-1.88 | 0.53-1.66 |
| efficientformer | 3 | 0.56-0.61 | 1.01-1.56 | 0.98-1.48 |
| fastvit | 3 | 0.54-0.55 | 0.53-1.03 | 0.43-0.89 |
| las2 | 3 | 0.82-0.91 | 1.86-5.41 | 0.81-3.31 |
| perception_encoder | 3 | 0.64-0.72 | 0.86-1.79 | 0.81-1.71 |
| restormer | 3 | 0.59-0.75 | 3.49-4.03 | 0.02-0.96 |
| rtmo | 3 | 0.72-1.03 | 1.39-1.54 | 0.67-1.21 |
| u2net | 3 | 0.56-0.83 | 2.22-4.97 | 1.58-4.36 |
| vitpose | 3 | 0.86-0.92 | 1.41-2.12 | 0.49-0.88 |
| birefnet | 2 | 0.81-0.91 | 5.18-7.28 | 3.30-3.39 |
| detr | 2 | 0.92-0.95 | 1.51-1.71 | 1.01-1.11 |
| foundationstereo | 2 | 0.93-1.01 | 59.93-127.25 | 1.78-48.38 |
| inspyrenet | 2 | 0.66-0.97 | 4.70-5.44 | 2.40-3.86 |
| isnet | 2 | 0.94-0.94 | 4.95-6.01 | 4.13-5.28 |
| loma | 2 | 0.90-1.02 | 4.82-5.86 | 1.83-2.43 |
| nafnet | 2 | 0.52-0.79 | 2.38-3.10 | 0.92-1.64 |
| parseq | 2 | 0.30-0.76 | 4.86-6.61 | 4.54-6.21 |
| pointdit | 2 | 0.94-1.03 | 8.72-23.79 | 7.57-20.70 |
| rtmdet | 2 | 0.91-0.98 | 1.50-1.93 | 1.17-1.22 |
| sea_raft | 2 | 0.74-0.83 | 1.62-2.02 | 0.79-0.85 |
| yunet | 2 | 0.91-1.03 | 1.30-1.54 | 1.12-1.35 |

One ref each (over budget, s): bridgedepth 4.23, clipseg 1.96, compact 1.28, deit 0.57, depthsplat 4.34, efficientvit 1.19, eomt 3.92, eva02 1.40, flowseek 4.90, geocalib 4.35, hrnet 1.57, inception_v3 0.94, lineart_anime 2.36, mask2former 3.09, megaloc 7.16, mlsd 1.72, mobilenetv4 0.75, nsfw_vit 0.58, oneformer 4.42, patchmatchnet 20.51, pidinet 0.70, raft 0.19, realesrgan 4.77, recover 0.50, rfdetr_keypoint 2.60, romav1 2.40, rt_monster_plusplus 2.57, sam2 1.04, siglip 0.80, span 1.08, swin 1.90, teed 1.67, unik3d 0.39, vggt_omega 1.30, vit 0.54, yolox 0.99.

Owned elsewhere: dfine, detr, rtdetr (detection), oneformer, mask2former, geocalib. Not on the list: aliked-flexglue
(MLX fp32 938 ms, 4.2 s first call) has no MPS row with a passing golden to compare against.

Nearly in: mmseg deeplabv3 (0.04 s over), restormer-sidd (0.02 s), unik3d (0.39 s). Most of the rest are exported graphs whose translation and first compile take
0.5-2 s on small classifiers; a hand-written network (no export) is the fix there.

### Done: SEA-RAFT and RAFT (2026-11-25)

M1 Pro, 1080x1920, all eleven MLX goldens pass; second of two surveys recorded (the two agreed within 3 %). `auto`
now takes MLX float16 for every ref: new for raft-small, sea-raft-s-spring and sea-raft-m-spring, whose first calls
were over the budget.

| ref | | warm ms | first call s | peak MB | auto |
|---|---|---|---|---|---|
| sea-raft-m (kitti, things alike) | MLX before, fp16 / fp32 | 1011 / 1330 | 2.72 / 2.99 | 2583 / 2719 | MLX fp16 |
| | MLX now, fp16 / fp32 | 928 / 1296 | 0.97 / 1.31 | 2002 / 2383 | MLX fp16 |
| | MPS kernels fp16 | 1221 | 1.31 | 4752 | |
| sea-raft-m-spring | MLX before | 281 / 345 | 2.02 / 2.04 | 1484 / 1448 | – |
| | MLX now | 265 / 319 | 0.30 / 0.36 | 1023 / 1203 | MLX fp16 |
| | MPS kernels fp16 | 340 | 0.49 | 1621 | |
| sea-raft-s (kitti alike) | MLX before | 665 / 957 | 2.10 / 2.42 | 2512 / 2716 | MLX fp16 |
| | MLX now | 617 / 832 | 0.65 / 0.84 | 2019 / 2274 | MLX fp16 |
| | MPS kernels fp16 | 833 | 0.91 | 4667 | |
| sea-raft-s-spring | MLX before | 172 / 229 | 1.62 / 1.76 | 1401 / 1382 | – |
| | MLX now | 167 / 218 | 0.20 / 0.24 | 985 / 1147 | MLX fp16 |
| | MPS kernels fp16 | 234 | 0.37 | 1527 | |
| raft-large (kitti, things alike) | MLX before | 996 / 1350 | 2.56 / 3.12 | 2004 / 2211 | MLX fp16 |
| | MLX now | 916 / 1348 | 0.96 / 1.40 | 1829 / 2051 | MLX fp16 |
| | MPS kernels fp16 | 1351 | 1.48 | 3647 | |
| raft-small | MLX before | 332 / 450 | 1.90 / 2.87 | 1645 / 1861 | – |
| | MLX now | 294 / 403 | 0.33 / 0.45 | 1092 / 1629 | MLX fp16 |
| | MPS kernels fp16 | 386 | 0.95 | 2482 | |

Before, both ports replayed an exported graph (`raft/mlx.py`, `sea_raft/mlx.py`, a PyTorch regroup for the export):
its translation and compiles were 1.5-3 s of each first call. Now each network is written in `mlx.core`
(`raft/mlx_net.py`, `sea_raft/mlx_net.py`), weights copied from the PyTorch twin built on the CPU, nothing exported:

- encoders channels last, batch norm folded, instance norm from float32 statistics (`ops.channel_stats`, the
  conv bias before it dropped). Evaluated block by block and one image at a time: built as one lazy graph over the
  pair, the 1/2-resolution convs' transients piled up to 3.4-3.8 GB of MLX peak (footprint 3274 MB on sea-raft-m,
  above the export's 2583); block by block the encoder peak is under 0.5 GB.
- no correlation volume: `graph_mlx.ops.corr_windows` on fmap1 and the 2x2-pooled fmap2 levels.
- one compiled update step. RAFT's GRUs convolve the unchanging context once per call (with the biases), z and r
  as one convolution; motion features zero-padded to multiples of 32 with the flow last, the motion conv's outputs
  padded to MLX's Winograd sizes. Float32: flow state, its 7x7 conv, the windows, the upsampling; SEA-RAFT's
  128 -> 128 encoder convs (MLX's half Winograd misses the golden there).

Left: the Spring variants' 512 MB buffer cache was tuned on the exported port; not re-tuned.

### Done: RF-DETR (2026-11-25)

M1 Pro, 800x1344, all ten MLX goldens pass (fp16 and fp32 alike); second of two surveys recorded (the seg refs
surveyed again on a busy machine, load average 4-6). `auto` now takes MLX float16 for every `-coco` ref: before,
each first call was 1.6-1.9 s over the budget and `auto` stayed on MPS.

| ref | | warm ms | first call s | peak MB | auto |
|---|---|---|---|---|---|
| rf-detr-n | MLX before, fp16 / fp32 | 19.0 / 21.0 | 1.82 / 1.86 | 657 / 714 | MPS |
| | MLX now, fp16 / fp32 | 19.1 / 20.9 | 0.08 / 0.08 | 594 / 658 | MLX fp16 |
| | MPS portable fp32 | 31.8 | 0.18 | 1718 | |
| rf-detr-s | MLX before | 28.0 / 32.6 | 2.13 / 1.99 | 679 / 736 | MPS |
| | MLX now | 28.6 / 33.1 | 0.18 / 0.12 | 656 / 727 | MLX fp16 |
| | MPS upstream fp32 | 59.2 | 0.18 | 2129 | |
| rf-detr-m | MLX before | 33.3 / 39.8 | 2.10 / 2.10 | 740 / 780 | MPS |
| | MLX now | 34.8 / 40.2 | 0.08 / 0.11 | 697 / 785 | MLX fp16 |
| | MPS portable fp16 | 55.5 | 0.14 | 1660 | |
| rf-detr-l | MLX before | 46.9 / 56.4 | 2.20 / 2.20 | 731 / 798 | MPS |
| | MLX now | 50.7 / 56.4 | 0.09 / 0.19 | 726 / 812 | MLX fp16 |
| | MPS upstream fp32 | 98.3 | 0.20 | 1938 | |
| rf-detr-seg-n | MLX before | 23.8 / 27.8 | 2.00 / 2.00 | 730 / 820 | MPS |
| | MLX now | 24.5 / 29.6 | 0.08 / 0.09 | 628 / 718 | MLX fp16 |
| | MPS portable fp32 | 44.8 | 0.14 | 1737 | |
| rf-detr-seg-s | MLX before | 30.2 / 38.0 | 2.02 / 2.05 | 729 / 824 | MPS |
| | MLX now | 31.1 / 37.7 | 0.09 / 0.08 | 668 / 740 | MLX fp16 |
| | MPS portable fp16 | 50.1 | 0.14 | 1651 | |
| rf-detr-seg-m | MLX before | 39.9 / 50.9 | 2.20 / 2.16 | 821 / 875 | MPS |
| | MLX now | 41.3 / 50.5 | 0.10 / 0.10 | 733 / 809 | MLX fp16 |
| | MPS portable fp16 | 64.7 | 0.16 | 1668 | |
| rf-detr-seg-l | MLX before | 50.6 / 65.1 | 2.18 / 2.18 | 814 / 884 | MPS |
| | MLX now | 53.0 / 67.0 | 0.10 / 0.11 | 738 / 829 | MLX fp16 |
| | MPS portable fp32 | 89.2 | 0.18 | 1741 | |
| rf-detr-seg-xl | MLX before | 84.7 / 117.0 | 2.28 / 2.33 | 859 / 986 | MPS |
| | MLX now | 90.2 / 113.6 | 0.13 / 0.16 | 840 / 994 | MLX fp16 |
| | MPS portable fp16 | 123.8 | 0.22 | 1669 | |
| rf-detr-seg-2xl | MLX before | 136.5 / 181.1 | 2.56 / 2.72 | 936 / 1083 | MPS |
| | MLX now | 141.6 / 179.8 | 0.18 / 0.22 | 994 / 1187 | MLX fp16 |
| | MPS portable fp16 | 184.5 | 0.33 | 1698 | |

Before, the port exported the PyTorch network on the first call and replayed the graph (1.8-2.7 s of translation
and compiles). Now the network is written in `mlx.core` (`shared/rfdetr/mlx_net.py`), weights copied from the
PyTorch twin built on the CPU, nothing exported (`_MlxPortable`, `mlx_wrap.port(..., attrs=())`):

- DINOv2 windowed backbone through `mlx_vit.block` (windows folded into the batch, the global blocks on the whole
  map), the patch embedding one `addmm`. One block in flight (`async_eval` this block, wait on the one before): as
  one lazy graph, or with `async_eval` alone, its transients reached 160-460 MB of MLX peak in float32 and the
  footprint ended above the export's; waiting on every block idled the GPU (rf-detr-n fp16 backbone 12.1 -> 15.2
  ms; pipelined 12.0 ms, +10 MB).
- From the projector on in float32: projector, two-stage top-k, decoder (`graph_mlx.ops.msda` on float32 sampling
  points), box and class heads. With the projector in float16, seg-m's boxes missed the golden (0.41) and seg-s /
  seg-m scores flipped near-tied top-k picks.
- Seg mask head in the run dtype, evaluated block by block at R/4 (lazy, seg-xl fp32 had +190 MB of MLX peak).
- Weights cast by NumPy before `mx.array` and the build's buffer cache cleared: no float32 copies left cached.

Left: rf-detr-seg-2xl's peak is 58 / 104 MB (6-10 %) above the exported port's, and the fp16 seg rows are 2-6 %
slower warm (within a busy machine's noise, but consistently on that side); the load footprint is 80-170 MB higher
(the MLX weights now exist at load). `pose/models/rfdetr_keypoint` (2.60 s over the budget) still uses the export.

### Done: RF-DETR Keypoint (2026-11-25)

M1 Pro, 1080x1920, MLX goldens pass (fp16 and fp32). `auto` now takes MLX float16 (it was 2.60 s over the budget).

| ref | | warm ms | first call s | peak MB | auto |
|---|---|---|---|---|---|
| rf-detr-keypoint-preview | MLX before, fp16 / fp32 | 67.0 / 81.4 | 3.61 / 3.67 | 915 / 971 | MPS |
| | MLX now, fp16 / fp32 (run 2; run 1 65.9 / 79.0) | 64.0 / 74.5 | 0.11 / 0.11 | 978 / 1034 | MLX fp16 |
| | MPS portable fp32 | 147.8 | 0.72 | 1830 | |

`shared/rfdetr/mlx_net.py` gained the GroupPose keypoint branch: the keypoint-only cross-attention projector,
per decoder layer the instance-keypoint self-attention (`mx.fast.scaled_dot_product_attention` over `1 + K` tokens
per query, the class mask additive), the keypoint deformable cross-attention (`msda` on the keypoint projector's
memory) and FFN, then the keypoint head and the visibility boost of the class logits, all float32 like the
decoder. The keypoint query initializer runs once at load (it only depends on the query weights).

Left: the peak is 60-63 MB (6 %) above the exported port's, the load footprint 120-165 MB higher (the MLX weights
exist at load, as for RF-DETR; the PyTorch twin is freed, checked). Only the paths this checkpoint uses are written
(downscale 1, no inter-instance attention, no registers); others raise `NotImplementedError`.

### Done: mmseg (FCN, PSPNet, DeepLabV3 / V3+, HRNet; 2026-11-25)

M1 Pro, 1024x2048, MLX goldens pass (fp16 and fp32, both modes). `auto` now takes MLX kernels float16 for fcn,
deeplabv3 and deeplabv3plus (pspnet already did; hrnet stays on MPS: its kernels first call is 1.26 s, the budget
0.80 s, and portable float16 is 240 vs 228 ms warm).

| ref | | warm ms | first call s | peak MB | auto |
|---|---|---|---|---|---|
| fcn-r101-d8-ade20k | MLX before, kernels fp16 / fp32 | 358.3 / 490.3 | 1.63 / 1.73 | 1373 / 1803 | MPS |
| | MLX now, kernels fp16 / fp32 (run 2; run 1 325.6 / 433.8) | 365.8 / 528.5 | 0.52 / 0.92 | 1391 / 1936 | MLX kernels fp16 |
| | MPS portable fp16 | 405.2 | 0.52 | 1875 | |
| pspnet-r101-d8-ade20k | MLX before, kernels fp16 / fp32 | 374.6 / 511.3 | 1.73 / 1.82 | 1450 / 2116 | MLX kernels fp16 |
| | MLX now, kernels fp16 / fp32 (run 2; run 1 385.9 / 502.8) | 376.2 / 498.3 | 0.49 / 0.62 | 1553 / 2159 | MLX kernels fp16 |
| | MPS portable fp16 | 410.8 | 1.22 | 1945 | |
| deeplabv3-r101-d8-ade20k | MLX before, kernels fp16 / fp32 | 441.2 / 675.4 | 1.75 / 2.09 | 1426 / 1770 | MPS |
| | MLX now, kernels fp16 / fp32 (run 2; run 1 400.5 / 588.7) | 444.0 / 600.7 | 0.56 / 0.68 | 1542 / 2055 | MLX kernels fp16 |
| | MPS portable fp16 | 527.9 | 0.65 | 2010 | |
| deeplabv3plus-r101-d8-ade20k | MLX before, kernels fp16 / fp32 | 333.0 / 462.8 | 1.68 / 1.76 | 1383 / 1879 | MPS |
| | MLX now, kernels fp16 / fp32 (run 2; run 1 377.4 / 475.8) | 359.4 / 478.2 | 0.45 / 0.52 | 1552 / 2135 | MLX kernels fp16 |
| | MPS portable fp16 | 430.2 | 0.56 | 1891 | |
| hrnet-w48-fcn-ade20k | MLX before, portable fp16 / fp32 | 220.3 / 282.2 | 3.64 / 3.69 | 1112 / 1424 | MPS |
| | MLX now, portable fp16 / fp32 (run 2; run 1 248.2 / 265.8) | 240.6 / 267.2 | 0.27 / 0.30 | 1258 / 1463 | MPS |
| | MLX now, kernels fp16 / fp32 (run 2; run 1 209.0 / 267.6) | 233.6 / 262.2 | 1.26 / 0.52 | 1500 / 1567 | |
| | MPS portable fp16 | 228.3 | 0.34 | 2044 | |

`segmentation/models/mmseg/mlx_net.py` writes the folded ResNetV1c / HRNet backbones and the FCN, PSP, ASPP and
depthwise-separable ASPP heads in `mlx.core`: 1 x 1 convs as matrix products, depthwise convs the shared kernel, kernels
mode the `conv_mlx` Winograd and direct convs (the translator's rules). Each block, HR module and head conv is its own
step (`_step`: `async_eval` it, then wait for the step before): MLX frees a command buffer's transients only when it
completes, so the head's Winograd convs in one lazy graph held them all (fcn fp32 MLX peak 1746 MB, now 1263; the
exported port 1235), while unbounded `async_eval` let Python run ahead (416 ms / 1848 MB vs depth 1 417 ms / 1756 MB).

Left: the footprint peaks are 110-170 MB (6-8 %) above the exported port's (deeplabv3 fp32 measured in one process:
load 986 vs 646 MB, calls 2010-2043 vs 1865-1930): the MLX weights exist at load, as for RF-DETR, while the MLX peak of
the call itself matches. Warm times moved by -10 to +8 % between the two runs (the shared Mac); deeplabv3plus fp16 is
8-13 % slower in both runs (the dilated depthwise ASPP convs), hrnet fp16 portable 9 %. 5 refs, all hand-written.

### Done: UniK3D (2026-11-25)

M1 Pro, 994x1482, MLX goldens pass (fp16 and fp32). `auto` now takes MLX portable float16 (it took MPS: the exported
port's 3.9 s first call was over the 3.48 s budget).

| ref | | warm ms | first call s | peak MB | auto |
|---|---|---|---|---|---|
| unik3d-vitl | MLX before, portable fp16 / fp32 | 947.3 / 1229.7 | 3.87 / 3.92 | 1830 / 3465 | MPS |
| | MLX now, portable fp16 / fp32 (run 2; run 1 920.7 / 1405.2) | 934.6 / 1266.2 | 0.94 / 1.78 | 1948 / 3114 | MLX portable fp16 |
| | MPS portable fp16 / fp32 | 1129.4 / 1217.5 | 1.22 / 1.39 | 4036 / 4001 | |

`depth/models/unik3d/mlx_net.py` writes the network in `mlx.core`: the DINOv2 ViT-L encoder on the shared `mlx_vit`
blocks, the angular module and the rays in float32 (camera tokens, spherical harmonics, the antialiased ray
downsampling as two matrix products), the radial decoder with its norms' affines folded, the transposed convs as one
GEMM and a depth-to-space, 1 x 1 convs as matrix products and the bilinear resizes on the shared NHWC kernel; the
spherical harmonics and the position-table resize are shared with the torch network (`net.rsh_terms`,
`net.pos_table`).

Left: fp16 peaks 118 MB (6 %) above the exported port's, the MLX weights at load (as for RF-DETR and mmseg); fp32 warm
+3 % in run 2 and +14 % in run 1 (the shared Mac; fp32 peak -351 MB). 1 ref, hand-written.

### Done: Restormer (2026-11-25)

M1 Pro, 512x512, MLX goldens pass (fp16 and fp32). `auto` now takes MLX portable float16 for all three (it took MPS:
the exported port's 3.5-4.0 s first call was over the 3.1-3.5 s budget).

| ref | | warm ms | first call s | peak MB | auto |
|---|---|---|---|---|---|
| restormer-sidd | MLX before, portable fp16 / fp32 | 665.2 / 1235.5 | 3.52 / 4.26 | 2136 / 2570 | MPS |
| | MLX now, portable fp16 / fp32 (run 2; run 1 549.3 / 795.1) | 550.7 / 796.1 | 0.57 / 0.80 | 2264 / 3110 | MLX portable fp16 |
| | MPS portable fp16 / fp32 | 1132.1 / 1112.0 | 1.24 / 1.29 | 3675 / 5777 | |
| restormer-deblur | MLX before, portable fp16 / fp32 | 600.7 / 1132.1 | 3.49 / 4.05 | 2046 / 2706 | MPS |
| | MLX now, portable fp16 / fp32 (run 2; run 1 554.9 / 804.2) | 553.8 / 808.8 | 0.59 / 0.87 | 2195 / 3075 | MLX portable fp16 |
| | MPS portable fp16 / fp32 | 990.4 / 988.8 | 1.10 / 1.16 | 3651 / 4726 | |
| restormer-derain | MLX before, portable fp16 / fp32 | 736.5 / 1547.5 | 4.03 / 4.39 | 2048 / 2658 | MPS |
| | MLX now, portable fp16 / fp32 (run 2; run 1 553.4 / 807.3) | 551.5 / 805.9 | 0.57 / 0.83 | 2262 / 3078 | MLX portable fp16 |
| | MPS portable fp16 / fp32 | 987.6 / 995.2 | 1.10 / 1.16 | 3653 / 4728 | |

`restoration/models/restormer/mlx_net.py` writes the U-Net in `mlx.core`: the LayerNorms on the shared row kernel
(new `center=False` for the BiasFree norm) with their affines folded into the 1 x 1 convs after them, MDTA's `q^T k`
and norms as one kernel (`token_gram`) with `project_out` multiplied into the `[C, C]` attention, GDFN's depthwise
conv + gelu + product as one kernel (`dw_gate`), the 3 x 3 convs through `mlx_graph._conv2d`. Each block's attention
and FFN halves are depth-1 steps (`_step`): the blocks as unbounded `async_eval` steps held 3466-3546 MB per sidd
fp32 call, the halves 2982 MB, synchronous 2600-2829 MB but 1050 ms. `restormer/mlx_ops.py` (the export's op
overrides) is gone.

Left: peaks +130-220 MB fp16 and +370-540 MB fp32 above the exported port's (sidd fp32 call footprint 2982 vs
2443-2500 MB in one process): the level-1 transients (qkv, its depthwise output, the 2.66x FFN hidden) of two halves
in flight; still 1.6-2.7 GB under MPS. Warm -8 to -48 %. 3 refs, hand-written.

### Done: RTMDet (2026-11-25)

M1 Pro, 800x1344, MLX goldens pass (fp16 and fp32). `auto` now also takes MLX portable float16 for rtmdet-m-person,
rtmdet-tiny-coco and rtmdet-x-coco (MPS before: the exported port's 1.5-2.3 s first call was over budget); the other
four stay MLX portable float16.

| ref | | warm ms | first call s | peak MB | auto |
|---|---|---|---|---|---|
| rtmdet-tiny-coco | MLX before, portable fp16 / fp32 | 24.4 / 32.4 | 1.93 / 1.78 | 618 / 703 | MPS |
| | MLX now, portable fp16 / fp32 (run 2; run 1 19.0 / 20.1) | 19.7 / 20.7 | 0.59 / 0.79 | 518 / 570 | MLX portable fp16 |
| | MPS portable fp16 / fp32 | 27.0 / 28.6 | 0.65 / 0.71 | 1545 / 1551 | |
| rtmdet-nano-person | MLX before, portable fp16 / fp32 | 8.9 / 9.3 | 2.31 / 2.22 | 417 / 437 | MLX portable fp16 |
| | MLX now, portable fp16 / fp32 (run 2; run 1 6.4 / 6.9) | 6.7 / 7.4 | 0.57 / 0.59 | 367 / 373 | MLX portable fp16 |
| | MPS portable fp16 / fp32 | 17.8 / 19.3 | 2.46 / 2.46 | 1426 / 1426 | |
| rtmdet-s-coco | MLX before, portable fp16 / fp32 | 25.9 / 33.0 | 1.30 / 1.28 | 721 / 800 | MLX portable fp16 |
| | MLX now, portable fp16 / fp32 (run 2; run 1 19.9 / 23.5) | 22.3 / 24.3 | 0.59 / 0.61 | 635 / 737 | MLX portable fp16 |
| | MPS portable fp16 / fp32 | 31.0 / 33.6 | 2.43 / 2.49 | 1636 / 1648 | |
| rtmdet-m-coco | MLX before, portable fp16 / fp32 | 50.1 / 60.2 | 1.62 / 1.60 | 921 / 1077 | MLX portable fp16 |
| | MLX now, portable fp16 / fp32 (run 2; run 1 40.2 / 48.5) | 43.7 / 51.2 | 0.61 / 0.57 | 958 / 1089 | MLX portable fp16 |
| | MPS portable fp16 / fp32 | 51.4 / 56.0 | 2.37 / 2.39 | 1869 / 1945 | |
| rtmdet-m-person | MLX before, portable fp16 / fp32 | 47.7 / 60.1 | 1.50 / 1.41 | 880 / 982 | MPS |
| | MLX now, portable fp16 / fp32 (run 2; run 1 39.2 / 48.3) | 41.5 / 51.1 | 0.07 / 0.09 | 830 / 997 | MLX portable fp16 |
| | MPS portable fp16 / fp32 | 48.8 / 53.4 | 0.24 / 0.23 | 1753 / 1825 | |
| rtmdet-l-coco | MLX before, portable fp16 / fp32 | 74.9 / 98.7 | 1.85 / 1.79 | 928 / 1060 | MLX portable fp16 |
| | MLX now, portable fp16 / fp32 (run 2; run 1 61.6 / 72.6) | 63.9 / 77.2 | 0.63 / 0.74 | 1096 / 1434 | MLX portable fp16 |
| | MPS portable fp16 / fp32 | 75.8 / 85.1 | 2.45 / 2.55 | 1941 / 1915 | |
| rtmdet-x-coco | MLX before, portable fp16 / fp32 | 126.5 / 162.5 | 2.14 / 2.15 | 1219 / 1516 | MPS |
| | MLX now, portable fp16 / fp32 (run 2; run 1 111.7 / 125.5) | 113.5 / 137.9 | 0.75 / 0.71 | 1478 / 1899 | MLX portable fp16 |
| | MPS portable fp16 / fp32 | 115.7 / 128.0 | 2.45 / 2.56 | 2124 / 2166 | |

`detection/models/rtmdet/mlx_net.py` writes CSPNeXt, the PAFPN and the shared-conv head in `mlx.core` from the new
`shared/cspnext/mlx_net.py` layers (RTMPose / RTMW's port moved onto them too): convs `mx.conv2d` (the translator's
`_conv2d` dispatch raised rtmdet-x fp32 to 2182 MB), the 5 x 5 depthwise convs the shared depthwise kernel, SiLU in
float32, the SPP's 9 / 13 pools as repeated 5 x 5 ones. Each stage, neck block and head level is a depth-1 step
(`csp.stepped`): one compiled graph of the whole detector held all its transients (rtmdet-x fp32 call footprint
1860 MB, stepped ~1800 MB). Warm -10 to -36 %, first call 1.3-2.3 -> 0.07-0.79 s.

Left: peaks of l / x +170-380 MB above the exported port's (x fp32 1899 vs 1516 MB; the load peak alone 1269 vs
1163 MB, the stepped call's transients the rest); s / tiny / nano 50-130 MB lower, m about level; all 0.4-1.1 GB under
MPS. 7 refs, hand-written.

### Done: YOLOX (2026-11-25)

M1 Pro, 800x1344, MLX goldens pass (portable and kernels, fp16 and fp32). `auto` now takes MLX for yolox-m too (kernels
float32; its kernels float16 first call 0.33 s is just over the 0.33 s budget) and kernels float16 for yolox-l / -x
(portable float16 before).

| ref | | warm ms | first call s | peak MB | auto |
|---|---|---|---|---|---|
| yolox-tiny | MLX before, portable fp16 / fp32 | 13.4 / 15.1 | 1.54 / 1.55 | 454 / 502 | MLX kernels fp16 |
|  | MLX before, kernels fp16 / fp32 | 12.6 / 14.5 | 1.74 / 1.55 | 470 / 538 |  |
|  | MLX now, portable fp16 / fp32 (run 2; run 1 9.8 / 10.5) | 9.8 / 10.4 | 0.50 / 0.67 | 417 / 459 | MLX kernels fp16 |
|  | MLX now, kernels fp16 / fp32 (run 2; run 1 9.0 / 9.8) | 9.1 / 9.9 | 0.53 / 0.54 | 427 / 472 |  |
| | MPS portable fp16 / fp32 | 20.1 / 20.1 | 2.69 / 3.29 | 1492 / 1497 | |
| yolox-s | MLX before, portable fp16 / fp32 | 22.4 / 28.6 | 1.26 / 1.25 | 607 / 666 | MLX kernels fp16 |
|  | MLX before, kernels fp16 / fp32 | 20.8 / 28.8 | 1.29 / 1.23 | 618 / 672 |  |
|  | MLX now, portable fp16 / fp32 (run 2; run 1 17.7 / 21.1) | 17.6 / 21.0 | 0.51 / 0.52 | 539 / 646 | MLX kernels fp16 |
|  | MLX now, kernels fp16 / fp32 (run 2; run 1 16.0 / 19.7) | 16.1 / 19.7 | 0.55 / 0.56 | 543 / 640 |  |
| | MPS portable fp16 / fp32 | 30.7 / 33.4 | 2.72 / 2.72 | 1542 / 1556 | |
| yolox-m | MLX before, portable fp16 / fp32 | 44.6 / 51.8 | 1.32 / 1.28 | 736 / 921 | MPS |
|  | MLX now, portable fp16 / fp32 (run 2; run 1 35.4 / 41.3) | 36.2 / 41.2 | 0.06 / 0.07 | 704 / 859 | MLX kernels fp32 |
|  | MLX now, kernels fp16 / fp32 (run 2; run 1 30.3 / 36.7) | 30.3 / 35.7 | 0.33 / 0.10 | 799 / 874 |  |
| | MPS portable fp16 / fp32 | 50.0 / 55.2 | 0.23 / 0.23 | 1640 / 1703 | |
| yolox-l | MLX before, portable fp16 / fp32 | 69.6 / 92.9 | 1.53 / 1.49 | 851 / 976 | MLX portable fp16 |
|  | MLX now, portable fp16 / fp32 (run 2; run 1 57.9 / 69.3) | 58.4 / 69.1 | 0.56 / 0.56 | 1021 / 1307 | MLX kernels fp16 |
|  | MLX now, kernels fp16 / fp32 (run 2; run 1 53.4 / 60.4) | 53.9 / 60.4 | 0.63 / 0.64 | 1104 / 1286 |  |
| | MPS portable fp16 / fp32 | 79.4 / 88.7 | 2.88 / 3.41 | 1861 / 1829 | |
| yolox-x | MLX before, portable fp16 / fp32 | 121.3 / 152.2 | 1.70 / 1.60 | 1229 / 1435 | MLX portable fp16 |
|  | MLX now, portable fp16 / fp32 (run 2; run 1 103.6 / 119.8) | 102.9 / 119.0 | 0.64 / 0.14 | 1350 / 1675 | MLX kernels fp16 |
|  | MLX now, kernels fp16 / fp32 (run 2; run 1 93.5 / 99.4) | 93.9 / 101.4 | 0.27 / 0.28 | 1522 / 1703 |  |
| | MPS portable fp16 / fp32 | 123.3 / 134.6 | 2.83 / 0.32 | 2036 / 2075 | |

`detection/models/yolox/mlx_net.py` writes the Focus stem, CSPDarknet, the PAFPN and the decoupled head in `mlx.core`
on the `shared/cspnext/mlx_net.py` layers, the convs dispatched as the graph translator does (`graph`: portable
`_conv2d`, kernels the `conv_mlx` Winograd / direct convs; 1 x 1 convs `mx.conv2d`, `gemm1x1=False` as before). SiLU
in the run dtype (`csp.run_dtype_silu`): the float32 one put yolox-m portable / kernels and yolox-s kernels float16
just past their golden limits (boxes p99 0.511 of 0.51, scores p99 0.0049), as the exported network did it passes.
Each stage, neck block and head level a depth-1 step (`csp.stepped`). The cspnext convs keep one MLX copy of each
weight (the GEMM takes the OHWI weight's transposed view, the Winograd cache key is a shape stand-in): two copies put
yolox-x fp32 at 2057 MB. Warm -15 to -32 %, first call 1.2-1.7 -> 0.06-0.67 s.

Left: peaks of l / x above the exported port's (l fp32 1307 vs 976, x fp32 1675 vs 1435 MB; the load peak is most
of it: the torch network and its MLX copy coexist while the weights are copied); tiny / s / m lower or level; all
0.4-1.1 GB under MPS. 5 refs, hand-written.

### Done: RTMO (2026-11-25)

M1 Pro, 1080x1920 images (letterboxed to 640 / 416), MLX goldens pass (fp16 and fp32). `auto` now takes MLX portable
float16 for all four (MPS before: the exported port's 1.4-1.6 s first call was over the 0.6-1.0 s budget).

| ref | | warm ms | first call s | peak MB | auto |
|---|---|---|---|---|---|
| rtmo-t | MLX before, portable fp16 / fp32 | 14.4 / 16.2 | 1.39 / 1.36 | 596 / 673 | MPS |
| | MLX now, portable fp16 / fp32 (run 2; run 1 11.7 / 12.3) | 11.8 / 12.3 | 0.05 / 0.06 | 486 / 534 | MLX portable fp16 |
| | MPS portable fp16 / fp32 | 19.9 / 21.0 | 0.68 / 0.69 | 1506 / 1523 | |
| rtmo-s | MLX before, portable fp16 / fp32 | 25.6 / 33.8 | 1.47 / 1.46 | 763 / 818 | MPS |
| | MLX now, portable fp16 / fp32 (run 2; run 1 18.6 / 21.7) | 19.0 / 21.2 | 0.05 / 0.07 | 607 / 679 | MLX portable fp16 |
| | MPS portable fp16 / fp32 | 31.0 / 32.1 | 0.37 / 0.35 | 1560 / 1577 | |
| rtmo-m | MLX before, portable fp16 / fp32 | 45.0 / 53.2 | 1.54 / 1.47 | 999 / 1074 | MPS |
| | MLX now, portable fp16 / fp32 (run 2; run 1 34.7 / 38.9) | 35.1 / 38.7 | 0.06 / 0.08 | 917 / 1039 | MLX portable fp16 |
| | MPS portable fp16 / fp32 | 43.9 / 47.6 | 0.24 / 0.24 | 1802 / 1879 | |
| rtmo-l | MLX before, portable fp16 / fp32 | 71.9 / 88.9 | 1.64 / 1.60 | 1171 / 1235 | MPS |
| | MLX now, portable fp16 / fp32 (run 2; run 1 54.5 / 62.1) | 55.0 / 62.0 | 0.07 / 0.09 | 1188 / 1280 | MLX portable fp16 |
| | MPS portable fp16 / fp32 | 61.9 / 68.8 | 0.36 / 0.27 | 1829 / 1869 | |

`pose/models/rtmo/mlx_net.py` writes the 6 x 6 stem, CSPDarknet, the hybrid encoder (the post-norm transformer layer
on the stride-32 map, the CSPRep top-down / bottom-up passes) and the head in `mlx.core` on the cspnext layers; the
person logit's 1 x 1 conv float32 and float16 Winograd convs in float32 (`half_wino_f32`) as the exported port, SiLU
in the run dtype (`csp.run_dtype_silu`: the float32 one put rtmo-t float16 past its golden limit). Each stage, neck
block and head level a depth-1 step: the whole network as one compiled graph peaked at 1282 / 1536 MB for rtmo-l.
The DCC stays PyTorch. Warm -18 to -37 %, first call 1.4-1.6 -> 0.05-0.09 s.

Left: rtmo-l peaks +17 / +45 MB over the exported port's; t / s / m 80-140 MB lower; all 0.6-1.0 GB under MPS.
4 refs, hand-written.

### Done: MLX memory peaks (2026-11-25)

M1 Pro, `tools/speed_survey.py`, each ref surveyed twice and the second run recorded; all goldens pass. Warm ms /
first call s / peak footprint MB, float16 then float32; the best MPS row is the one with the lowest peak (all
float16 portable).

| ref | MLX before | MLX now | best MPS peak |
|---|---|---|---|
| oneformer-swinl-ade20k | 812 / 0.88 / 3354, 919 / 1.01 / 3838 | 824 / 0.90 / 2587, 924 / 1.06 / 3339 | 1161 / 1.38 / 5559 |
| mask2former-swinl-ade20k | 596 / 0.65 / 2907, 672 / 0.72 / 3451 | 607 / 0.68 / 2149, 692 / 0.87 / 3017 | 964 / 1.17 / 4503 |
| gmflow-scale2-things | 4146 / 6.66 / 6363, 5932 / 8.44 / 6408 | 4167 / 6.83 / 2554, 5990 / 8.73 / 2605 | 5982 / 6.28 / 9577 |
| gmflow-scale2-mixdata | 4097 / 6.57 / 6369, 5903 / 8.84 / 6408 | 4132 / 6.80 / 2559, 5997 / 8.77 / 2586 | 6039 / 5.90 / 9667 |
| gmflow-scale2-sintel | 4115 / 6.51 / 6357, 5917 / 8.64 / 6446 | 4129 / 6.90 / 2494, 5979 / 8.81 / 2648 | 5725 / 5.89 / 9669 |
| gmflow-scale2-regrefine6-things | 7460 / 11.10 / 6663, 10122 / 13.19 / 6770 | 6487 / 11.48 / 2834, 9869 / 14.76 / 2884 | 11300 / 11.28 / 9692 |
| gmflow-scale2-regrefine6-kitti | 7413 / 10.92 / 6732, 9992 / 13.30 / 6724 | 6520 / 11.55 / 2791, 9845 / 15.65 / 2879 | 10998 / 10.95 / 9696 |
| gmflow-scale2-regrefine6-mixdata | 7455 / 10.73 / 6636, 10070 / 13.20 / 6754 | 6693 / 11.44 / 2789, 9804 / 14.69 / 2899 | 11156 / 11.01 / 9694 |
| gmflow-scale2-regrefine6-sintelft | 7371 / 10.48 / 6700, 9905 / 13.06 / 6777 | 6491 / 12.44 / 2788, 9787 / 14.55 / 2877 | 10867 / 10.99 / 9689 |
| gmflow-scale1-mixdata (stale 11-23 row) | 4340 / 6.87 / 12170, 6050 / 8.98 / 11850 | 1820 / 3.19 / 1699, 2482 / 4.00 / 1781 | 2904 / 2.89 / 7113 |
| realplksr-nomoswebphoto-x4 kernels | 1020 / 2.69 / 1923 | unchanged | 1092 / 1.30 / 1368 |
| ema-vfi | 1320 / – / 3386, 1741 / – / 4648 | unchanged | 1981 / 2.47 / 6883 |
| ema-vfi-small | 426 / – / 1930, 538 / – / 2881 | unchanged | 556 / 1.57 / 3587 |

- OneFormer / Mask2Former: the runners requested a 1 GB MLX buffer cache, and the cache is resident memory.
  `mlx_net.cache_mb` now gives 256 MB for float16 and 512 MB for float32. Same-process sweep, 1024x2048, warm ms /
  footprint MB at 1024 / 512 / 256 / 128 MB of cache:
  - OneFormer fp16: 833 / 3370, 837 / 2895, 845 / 2605, 845 / 2481.
  - OneFormer fp32: 952 / 3790, 958 / 3338, 992 / 3053, 1150 / 2902.
  - Mask2Former fp16: 607 / 2945, 608 / 2454, 613 / 2190, 620 / 2018.
  - Mask2Former fp32: 715 / 3530, 713-777 / 3000, 741-841 / 2678, 794-836 / 2550.

  float32 slows sooner as the cache shrinks, hence 512 MB there. The cost is 1-2% warm time, and the peak falls by
  0.4-0.8 GB.
- GMFlow scale 2 / regrefine6: the 6.4-6.8 GB peak was the scale-2 local lookup, not the global matching. CUDA / MPS
  eager already chunks its `grid_sample` at 256 MB, but the MLX export recorded it in one piece: 5.4 GB of float32
  samples at 1080x1920. Matching runs in float32 for both dtypes. `_local_correlation` now chunks during the export
  too, with a budget per caller:
  - 256 MB for the scale-2 lookup (`local_correlation_softmax`, once).
  - 128 MB for the refinement (`local_correlation_with_flow`, six times).

  Same-process sweep, fp16 / fp32 warm ms:
  - scale2-things: 4069 / 5942 at 256 MB, 4155 / 6176 at 128, 4189 / 5936 whole.
  - regrefine6-things: 6395 / 9878 with the split, 7439 / 9907 with 256 for both, 7655 / 10182 whole.

  The peak falls to 2.5-2.9 GB. regrefine6 float16 is also 0.9 s faster. The cost is the first call: up to 0.4 s more
  for scale2 and 0.4-2.4 s more for regrefine6, because the trace holds more chunks. That is well inside the auto
  budget (MPS first call 11 s plus 2 x 11 s warm). The eager CUDA / MPS chunking is unchanged.
- EMA-VFI: profiled, not changed. Per op, eager MLX peaks are at most about 2.4 GB:
  - MLX's conv workspace at 544x960x128: 394 MB.
  - The backbone convolutions at 272x480x128: 200-230 MB.
  - The attention's concatenates: about 270 MB.

  The single `mx.compile` evaluated in one piece reaches 3.56 GB of MLX peak. Compiling the network in two stages with
  a synchronous evaluation between them cuts the float16 footprint from 3.6-4.0 GB to about 3.0 GB, for 3.5% warm time
  (1318-1336 to 1365-1386 ms); ema-vfi-small loses 6%. float32 stays at about 4.9 GB. Splitting without a sync, or
  `mx.async_eval` barriers, saves nothing. It was not adopted: the peak is already half of MPS's.
- RealPLKSR kernels fp16: re-swept, nothing found that is lean and fast at once. PLK band MB / graph chunk MB / cache MB
  to warm ms and footprint MB:
  - 192 / 256 / 1024 (default): 1001-1007, 1922-1953.
  - 96 / 128 / 1024: 1026-1030, 1851-1920.
  - 48 / 64 / 1024: 1089-1113, 1776-1803.
  - 48 / 128 / 896: 1087-1108, 1820-1836.
  - 96 / 256 / 768: 1107-1110, 1873.
  - 48 / 64 / 768: 1187-1193, 1715-1726.

  The speed comes from the 1 GB cache, which is resident, so MPS's 1092 ms and its 1368 MB cannot both be had. Portable
  float16 (1215 MB) is the lean mode.

MLX rows whose peak is above the best MPS peak (the fastest MLX row of each ref and size against the leanest MPS row,
in MB above it; 51 rows, gmflow-scale1-mixdata dropped out):

- Excluded from this pass (the depth family): stablenormal-turbo +2068, lingbot-depth +702 and lingbot-depth-dc +619
  (both have a float16 row below MPS), lotus-normal-g / -d +46 / +42.
- Point tracking:
  - Above 300 MB: cotracker3-online +771, bootstapir +754, cotracker3-offline +482.
  - Smaller: locotrack-b +127, tapir +113, track-on2 / track-on-r +38 / +37.
- Classification and embedding backbones:
  - Above 300 MB: dinov2_vitl14_lc +690, vit_so400m siglip +574.
  - 100-300 MB: efficientformer_l7 +211, wd-vit-large-tagger-v3 +200, hgnetv2_b5 +115, deit_base +107,
    pe-spatial-b16 / s16 +104 / +102, pe-core-s16 / b16 +104 / +99.
  - Below 100 MB:
    - tipsv2-l14 +91 (its float16 row is 1038 MB, below MPS)
    - vgg16 +86, pe-spatial-t16 / pe-core-t16 +77
    - boq-dinov2 +61, fastvit_sa24 +57, focalnet_small +56, coatnet_rmlp_1 +56
    - dinov2-vits14 (-reg) +52, coatnet_rmlp_nano +51, coatnet_nano +36, dinov3-vits16 +33, efficientformer_l3 +32
    - coatnet_rmlp_1_rw2 +31, coatnet_1 +29, davit_tiny +14, tiny_vit_5m +10, coatnet_0 +10, tiny_vit_11m +9,
      focalnet_tiny +5

  These are mostly the process base: MLX plus torch against torch alone.
- Other:
  - totalsegmentator-total-3mm +658, now +1666 in fp16 with the hand-written network's 2 GB cache ("Done: TotalSegmentator" below; not auto-routed).
  - realplksr +555 (above).
  - gimm-vfi-r +299 and film +276, at 1080p: 12.2 against 11.9 GB and 9.5 against 9.2 GB.
  - bisenet-face-parsing +167, vitmatte-s +92, parseq-tiny +78, parseq +55.

### Done: CoAtNet, EfficientFormerV2 and StarNet (2026-11-25)

M1 Pro, 224x224 (384x384 for `rmlp_2_rw_384`), all MLX goldens pass; second of two surveys recorded (the two agreed
within 3 % except one noisy first-pass row). `auto` now takes MLX for all 18 refs; none did before.

| ref | | warm ms fp16 / fp32 | first call s | peak MB | auto |
|---|---|---|---|---|---|
| coatnet_nano_rw_224 | MLX before | 7.6 / 9.3 | 1.22 / 1.39 | 600 / 680 | – |
| | MLX now | 6.7 / 6.9 | 0.03 / 0.04 | 560 / 613 | MLX fp16 |
| | best MPS (fp16) | 19.6 | 0.24 | 572 | |
| coatnet_rmlp_nano_rw_224 | MLX before | 8.3 / 10.0 | 1.23 / 1.10 | 622 / 715 | – |
| | MLX now | 6.7 / 7.2 | 0.03 / 0.04 | 564 / 622 | MLX fp16 |
| | best MPS (fp16) | 21.5 | 0.21 | 574 | |
| coatnet_0_rw_224 | MLX before | 9.7 / 12.0 | 0.86 / 0.82 | 735 / 863 | – |
| | MLX now | 8.3 / 9.1 | 0.03 / 0.05 | 712 / 792 | MLX fp16 |
| | best MPS (fp32) | 20.1 | 0.20 | 735 | |
| coatnet_1_rw_224 | MLX before | 16.0 / 20.2 | 1.48 / 1.38 | 966 / 1094 | – |
| | MLX now | 13.3 / 15.2 | 0.04 / 0.04 | 884 / 1027 | MLX fp16 |
| | best MPS (fp16) | 32.4 | 0.23 | 937 | |
| coatnet_rmlp_1_rw_224 | MLX before | 16.1 / 21.2 | 1.64 / 1.70 | 968 / 1080 | – |
| | MLX now | 13.3 / 14.6 | 0.04 / 0.04 | 883 / 1023 | MLX fp16 |
| | best MPS (fp16) | 34.6 | 0.23 | 933 | |
| coatnet_rmlp_1_rw2_224 (in12k) | MLX before | 16.3 / 24.8 | 1.67 / 1.92 | 968 / 1102 | – |
| | MLX now | 13.2 / 14.7 | 0.04 / 0.04 | 890 / 1031 | MLX fp16 |
| | best MPS (fp16) | 34.8 | 0.24 | 937 | |
| coatnet_2_rw_224 (in12k) | MLX before | 23.5 / 30.4 | 1.67 / 1.60 | 1288 / 1498 | – |
| | MLX now | 18.3 / 21.3 | 0.04 / 0.04 | 1156 / 1376 | MLX fp16 |
| | best MPS (fp16) | 42.4 | 0.23 | 2189 | |
| coatnet_rmlp_2_rw_224 (in1k, in12k alike) | MLX before | 23.2 / 30.3 | 1.61 / 1.52 | 1303 / 1502 | – |
| | MLX now | 18.2 / 21.5 | 0.04 / 0.05 | 1158 / 1379 | MLX fp16 |
| | best MPS (fp16) | 45.4 | 0.24 | 2189 | |
| coatnet_rmlp_2_rw_384 (in12k) | MLX before | 56.8 / 82.2 | 2.86 / 2.83 | 1543 / 1895 | – |
| | MLX now | 45.2 / 55.6 | 0.06 / 0.10 | 1362 / 1695 | MLX fp16 |
| | best MPS (fp16) | 99.5 | 0.28 | 2303 | |
| efficientformerv2_s0 | MLX before | 4.2 / 4.8 | 1.42 / 1.39 | 421 / 449 | – |
| | MLX now | 3.9 / 3.8 | 0.03 / 0.04 | 392 / 391 | MLX fp32 |
| | best MPS (fp32) | 13.9 | 0.02 | 510 | |
| efficientformerv2_s1 | MLX before | 5.7 / 6.4 | 1.39 / 1.37 | 466 / 512 | – |
| | MLX now | 5.7 / 4.7 | 0.03 / 0.04 | 434 / 435 | MLX fp32 |
| | best MPS (fp32) | 17.4 | 0.02 | 554 | |
| efficientformerv2_s2 | MLX before | 8.5 / 9.5 | 1.76 / 1.70 | 551 / 634 | – |
| | MLX now | 7.5 / 7.0 | 0.03 / 0.04 | 554 / 547 | MLX fp32 |
| | best MPS (fp32) | 25.4 | 0.03 | 657 | |
| efficientformerv2_l | MLX before | 11.7 / 13.5 | 2.29 / 2.26 | 718 / 824 | – |
| | MLX now | 11.5 / 10.4 | 0.04 / 0.05 | 761 / 752 | MLX fp32 |
| | best MPS (fp32) | 34.7 | 0.04 | 913 | |
| starnet_s1 / s2 / s3 / s4 | MLX before (fp16) | 3.1 / 2.7 / 3.3 / 4.4 | 0.53-0.55 | 342-397 | – |
| | MLX now (fp16) | 2.8 / 2.5 / 3.1 / 3.9 | 0.015-0.017 | 357-416 | MLX fp16 |
| | best MPS | 8.3 / 7.2 / 9.5 / 12.7 | 0.06-0.14 | 400-491 | |

Kernels mode (the cards now name `cnn_mlx`, the global pool a Metal kernel) measures within noise of portable;
`auto` picks whichever row is faster.

- CoAtNet (`libnet/mlx_coatnet.py`): timm's `MaxxVit` written in MLX channels last, built into `mlx_cnn.Network`
  (FAMILIES; `_MODULES` for builders in their own modules). MBConv batch norms fold into the 1x1 convs; transformer
  stages are full-map attention with the relative-position bias (`RelPosBias` table or `RelPosMlp`) computed once in
  PyTorch for the model's input size; exact GELU and the SE mean in float32. In float16 the depthwise conv's norm is
  not folded: the in12k weights scale its output by up to 5e2 on activations of 5e3 (folded, the float16 products
  overflowed to NaN; a 1.4e4 norm output fits), so the conv runs float16 and the affine float32. On random-noise
  inputs `rmlp_2_rw_224.sw_in12k_ft_in1k` float16 still reaches inf (the old graph port and MPS float16 too); the
  golden image does not.
- EfficientFormerV2 (`libnet/mlx_efficientformerv2.py`): ConvNorms folded, LayerScales folded into the convs before
  them, `Attention2d`'s talking heads folded into one head mix with the attention bias, precise softmax, the
  distillation head averaged into the classifier. float32 is as fast as float16 here, so `auto` takes float32.
- Left: `efficientformerv2_l` float16 peaks at 761 MB, above the graph port's 718 (float32: 752, was 824; s0, s1,
  s2 are lower or equal). The load is ~100 MB above the graph port's, and the run's MLX transients are 128 MB
  against 54 (MLX peak 178 vs 105 MB) although the activations are ~1 MB; eager, each block's transient is about
  its own weights' size, so some op seems to copy its weights per call. `auto` takes float32 there, so no routed
  row regresses; the float16 copy is not yet found.
- StarNet was already a hand-written network (`mlx_cnn._star_net`); its 2026-11-19 rows predated later first-call
  fixes. Re-surveyed, it fits the budget without a code change.

### Done: TotalSegmentator (2026-11-25)

M1 Pro, a 200^3 CT volume (`total`: five 1.5 mm parts x eight 128^3 windows; `total-3mm`: one 112x112x128 window),
all four MLX goldens pass (`tools/speed_survey.py`):

| ref | | warm ms | first call s | peak MB | auto |
|---|---|---|---|---|---|
| totalsegmentator-total | MLX before, fp16 / fp32 | 33823 / 42521 | 38.3 / 47.6 | 3402 / 4198 | – |
| | MLX now, fp16 / fp32 | 19980 / 25905 | 20.1 / 27.4 | 5853 / 5257 | MLX fp16 |
| | MPS portable, fp16 / fp32 | 23070 / 27804 | 23.6 / 25.5 | 6058 / 10180 | |
| totalsegmentator-total-3mm | MLX before, fp16 / fp32 | 740 / 828 | 1.91 / 2.21 | 3246 / 3031 | – |
| | MLX now, fp16 / fp32 | 495 / 709 | 2.26 / 0.78 | 4254 / 5203 | MPS |
| | MPS portable, fp16 / fp32 | 522 / 593 | 0.69 / 0.75 | 2588 / 4385 | |

`total` goes to MLX under `auto` (both dtypes routed for explicit `device="mlx"`). `total-3mm` stays on MPS: fp16 is
only 1.05x faster warm and its first call (2.26 s; an earlier run read 0.58 s, so it is noisy) is above the
0.69 + 2 x 0.52 s limit; fp32 is slower than MPS.

Before, the port replayed the exported PlainConvUNet. Now `volume/mlx_net.py` is a hand-written channels-last network
built from the nnU-Net plan, weights in the conversion cache (layout `unet-v1`), nothing exported:

- 3x3x3 convs at stride 1 with at least 16^3 voxels and 16 channels: banded Winograd F(4,3) (`conv_mlx`), about 2.5x
  `mx.conv3d`, in float16 only. Float32 Winograd ran 16-60 s per window (`mx.conv3d`: 525 ms), so float32 and the
  deep small maps and stride-2 convs use `mx.conv3d`. The one-channel input conv is an im2col of 27 taps and a GEMM.
- Biases before an instance norm are dropped; the norm statistics are float32, scale-shift and LeakyReLU one
  compiled function. The transposed convs are a GEMM and an interleave; only the last deep-supervision head runs.
- The forward is one lazy graph per window, no per-layer `mx.eval`. Fresh zero-filled Metal allocations past the
  buffer cache dominated, so the runner raises the cache to 2 GB (`cache_mb=2048`, the 1/8 cap at 16 GB). Dataset291
  fp16 per window:

| cache | lazy graph | eval per layer |
|---|---|---|
| 128 MB (base) | 420 ms | 495 ms |
| 2 GB | 350 ms | 460 ms |
| unlimited (about 6 GB held) | 255 ms | – |

  `mx.compile` of the whole forward ran 806 ms.
- `MlxPredictor._accumulate` sums the windows channels last in a float16 accumulator and takes the argmax there.

Left: the accumulate still costs about 4 s of the 20 s `total` call (slice updates on the 1.2 GB accumulator); an
unlimited cache would give about 255 ms per window but holds 6 GB, past the cap policy; the 3mm first call; the
other TotalSegmentator refs need weights and goldens.

### Done: HGNetV2, FocalNet, SAM / SAM-HQ, RTMPose, CLIP and SigLIP 2 (2026-11-25)

M1 Pro, second of two surveys recorded; every MLX golden of these families passes. Each network is now written in
`mlx.core` under `mx.compile` (no exported graph, no translation). The tables give warm ms fp16 / fp32 and the
float16 first call and peak, MLX before -> now, then the best MPS row (ms, dtype, first call) and what `auto` picks.

HGNetV2 / FocalNet (`libnet/mlx_hgnetv2.py`, `libnet/mlx_focalnet.py` in `mlx_cnn.Network`, each at its
card's input size): `auto` now takes MLX float16 for all 13 (none before). Peaks fall 5-17 %.

| ref | warm before | warm now | first call s | peak MB | best MPS | auto |
|---|---|---|---|---|---|---|
| hgnetv2_b0 | 3 / 3 | 2 / 3 | 0.75 -> 0.05 | 456 -> 416 | 6 fp32 / 0.10 | MLX portable |
| hgnetv2_b1 | 3 / 4 | 3 / 3 | 0.73 -> 0.05 | 463 -> 426 | 7 fp16 / 0.13 | MLX kernels |
| hgnetv2_b2 | 4 / 5 | 5 / 4 | 0.93 -> 0.08 | 553 -> 510 | 9 fp16 / 0.12 | MLX kernels |
| hgnetv2_b3 | 8 / 7 | 5 / 5 | 8.09 -> 0.06 | 649 -> 591 | 11 fp16 / 0.13 | MLX kernels |
| hgnetv2_b4 | 6 / 8 | 6 / 6 | 1.03 -> 0.03 | 710 -> 644 | 12 fp16 / 0.13 | MLX portable |
| hgnetv2_b5 | 11 / 13 | 11 / 12 | 1.45 -> 0.06 | 1063 -> 926 | 18 fp16 / 0.14 | MLX kernels |
| hgnetv2_b6 | 22 / 27 | 21 / 23 | 1.76 -> 0.04 | 1542 -> 1289 | 31 fp16 / 0.17 | MLX portable |
| focalnet_tiny_srf / lrf | 10 / 11-12 | 8-10 / 9-11 | 0.80-0.84 -> 0.04 | 720-732 -> 686-691 | 18-19 / 0.16-0.48 | MLX |
| focalnet_small_srf / lrf | 17-18 / 20-21 | 16 / 17-18 | 1.35-1.45 -> 0.05 | 967-977 -> 854-859 | 31-34 / 0.16-0.18 | MLX |
| focalnet_base_srf / lrf | 22-23 / 28-31 | 20-21 / 23-24 | 1.37-1.48 -> 0.05 | 1381-1395 -> 1217-1222 | 40-43 / 0.18-0.22 | MLX |

SAM / SAM-HQ (`shared/mlx_sam.py`: the ViTDet image encoder with decomposed relative positions, plus
SAM-HQ's early-feature path; the prompt decoder is unchanged), 1024x1024: `auto` now takes MLX float16 for all six
(before: only sam-vit-l and sam-vit-h). Warm, first call and peak all improve.

| ref | warm before | warm now | first call s | peak MB | best MPS | auto |
|---|---|---|---|---|---|---|
| sam-vit-b | 441 / 600 | 352 / 409 | 2.35 -> 0.35 | 1150 -> 1069 | 600 fp16 / 0.80 | MLX fp16 |
| sam-vit-l | 1010 / 1282 | 864 / 1051 | 3.69 -> 0.92 | 1644 -> 1639 | 1279 fp16 / 1.44 | MLX fp16 |
| sam-vit-h | 1884 / 2413 | 1589 / 1968 | 5.52 -> 1.69 | 2387 -> 2350 | 2333 fp16 / 2.50 | MLX fp16 |
| sam-hq-vit-b | 493 / 648 | 398 / 500 | 2.36 -> 0.42 | 1464 -> 1374 | 645 fp32 / 0.78 | MLX fp16 |
| sam-hq-vit-l | 1051 / 1350 | 899 / 1091 | 4.53 -> 1.03 | 1900 -> 1884 | 1292 fp16 / 1.47 | MLX fp16 |
| sam-hq-vit-h | 1901 / 2462 | 1919 / 2318 | 7.57 -> 2.08 | 2602 -> 2466 | 2347 fp16 / 2.53 | MLX fp16 |

RTMPose / RTMW / DWPose (`pose/models/rtmpose/mlx_net.py`: CSPNeXt and RTMW's PAFPN neck channels last, batch norms
folded, SiLU in float32, the SimCC head float32), 28 refs: first calls 1.1-2.1 s -> 0.04-0.43 s, warm 0-25 % faster.
`auto` now takes MLX float16 for 19; it stays on MPS (kernels) where MLX is still slower warm: dwpose-t,
rtmpose-t(-face6, -halpe26), rtmpose-s-face6, rtmpose-m-hand5, rtmpose-x-halpe26-384, rtmw-x(-384).

| ref | warm before | warm now | first call s | peak MB | best MPS | auto |
|---|---|---|---|---|---|---|
| rtmpose-t | 25 / 30 | 23 / 28 | 1.14 -> 0.06 | 709 -> 521 | 20 fp32 / 0.19 | MPS |
| rtmpose-s | 30 / 34 | 24 / 25 | 1.14 -> 0.05 | 730 -> 580 | 25 fp32 / 0.17 | MLX fp16 |
| rtmpose-m | 51 / 64 | 46 / 51 | 1.23 -> 0.06 | 933 -> 810 | 45 fp32 / 0.19 | MLX fp16 |
| rtmpose-m-384 | 108 / 142 | 90 / 106 | 1.77 -> 0.11 | 1047 -> 870 | 84 fp32 / 0.23 | MLX fp16 |
| rtmpose-l | 75 / 98 | 62 / 71 | 1.36 -> 0.20 | 1094 -> 1054 | 70 fp16 / 0.23 | MLX fp16 |
| rtmpose-l-384 | 150 / 205 | 118 / 138 | 1.44 -> 0.13 | 1157 -> 1159 | 136 fp16 / 0.30 | MLX fp16 |
| rtmpose-x-halpe26-384 | 257 / 367 | 230 / 283 | 1.91 -> 0.26 | 1675 -> 1414 | 213 fp16 / 0.33 | MPS |
| dwpose-l | 81 / 105 | 72 / 83 | 1.40 -> 0.09 | 1157 -> 1144 | 76 fp16 / 0.23 | MLX fp16 |
| dwpose-l-384 | 165 / 217 | 137 / 156 | 1.52 -> 0.15 | 1207 -> 1232 | 155 fp32 / 0.30 | MLX fp16 |
| rtmw-m | 87 / 110 | 89 / 99 | 1.53 -> 0.11 | 1037 -> 983 | 90 fp16 / 0.30 | MLX fp16 |
| rtmw-l | 128 / 157 | 126 / 134 | 1.65 -> 0.16 | 1331 -> 1258 | 125 fp16 / 0.41 | MLX fp16 |
| rtmw-l-384 | 280 / 348 | 246 / 283 | 1.83 -> 0.25 | 1379 -> 1343 | 248 fp16 / 0.50 | MLX fp16 |
| rtmw-x | 236 / 293 | 205 / 235 | 2.04 -> 0.22 | 1736 -> 1605 | 184 fp16 / 0.35 | MPS |
| rtmw-x-384 | 472 / 613 | 418 / 531 | 2.14 -> 0.43 | 2040 -> 1713 | 363 fp16 / 0.51 | MPS |

(The other 14 refs follow their sizes: the halpe26 / face6 / hand5 / ap10k heads change little.)

- SiLU in float32: with a float16 SiLU, rtmw-l-384 float16 keypoints are p99 1.30 px against tol 1.2 (0.79 px with
  it, as the exported port had). `mx.compile` fuses the casts into the conv epilogue.
- Left: some float32 peaks rose 2-10 % (dwpose-l, rtmpose-l(-halpe26)(-384), rtmw-l(-384)) and dwpose-l-384 float16
  1207 -> 1232 MB; `auto` routes float16, whose peaks are lower except dwpose-l-384.

CLIP / SigLIP 2 (`libnet/mlx_features.py` on `shared/mlx_vit.py`: patch embedding, QuickGELU or GELU blocks, cls
token or attention-pool head): first calls 0.7-4.2 s -> 0.03-0.73 s, peaks 45-70 % lower (the float32 graph-port
weights are gone). `auto` now takes MLX float16 for 15 of 20 (before: none); it stays on MPS for clip-h14-laion2b,
siglip2-g16-256 / 384 and siglip2-so400m16-256 / 512, where MPS kernels are faster warm.

| ref | warm before | warm now | first call s | peak MB | best MPS | auto |
|---|---|---|---|---|---|---|
| clip-b16-laion2b / openai | 14-15 / 16-19 | 15 / 17 | 0.68-1.20 -> 0.03-0.05 | 1245-1478 -> 673-680 | 15-16 fp16 / 0.05-0.06 | MLX fp16 |
| clip-l14 (openai, 336, laion2b, datacompxl, dfn2b) | 54-55 / 63 | 56-57 / 65 | 1.09-1.18 -> 0.08-0.09 | 2958-3425 -> 1112-1151 | 57-60 fp16 / 0.09-0.10 | MLX fp16 |
| clip-h14-dfn5b / 378-dfn5b | 105 / 126 | 108 / 131-141 | 1.55-1.81 -> 0.25-0.32 | 5248-5255 -> 1704-1707 | 108-109 fp16 / 0.36-0.37 | MLX fp16 |
| clip-h14-laion2b | 105 / 125 | 108 / 130 | 1.60 -> 0.14 | 5245 -> 1736 | 102 fp16 / 0.17 | MPS |
| siglip2-b16-256 / 512 | 15-17 / 17-20 | 15 / 17 | 0.71-1.25 -> 0.04 | 1306-1322 -> 707-713 | 16 fp16 / 0.06-0.08 | MLX fp16 |
| siglip2-l16-256 / 512 | 44-45 / 52 | 46 / 53-54 | 1.13-1.16 -> 0.07 | 3010-3017 -> 1133-1148 | 46 fp16 / 0.09-0.10 | MLX fp16 |
| siglip2-so400m14-224 / 378 | 66 / 72-75 | 65 / 76-79 | 1.42-1.55 -> 0.09 | 3796-3825 -> 1337-1365 | 69-70 fp16 / 0.12-0.13 | MLX fp16 |
| siglip2-so400m16-256 / 512 | 64-65 / 75-79 | 64-65 / 74-75 | 1.45-1.48 -> 0.15-0.22 | 3801-3806 -> 1320-1324 | 57-58 fp16 / 0.10-0.13 | MPS |
| siglip2-g16-256 / 384 | 150-154 / 183-191 | 154 / 187 | 3.63-4.16 -> 0.67-0.73 | 9161-9166 -> 2791-2794 | 142-143 fp16 / 0.33-0.36 | MPS |

- clip-l14-dfn2b runs its residual stream in float32 under float16 (`mlx_features.STREAM_F32`): the DFN L/14 carries
  a channel near 120, where float16 steps are 0.06, and `last_hidden_state` came to mean 0.0209 against tol 0.02
  (0.0103 with it). The norms' outputs are cast to the weights' dtype (`mlx_vit.block`), so the GEMMs stay float16.
  For every ref it cost 5-8 % warm on the L / H towers, hence the one ref.
- Left: warm is 2-5 % slower than the graph port on the L / H CLIPs and siglip2-l16 / g16-256 float16 (clip-l14 54
  -> 56-57 ms, clip-h14 105 -> 108, siglip2-g16-256 150 -> 154), and up to 12 % in float32 (clip-h14-378 126 -> 141,
  maybe noise: its siblings read 131). The first call and peak make up for it in `auto`, but the rule "warm not
  worse" is not met there; the graph port's fused attention / GEMM layout is the place to look.

### Done: C-RADIO, DINOv2, DINOv3, TIPSv2, SAM 2.1 and SAM 3 tuning (2026-11-25)

M1 Pro, second of two surveys recorded; every MLX golden of these families passes in float16 and float32, and
`tests/test_mlx.py` holds a match test against PyTorch for each network (DINOv2 engine and linear probe, DINOv3,
C-RADIO, the SAM 2 Hiera encoder with and without head padding, the SAM 3 geometry encoder with its RoIAlign
exemplars). The tables give MLX warm ms fp16 / fp32, the float16 first call and the float16 / float32 peak,
before -> now, then the best MPS row (warm ms / peak MB).

**ViTs (`shared/mlx_vit.py`, `features/models/dinov3/mlx_net.py`, `features/models/c_radio`).** The forward is
no longer one `mx.compile`d graph: the blocks are built and evaluated one by one, layer N started
(`mx.async_eval`) before layer N-1 is waited for. One graph kept every block's temporaries alive until the end
(ViT-L at 1370 tokens: 614 MB of transients, 75 MB bounded) and the compile step cost up to a second on the first
call. C-RADIO additionally converts its checkpoint once and keeps the MLX weights in the conversion cache, which
is what moved its float32 first call (v3-g 1.47 -> 0.81 s).

| ref | warm before | warm now | first call s | peak MB fp16 / fp32 | best MPS |
|---|---|---|---|---|---|
| c-radio-v3-b | 15.4 / 16.8 | 15.0 / 16.7 | 0.04 -> 0.05 | 759 -> 518 / 826 -> 657 | 18 / 1908 |
| c-radio-v3-l | 46.1 / 53.5 | 45.6 / 52.6 | 0.07 -> 0.07 | 1651 -> 932 / 1698 -> 1523 | 50 / 2477 |
| c-radio-v3-h | 90.0 / 106.4 | 88.6 / 103.6 | 0.12 -> 0.11 | 2975 -> 1617 / 3012 -> 2817 | 93 / 4607 |
| c-radio-v3-g | 154.1 / 185.5 | 151.0 / 180.5 | 0.28 -> 0.43 | 4964 -> 2590 / 4996 -> 4786 | 155 / 7659 |
| c-radio-v4-h | 89.9 / 106.8 | 88.6 / 104.0 | 0.12 -> 0.12 | 2961 -> 1619 / 3015 -> 2815 | 91 / 4600 |
| c-radio-v4-so400m | 64.0 / 73.1 | 62.5 / 71.6 | 0.09 -> 0.09 | 2091 -> 1166 / 2127 -> 1960 | 62 / 2793 |
| dinov2-vits14 (reg) | 7.2 / 8.2 | 7.0 / 8.2 | 0.03 -> 0.03 | 398 -> 268 / 367 -> 305 | 13 (24) |
| dinov2-vitb14 (reg) | 18.6 / 20.5 | 18.0 / 20.6 | 0.04 -> 0.05 | 607 -> 439 / 700 -> 580 | 25 (46) |
| dinov2-vitl14 | 55.5 / 64.3 | 55.6 / 64.6 | 0.08 -> 0.08 | 1011 -> 889 / 1485 -> 1415 | 65 |
| dinov2-vitl14-reg | 58.2 / 75.2 | 55.5 / 64.8 | 0.08 -> 0.08 | -> 876 / -> 1416 | 96 |
| dinov2-vitg14 | 192.8 / 226.6 | 188.6 / 224.9 | 0.56 -> 0.58 | 2634 -> 2527 / 4692 -> 4636 | 218 / 4504 |
| dinov2-vitg14-reg | 203.4 / 233.6 | 189.0 / 224.8 | -> 0.34 | -> 2529 / -> 4646 | 261 |
| dinov2_vitl14_lc | 57.3 / 66.7 | 56.1 / 65.0 | 0.13 -> 0.08 | 1151 -> 1108 / 1697 -> 1660 | 63 / 3268 |
| dinov2-s-linear-ade20k | 111.7 / 131.5 | 115.5 / 135.1 | 0.13 -> 0.14 | 1002 -> 1201 / 1114 -> 1025 | 195 |
| dinov2-b-linear-ade20k | 256.2 / 311.9 | 255.8 / 313.4 | | 1372 -> 1356 / 1651 -> 1659 | 361 |
| dinov2-l-linear-ade20k | 760.7 / 936.8 | 760.3 / 940.7 | | 2223 -> 2178 / 2890 -> 2848 | 927 |
| dinov3-vits16 | 6.5 / 7.3 | 6.4 / 7.3 | | 385 -> 261 / 354 -> 296 | 14 |
| dinov3-vitb16 | 15.0 / 17.1 | 15.1 / 17.6 | | 576 -> 438 / 670 -> 564 | 23 |
| dinov3-vitl16 | 45.8 / 53.3 | 46.4 / 54.7 | | 1017 -> 909 / 1493 -> 1398 | 61 |
| dinov3-vith16plus | 119.9 / 154.7 | 115.9 / 139.3 | 0.14 -> 0.15 | 2174 -> 1949 / 3527 -> 3485 | 143 |
| tipsv2-b14 | 17.8 / 20.6 | 18.0 / 20.6 | | 598 -> 433 / 828 -> 572 | |
| tipsv2-l14 | 72.9 / 68.5 | 55.4 / 64.5 | | 1038 -> 877 / 1665 -> 1403 | |

Known small losses, kept: dinov2-s-linear-ade20k is 3 % slower in both runs (111.7 -> 115.5 ms; the backbone is a
tenth of that call, the rest is the 518-pixel sliding window, and the bounded evaluation adds one wait per block
and window). Its float16 peak moved 1002 -> 920 (run 1) -> 1201 MB (run 2), so that figure is process noise, not
the network. DINOv3 B/L are 1-3 % slower in float32 at 100-140 MB less peak. C-RADIO v3-g's float16 first call
rose 0.28 -> 0.43 s (still far inside the budget; MPS takes 3.84 s).

Tried on the ViT block and dropped, none faster than what is there: compiling one block and reusing it, a manual
`softmax(q @ k^T)` attention, three separate q/k/v projections instead of one qkv GEMM, `x @ w + b` instead of
`mx.addmm`, the raw erf GELU instead of `nn.gelu`, and a float32 residual stream under float16 blocks. The
`rotate(...).astype(qkv.dtype)` cast suggested for `mlx_vit.attention` is a no-op for DINOv3, whose RoPE tables
are already cast to the run dtype when they are built; it is left to the PE round (the PE work-in-progress patch
still applies on top of this).

**SAM 2.1 (`promptable_segmentation/models/sam2/mlx_net.py`, new).** The Hiera trunk and the folded neck are
written in `mlx.core`; the exported graph is gone, and with it 1.5-3.2 s of first call.

| ref | warm before | warm now | first call s | peak MB fp16 / fp32 | best MPS (ms / first / peak) |
|---|---|---|---|---|---|
| sam2.1-hiera-tiny | 147.0 / 173.9 | 137.4 / 156.3 | 1.63 -> 0.16 | 973 -> 1023 / 1069 -> 1180 | 129 / 0.27 / 1514 |
| sam2.1-hiera-small | 166.9 / 201.5 | 159.0 / 182.3 | 1.87 -> 0.17 | 982 -> 998 / 1062 -> 1206 | 148 / 0.26 / 1550 |
| sam2.1-hiera-base-plus | 281.1 / 352.4 | 263.3 / 297.7 | 2.34 -> 0.28 | 1119 -> 1112 / 1461 -> 1398 | 394 / 0.51 / 3988 |
| sam2.1-hiera-large | 598.0 / 698.5 | 583.9 / 643.3 | 3.80 -> 0.59 | 1495 -> 1512 / 1939 -> 2084 | 544 / 0.65 / 2206 |

`auto` now takes MLX float16 for base-plus (new); tiny, small and large stay on MPS float16, which is still
6-8 % faster warm, and MLX is their route for an explicit float32.

- Head padding. Hiera's head widths are 96 (tiny, small), 56 (base-plus) and 72 (large); the fused attention
  kernel exists only at 64, 80 and 128. Zero-padding q/k/v into the weights to a fused width, encoder ms float16
  padded / unpadded: tiny 129.6 / 113.7, small 153.6 / 134.0, base-plus 250.6 / 261.6, large 620.3 / 555.9. Only
  56 -> 64 wins, so `PAD_TO = {56: 64}`; accuracy against CPU float32 is the same either way.
- Evaluation. Pipelining every block is 3-5 % faster but keeps two 256x256-token stage-1 blocks in flight: MLX
  peak 695 -> 422 MB (tiny fp16), 1004 -> 712 (base-plus), 1623 -> 1227 (large), 2456 -> 1952 (large fp32) with
  those blocks evaluated alone, for 137.7 -> 141.9, 259 -> 272, 572 -> 588 and 633 -> 651 ms. Blocks at or above
  `SYNC_TOKENS` are evaluated alone. Doing the same for stage 2, or evaluating inside a block, was slower for
  almost no further saving.
- Chunked global attention (score chunks of 256, 64 or 16 MB): no peak change until 16 MB (-100 MB) at 3-15 %
  more time. Dropped.
- Remaining peak increase: tiny float16 +50 MB, float32 +111 (tiny), +144 (small), +145 (large). The survey
  figure is the process peak, which also holds the PyTorch twin whose weights are read while the MLX encoder is
  built and the float32 residual stream the float16 mode keeps; which of the two it is was not measured. The
  rows are 300-900 MB under MPS, so it was not followed further.

**SAM 2.1, second pass (2026-11-26).** The blocks use the fused kernels throughout, the mask decoder, the video
memory attention, the memory encoder and the hole filling run on MLX (`mlx_heads.py`), and attention and MLP of
the large maps run in bands. `auto` now takes MLX float16 for all four sizes. "Graph" below is the exported-graph
runner of before the first pass, rebuilt from `mlx_wrap.port` for the comparison.

Network only, warm ms, float16 / float32:

| ref | encoder graph | encoder written | prompt decode graph (torch CPU) | written (MLX) |
|---|---|---|---|---|
| tiny | 141.6 / 170.1 | 106.7 / 139.5 | 17 | 9.8 / 9.0 |
| small | 160.0 / 197.8 | 124.1 / 159.0 | 17 | 9.5 / 9.7 |
| base-plus | 284.9 / 363.7 | 222.9 / 271.4 | 18 | 9.4 / 9.7 |
| large | 599.5 / 706.4 | 501.4 / 585.5 | 18 | 9.5 / 9.6 |

Encoder call peak (MLX allocator, weights included; weights alone in brackets), MB: tiny float16 graph 206 (73),
written 348 (125); tiny float32 241 (136) against 504 (188); large float16 516 (434) against 822 (486). The
written encoder is 17-25 % faster than the graph but not as lean in one call: the graph path evaluates in
compiled segments of a fixed memory budget, the written one holds a whole stage-1 block. Bands of 8192 tokens
took it from 455 to 348 MB (tiny), 616 to 476 (base-plus) and 981 to 822 (large) for 1-5 % of encoder time.

Around the network and end to end (survey rows, two runs, the second listed; before = first pass):

| ref | warm fp16 | warm fp32 | first call s fp16 / fp32 | run peak MB fp16 / fp32 | load peak MB fp16 / fp32 | best MPS ms |
|---|---|---|---|---|---|---|
| tiny | 137.4 -> 116.7 | 156.3 -> 146.2 | 0.16 -> 0.15 / 0.27 -> 0.18 | 1023 -> 919 / 1180 -> 1043 | 461 -> 486 / 464 -> 501 | 129 |
| small | 159.0 -> 136.6 | 182.3 -> 169.0 | 0.17 -> 0.17 / 0.30 -> 0.20 | 998 -> 931 / 1206 -> 1075 | 474 -> 498 / 491 -> 528 | 148 |
| base-plus | 263.3 -> 233.8 | 297.7 -> 273.2 | 0.28 -> 0.26 / 0.40 -> 0.31 | 1112 -> 1072 / 1398 -> 1311 | 598 -> 624 / 676 -> 713 | 394 |
| large | 583.9 -> 522.8 | 643.3 -> 600.1 | 0.59 -> 0.55 / 0.74 -> 0.78 | 1512 -> 1474 / 2084 -> 1986 | 960 -> 985 / 1287 -> 1325 | 544 |

The load peak is 25-40 MB higher: the float32 weights of the MLX decoder are built at load. Large float32 first
call is 0.04 s slower, within what the row moves between runs of the first pass.

Video, float16, 12 frames of 400x600, ms per frame: tiny graph 703, written 238, MPS 380; small 732 / 256 / 403;
base-plus 846 / 357 / 643; large 1174 / 645 / 797. Split of a tiny frame, graph -> written: embed 138 -> 107,
memory attention 311 -> 101, memory encoder 208 -> 1.4, heads 21 -> 9, hole filling 14 -> 6.6.

- Did not pay in the blocks: `mx.compile` of a block (3 %), a thread per row in the layer-norm kernel, qkv
  transposed first, 1x1 convolutions for the projections, a float16 residual stream (6 %, fails the golden),
  padding the global-attention heads (96 -> 128, 72 -> 80, 72 -> 128).
- Did not pay for the peak: an eval before the MLP, an eval after every op (359-437 MB for 7-25 % more time),
  `mx.synchronize` after block evals, a lower `SYNC_TOKENS`, bands not pipelined (same peak, 10 % slower), bands
  of 4096 or 2048 tokens (18-41 MB for 3 ms).
- Did not pay in the memory path: batched scaled-dot-product attention for the cross attention, 128 queries.
- Left: the encoder's call peak against the graph path; the memory attention at a full bank is GEMM-bound at
  100 ms a frame; the prompt encoder is still PyTorch on the CPU; the load does not use `mlx_port.recorded` yet
  (it still needs the PyTorch prompt encoder and video modules, and is 0.3-0.8 s in float16).

**SAM 3 (`promptable_segmentation/models/sam3/net/mlx_net.py`).** Already hand-written. Stage profile float16,
one call 1693 ms: trunk 1328 (32 layers at 5184 tokens, GEMM-bound), neck 41, text 11, geometry 3, DETR encoder
115, decoder 35, masks 54.

| ref | warm before | warm now | first call s | peak MB fp16 / fp32 | best MPS (ms / first / peak) |
|---|---|---|---|---|---|
| sam3 | 1656.6 / 2062.0 | 1573.2 / 1961.3 | 1.70 -> 1.60 | 2768 -> 2775 / 4705 -> 4699 | 2203 / 3.58 / 4842 |

- Pipelined evaluation everywhere: 1705 -> 1565 ms, but MLX peak 2316 -> 2591 MB (float32 4308 -> 4726). The
  increase comes from the global trunk layers (+180 MB), the neck (+117) and the mask levels (+275); those are
  evaluated alone and everything else pipelined, which keeps the peak and most of the time.
- DETR attention (head width 32, zero-padded to 64 for the fused kernel) against a manual unpadded attention:
  encoder 125 ms padded, 241 ms manual with the native softmax, 634 ms with a float32 softmax. Padding stays.
- Parity pass against the graph translation (2026-11-26, [mlx-core-ab.md](mlx-core-ab.md#sam-3-after-its-parity-pass-2026-11-26)):
  the graph arm is only `embed`; on that call the hand net is 5 % faster and leaner over its weights. Adopted:
  linear weights stored `[in, out]` (the translator's layout: 2 to 5 % on the GEMMs), the cached load path
  (`convert_cached`: load 4.0 -> 2.2 s fp16, load peak 2133 -> 1858 MB), an evaluation before the 3 x 3 convolution
  of the neck's 288 x 288 level and between convolution and group norm of the mask decoder's (neck 396 -> 315 MB over
  the start, masks 542 -> 310 MB, same time, same bits), and the prompt reads the neck levels `embed` returned
  without the PyTorch round trip. Survey: 1573.2 -> 1543.8 ms and 2775 -> 2590 MB (fp16), 1961.3 -> 1901.6 ms and
  4699 -> 4501 MB (fp32).
- Did not pay there: banding the trunk's MLP (2 / 4 / 8 bands: +3.5 / +5.5 / +10 % time for 30 to 60 MB); row bands
  for the 3 x 3 convolution at 288 x 288 (slower, and no leaner below 8 bands); banded group-norm statistics (same
  peak as the plain evaluation boundary, results move by 6e-2 in the mask logits); the conv bias folded into the
  compiled norm (no gain); a lazily built weight dict under `convert_cached` (the miss peaks at 4.8 GB: `read`
  evaluates group by group, 1.8 GB).

**Left.** (SAM 2's mask decoder and video memory path and SAM 3's tracker heads, on the CPU in PyTorch at the time,
are in `mx` since 2026-11-27: `mlx-core-ab.md`.) The bounded evaluation was not tried on `libnet/mlx_features.py` (CLIP, SigLIP 2; done in the next
section). No DINOv3 ViT-7B weights on this machine.

### Done: Perception Encoder, timm ViT classifiers, Swin, DaViT; bounded CLIP / SigLIP 2 (2026-11-26)

M1 Pro, second of two surveys recorded; every MLX golden of these families passes (fp16 and fp32), and each has a
`test_mlx` match test against torch. The networks are written in `mlx.core` (no exported graph, no translation);
the tables give warm ms fp16 / fp32 and the float16 first call and peak, MLX before -> now, then the best MPS row
(ms, dtype, first call) and what `auto` picks.

Perception Encoder (`libnet/mlx_features.py`: the Eva blocks with 2D RoPE, its tables and rotation in float32, the
SwiGLU's `ffn_norm`, the attention pool; one `mx.compile`d forward per layer set, 3-5 % faster than bounded blocks
with RoPE): `auto` now takes MLX float16 for all ten (none before). G/14 loses its 50-54 s first call and its
float32 rows, 3.3 s and 14 s, were a translation artefact. The PE work-in-progress patch is gone.

| ref | warm before | warm now | first call s | peak MB | best MPS | auto |
|---|---|---|---|---|---|---|
| pe-core-t16-384 | 5.0 / 7.9 | 3.8 / 4.1 | 1.12 -> 0.02 | 431 -> 343 | 7.4 fp32 / 0.28 | MLX fp16 |
| pe-core-s16-384 | 10.5 / 8.3 | 6.7 / 7.6 | 1.08 -> 0.03 | 593 -> 410 | 8.8 fp16 / 0.07 | MLX fp16 |
| pe-core-b16-224 | 23 / 18.6 | 15.2 / 17.6 | 1.19 -> 0.04 | 918 -> 607 | 16.7 fp16 / 0.06 | MLX fp16 |
| pe-core-l14-336 | 86 / 69 | 57 / 67 | 1.80 -> 0.08 | 1596 -> 1080 | 58 fp16 / 0.10 | MLX fp16 |
| pe-core-g14-448 | 379 / 3316 | 250 / 293 | 54.06 -> 0.78 | 4584 -> 4082 | 313 fp16 / 0.66 | MLX fp16 |
| pe-spatial-t16-512 | 5.0 / 6.4 | 4.0 / 4.2 | 0.91 -> 0.02 | 430 -> 343 | 6.2 fp16 / 0.06 | MLX fp16 |
| pe-spatial-s16-512 | 9.3 / 8.1 | 6.4 / 7.3 | 0.94 -> 0.02 | 586 -> 408 | 9.0 fp16 / 0.06 | MLX fp16 |
| pe-spatial-b16-512 | 23 / 17.8 | 14.8 / 17.1 | 0.96 -> 0.03 | 903 -> 599 | 16.0 fp16 / 0.07 | MLX fp16 |
| pe-spatial-l14-448 | 84 / 69 | 57 / 66 | 1.77 -> 0.08 | 1567 -> 1048 | 70 fp16 / 0.13 | MLX fp16 |
| pe-spatial-g14-448 | 377 / 14121 | 249 / 292 | 48.86 -> 1.01 | 4376 -> 4030 | 376 fp32 / 8.29 | MLX fp16 |

timm ViT / DeiT / SigLIP / EVA-02, the ViT and EVA-02 WD taggers and the Falconsai ViT (`libnet/mlx_vit_cls.py`,
one `mx.compile`d forward: at 197-785 tokens 1.5-5.5 % faster than bounded blocks; the WD ConvNeXt tagger in
`mlx_cnn`, with its tanh GELU): `auto` now takes MLX float16 for all nine (none before). The float32 conversion is
cached (`converted`, configuration from a meta-device network), so a cache hit reads no checkpoint: EVA-02 load
peak fp16 980 MB on a hit, 1793 MB on a miss (graph port 1133). Warm peaks rise 1-9 % against the graph port.

| ref | warm before | warm now | first call s | peak MB | best MPS | auto |
|---|---|---|---|---|---|---|
| vit_base_patch16_224 | 14.4 / 17.5 | 14.7 / 18.7 | 0.71 -> 0.03 | 588 -> 600 | 15.6 fp16 / 0.06 | MLX fp16 |
| deit_base_patch16_224 | 14.5 / 17.7 | 14.5 / 16.8 | 0.84 -> 0.03 | 592 -> 602 | 16.5 fp16 / 0.07 | MLX fp16 |
| falconsai-nsfw-vit | 14.0 / 16.5 | 14.1 / 16.2 | 0.82 -> 0.04 | 664 -> 677 | 15.8 fp16 / 0.05 | MLX fp16 |
| eva02_large_patch14_448 | 205 / 251 | 196 / 242 | 3.31 -> 0.21 | 1133 -> 1145 | 246 fp16 / 0.42 | MLX fp16 |
| vit_so400m_patch14_siglip_378 | 181 / 215 | 182 / 215 | 1.75 -> 0.20 | 1279 -> 1360 | 196 fp16 / 0.24 | MLX fp16 |
| wd-vit-tagger-v3 | 45 / 56 | 45 / 54 | 0.78 -> 0.06 | 636 -> 691 | 52 fp16 / 0.10 | MLX fp16 |
| wd-vit-large-tagger-v3 | 181 / 207 | 179 / 203 | 1.52 -> 0.20 | 1100 -> 1183 | 201 fp16 / 0.24 | MLX fp16 |
| wd-eva02-large-tagger-v3 | 201 / 249 | 196 / 242 | 2.41 -> 0.22 | 1275 -> 1215 | 235 fp16 / 0.27 | MLX fp16 |
| wd-convnext-tagger-v3 | 46 / 56 | 46 / 55 | 1.23 -> 0.06 | 821 -> 912 | 56 fp16 / 0.13 | MLX fp16 |

Swin / DaViT (`libnet/mlx_windowed.py` in `mlx_cnn.Network`, channels last; window biases gathered at load; DaViT's
channel attention float32): `auto` now takes MLX for all four (none before). DaViT float16 stays 2-6 % behind the
graph port warm (fp32 is 6-11 % ahead). Tried without a gain: GELU in the run dtype, manual attention, the
depthwise conv as shifted multiply-adds (slower) or the depthwise Metal kernel, a float16 channel attention
(within 1-2 %).

| ref | warm before | warm now | first call s | peak MB | best MPS | auto |
|---|---|---|---|---|---|---|
| swin_base_patch4_window7_224 | 19.5 / 24 | 19.2 / 21 | 2.13 -> 0.04 | 690 -> 741 | 25 fp16 / 0.09 | MLX kernels fp16 |
| davit_tiny | 8.9 / 11.8 | 9.3 / 10.6 | 1.30 -> 0.03 | 498 -> 497 | 15.0 fp32 / 0.14 | MLX fp16 |
| davit_small | 15.1 / 18.7 | 16.0 / 17.6 | 2.24 -> 0.04 | 572 -> 586 | 26 fp16 / 0.18 | MLX kernels fp16 |
| davit_base | 19.4 / 24 | 19.9 / 22 | 2.46 -> 0.04 | 662 -> 732 | 34 fp16 / 0.19 | MLX kernels fp16 |

CLIP / SigLIP 2 (`libnet/mlx_features.py`, already written): the blocks are now evaluated one by one
(`mlx_vit.blocks(bounded=True)`): warm peaks fall 3-24 %, warm 0-6 % better. `auto` takes MLX float16 for all but
siglip2-so400m16-256 / -512 (MPS, as before).

| ref | warm before | warm now | first call s | peak MB | best MPS | auto |
|---|---|---|---|---|---|---|
| clip-b16-openai | 15.3 / 16.9 | 14.4 / 16.7 | 0.05 -> 0.04 | 673 -> 527 | 17.9 fp16 / 0.08 | MLX fp16 |
| clip-l14-openai | 56 / 65 | 56 / 64 | 0.08 -> 0.07 | 1151 -> 982 | 59 fp16 / 0.11 | MLX fp16 |
| clip-l14-336-openai | 56 / 65 | 56 / 64 | 0.09 -> 0.08 | 1133 -> 984 | 62 fp16 / 0.12 | MLX fp16 |
| clip-b16-laion2b | 15.0 / 17.2 | 14.6 / 16.7 | 0.03 -> 0.04 | 680 -> 524 | 17.1 fp16 / 0.07 | MLX fp16 |
| clip-l14-laion2b | 56 / 65 | 56 / 65 | 0.08 -> 0.08 | 1116 -> 982 | 58 fp16 / 0.11 | MLX fp16 |
| clip-h14-laion2b | 108 / 130 | 108 / 128 | 0.14 -> 0.13 | 1736 -> 1658 | 105 fp16 / 0.29 | MLX fp16 |
| clip-l14-datacompxl | 56 / 65 | 56 / 65 | 0.08 -> 0.08 | 1112 -> 981 | 58 fp16 / 0.11 | MLX fp16 |
| clip-l14-dfn2b | 57 / 65 | 57 / 64 | 0.08 -> 0.09 | 1116 -> 987 | 59 fp16 / 0.11 | MLX fp16 |
| clip-h14-dfn5b | 108 / 131 | 108 / 128 | 0.32 -> 0.13 | 1704 -> 1657 | 110 fp16 / 0.48 | MLX fp16 |
| clip-h14-378-dfn5b | 108 / 141 | 108 / 128 | 0.25 -> 0.13 | 1707 -> 1661 | 111 fp16 / 0.45 | MLX fp16 |
| siglip2-b16-256 | 15.2 / 17.1 | 14.9 / 16.8 | 0.04 -> 0.05 | 707 -> 537 | 16.9 fp16 / 0.07 | MLX fp16 |
| siglip2-b16-512 | 15.1 / 17.3 | 14.5 / 16.8 | 0.04 -> 0.04 | 713 -> 541 | 16.5 fp16 / 0.09 | MLX fp16 |
| siglip2-l16-256 | 46 / 53 | 45 / 52 | 0.07 -> 0.07 | 1133 -> 1000 | 46 fp16 / 0.09 | MLX fp16 |
| siglip2-l16-512 | 46 / 54 | 47 / 54 | 0.07 -> 0.08 | 1148 -> 1024 | 46 fp16 / 0.11 | MLX fp16 |
| siglip2-so400m14-224 | 65 / 79 | 64 / 74 | 0.09 -> 0.09 | 1337 -> 1246 | 70 fp16 / 0.17 | MLX fp16 |
| siglip2-so400m14-378 | 65 / 76 | 65 / 74 | 0.09 -> 0.08 | 1365 -> 1251 | 69 fp16 / 0.13 | MLX fp16 |
| siglip2-so400m16-256 | 64 / 74 | 64 / 73 | 0.15 -> 0.09 | 1324 -> 1266 | 59 fp16 / 0.11 | MPS |
| siglip2-so400m16-512 | 65 / 75 | 64 / 73 | 0.22 -> 0.09 | 1320 -> 1275 | 57 fp16 / 0.13 | MPS |
| siglip2-g16-256 | 154 / 187 | 155 / 185 | 0.67 -> 0.34 | 2791 -> 2677 | 148 fp16 / 0.28 | MLX fp16 |
| siglip2-g16-384 | 154 / 187 | 155 / 185 | 0.73 -> 0.18 | 2794 -> 2687 | 143 fp16 / 0.30 | MLX fp16 |

**Left (Fable candidates).** Below the MPS warm bar: siglip2-so400m16-256 / -512 (64 vs 57-59 ms), siglip2-g16-256 /
-384 (155 vs 143-148), clip-h14-laion2b (108 vs 105), siglip2-l16-512 (47 vs 46). All have 196 or 256 tokens of
width 1152-1536, where MLX's GEMM tiles cost the same as for 256 rows and MPS's do not. Tried this round: bounded
blocks against one compiled forward; earlier rounds: a compiled single block, manual attention, split q / k / v, no
`addmm`, raw GELU, a float32 residual stream. Below the previous MLX
row: DaViT float16 (above). TinyViT is left to the stereo / flow round's port.

### Done: stereo, flow, matching, detection, restoration, SegFormer, EfficientViT-SAM and CNN classifiers (2026-11-26)

M1 Pro, second of two surveys recorded; every MLX golden of these families passes in float16 and float32 and each has
a `test_mlx` match test. Each network is now written in `mlx.core` (per-block `mx.compile`, one block in flight: the
current one `async_eval`ed, the previous one `eval`ed), replacing the exported graph and its translation, which were
most of the old first call. Columns as above; `auto` is before -> now.

Classifiers (EfficientFormer, EfficientViT (MIT), FastViT, Inception-v3, MobileNetV4, SHViT, TinyViT, in
`mlx_cnn.Network`): first calls 0.6-1.8 s -> 0.02-0.05 s, peaks 3-13 % lower, `auto` takes MLX for all but
tiny_vit_21m_384. tiny_vit_21m_384 / 512 and fastvit_t12 are slightly slower warm than the export (TinyViT's attention
uses the ViT-owned shared code, left alone).

| ref | warm before | warm now | first call s | peak MB | best MPS | auto |
|---|---|---|---|---|---|---|
| efficientformer_l1.snap_dist_in1k | 6 / 5 | 4 / 4 | 0.94 -> 0.03 | 444 -> 403 | 9 fp16 / 0.12 | MPS -> MLX float16 |
| efficientformer_l3.snap_dist_in1k | 8 / 9 | 7 / 8 | 1.33 -> 0.04 | 541 -> 484 | 15 fp16 / 0.09 | MPS -> MLX float16 |
| efficientformer_l7.snap_dist_in1k | 15 / 18 | 13 / 16 | 1.81 -> 0.05 | 748 -> 664 | 27 fp16 / 0.10 | MPS -> MLX float16 |
| efficientvit_b2.r288_in1k | 10 / 16 | 7 / 8 | 1.56 -> 0.03 | 555 -> 539 | 20 fp16 / 0.17 | MPS -> MLX float16 |
| fastvit_sa24.apple_dist_in1k | 7 / 9 | 7 / 8 | 0.96 -> 0.03 | 556 -> 528 | 16 fp16 / 0.32 | MPS -> MLX float16 |
| fastvit_t12.apple_dist_in1k | 4 / 4 | 4 / 5 | 0.58 -> 0.03 | 434 -> 412 | 9 fp16 / 0.21 | MPS -> MLX float16 |
| fastvit_t8.apple_dist_in1k | 3 / 4 | 3 / 4 | 0.57 -> 0.03 | 403 -> 370 | 8 fp16 / 0.13 | MPS -> MLX float16 |
| inception_v3.tv_in1k | 11 / 13 | 8 / 9 | 1.38 -> 0.03 | 548 -> 489 | 16 fp16 / 0.69 | MPS -> MLX float16 |
| mobilenetv4_conv_medium.e500_r256_in1k | 4 / 4 | 3 / 4 | 1.13 -> 0.02 | 433 -> 388 | 10 fp16 / 0.14 | MPS -> MLX float16 |
| shvit_s1.in1k | 4 / 4 | 3 / 4 | 1.35 -> 0.03 | 389 -> 352 | 11 fp16 / 0.48 | MPS -> MLX float16 |
| shvit_s2.in1k | 4 / 4 | 4 / 4 | 1.41 -> 0.03 | 413 -> 366 | 12 fp32 / 0.23 | MPS -> MLX float16 |
| shvit_s3.in1k | 5 / 5 | 4 / 5 | 1.47 -> 0.02 | 432 -> 377 | 13 fp32 / 0.16 | MPS -> MLX float16 |
| shvit_s4.in1k | 5 / 6 | 5 / 6 | 1.67 -> 0.03 | 451 -> 387 | 15 fp16 / 0.24 | MPS -> MLX float16 |
| tiny_vit_11m_224.dist_in22k_ft_in1k | 7 / 8 | 5 / 5 | 1.09 -> 0.03 | 431 -> 410 | 10 fp32 / 0.11 | MPS -> MLX float16 |
| tiny_vit_21m_224.dist_in22k_ft_in1k | 8 / 10 | 7 / 8 | 1.12 -> 0.03 | 475 -> 456 | 11 fp16 / 0.29 | MPS -> MLX float16 |
| tiny_vit_21m_384.dist_in22k_ft_in1k | 15 / 20 | 16 / 19 | 1.16 -> 0.03 | 641 -> 699 | 19 fp16 / 0.12 | MPS -> MPS |
| tiny_vit_21m_512.dist_in22k_ft_in1k | 26 / 39 | 29 / 41 | 1.28 -> 0.05 | 840 -> 919 | 29 fp16 / 0.17 | MPS -> MLX float16 |
| tiny_vit_5m_224.dist_in22k_ft_in1k | 5 / 6 | 5 / 5 | 1.09 -> 0.03 | 411 -> 374 | 8 fp16 / 0.10 | MPS -> MLX float16 |

Detection (D-FINE, RT-DETRv2, LW-DETR): first calls 1.5-2.7 s -> 0.06-0.13 s, warm 3-30 % faster in float16, `auto`
now takes MLX float16 for all 15. Peaks rise on the largest refs (dfine-x, rtdetrv2-l/x, lw-detr-large/xlarge: the
float32 decoder kept in float32 holds more); lw-detr-small/medium float32 is slower warm than before (its ViT backbone
is the Fable-owned `mlx_vit`).

| ref | warm before | warm now | first call s | peak MB | best MPS | auto |
|---|---|---|---|---|---|---|
| dfine-l-coco | 60 / 74 | 52 / 64 | 2.16 -> 0.10 | 881 -> 785 | 71 fp16 / 0.32 | MPS -> MLX float16 |
| dfine-m-coco | 47 / 58 | 37 / 42 | 1.97 -> 0.12 | 821 -> 663 | 57 fp16 / 0.33 | MPS -> MLX float16 |
| dfine-n-coco | 22 / 24 | 17 / 18 | 2.00 -> 0.09 | 578 -> 406 | 25 fp16 / 0.38 | MPS -> MLX float16 |
| dfine-s-coco | 30 / 35 | 29 / 31 | 2.07 -> 0.10 | 652 -> 512 | 41 fp16 / 0.32 | MPS -> MLX float16 |
| dfine-x-coco | 95 / 120 | 78 / 99 | 2.42 -> 0.12 | 1133 -> 1220 | 101 fp16 / 0.34 | MPS -> MLX float16 |
| lw-detr-large-coco | 65 / 71 | 57 / 68 | 2.71 -> 0.09 | 891 -> 985 | 73 fp16 / 0.34 | MPS -> MLX float16 |
| lw-detr-medium-coco | 48 / 47 | 40 / 51 | 1.97 -> 0.08 | 809 -> 704 | 47 fp16 / 0.12 | MPS -> MLX float16 |
| lw-detr-small-coco | 34 / 33 | 27 / 42 | 1.77 -> 0.08 | 837 -> 662 | 55 fp16 / 0.15 | MPS -> MLX float16 |
| lw-detr-tiny-coco | 35 / 38 | 20 / 24 | 2.16 -> 0.06 | 935 -> 600 | 41 fp16 / 0.15 | MPS -> MLX float16 |
| lw-detr-xlarge-coco | 117 / 123 | 102 / 109 | 2.21 -> 0.13 | 1077 -> 1430 | 130 fp16 / 0.23 | MPS -> MLX float16 |
| rtdetrv2-l-coco | 68 / 89 | 55 / 65 | 2.02 -> 0.09 | 815 -> 831 | 77 fp16 / 0.29 | MPS -> MLX float16 |
| rtdetrv2-m-coco | 50 / 65 | 44 / 53 | 1.54 -> 0.07 | 811 -> 713 | 55 fp16 / 0.21 | MPS -> MLX float16 |
| rtdetrv2-ms-coco | 57 / 72 | 46 / 54 | 1.55 -> 0.07 | 791 -> 788 | 63 fp16 / 0.25 | MPS -> MLX float16 |
| rtdetrv2-s-coco | 37 / 46 | 33 / 39 | 1.84 -> 0.07 | 768 -> 631 | 44 fp32 / 0.20 | MPS -> MLX float16 |
| rtdetrv2-x-coco | 118 / 139 | 89 / 104 | 2.12 -> 0.11 | 953 -> 1115 | 109 fp16 / 0.27 | MPS -> MLX float16 |

Stereo (Fast-ACVNet, IGEV-Stereo, Selective-IGEV, IGEV++): first calls 2.8-24.7 s -> 0.35-5.8 s. The IGEV family
runs with a 512 MB buffer cache (2048 before): the active peak is 1873 MB at any cache limit, the cache only added
resident memory. Selective-IGEV and IGEV++ peaks stay 2-5 % above the export (the GRU loop's live set); IGEV-Stereo
float32 and IGEV++ float16 are slightly slower warm than the export but faster than MPS.

| ref | warm before | warm now | first call s | peak MB | best MPS | auto |
|---|---|---|---|---|---|---|
| fast-acvnet-generalization | 475 / 505 | 335 / 385 | 2.79 -> 0.35 | 1918 -> 1201 | 410 fp16 / 1.01 | MPS -> MLX float16 |
| fast-acvnet-kitti12 | 457 / 521 | 336 / 386 | 2.77 -> 0.35 | 1808 -> 1199 | 397 fp16 / 0.88 | MPS -> MLX float16 |
| fast-acvnet-kitti15 | 455 / 506 | 337 / 386 | 2.77 -> 0.35 | 1831 -> 1200 | 397 fp16 / 0.80 | MPS -> MLX float16 |
| fast-acvnet-plus-generalization | 541 / 587 | 411 / 463 | 3.32 -> 0.43 | 1812 -> 1396 | 401 fp16 / 0.75 | MPS -> MLX float16 |
| fast-acvnet-plus-kitti12 | 564 / 582 | 411 / 461 | 2.82 -> 0.42 | 1814 -> 1390 | 401 fp16 / 0.69 | MPS -> MLX float16 |
| fast-acvnet-plus-kitti15 | 562 / 580 | 411 / 461 | 2.80 -> 0.43 | 1810 -> 1394 | 402 fp16 / 0.70 | MPS -> MLX float16 |
| fast-acvnet-plus-sceneflow | 540 / 584 | 412 / 461 | 2.83 -> 0.43 | 1813 -> 1394 | 402 fp16 / 0.70 | MPS -> MLX float16 |
| fast-acvnet-sceneflow | 459 / 523 | 339 / 389 | 2.78 -> 0.35 | 1934 -> 1145 | 396 fp16 / 0.76 | MPS -> MLX float16 |
| igev-plusplus-eth3d | 5478 / 10129 | 5726 / 7868 | 17.31 -> 5.76 | 2863 -> 2959 | 6139 fp16 / 6.40 | MLX float16 -> MLX float16 |
| igev-plusplus-kitti12 | 5297 / 10166 | 5685 / 7821 | 12.96 -> 5.75 | 2873 -> 3016 | 6124 fp16 / 6.45 | MLX float16 -> MLX float16 |
| igev-plusplus-kitti15 | 5268 / 10077 | 5701 / 7788 | 12.82 -> 5.77 | 2894 -> 2962 | 6125 fp16 / 6.41 | MLX float16 -> MLX float16 |
| igev-plusplus-middlebury | 5290 / 10176 | 5700 / 8011 | 12.92 -> 5.76 | 2872 -> 2920 | 6130 fp16 / 6.42 | MLX float16 -> MLX float16 |
| igev-plusplus-sceneflow | 6039 / 10647 | 5724 / 7876 | 17.38 -> 5.79 | 2957 -> 2963 | 6135 fp16 / 6.39 | MLX float16 -> MLX float16 |
| igev-stereo-eth3d | 3628 / 4658 | 3311 / 4910 | 9.29 -> 3.37 | 3428 -> 2546 | 3998 fp16 / 4.22 | MLX float16 -> MLX float16 |
| igev-stereo-kitti12 | 3654 / 4594 | 3298 / 5159 | 9.30 -> 3.31 | 3414 -> 2542 | 4006 fp16 / 4.21 | MLX float16 -> MLX float16 |
| igev-stereo-kitti15 | 3674 / 4609 | 3304 / 5031 | 9.29 -> 3.31 | 3419 -> 2575 | 4008 fp16 / 4.21 | MLX float16 -> MLX float16 |
| igev-stereo-middlebury | 3649 / 4622 | 3297 / 4986 | 9.32 -> 3.31 | 3439 -> 2548 | 4007 fp16 / 4.21 | MLX float16 -> MLX float16 |
| igev-stereo-sceneflow | 3598 / 4607 | 3290 / 4888 | 9.07 -> 3.32 | 3421 -> 2568 | 4001 fp16 / 4.19 | MLX float16 -> MLX float16 |
| selective-igev-eth3d-finetune | 5218 / 9963 | 3751 / 5448 | 12.33 -> 3.76 | 2522 -> 2767 | 5708 fp16 / 5.92 | MLX float16 -> MLX float16 |
| selective-igev-eth3d-train | 5353 / 9762 | 3746 / 5386 | 12.02 -> 3.78 | 2710 -> 2763 | 5710 fp16 / 5.91 | MLX float16 -> MLX float16 |
| selective-igev-kitti12 | 5422 / 10046 | 3751 / 5363 | 11.89 -> 3.76 | 2711 -> 2778 | 5709 fp16 / 5.91 | MLX float16 -> MLX float16 |
| selective-igev-kitti15 | 5238 / 9783 | 3746 / 5369 | 11.91 -> 3.77 | 2531 -> 2777 | 5710 fp16 / 5.91 | MLX float16 -> MLX float16 |
| selective-igev-middlebury-finetune | 5222 / 10115 | 3755 / 5378 | 11.88 -> 3.77 | 2717 -> 2779 | 5778 fp16 / 5.93 | MLX float16 -> MLX float16 |
| selective-igev-middlebury-train | 5266 / 10062 | 3753 / 5377 | 12.09 -> 3.75 | 2523 -> 2762 | 5738 fp16 / 5.95 | MLX float16 -> MLX float16 |
| selective-igev-sceneflow | 6296 / 10715 | 3741 / 5363 | 24.69 -> 3.77 | 2735 -> 2772 | 5710 fp16 / 5.90 | MPS -> MLX float16 |

Flow and matching (GMFlow, LoMa): first calls 3.2-12.4 s -> 0.85-4.7 s, LoMa peaks 4.5-5.2 GB -> 2.8-3.0 GB. GMFlow
scale2 peaks rise 1-14 % (the refinement's correlation volume). LoMa float32 is slower than MPS float32 on b, g, l and r
(Fable candidate); `auto` uses float16, which beats every MPS row.

| ref | warm before | warm now | first call s | peak MB | best MPS | auto |
|---|---|---|---|---|---|---|
| gmflow-scale1-mixdata | 1820 / 2482 | 1827 / 2494 | 3.19 -> 1.89 | 1699 -> 1191 | 2904 fp16 / 2.89 | MLX float16 -> MLX float16 |
| gmflow-scale1-things | 1934 / 2627 | 1690 / 2387 | 3.51 -> 1.71 | 1698 -> 1150 | 2756 fp16 / 2.90 | MLX float16 -> MLX float16 |
| gmflow-scale2-mixdata | 4132 / 5997 | 3600 / 5350 | 6.79 -> 3.76 | 2559 -> 2843 | 6039 fp16 / 5.90 | MLX float16 -> MLX float16 |
| gmflow-scale2-regrefine6-kitti | 6520 / 9845 | 4596 / 6554 | 11.55 -> 4.66 | 2791 -> 2846 | 10998 fp16 / 10.95 | MLX float16 -> MLX float16 |
| gmflow-scale2-regrefine6-mixdata | 6693 / 9804 | 4563 / 6569 | 11.44 -> 4.62 | 2789 -> 2841 | 11156 fp16 / 11.01 | MLX float16 -> MLX float16 |
| gmflow-scale2-regrefine6-sintelft | 6491 / 9787 | 4569 / 6541 | 12.44 -> 4.62 | 2788 -> 2846 | 10867 fp16 / 10.99 | MLX float16 -> MLX float16 |
| gmflow-scale2-regrefine6-things | 6487 / 9869 | 4616 / 6656 | 11.48 -> 4.60 | 2834 -> 2842 | 11300 fp16 / 11.28 | MLX float16 -> MLX float16 |
| gmflow-scale2-sintel | 4129 / 5979 | 3509 / 5201 | 6.90 -> 3.58 | 2494 -> 2839 | 5725 fp16 / 5.89 | MLX float16 -> MLX float16 |
| gmflow-scale2-things | 4167 / 5990 | 3540 / 5250 | 6.83 -> 3.63 | 2554 -> 2841 | 5982 fp16 / 6.28 | MLX float16 -> MLX float16 |
| loma-b | 2760 / 3617 | 2375 / 3246 | 8.52 -> 2.38 | 4561 -> 2819 | 3041 fp32 / 3.65 | MLX float16 -> MLX float16 |
| loma-b128 | 1085 / 1546 | 990 / 1446 | 5.86 -> 1.03 | 1902 -> 1409 | 1065 fp32 / 1.30 | MPS -> MLX float16 |
| loma-b64 | 828 / 1228 | 830 / 1204 | 4.82 -> 0.85 | 1630 -> 1330 | 917 fp32 / 1.16 | MPS -> MLX float16 |
| loma-g | 3230 / 4152 | 3201 / 4322 | 8.75 -> 3.20 | 5159 -> 2984 | 3628 fp32 / 4.68 | MLX float16 -> MLX float16 |
| loma-l | 2810 / 3706 | 2793 / 3944 | 8.64 -> 2.81 | 4929 -> 2820 | 3178 fp32 / 4.22 | MLX float16 -> MLX float16 |
| loma-r | 2708 / 3622 | 2401 / 3327 | 7.98 -> 2.42 | 4549 -> 2818 | 3076 fp32 / 3.77 | MLX float16 -> MLX float16 |

Restoration (NAFNet, RealPLKSR) and SegFormer: NAFNet writes the channel LayerNorm out below 256 channels
(`mx.fast.layer_norm` is 4-6x slower at small C on large maps) and caps its cache at 512 MB; its peaks stay 4-6 %
above the export. RealPLKSR: Winograd 3x3, the 17x17 partial large kernel as a row GEMM; float16 beats MPS but float32 does not
(GEMM-bound 17x17, Fable candidate) and `auto` keeps MPS. SegFormer writes its
LayerNorm out the same way and keeps the logits on MLX, but its blocks are dispatch-bound sub-millisecond ops and b0,
b2-clothes and b5-ade20k stay slower warm than the export (Fable candidate); peaks are higher (the float32 logits at
H/4).

| ref | warm before | warm now | first call s | peak MB | best MPS | auto |
|---|---|---|---|---|---|---|
| nafnet-gopro | 293 / 458 | 221 / 322 | 3.10 -> 0.24 | 1359 -> 1414 | 368 fp16 / 0.73 | MPS -> MLX float16 |
| nafnet-sidd | 228 / 380 | 225 / 271 | 2.38 -> 0.24 | 1395 -> 1473 | 423 fp32 / 0.70 | MPS -> MLX float16 |
| realplksr-nomoswebphoto-x4 | 1020 / 2122 | 904 / 2150 | 2.69 -> 1.17 | 1923 -> 1850 | 1092 fp16 / 1.30 | MPS -> MPS |
| segformer-b0-ade20k | 57 / 68 | 70 / 77 | 1.05 -> 0.10 | 725 -> 917 | 106 fp32 / 0.51 | MPS -> MLX float16 |
| segformer-b2-clothes | 41 / 63 | 54 / 59 | 2.21 -> 0.09 | 760 -> 982 | 50 fp16 / 0.20 | MPS -> MPS |
| segformer-b5-ade20k | 270 / 351 | 348 / 393 | 3.44 -> 0.38 | 1283 -> 2048 | 375 fp16 / 0.47 | MPS -> MLX float16 |
| segformer-b5-face-parsing | 101 / 137 | 94 / 108 | 5.57 -> 0.13 | 963 -> 1197 | 111 fp16 / 0.25 | MPS -> MLX float16 |

EfficientViT-SAM (float32 only on MLX): each stage one `mx.compile`d chain, stride-2 3x3 convs as im2col plus one GEMM
(20-25 % faster than `mx.conv2d`). l1 and l2 now beat MPS and route to MLX; l0, xl0 and xl1 stay slower than MPS
(Fable candidates), xl0 / xl1 peaks 5-15 % higher.

| ref | warm before | warm now | first call s | peak MB | best MPS | auto |
|---|---|---|---|---|---|---|
| efficientvit-sam-l0 | - / 113 | - / 60 | 1.85 -> 0.16 | 1102 -> 893 | 51 fp32 / 0.25 | MPS -> MPS |
| efficientvit-sam-l1 | - / 101 | - / 69 | 1.49 -> 0.18 | 1127 -> 1090 | 75 fp32 / 0.30 | MPS -> MLX float32 |
| efficientvit-sam-l2 | - / 120 | - / 83 | 1.68 -> 0.19 | 1253 -> 1247 | 91 fp32 / 0.31 | MPS -> MLX float32 |
| efficientvit-sam-xl0 | - / 268 | - / 219 | 1.70 -> 0.33 | 1968 -> 2075 | 157 fp32 / 0.42 | MPS -> MPS |
| efficientvit-sam-xl1 | - / 435 | - / 380 | 2.11 -> 0.48 | 2595 -> 2983 | 245 fp32 / 0.50 | MPS -> MPS |

## 1x1 convs as a GEMM (2026-11-24)

The Restormer lead as a translator rule: a dense 1x1 stride-1 unpadded conv on the channels-last data is
`mx.addmm(bias, x.reshape(-1, C), W)` (`conv1x1` / `conv1x1_ok` in `shared/mlx_graph.py`, also used by
`libnet/mlx_cnn.py` and RoMa v2's `mlx_net.py`). Off with `FF_MLX_NO_MM1X1=1`, per port with
`mlx_wrap.port(..., gemm1x1=False)`; `FF_MLX_MM1X1_ALL=1` takes every width, `FF_MLX_MM1X1_NO_ADDMM=1` adds the bias
separately.

Microbenchmark, M1 Pro, MLX 0.32.4, one conv with bias, ms (`mx.conv2d` + bias through `_conv2d`'s padding / GEMM
with fused bias):

| in -> out | fp16 64x64 | fp16 128x128 | fp16 512x512 | fp32 64x64 | fp32 128x128 | fp32 512x512 |
|---|---|---|---|---|---|---|
| 24 -> 96 | 0.27 / 0.22 | 0.37 / 0.26 | 2.66 / 1.03 | 0.28 / 0.22 | 0.43 / 0.29 | 4.09 / 1.24 |
| 96 -> 288 | 0.42 / 0.36 | 0.60 / 0.47 | 6.94 / 4.36 | 0.45 / 0.34 | 0.83 / 0.51 | 9.92 / 5.16 |
| 96 -> 512 | 0.68 / 0.51 | 0.87 / 0.59 | 11.26 / 6.41 | 0.84 / 0.43 | 1.18 / 0.63 | 16.08 / 7.22 |
| 180 -> 180 | 0.46 / 0.31 | 1.06 / 0.51 | 10.25 / 5.18 | 0.47 / 0.30 | 1.05 / 0.58 | 12.66 / 6.22 |
| 256 -> 64 | 0.26 / 0.23 | 0.39 / 0.35 | 2.99 / 2.14 | 0.25 / 0.23 | 0.44 / 0.34 | 4.19 / 2.45 |
| 256 -> 96 | 0.37 / 0.29 | 0.57 / 0.46 | 5.66 / 4.45 | 0.33 / 0.28 | 0.67 / 0.52 | 7.54 / 5.30 |
| 256 -> 256 | 0.42 / 0.35 | 0.85 / 0.67 | 11.29 / 7.76 | 0.40 / 0.32 | 1.11 / 0.73 | 15.02 / 8.60 |
| 512 -> 512 | 0.88 / 0.67 | 2.69 / 2.05 | 39.97 / 29.48 | 0.95 / 0.71 | 3.37 / 2.23 | 50.56 / 32.09 |
| 256 -> 1 | 0.23 / 0.19 | 0.27 / 0.22 | 1.05 / 0.94 | 0.22 / 0.18 | 0.28 / 0.24 | 1.71 / 1.66 |
| 144 -> 24 | 0.26 / 0.25 | 0.61 / 0.51 | 1.91 / 1.64 | 0.24 / 0.23 | 0.36 / 0.31 | 2.49 / 1.95 |
| 128 -> 2 | 0.23 / 0.25 | 0.25 / 0.30 | 0.69 / 1.39 | 0.22 / 0.22 | 0.26 / 0.31 | 1.02 / 1.75 |
| 16 -> 16 | 0.23 / 0.22 | 0.27 / 0.23 | 0.62 / 0.51 | 0.24 / 0.15 | 0.24 / 0.26 | 0.70 / 0.60 |

The rule that came out of the full grid (8x8 to 512x512, 27 width pairs, with and without bias):

- 33 outputs and more, and 1 output: GEMM. Below 32x32 both are launch-bound and equal.
- 2 to 16 outputs: `mx.conv2d` has a narrow-output path, 1.1 to 2.2x faster than the GEMM from 16 inputs on (256 -> 8
  at 256x256: 1.70x fp16, 1.37x fp32). They stay convs.
- 17 to 32 outputs: GEMM only from 64 inputs and 128x128 positions on (0.46 to 0.93 there; 0.9 to 1.1 otherwise,
  48 -> 32 at 512x512 1.08).
- Stride 2: no gain (the conv reads a quarter of the positions). Grouped, padded: conv.
- A weight of 2^20 elements or more stays a conv. RegNetY-160's 1232 -> 1232 layers at 14x14 are 25% faster as GEMMs
  (the net 18.4 -> 16.3 ms fp16) but its peak footprint rose 40 MB each time (1060 -> 1104, 1160 -> 1213 MB): MLX's
  buffer cache holds about 40 MB more after a stack of such GEMMs (22 layers: cache 52 against 13 MB), with the fused
  bias or a separate add, from a contiguous matrix or a transposed view. At 448 channels there is no difference. With
  the limit: 18.0 ms, 1063 MB.
- The fused bias is worth keeping: with a separate add Restormer deblur is 655 / 1324 ms (fp16 / fp32) instead of
  599 / 1153, NAFNet GoPro 304 / 473 instead of 290 / 451. It is also the more accurate form: float16 against a
  float32 reference, `conv2d + b` and `matmul + b` have the same error to the digit (relative 2.0e-4 to 2.5e-4),
  `addmm` 1.76e-4 with about half the maximum error.

Survey, MLX, warm ms and peak footprint MB, without (`FF_MLX_NO_MM1X1=1`) and with the rule, same session. All
goldens pass on both sides.

| ref (input) | row | ms before | ms now | | peak before | peak now |
|---|---|---|---|---|---|---|
| restormer-deblur (512x512) | fp16 | 726.2 | 599.0 | -17.5% | 2067 | 2081 |
| | fp32 | 1539.5 | 1121.1 | -27.2% | 2666 | 2737 |
| restormer-sidd | fp16 | 794.7 | 665.2 | -16.3% | 2136 | 2136 |
| | fp32 | 1577.2 | 1235.5 | -21.7% | 2644 | 2570 |
| nafnet-gopro | portable fp16 | 359.6 | 289.7 | -19.4% | 1354 | 1424 |
| | portable fp32 | 527.8 | 423.0 | -19.9% | 1641 | 1577 |
| | kernels fp16 | 357.8 | 292.3 | -18.3% | 1355 | 1359 |
| | kernels fp32 | 533.4 | 427.3 | -19.9% | 1641 | 1578 |
| nafnet-sidd | portable fp16 | 279.3 | 231.8 | -17.0% | 1395 | 1395 |
| | portable fp32 | 445.9 | 383.0 | -14.1% | 1775 | 1710 |
| | kernels fp16 | 278.0 | 228.4 | -17.8% | 1395 | 1395 |
| | kernels fp32 | 446.2 | 380.4 | -14.7% | 1775 | 1712 |
| efficientnet_b0.tv_in1k | fp16 / fp32 | 4.4 / 4.7 | 3.8 / 4.8 | -14% / +2% | 356 / 364 | 360 / 367 |
| | kernels | 4.3 / 4.7 | 3.6 / 4.1 | -15% / -13% | 356 / 365 | 358 / 367 |
| mobilenet_v2.tv2_in1k | kernels | 3.1 / 3.1 | 2.5 / 2.7 | -20% / -14% | 327 / 337 | 330 / 341 |
| mobilenet_v3_large.tv2_in1k | kernels | 3.2 / 3.7 | 2.7 / 3.6 | -16% / -3% | 348 / 355 | 348 / 355 |
| repvit_m1_0.dist_300e_in1k | fp16 / fp32 | 5.1 / 6.1 | 4.4 / 4.6 | -13% / -24% | 423 / 440 | 424 / 444 |
| hgnetv2_b2.ssld_stage2_ft_in1k | fp16 / fp32 | 4.7 / 5.3 | 4.3 / 4.8 | -9% / -9% | 553 / 593 | 553 / 593 |
| resnet50.tv2_in1k | fp16 / fp32 | 6.9 / 7.9 | 6.5 / 7.4 | -6% / -6% | 518 / 549 | 518 / 554 |
| regnety_160.tv2_in1k | fp16 / fp32 | 18.4 / 19.2 | 18.0 / 18.8 | -2% / -2% | 1060 / 1160 | 1063 / 1165 |
| segnext-mscan-s-ade20k | kernels | 80.5 / 99.9 | 74.9 / 89.9 | -7% / -10% | 784 / 910 | 786 / 916 |
| deeplabv3plus-r101-d8-ade20k | fp16 / fp32 | 359.6 / 502.9 | 337.9 / 466.8 | -6% / -7% | 1392 / 1903 | 1395 / 1863 |
| dfine-s-coco | fp16 / fp32 | 32.3 / 36.0 | 29.5 / 34.6 | -9% / -4% | 668 / 703 | 652 / 699 |
| rtdetrv2-s-coco | fp16 / fp32 | 39.0 / 50.0 | 37.1 / 46.4 | -5% / -7% | 760 / 855 | 751 / 839 |
| rtmdet-s-coco | fp16 / fp32 | 25.9 / 35.3 | 25.9 / 33.0 | 0% / -7% | 719 / 797 | 721 / 800 |
| yolox-s | fp16 / fp32 | 22.9 / 28.6 | 22.3 / 26.9 | -3% / -6% | 605 / 663 | 616 / 666 |
| matanyone | fp16 / fp32 | 3691 / 5137 | 3513 / 4891 | -5% / -5% | 3563 / 4172 | 3562 / 4175 |
| raft-large | fp16 / fp32 | 1020 / 1385 | 996 / 1350 | -2% / -3% | 2004 / 2216 | 2004 / 2211 |
| sea-raft-m | fp16 / fp32 | 1037 / 1354 | 1011 / 1330 | -3% / -2% | 2608 / 2783 | 2583 / 2719 |
| hrnet-w32 | fp16 / fp32 | 111.3 / 149.4 | 109.0 / 144.9 | -2% / -3% | 867 / 1060 | 860 / 1072 |
| birefnet-lite | fp16 / fp32 | 389.7 / 637.9 | 382.1 / 617.6 | -2% / -3% | 1813 / 2703 | 1810 / 2695 |

Within +-2.6% in time (noise) and the same peak: segformer-b0 / b5, oneformer-swinl, zoedepth-nk, moge-2-vitl-normal,
romav2, realplksr (portable; kernels opted out), sam2.1-hiera-tiny, igev-stereo-sceneflow, neuflow-v2, rife-4.25,
u2net, swinir-m-x4, vit_base_patch16_224, convnext_tiny, depth-anything-v2-s, midas-dpt-beit-large-512 in time.

Peak footprint is the one open point. Repeats of the same row differ by up to about 70 MB on this machine, and on
three rows the higher value shows only with the rule: nafnet-gopro portable fp16 (1354 to 1357 MB in 3 runs without;
1359, 1360, 1424, 1424 with), restormer-deblur fp32 (2656, 2666 without; 2704, 2706, 2737 with), and
midas-dpt-beit-large-512 fp32 (3039 to 3085 in 5 runs without; 3071 to 3079 in 4 runs and 3221, 3231 in 2 with).
The other dtype of each, and the sibling refs (nafnet-sidd, restormer-sidd, zoedepth-nk), show none or a lower peak.
Not chased further: it is 1.5 to 5% for a 17 to 27% faster call on the first two. Midas gains nothing in time, so
its ports opt out (`gemm1x1=False` in `midas/model.py`). YOLOX opts out too: about 3% on yolox-s, and the yolox-x
kernels float16 golden drifted past its limit with the GEMMs (boxes mean |diff| 0.80 of 0.2; 0 failures without).

Goldens with the rule: 293 MLX goldens (every family above and every second ref of the rest) in seven batches, 289
pass. The four: realplksr kernels fp16 (p99 0.00181 of 0.0018, 0.00180 without the rule: opted out, passes),
rmbg-2.0 (gated weights, HTTP 401), owlv2-b16 (portable fp16 boxes mean 0.19) and sam2.1-hiera-base-plus (portable
fp16 masks mean 0.0028), the last two failing the same way with `FF_MLX_NO_MM1X1=1`.

**Left:** the 1232-wide-and-up GEMMs if the cache growth can be avoided (RegNetY-160 -11%); stride-2 1x1 convs as a
strided slice plus GEMM (equal in isolation); 1-D and 3-D convs with kernel 1; hand-written ports that call
`mx.conv2d` themselves (only `libnet/mlx_cnn.py` and RoMa v2 were switched).

## OWLv2 and SAM 2.1 float16 goldens: float32 stages that ran in float16 (2026-11-24)

`test_mlx[owlv2-b16@1]` (boxes mean |diff| 0.191 px, limit 0.15) and `test_mlx[sam2.1-hiera-base-plus@1]`
(pred_masks mean 0.0028 of the median, limit 0.0026) failed in portable float16, with and without
`FF_MLX_NO_MM1X1=1`. Float32 passed (2e-04 px, 1e-05).

**Since when**: 921afaa7 (GELU computed in float32 inside a float16 replay), found by bisect on owlv2-b16; at HEAD
with the old GELU sam2.1-hiera-base-plus is back at 0.0018. That GELU is not wrong: against a float64 reference it
is the correctly rounded float16 value (mean error 3.5e-05 at sigma 0.5, the old all-float16 one 5.4e-05, neither
biased). Both refs were inside their limits by luck before it (owlv2-b16 0.143 of 0.15, the survey row of
2026-11-23); a different rounding pattern moved them over.

**Cause**: stages PyTorch keeps in float32 ran in float16 on MLX.

- **OWLv2**: `Portable.heads` (post layer norm, the class-token merge, layer norm, box and class heads) is the
  float32 part after the float16 encoder, written as `t.float()`. An MLX replay is exported from a float32 twin, on
  which `.float()` records nothing, so the heads were replayed in float16: the box MLP's rounding goes straight into
  boxes (one float16 step of the sigmoid is 0.47 px at 960 px). They are `float32_call`s now (float32 inputs and
  weights in the replay; the same `module(x.float())` everywhere else). OWLv2 is routed to MLX float16 on `auto`, so
  this was a user-visible accuracy loss on `owlv2-b16`, not only a test failure.
- **SAM 2.1**: the float16 Hiera replay keeps a float32 residual stream (`fast._block_f32_stream`), but at the three
  stage transitions the shortcut is `pool(proj(norm1(x)))`, and `proj` ran in float16 on a float16 copy of the norm:
  the stream itself was rounded once per stage. `proj` is a `float32_call` on the float32 norm output now. Tried on
  base-plus and not needed (mean / p99, limits 0.0026 / 0.009): neck linears in float32 0.00257 / 0.0104, patch embed
  and position embedding in float32 0.00205 / 0.0098, the projection alone 0.00124 / 0.0056.

MLX portable float16 golden, mean / p99 before -> after (limits), M1 Pro; float32 is unchanged and passes everywhere:

| ref | before | after | limit |
|---|---|---|---|
| owlv2-b16 (boxes, px) | 0.1914 / 0.456 fail | 0.0871 / 0.288 | 0.15 / 0.39 |
| owlv2-l14 | 0.1334 / 0.356 | 0.0585 / 0.160 | 0.15 / 0.39 |
| sam2.1-hiera-tiny (pred_masks, relative) | 0.00111 | 0.00151 / 0.0067 | 0.0037 / 0.015 |
| sam2.1-hiera-small | 0.00580 | 0.00550 / 0.0167 | 0.017 / 0.051 |
| sam2.1-hiera-base-plus | 0.00280 / 0.0110 fail | 0.00124 / 0.0056 | 0.0026 / 0.009 |
| sam2.1-hiera-large | 0.00326 | 0.00362 / 0.0098 | 0.023 / 0.1 |

Cost (`tools/speed_survey.py`, float16, warm ms / peak MB, before -> after; the time differences are run-to-run
noise, the peak grows by the float32 head and projection weights and activations): owlv2-b16 294 / 991 -> 291 /
1043, owlv2-l14 1423 / 1755 -> 1427 / 1792, sam2.1 tiny 141 / 933 -> 145 / 949, small 164 / 951 -> 169 / 969,
base-plus 282 / 1099 -> 282 / 1099, large 597 / 1460 -> 598 / 1498. Routing is unchanged (OWLv2 `auto` on MLX
float16; SAM 2.1 `auto` stays on MPS, MLX float16 is the default of `device="mlx"`).

The same trap is possible wherever a portable runner marks its float32 part with `.float()` and has an MLX port
through `mlx_wrap.port`: on the float32 twin the cast vanishes.

### Audit across the MLX families (2026-11-25)

**Method.** `tools/mlx_dtype_report.py --float32-casts REF` lists every literal float32 cast (`.float()`,
`.to(torch.float32)`, `.type(torch.float32)`) that a module or function runs while the twin is being exported for
MLX, with its source line: each one records nothing in the replay. Not all of them matter. A constant made in float32
(`zeros`, `arange`, a coordinate grid) stays float32 in the replay and MLX promotes float16 with float32 to float32,
so a `.float()` on an accumulator is often already float32; a cast right before the output only changes the output
dtype. To screen, an A/B harness turned *every* vanishing cast into `fastforks::float32` (a monkeypatch, not
committed) and compared the float16 golden error and warm time with and without it, on the families whose report
listed casts (the float16 goldens of the 198 fastest MLX refs were swept first: all passed). A family was fixed when the strict run moved
its error materially and its runner marks a stage as float32 on PyTorch; the fix uses the existing helpers
(`to_float32`, `to_run_dtype`, `float32_call`) plus one new one, `mlx_cast.keep_float32(*modules)`, which runs
whole modules on float32 inputs and weights during the MLX export (the module form of `float32_call`, for heads that
are called from inside upstream code).

**Fixed** (MLX portable float16 golden, mean before -> after, M1 Pro; float32 passes unchanged everywhere, the
whole `test_mlx` golden set of each family passes float16 and float32):

| ref | float32 stage | before | after |
|---|---|---|---|
| nnfoundation-vit (`auto` MLX float16) | Primus residual stream, layer norms, layer-scale adds, RoPE | 0.0189 | 0.0052 (limit 0.03) |
| prompt-depth-anything-s / -l (-l `auto` MLX float16) | last DPT conv (`output_conv2[2]`) | 0.00049 | 0.00051 |
| any2full-s / -b / -l | depth embedding, last DPT conv | 0.000126 | 0.000088 |
| omni-dc | last DPT conv, the normal-equation solve, backbone and post stage | 0.000119 | 0.000087 |
| detr-r50 / -r101 | class and box heads | 0.0112 | 0.0058 |
| dfine-n..x | decoder heads, query selection, distribution projection | 0.0671 | 0.0623 |
| deim-n..x (D-FINE runner) | same | 0.106 | 0.0702 |
| rtdetrv2-s..x | encoder output projection and norm, decoder heads | 0.0371 | 0.0360 |
| geocalib-pinhole | NMF in float32 | 0.0355 | 0.0304 |
| anycalib-pinhole | tangent head, upsampling softmax | 0.050 | 0.071 (limit 0.094) |

anycalib is the one that got worse in float16 (p99 0.26 -> 0.41, inside its limits). It is kept: the float32
stages are what the PyTorch runner computes, the float16 replay is now the same computation, and anycalib's MLX
default is float32 anyway (`device="mlx"` float16 is opt-in). prompt-depth moved within noise; the fix is kept for
the same reason.

**Video Depth Anything is not changed.** Its float16 runner keeps the DPT output head (`output_conv2`) in float32,
and the replay does not. Keeping it float32 in the replay (`keep_float32`, tried) costs 12-14% warm time at the
standard 994x1482: metric-s 893 -> 1018 ms and s 900 -> 1009 ms, at the same peak (2978 MB). The error does not
improve consistently: metric-s 0.00204 -> 0.00159, s 0.00030 -> 0.00056, limits 0.0042 and 0.0055. Keeping only the
last conv in float32, as the other DPT heads do, gave 0.00181 at the same cost as the whole head. Neither ref is
routed to MLX on `auto`.

**Screened and left alone** (strict run vs. current, float16 mean / warm ms): raft-large 0.00082 / 125 -> 0.00074 /
148 and memflow-kitti 0.00102 / 488 -> 0.00096 / 543 (their `.float()` are on coordinate accumulators that are float32
in the replay already; the rest only costs time), sea-raft-s 0.00089 -> 0.00087, gimm-vfi-r-p 0.000144 -> 0.000142,
dedode-v2-g identical (3445 -> 3798 ms), monster-mix-all 0.00115 -> 0.00089 (limit 0.02), monster-plusplus-mix-all
0.0232 -> 0.0261 (worse), loftr-outdoor 0.00233 -> 0.00220 (a cast after a mean, not a float32 stage),
retinaface-mobilenet0.25 identical, gmflow-scale1-things 0.00245 -> 0.00241. lwdetr and rfdetr only cast their
outputs.

**Cost** (`tools/speed_survey.py` re-run of the changed refs on apple-m1-pro-mlx-16gb, MLX portable float16, warm
ms / first call s / peak MB). The baseline is the 2026-11-19 rows at an older commit, so the deltas also include
other work since then; the like-for-like A/B runs above showed no slowdown beyond noise for the fixed families.

| ref | 2026-11-19 | now |
|---|---|---|
| nnfoundation-vit | 13037 / 29.5 / 2469 | 13240 / 17.7 / 2519 |
| prompt-depth-anything-l | 1022 / 3.2 / 2862 | 1008 / 3.3 / 2710 |
| any2full-s | 160 / 3.4 / 1012 | 113 / 2.4 / 819 |
| omni-dc | 3873 / 11.9 / 5387 | 3352 / 9.5 / 5336 |
| detr-r50-coco | 97 / 1.5 / 1414 | 91 / 1.9 / 1397 |
| dfine-n-coco | 22.3 / 9.1 / 624 | 21.6 / 2.0 / 578 |
| deim-n-coco | 21.0 / 1.5 / 602 | 21.7 / 2.0 / 575 |
| rtdetrv2-s-coco | 37.1 / 1.8 / 751 | 37.1 / 1.8 / 768 |
| geocalib-pinhole | 352 / 6.0 / 1013 | 276 / 5.0 / 961 |
| anycalib-pinhole | 439 / 5.3 / 1495 | 295 / 2.4 / 1287 |

prompt-depth-anything-s and both Video Depth Anything refs had rows only at older standard inputs (756x1008,
480x640). Those rows were replaced by rows at today's 994x1482: prompt-depth-s 148 ms / 971 MB. `auto` routing is
unchanged: `tools/gen_auto_mode.py` keeps nnfoundation-vit and prompt-depth-anything-l on MLX float16. Two
secondary routes moved with the new rows. anycalib-pinhole's `device="mlx"` default is float16 now: 295 ms against
310 ms for float32, with the float16 golden passing at 0.071 of 0.094. geocalib-pinhole's explicit `dtype="float32"`
on `auto` now goes to MLX float32 (314 ms).

**Left**: the strict screen covered the families the report flagged, not every ref with an MLX port (the slow
ones beyond the 198 were only checked where flagged); monster-plusplus sits at 0.023 of 0.03 in float16 and
strict float32 did not help, so its margin comes from elsewhere. The report flag stays the way to check a new port:
`tools/mlx_dtype_report.py --float32-casts REF` should list nothing that the runner means as a float32 stage.

## Done: MLX memory peaks, round 2 (2026-11-25)

Goal: each remaining ref's MLX peak below its leanest MPS row, with no loss of speed or goldens. Peak is the
survey's lifetime max phys footprint, so load transients count too. Survey rows are from apple-m1-pro-mlx-16gb, the
same day. Each cell gives warm ms / first call s / peak MB.

| ref, dtype | MLX before | MLX after | leanest MPS row |
|---|---|---|---|
| vit_so400m siglip, fp16 | 179 / 1.80 / 4547 | 179 / 1.69 / 1284 | upstream 3973 (portable now 3917, was 5547) |
| vit_so400m siglip, fp32 | 211 / 2.71 / 5460 | 211 / 3.43 / 2195 | upstream 3973 |
| deit_base, fp16 | 14.4 / 0.67 / 1254 | 14.3 / 0.72 / 587 | upstream 1147 (portable now 1157, was 1496) |
| deit_base, fp32 | 16.6 / 0.68 / 1438 | 16.6 / 0.76 / 772 | upstream 1147 |
| dinov2_vitl14_lc, fp16 | 57.6 / 0.086 / 3981 | 55.9 / 0.084 / 1150 | upstream 3291 |
| dinov2_vitl14_lc, fp32 | 66.4 / 0.109 / 3894 | 65.3 / 0.105 / 1736 | upstream 3291 |
| vgg16, fp16 | 13.8 / 0.035 / 2521 | 13.8 / 0.038 / 2004 | – |
| bootstapir, fp32 | 1881 / 9.6 / 2497 | 2003 / 8.8 / 1925 | 1703 ms / 1743 MB |
| tapir, fp32 | 1592 / 16.7 / 1717 | 1319 / 8.3 / 1601 | 1356 ms / 1604 MB |

What changed:

- **timm deep-copied every checkpoint.** `build_model_with_cfg` calls `pretrained_cfg.to_dict()`, and
  `dataclasses.asdict` deep-copies the overlay's `state_dict` into it. That copy then lives on `model.pretrained_cfg`
  for the model's lifetime: 1.6 GB of anonymous memory for siglip. It hit every timm family in every mode, MPS
  included. `libnet.build` now makes `to_dict` keep that state dict itself, scoped to the one build and thread-safe.
  It drops the reference after loading. Covered by `test_timm_build_shares_the_state_dict`.
- **`deferred_library_inits` zero-filled under `skipped_init`.** The timm init wrappers did `tensor.zero_()`, which
  touches as much memory as the weights. They are now `skippable` and do nothing inside `skipped_init`, like
  `torch.nn.init`'s.
- **Lazy twins.** mlx_wrap, libnet's MLX CNN and dinov2_linear_cls build the torch twin with `lazy_build`, which falls
  back on `LazyTwinError`. `mlx_vit`'s putter casts and evaluates each array as it goes, so a full-size second copy
  never exists.
- **BootsTAPIR chunk 64 MB** (`chunk_mb={"bootstapir": 64}`). In one session it went from 2110 ms / 2612 MB to
  2049 ms / 1960 MB. The survey has it at 2003 ms against 1881 ms before. Bench noise between sessions is about that
  large, and the ref was already slower than MPS. TAPIR keeps 256 MB.
  `tracking._mlx.port` now takes per-variant `cache_mb` and `chunk_mb`.

Tried and dropped:

- **TAPIR chunk 64.** 1765 to 1548 MB, but 1492 to 1946 ms. Chunk 0 (a cut at every step) gave 1476 MB at 2774 ms.
- **BootsTAPIR chunk 32 and 48.** 1913 MB and 1884 MB, both at about 2185 ms. Not better than 64.
- **locotrack-b chunk 64.** 1595 to 1482 MB, but 1301 to 1463 ms. MPS is 1470 MB.
- **cotracker3-online buffer cache.**
  - 1024 to 512 MB: 2640 to 2156 MB at 1575 to 1761 ms.
  - 256 MB: 1893 MB at 1950 ms, slower than MPS fp16 (1913 ms / 1682 MB).
  - About 500 MB is libmalloc "Malloc Large (empty)" retention from the eager torch CPU loop. `MallocLargeCache=0`,
    used only as a diagnostic, gives 2139 MB at the current cache.
  - A real fix moves the encode post-processing into MLX. Not done.
- **cotracker3-offline buffer cache.**
  - 1536 to 1024 MB: 3214 to 2703 MB at 1467 to 1655 ms.
  - 512 MB: 2181 MB at 1859 ms.
  - Chunk 128: 3128 MB.
  - `MallocLargeCache=0`: 3041 MB.
  - MPS fp32 is 2737 MB. The same post-processing fix applies.
- **A `dict` subclass state dict, to stop the deep copy.** `dataclasses.asdict` recurses into dict subclasses too.
  The `to_dict` override replaced it.

**Left**:

- bootstapir is still above MPS (1925 against 1743 MB).
- cotracker3-online and -offline are unchanged (2453 and 3219 MB), pending the MLX post-processing.
- locotrack-b (1597 against 1470 MB). Resolved (2026-11-29): the hand-written MLX network
  (`tracking/models/locotrack/mlx_net.py`) peaks at 1200 MB fp16 / 1221 MB fp32 (locotrack-s 1192 / 1216 MB) at 480x854.
- gimm-vfi-r and film at 1080p were not reached.
- The timm fix also lowers the MPS rows of the other timm families; only siglip and deit were re-surveyed.

## How to: A/B a hand-written MLX network against its graph translation (2026-11-26)

A hand-written MLX network must be at least as fast (warm) and as lean (peak) as the exported-graph translation
(`shared/mlx_graph`) it replaced, measured on the network alone. The survey rows include loading, the conversion cache
and pre- and post-processing, so a slower core can hide behind a faster load. The results are in
[mlx-core-ab.md](mlx-core-ab.md).

- **The switch.** `FASTFORKS_MLX_GRAPH=1` (`fastforks._core.mlx.graph_switch`, diagnostics only, off by default)
  builds the graph runner instead of the hand one.
  - A family keeps the runner its MLX port had before the hand port as `GRAPH_RUNNERS` next to `RUNNERS` in its
    `model.py`; `_core/model.py::_build_mlx` takes it when the switch is on.
  - The libnet classifiers written out in `mlx_cnn` / `mlx_vit_cls` fall back to the generic `GraphNet`.
  - `tests/test_golden.py::test_mlx_graph_switch` (yolox-tiny against its golden, both arms) and the
    `GRAPH_RUNNERS` tests in `tests/test_mlx.py` keep it honest.
  - A new hand port keeps the graph runner it replaces as `GRAPH_RUNNERS` (same arguments, minimal wrapper).
- **The tool.** `tools/mlx_core_ab.py`, through the GPU lock, one family per call:

  ```bash
  python tools/mlx_core_ab.py list --family yolox            # the hand-ported refs (no GPU)
  python tools/mlx_core_ab.py run --family yolox [--dtypes float16 float32] [--cache-mb 2048] [--force]
  python tools/mlx_core_ab.py table                           # the markdown table of the rows
  ```

  - Per (ref, mode, dtype), each arm runs in its own process under the same buffer cache limit
    (`FASTFORKS_MLX_CACHE_MB`), on the survey's input of the ref.
  - A throwaway process loads and calls each arm once first, so both are measured with a warm conversion cache.
  - It times every outermost network call (`MlxModule` / `GraphNet`, or `__call__` / a public
    method of a class of the family's `mlx*` / `*_mlx` modules),
    synchronised: first call, warm median (4 warm-ups, median of 5), peak (`mx.reset_peak_memory` /
    `mx.get_peak_memory`), resident memory, and end-to-end figures beside them.
  - It compares the two arms' outputs (a sanity check, not a golden) and flags a ref where the hand network is more
    than 2 % slower or heavier.
  - Rows go to `docs/plans/mlx-core-ab.jsonl` (`--out`); it never writes survey rows.
