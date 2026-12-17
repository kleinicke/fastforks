# Ports in progress: who does what, and where each network stands

Status (2026-11-10): working notes for the branch `work/ports`, which sits on top of 0.1.1. Two machines work on it:

- **CUDA machine (RTX 5060 Ti):** ports a network, tunes its CUDA kernels and records its rows. It owns the model
  code, the CUDA kernels and every file in `docs/data/` except the Mac speed file.
- **Mac (M1 Pro):** takes a network once the CUDA machine is done with it: MPS validation, Metal kernels where they
  pay, and the Mac rows in `docs/data/speed/apple-m1-pro-16gb.jsonl`. It does not change the portable model code
  beyond what MPS needs.

## Rules for the branch

- One commit per finished network, not before. Finished means: `ruff format --check`, `ruff check`, `ty check`,
  `tools/gen_docs.py --check` and `pytest -m "not gpu"` pass, the GPU goldens are recorded (`pytest -m gpu --record`),
  the size-table entries exist (`tools/bench_sizes.py run --modes portable --runs 3 --out new.jsonl REF ...`, then
  `tools/extract_sizes.py new.jsonl`; `tests/test_sizes.py` fails without them), and the rows below exist.
- `git pull --rebase` before every push. Never force-push.
- A licence gate comes first: code and weights licences are checked against the source before any work starts, and
  a non-commercial weight licence stops the port (see [model-landscape.md](model-landscape.md)).
- Rows every network needs (the statistics pages reuse them): original fp32 and fp16, `portable`, `kernels`,
  `torch.compile` and TensorRT, each with peak memory, and accuracy against the original. A failed export is a row
  too.
- Notes on how to tune a network differently on datacenter GPUs go to
  [datacenter-tuning.md](datacenter-tuning.md).
- When the CUDA machine finishes a network it adds a line to "Waiting for the Mac" below. The Mac removes the line
  when its part is committed.

## Open on the CUDA machine

In this order, unless something more useful turns up:

1. CLIP: `clip-l14-dfn2b`, `clip-h14-dfn5b` and `clip-h14-378-dfn5b` have no `torch.compile` or TensorRT rows in
   `docs/data/speed_compile.jsonl`.
2. BioCLIP (`bioclip`, `bioclip-2`) and MaxViT (5 variants), added 2026-12-17 from the Mac: CPU, MPS and MLX goldens
   pass, Jetson rows come from its queue. Missing: the GPU goldens with `--record` (`test_kernels_validated` fails
   until then), the size-table entries (`test_every_ref_has_a_tested_size`), the RTX 5060 Ti rows, `torch.compile`
   and TensorRT.
3. Next networks, from [model-landscape.md](model-landscape.md): `moge-2-vitl` (no normal head), and more
   flow and pose models. ConvNeXt features, TIPSv2, RepViT and MobileSAM are already merged.

## Waiting for the Mac

- nnFoundation (`nnfoundation-cnn`, `nnfoundation-vit`, volume encoders; CC-BY-SA-4.0 weights): portable MPS goldens
  and Mac speed rows (CNN 200^3, ViT 192^3; the ViT's 13824-token attention may not fit an MPS fp32 path). Weights in
  the maintainers' local weights store `ff-weights/nnfoundation/`.
- nnU-Net v2 loader (`fastforks.volume.load(path)`, volume; shared engine with TotalSegmentator): MPS check of
  `tests/test_volume.py` and the TotalSegmentator MPS goldens / speed rows again (the engine now accumulates in float16
  like nnU-Net, also on the CPU). Weights: any nnU-Net v2 results folder (TotalSegmentator's Dataset297 in
  the maintainers' local weights store `ff-weights/totalsegmentator/`).
- PP-OCRv5 and PARSeq (`ppocrv5-server`, `ppocrv5-mobile`, `parseq`, `parseq-tiny`, ocr): portable MPS goldens
  and Mac speed rows (1080x1920 page, 32x128 crop). No kernels runner. Weights: the pinned Hugging Face (PP-OCRv5) and
  GitHub release (PARSeq) URLs of the cards (also in the maintainers' local weights store `ff-weights/ppocrv5/` and
  the maintainers' local weights store `ff-weights/parseq/`).
- **Since 2026-11-15 `stream` defaults to True (CUDA only; MPS / CPU stay resident) for SeedVR2 and Marigold V2: Mac re-measures Marigold V2 and SeedVR2 after this change (speed rows and goldens).**
- SeedVR2 (`seedvr2-3b`, `seedvr2-7b`, restoration): portable MPS goldens and Mac speed rows (512x512 -> 1024x1024;
  7B only with `stream=True` or `quant="nf4"` below 32 GB). No kernels runner (nf4 is CUDA only). Weights: converted
  bf16 files in the maintainers' local weights store `ff-weights/seedvr2/` (7B on the cold-storage disk, symlinked); HF repos not created yet.
- CodeFormer (`codeformer`, restoration): portable MPS goldens and Mac speed rows (512x512 aligned face; MPS runs
  float32). No kernels runner. Weights: the pinned GitHub release URL of the card (also in
  the maintainers' local weights store `ff-weights/codeformer/`).
- SegFormer fine-tunes (`segformer-b2-clothes`, `segformer-b5-face-parsing`, segmentation): portable MPS goldens
  and Mac speed rows (512x512). Weights: the pinned Hugging Face URLs of the card (also in
  the maintainers' local weights store `ff-weights/segformer/`).
- Falconsai NSFW (`falconsai-nsfw-vit`, classification): portable MPS goldens and Mac speed rows (224x224). Weights:
  the pinned Hugging Face URL of the card (also in the maintainers' local weights store `ff-weights/nsfw_vit/`).
- WD v3 taggers (`wd-vit-tagger-v3`, `wd-convnext-tagger-v3`, `wd-vit-large-tagger-v3`, `wd-eva02-large-tagger-v3`,
  classification): portable MPS goldens and Mac speed rows (448x448). Weights: the pinned Hugging Face URLs of the
  card (also in the maintainers' local weights store `ff-weights/wd_tagger/`).
- DAT (`dat-x4`, `dat-2-x4`, `dat-light-x4`, restoration): portable MPS goldens and Mac speed rows (512x512; MPS runs
  float32). No Metal kernels runner. Weights: the pinned Google Drive URLs of the card (also in
  the maintainers' local weights store `ff-weights/dat/`).
- HAT (`hat-x4`, `hat-s-x4`, `real-hat-gan-x4`, restoration): portable MPS goldens and Mac speed rows (512x512; MPS
  runs float32). No Metal kernels runner. Weights: the pinned Google Drive URLs of the card (also in
  the maintainers' local weights store `ff-weights/hat/`).
- DRCT (`drct-x4`, `drct-l-x4`, restoration): portable MPS goldens and Mac speed rows (512x512; MPS runs float32). No
  Metal kernels runner. Weights: the pinned Google Drive URLs of the card (also in
  the maintainers' local weights store `ff-weights/drct/`).
- Swin2SR (`swin2sr-x4`, `swin2sr-x2`, `swin2sr-x4-real`, restoration): portable MPS goldens and Mac speed rows
  (512x512; MPS runs float32). No Metal kernels runner. Weights: the pinned GitHub release URLs of the card (also in
  the maintainers' local weights store `ff-weights/swin2sr/`).
- NAFNet (`nafnet-gopro`, `nafnet-sidd`, restoration): portable MPS goldens and Mac speed rows (512x512; MPS runs
  float32). No Metal kernels runner. Weights: the pinned Google Drive URLs of the card (also in
  the maintainers' local weights store `ff-weights/nafnet/`).
- Restormer (`restormer-deblur`, `restormer-derain`, `restormer-sidd`, restoration): portable MPS goldens and Mac
  speed rows (512x512; MPS runs float32). No Metal kernels runner. Weights: the pinned GitHub release URLs of the card
  (also in the maintainers' local weights store `ff-weights/restormer/`).
- YuNet (`yunet-n`, `yunet-s`, pose): portable MPS goldens and Mac speed rows (1080x1920; MPS runs float32). No Metal
  kernels runner. Weights: the pinned GitHub URLs of the card (also in the maintainers' local weights store `ff-weights/yunet/`).
- MatAnyone (`matanyone`, matting): portable MPS goldens and Mac speed rows (1080x1920; MPS runs float32). No Metal
  kernels runner. Weights: the pinned GitHub release URL of the card (also in
  the maintainers' local weights store `ff-weights/matanyone/`).
- InSPyReNet (`inspyrenet`, `inspyrenet-fast`, matting): portable MPS goldens and Mac speed rows (1080x1920; check
  float16 on MPS: the context sums need float32). Weights: the pinned GitHub release URLs of the card.
- IS-Net (`isnet-general-use`, `isnet`, matting): portable MPS goldens and Mac speed rows (1080x1920). No Metal
  kernels runner. Weights: the pinned Google Drive URLs of the card (also in `~/scratch_tests/port-p5/w/`).
- U²-Net (`u2net`, `u2netp`, `u2net-human-seg`, matting): portable MPS goldens and Mac speed rows (1080x1920). No
  Metal kernels runner. Weights: the pinned Google Drive URLs of the card (also in `~/scratch_tests/port-p5/w/`).
- SwinIR (`swinir-m-x4`, `swinir-m-x2`, `swinir-m-x4-real`, `swinir-l-x4-real`, restoration): portable MPS goldens
  and Mac speed rows (512x512; check the float16 last-group scaling on MPS). No Metal kernels runner. Weights: the
  pinned GitHub release URLs of the card.
- SPAN (`span-x4`, `span-x2`, restoration): portable MPS goldens and Mac speed rows (512x512). No Metal kernels
  runner. Weights: the pinned Google Drive URLs of the card (also in `~/scratch_tests/port-p5/w/` on the CUDA machine).
- Real-ESRGAN (`realesrgan-x4plus`, `realesrgan-x2plus`, `realesrgan-x4plus-anime-6b`, restoration): portable MPS
  goldens and Mac speed rows (512x512). No Metal kernels runner. Weights: the pinned GitHub release URLs of the card.
- RIFE (`rife-4.25`, `rife-4.26`, `rife-4.25-lite`, interpolation): portable MPS goldens and Mac speed rows
  (1080x1920 pair). No Metal kernels runner. Weights: the pinned Google Drive URLs of the card (also in
  `~/scratch_tests/port-p5/w/rife/` on the CUDA machine).
- GIMM-VFI (`gimm-vfi-r`, `gimm-vfi-r-p`, interpolation, nc weights): portable MPS goldens and Mac speed rows
  (480x854 pair; the splatting is plain torch `scatter_add`, check its speed on MPS). No Metal kernels runner. Weights:
  the pinned HF URLs of the card (also in `data/ff-weights/gimm_vfi/`).
- EMA-VFI (`ema-vfi`, `ema-vfi-small`, `ema-vfi-t`, `ema-vfi-small-t`, interpolation, Apache-2.0): portable MPS goldens
  and Mac speed rows (480x854 pair). No Metal kernels runner. Weights: Google Drive URLs of the card (also in
  `data/ff-weights/ema_vfi/`); mirror them to HF at release.
- FILM (`film`, interpolation, Apache-2.0): portable MPS goldens and Mac speed rows (480x854 pair). No Metal kernels
  runner. Weights: the pinned GitHub release URL of the card (also in `data/ff-weights/film/`).
- MegaLoc (`megaloc`, new retrieval task): portable float32 MPS goldens and Mac speed rows at 480x640. No Metal
  kernels runner. Weights: the pinned HF URL of the card (also in `data/ff-weights/megaloc/`).
- BoQ (`boq-dinov2`, retrieval): portable float32 MPS goldens and Mac speed rows at 480x640. No Metal kernels runner.
  Weights: the pinned GitHub release URL of the card (also in `data/ff-weights/boq/`).
- SAMURAI (`samurai` option of the `sam2.1-hiera-*` cards, promptable_segmentation `track`): portable float32 MPS
  goldens (`samurai_box_*` keys). The sam2 goldens were regenerated, so all sam2 MPS validation is needed again. Golden
  files in `golden_ports/`. No new weights.
- ByteTrack multi-object tracking (`detection.ByteTracker`): CPU numpy, nothing device-specific; optional Mac row of
  `tools/eval_mot.py track` (tracker ms per frame). No weights.
- GeoCalib (`geocalib-pinhole`, new calibration task): portable float32 MPS goldens and Mac speed rows at 1080x1920;
  check the LM fit's `cholesky_ex` / `cholesky_solve` on MPS. No Metal kernels runner. Weights: the pinned GitHub
  release URL of the card (also in `data/ff-weights/geocalib/`).
- AnyCalib (`anycalib-pinhole`, calibration): portable float32 MPS goldens and Mac speed rows at 1080x1920; check the
  fit's `linalg.lstsq` / `solve_ex` / `cholesky_ex` on MPS. No Metal kernels runner. Weights: the pinned GitHub release
  URL of the card (also in `data/ff-weights/anycalib/`).
- LW-DETR (`lw-detr-tiny-coco` ... `lw-detr-xlarge-coco`, detection): portable MPS goldens and Mac speed rows
  (800x1344). No Metal kernels runner. Weights: the pinned HF URLs of the card.
- MM-Grounding-DINO (`mm-grounding-dino-tiny`, `mm-grounding-dino-base`, detection): portable MPS goldens and Mac
  speed rows (800x1344). No kernels. Weights: the pinned HF URLs of the card.
- StableNormal turbo (`stablenormal-turbo`, depth task, normals): portable MPS goldens and Mac speed rows (994x1482).
  No Metal kernels runner. Weights: the pinned HF URLs of the card.
- DeDoDe v2 (`dedode-v2-b`, `dedode-v2-g`, matching): portable MPS goldens and Mac speed rows (768x1024 pair). No
  kernels. Weights: the pinned GitHub release URLs of the card.
- LoFTR (`loftr-outdoor`, `loftr-indoor`, matching): portable MPS goldens and Mac speed rows (768x1024 pair). No
  kernels. Weights: the pinned HF URLs of the card (kornia mirror).
- AnySplat (`anysplat`, multiview with `result.gaussians`): portable float32 MPS goldens and Mac speed rows (8 views
  336x518). No Metal kernels runner. Weights: the pinned HF URL of the card.
- DepthSplat (`depthsplat-small-re10k`, multiview with `result.gaussians`): portable float32 MPS goldens and Mac speed
  rows (8 views 336x518, calibrated). No Metal kernels runner. Weights: the pinned HF URL of the card.
- MVSplat (`mvsplat-re10k`, multiview with `result.gaussians`): portable float32 MPS goldens and Mac speed rows (8
  views 336x518, calibrated). No Metal kernels runner. Weights: the pinned HF URL of the card.
- π3 (`pi3`, multiview): portable float32 MPS goldens and Mac speed rows (8 views 336x518). No Metal kernels runner.
  Weights: the pinned HF URL of the card.
- Prompt Depth Anything (`prompt-depth-anything-s`, `-l`, depth with `prompt=`): portable MPS goldens and Mac speed
  rows (756x1008 + 192x256 prompt). No Metal kernels runner. Weights: the pinned HF URLs of the card.
- TAPNext (`tapnext`, `tapnext-pp`): portable float32 MPS goldens and Mac speed rows (24-frame 480x854 video, 256
  queries). No Metal kernels runner. Weights: the pinned URLs of the card (also in `data/ff-weights/tapnext/`).
- TAPIR (`bootstapir`, `tapir`): portable float32 MPS goldens and Mac speed rows (24-frame 480x854 video, 256
  queries). No Metal kernels runner. Weights: the pinned URLs of the card (also in `data/ff-weights/tapir/`).
- AllTracker (`alltracker`, `alltracker-tiny`): portable float32 MPS goldens and Mac speed rows (24-frame 480x854
  video, 256 queries). No Metal kernels runner. Weights: the pinned URLs of the card (also in
  `data/ff-weights/alltracker/`).
- Track-On2 (`track-on2`, `track-on-r`): portable float32 MPS goldens and Mac speed rows (24-frame 480x854 video,
  256 queries); the DINOv3 ViT-S+ backbone weights are gated on Hugging Face. No Metal kernels runner. Weights: the
  pinned URLs of the card (also in `data/ff-weights/track_on/` and `data/ff-weights/dinov3/`).
- LocoTrack (`locotrack-b`, `locotrack-s`): portable float32 MPS goldens and Mac speed rows (24-frame 480x854 video,
  256 queries). No Metal kernels runner. Weights: the pinned URLs of the card (also in `data/ff-weights/locotrack/`).
- YOLOX (`yolox-tiny` to `yolox-x`, detection): portable float32 MPS goldens and Mac speed rows (800x1344). No Metal
  kernels runner. Weights: the pinned URLs of the card (also in `data/ff-weights/yolox/`).
- MemFlow (`memflow`, `memflow-sintel`, `memflow-kitti`, flow): portable float32 MPS goldens and Mac speed rows
  (375x1242, 1080x1920). No Metal kernels runner. Weights: the pinned URLs of the card (also in
  `data/ff-weights/memflow/`).
- SAM 2 video (`track` of `sam2.1-hiera-*`): portable float32 MPS video goldens (`video_*` keys of
  `tests/test_golden.py`); the memory features are stored in bfloat16 as upstream.
- ViTMatte (`vitmatte-s`, `vitmatte-b`, matting with a trimap input): portable float32 MPS goldens and Mac speed
  rows at 1080x1920. No Metal kernels runner. Weights: the pinned HF URLs of the card.
- BEN2 (`ben2`, matting): portable float32 MPS goldens and Mac speed rows at 1080x1920. No Metal kernels runner.
  Weights: the pinned HF URL of the card (also in `~/scratch_tests/port-p1/w/ben2/`).
- BiRefNet (`birefnet`, `birefnet-lite`, new matting task; new `shared/swin_v1`): portable float32 MPS goldens and
  Mac speed rows at 1080x1920. No Metal kernels runner (CUDA kernels: `deform_conv` in the ASPP branches). Weights: the
  pinned HF URLs of the card (also in `~/scratch_tests/port-p1/w/birefnet/`).
- Video Depth Anything (`video-depth-anything-s`, `video-depth-anything-metric-s`): portable float32 MPS goldens and
  Mac speed rows (an 88-frame 480x640 video). No Metal kernels runner. Weights: the pinned HF URLs of the card (also in
  `~/scratch_tests/port-p1/w/video_depth_anything/`).
- Grounding DINO (`grounding-dino-tiny`, `grounding-dino-base`): portable float32 MPS goldens and Mac speed rows at
  800x1344; needs transformers. No Metal kernels runner. Weights: the pinned HF URLs of the card (also in
  `data/ff-weights/grounding_dino/`).
- OWLv2 (`owlv2-b16`, `owlv2-l14`): portable float32 MPS goldens and Mac speed rows at 800x1344; needs transformers.
  No Metal kernels runner. Weights: the pinned HF URLs of the card (also in `data/ff-weights/owlv2/`).
- DEIM (`deim-{n,s,m,l,x}-coco`, in the dfine family): portable float32 MPS goldens and Mac speed rows at 800x1344.
  No Metal kernels runner. Weights: the pinned Google Drive URLs of the card (also in `data/ff-weights/dfine/`).
- Lotus normals (`lotus-normal-g-v1-1`, `lotus-normal-d-v1-1`): portable float32 MPS goldens and Mac speed rows
  (994x1482). No Metal kernels runner. Weights: the pinned HF URLs of the card (also in
  `~/scratch_tests/port-p1/w/lotus/`).
- Marigold normals LCM (`marigold-normals-lcm-v0-1`): portable float32 MPS golden and Mac speed rows (994x1482). No
  Metal kernels runner. Weights: the pinned HF URLs of the card (also in `~/scratch_tests/port-p1/w/marigold_normals/`).
- XFeat (`xfeat`, `xfeat-lighterglue`): portable float32 MPS goldens and Mac speed rows at 768x1024. No Metal kernels
  runner. Weights: the pinned GitHub URLs of the card (also in `~/scratch_tests/port-p1/w/xfeat/`).
- LightGlue (`aliked-lightglue`, `disk-lightglue`): portable float32 MPS goldens (sparse: keypoint recall and match
  agreement) and Mac speed rows at 768x1024. No Metal kernels runner. Weights: the pinned GitHub release URLs of the
  card (also in `~/scratch_tests/port-p1/w/lightglue/`).
- MEMFOF (`memfof`, `memfof-kitti`): portable float32 MPS goldens and Mac speed rows (375x1242, 1080p). No Metal
  kernels runner. Weights: the pinned HF URLs of the card (also in `~/scratch_tests/port-p1/w/memfof/`).
- RF-DETR detection / Seg (10 variants): portable float32 MPS goldens and Mac speed rows at 800x1344. No Metal
  kernels runner. Weights: the pinned Roboflow URLs of the card (also on CUDA in `~/scratch_tests/port-p1/w/rfdetr/`).
- RoMa v2 (`romav2`, new matching task): portable float32 MPS goldens (`warp` checked where the golden certainty
  is >= 0.5) and Mac timings at 768x1024. No Metal kernels runner. Weights: the pinned GitHub release URL (1.1 GB).
- RoMa v1 (`romav1`): portable float32 MPS goldens (`warp` checked where the golden certainty is >= 0.5) and Mac
  timings at 768x1024. No Metal kernels runner. Weights: the pinned URLs of the card (GitHub release +
  Meta's DINOv2 ViT-L/14, also in `data/ff-weights/romav1/`).
- RTMPose zoo (7 Halpe26, hand5, 3 face6, AP-10K): MPS golden checks and portable speed rows.
  COCO accuracy covers Halpe26 body joints; hand, face and animal validation datasets are not staged.
  Weights on CUDA in `~/scratch_tests/port-rtmo/w/`.
- Real-ESRGAN Compact (`realesr-general-x4v3`, restoration): portable MPS goldens and Mac speed rows (512x512).
  No Metal kernels runner. Weights: the pinned GitHub release URL of the card (also in the maintainers' local weights store `ff-weights/compact/`).
- RealPLKSR (`realplksr-nomoswebphoto-x4`, restoration): portable MPS goldens and Mac speed rows (512x512; check
  the per-channel GroupNorm statistics in float16 on MPS). No Metal kernels runner. Weights: the pinned GitHub release
  URL of the card (also in the maintainers' local weights store `ff-weights/realplksr/`).
- GFPGAN v1.4 (`gfpgan-v1.4`, restoration): portable MPS goldens and Mac speed rows (512x512 aligned face; MPS runs
  float32). No Metal kernels runner. Weights: the pinned GitHub release URL of the card (also in the maintainers' local weights store `ff-weights/gfpgan/`).
- BiSeNet face parsing (`bisenet-face-parsing`, segmentation): portable MPS goldens and Mac speed rows (512x512
  face). No kernels runner. Weights: the pinned GitHub release URL of the card (also in the maintainers' local weights store `ff-weights/bisenet/`).

- RTMW whole-body (5 variants): MPS golden checks, especially the 384-pixel variants, and portable speed rows.
  Weights on CUDA in `~/scratch_tests/port-rtmo/w/` or its `cache/`, otherwise the pinned upstream URLs.
- HGNetV2 B0-B6: portable fp32 MPS goldens and speed at native 224 crops. CUDA portable goldens use
  measured mean/p99 bounds 0.0080/0.033; weights are downloadable from the pinned timm Hugging Face card URLs.
- EfficientFormerV2 S0/S1/S2/L: portable fp32 MPS goldens and speed at native 224 crops. CUDA portable
  mean/p99 bounds are 0.12/0.42 from measured fp16 errors; pinned timm Hugging Face weights are downloadable.
- CoAtNet: validate MPS float32 at native 224/384 crops. CUDA portable FP16 is checked; no custom kernels
  runner exists. Download weights from the pinned card URLs; owned CUDA caches are removed after validation
  to stay within the scratch budget.
- FocalNet: validate portable MPS float32 and record Mac timings. No custom kernels runner exists.
- DaViT: validate portable MPS float32 and record Mac timings. No custom kernels runner exists.
  Download weights from the pinned card URLs; owned CUDA caches are removed after validation to stay
  within the scratch budget.

- EfficientFormer L1/L3/L7: portable fp32 MPS goldens and speed at native 224 crops. CUDA portable passes
  measured mean/p99 bounds 0.0046/0.019; pinned timm Hugging Face weights are downloadable.

- SegNeXt: validate portable MPS float32 and record Mac timings. No custom kernels runner exists.
  Download weights from the pinned card URLs; owned CUDA caches are removed after validation to stay
  within the scratch budget.

- SHViT S1-S4: portable fp32 MPS goldens and speed at native 224 crops (S4: 256). CUDA portable goldens pass
  with mean/p99 bounds 0.0060/0.023; weights are downloadable from the pinned timm Hugging Face card URLs.
- FlowFormer Small, all three variants: MPS float32 goldens and portable timing/memory; weights in
  `~/scratch_tests/codex-flow-finish/weights/flowformer-small/` or the pinned authors' archive.

- FlowSeek-T, all three variants: MPS float32 goldens and portable speed/memory; pinned weights also in
  `~/scratch_tests/port-flow2/weights/`.

- GMFlow, all nine variants: MPS float32 goldens and portable speed/memory; CUDA weights are in
  `~/scratch_tests/port-flow2/weights/` or available through the pinned authors' URLs.

- NeuFlow v2, all three variants: MPS float32 goldens and portable speed/memory rows. CUDA weights are in
  `~/scratch_tests/port-flow2/weights/` (symlinks to its cache), or use the pinned authors' URLs.

- RetinaFace (resnet50, mobilenet0.25): MPS goldens and portable speed rows. Weights: the pinned facexlib release
  URLs of the card (also on CUDA in `data/ff-weights/retinaface/`).
- RTMO (4 bottom-up pose variants): MPS goldens, person counts near the score threshold, and portable speed.
  Weights in `~/scratch_tests/port-rtmo/w/` or its `cache/` on CUDA, otherwise the pinned upstream URLs.
- HRNet top-down pose (w32, w32-384, w48, w48-384): MPS goldens and portable speed rows. CUDA bounds
  mean/p99 0.32/4.8 px; weights in `~/scratch_tests/port-next/w/`, otherwise the pinned card URLs. The
  top-down crop code moved from rtmpose to `shared/topdown`: recheck the RTMPose MPS goldens once.
- StarNet S1-S4: portable fp32 MPS goldens and speed at native 224 crops after explicit CNN dispatch. CUDA
  portable/kernels pass measured mean/p99 bounds 0.0035/0.012; pinned timm Hugging Face weights are downloadable.

- TinyViT, five classifiers: run portable fp32 MPS goldens and speed at native 224/384/512 crops. CUDA GPU goldens
  passed for portable and kernels; weights are downloadable from the pinned timm Hugging Face URLs in the card.

- RF-DETR Keypoint Preview (`rfdetr-keypoint`, new `shared/rfdetr`): MPS golden (CUDA mean/p99 bounds 0.072/0.17 px
  portable) and portable speed at 576. Weights `~/scratch_tests/codex-pose/rf-reference/` on CUDA, else the pinned URL.

- CSPNeXt moved to `shared/cspnext` (RTMDet, RTMPose/RTMW/DWPose): rerun the rtmdet and rtmpose MPS goldens and Metal
  kernels speed rows on the Mac. CUDA: all 35 goldens pass unchanged, speed A/B equal to the previous commit.

- FastViT T8 / T12 (`fastvit_t8.apple_dist_in1k`, `fastvit_t12.apple_dist_in1k`): portable fp32 MPS goldens and speed at
  the native 256 crop. CUDA bounds mean/p99 T8 0.023/0.069, T12 0.032/0.055; pinned timm Hugging Face weights.

Done on 2026-11-10 for every family on the branch: Mac speed rows (`portable`, and `kernels` where Metal kernels
exist) and the MPS goldens, all passing. Still open:

- TIPSv2 `b14`, `l14` (new family, features): MPS goldens (cpu_atol 6.9e-05, gpu mean 0.019 / p99 0.069) and
  portable fp32/fp16 speed rows. Weights from the pinned HF URLs.
- MobileSAM `mobile-sam` (new, promptable segmentation; new `shared/sam_prompt`): MPS golden and portable speed.
  Weights `~/scratch_tests/port-mobilesam/weights/mobile_sam.pt` on the CUDA machine, or the pinned URL.
- RepViT, 10 variants (new family, classification; changes shared `_optimize/fold.py` reparam and
  `_core/deferred_init.py`): portable fp32 MPS goldens of all 10, check that fused weights load through
  `deferred_init`. Weights `~/scratch_tests/port-repvit/weights/` or the pinned timm URLs.
- ConvNeXt features `convnext_{tiny,small,base,large}.fb_in22k` (new family; the kernels trunk moved to
  `shared/convnext_trunk`): portable fp32 MPS goldens of the 4 refs, `tests/test_convnext_features.py::test_layout_cpu`,
  and classification ConvNeXt on MPS after the move. Weights `~/scratch_tests/port-convnext1/w/` or the pinned URLs.
- MoGe-2 `moge-2-vitb-normal` (new variant of the existing depth family `moge`): MPS golden (cpu_atol 0.005, gpu
  portable mean / p99 0.019, kernels 0.033) and portable fp32/fp16 speed rows. Weights from the pinned HF URL.
- Perception Encoder `g14`: the peak footprint (about 17.8 GB) is above the 16 GB of the machine, so the times
  include swapping.
- Metal kernels for the families that have none (the feature backbones except Perception Encoder, RTMDet,
  ConvNeXt, the SAM variants): not tried yet. Flow has them since 2026-11-11 (`flow_metal`, see the device page).

## DINOv3 ViT-H+ on MLX: where the time goes, two Metal kernels (2026-12-03)

- Profile, fp16, 8 x 1029 tokens (512 px), one block, M1 Pro 16-core (about 5.3 TFLOPS fp16 peak): a square 4096
  matmul reaches 4.35 TFLOPS (82 %). The block's four GEMMs run at 3.65-4.36 TFLOPS (qkv 18.6 ms, proj 7.4, w12 50.8,
  w3 25.4) and take about 81 % of the 125 ms block; attention (MLX SDPA) 12.9 ms at 3.4 TFLOPS, about 10 %; the
  rest (LayerNorms, RoPE with the q/k/v copies, the SwiGLU gate) about 10 %. So the GEMMs are at the rate MLX
  reaches on square matrices, and only the elementwise part had room.
- Kept, as `mlx_vit.rope_qkv` and `mlx_vit.swiglu` (`block(fused=True)`, on by default in `dinov3.mlx_net.forward`,
  so SAM 3D Body, GEM-X, PointDiT and the feature engine get them): RoPE of q and k plus the v copy in one pass
  (6.1 -> 1.0 ms fp16, 8.6 -> 1.7 ms fp32) and the SwiGLU gate in one pass (4.8 -> 1.6 ms fp16, 8.3 -> 3.1 ms fp32),
  both in float32 registers with one rounding. Kernel errors against float32: RoPE 0.006 vs 0.009 before, SwiGLU 0.05
  vs 0.10.
- Whole backbone, alternating in one process, warm:

  | dtype | batch | before | after | speed-up | MLX peak before / after | footprint before / after |
  | --- | --- | --- | --- | --- | --- | --- |
  | fp16 | 1 | 517 ms | 491 ms | 1.05x | 1.76 / 1.79 GB | 1.88 / 1.89 GB |
  | fp16 | 8 | 482 ms/img | 447 ms/img | 1.08x | 2.47 / 2.60 GB | 2.94 / 2.84 GB |
  | fp32 | 1 | 640 ms | 600 ms | 1.07x | 3.56 / 3.47 GB | 3.67 / 3.58 GB |
  | fp32 | 8 | 589 ms/img | 549 ms/img | 1.07x | 4.92 / 5.14 GB | 5.59 / 5.39 GB |

  The batch-8 MLX peak rises by about 0.13-0.22 GB, from the SwiGLU kernel's output (with the RoPE kernel alone it
  does not); the process footprint falls.
- Accuracy (2 crops, layers 8/16/24/32, against the unfused fp32 run): fp32 fused max 0.008 at values up to 2.3e4
  (relative 4e-7). fp16 mean error 0.0341 vs 0.0356 before at layer 32, p99.99 0.72 vs 0.72, lowest cosine 0.99993
  vs 0.99992; the max error lands on the outlier channels (|x| about 2e4, where fp16 steps by 16) and moves either way
  (layer 16: 0.33 vs 0.61; layer 32: 28 vs 16).
- Tried, no gain, not kept: a fused residual add + LayerNorm kernel (0.84 vs 0.96 ms, lost in the noise of a block);
  that kernel also writing the next bias and moving the residual into the `addmm` epilogue (block 118.6 vs 116.1 ms);
  `mx.compile` of the SwiGLU ops (1.8 ms, still rounding in fp16). Not attempted: own GEMM or flash attention, since
  the GEMMs already run at the square-matmul rate and attention is a tenth of the block.
- At 224 px (single image, old and new alternated in one process): ViT-L fp32 58.8 -> 55.8 ms, fp16 45.7 -> 43.6 ms;
  ViT-H+ fp32 152.4 -> 145.1 ms, fp16 118.2 -> 112.2 ms. The `dinov3-vit*` MLX survey rows are re-measured with the
  kernels (golden checks pass).
- Also on in INSID3 (`mlx_vit.Stepped(fused=True)`), Track-On and EoMT (only its DINOv3 variants have RoPE). A/B in one
  process at the models' native inputs, fp32 / fp16: INSID3 2.4 / 2.5 % faster warm, Track-On2 4.6 / 6.5 %, EoMT-L
  DINOv3 5.2 / 3.9 % (9.8 / 6.5 % in an earlier run); golden checks pass and the rows are re-measured. Track-On's peak
  process footprint is higher than in the 2026-11-29 rows (fp16 1.51 vs 1.33 GB); MLX's own peak is not the cause
  (fp16 1.86 GB without the kernel, 1.82 GB with it).
- Side effect: editing `mlx_vit.py` and `dinov3/mlx_net.py` changes the source hashes of the converted-weight caches
  of SAM 3D Body and of the families that hash `mlx_vit.py` (EoMT, PARSeq, Sapiens 2, DeDoDe, ViTPose, OWLv2,
  RoMa v1); each converts once more on its next load.

## SAM 3D Body (pose, body mesh recovery): registered, experimental

- `sam-3d-body-dinov3-h@1`: `pose/models/sam3dbody` (PyTorch portable and a hand-written MLX `portable_mlx`, fp32 /
  fp16), golden from Meta's code (`tools/golden/sam3dbody.py`, run on a Mac with shims: MPS float32, MHR on the CPU,
  Meta's DINOv3, OpenCV 4.10).
- Against that reference (scikit-image `camera.png`, M1 Pro): fp32 MPS and MLX keypoints mean 0.003 px, max 0.019 px,
  vertices mean 4 um, max 43 um; fp16 keypoints mean 0.05-0.064 px, max 0.26 px, vertices mean 0.08 mm, max 0.6 mm.
- Found on the way: the checkpoint's `rope_embed.periods` are bf16-rounded and upstream runs with them; the port now
  takes them from the checkpoint (`net.backbone_periods`).
- Hands outside the image are unstable in the network: a 0.5 px box shift moves their keypoints by about 25 px (body
  keypoints 1.5 px), and fp16 differs from fp32 by as much there (astronaut photo).
- Upstream's `pred_global_rots` keeps the rotations from before the hand merge; the golden leaves it out.
- One person, whole pipeline (body and both hands), 2250x1500 photo, M1 Pro 16 GB, warm, shared machine (2026-12-02):

  | code | dtype | load | call | peak GPU memory | peak footprint |
  | --- | --- | --- | --- | --- | --- |
  | Meta's code (MPS, MHR on CPU, shims) | fp32 | 10-12 s | 4.6-4.7 s | 4.4 GB driver | 7.6 GB |
  | fastforks MPS | fp32 | 17 s | 2.49 s | 5.05 GB driver | 7.0 GB |
  | fastforks MPS | fp16 | 9 s | 2.3 s | 3.97 GB driver | 5.2 GB |
  | fastforks MLX | fp32 | 5.8 s | 2.27 s | 4.48 GB MLX | 5.4 GB |
  | fastforks MLX | fp16 | 3.9 s | 1.80 s | 2.8 GB MLX | 3.7 GB |

  Body only, Meta's code: about 1.2 s. MLX loads with the converted weights cached (first load converts: 15-18 s, 6.2 GB
  footprint). Most of a call is the three ViT-H+ passes.
- Survey (2026-12-02, synthetic 1080x1920 with 15 person boxes, warm, golden checks pass; peak = process footprint):

  | backend | dtype | call | first call | peak footprint |
  | --- | --- | --- | --- | --- |
  | fastforks MPS | fp32 | 26.8 s | 29.4 s | 8.8 GB |
  | fastforks MPS | fp16 | 23.7 s | 24.4 s | 6.1 GB |
  | fastforks MLX | fp32 | 29.4 s | 31.2 s | 6.1 GB |
  | fastforks MLX | fp16 | 21.9 s | 22.0 s | 5.9 GB |

- MLX re-measured on a warm conversion cache with the RoPE and SwiGLU kernels (2026-12-03, M1 Pro 16 GB, shared
  machine, golden checks pass): fp32 28.0 s (fastest of 5: 26.8 s), first call 28.0 s, peak footprint 6.4 GB; fp16
  20.7 s, first call 21.1 s, peak 4.2 GB (these replace the MLX times and peaks of the table above).
- Accuracy with the kernels, MLX ops -> kernels against the same reference, one box: fp32 keypoints mean 0.005 ->
  0.008 px, max 0.019 -> 0.032 px, vertices mean 8 -> 14 um, max 48 -> 78 um (slightly farther from Meta's MPS fp32);
  fp16 keypoints mean 0.103 -> 0.093 px, max 0.31 -> 0.31 px, vertices mean 0.16 -> 0.15 mm, max 0.82 -> 0.85 mm. The
  fp32 MLX figures in the accuracy bullet above are from before the kernels.
- MLX fp16 profile of that call (2026-12-03, 23.2 s): 21.9 s in the six DINOv3 ViT-H+ backbone calls, 1.1 s in the
  decoders, 0.4 s in the NumPy body model, crops and hand boxes. Only the backbone is worth optimising.
- The speed floor now has this model at 512x512 with one person, which makes that the survey's default input; the Mac
  files keep 1080x1920 (measure with the input overridden) until the MPS rows are redone at the floor's input.
- Open: Meta's code on the survey input (not run: 11 GB internal disk free and swap nearly full), CUDA (unmeasured),
  Metal kernels of its own (only the DINOv3 ones), mask prompt and intrinsics input. The weights are gated: they come
  through the user's Hugging Face login.

## GEM-X Body Pose (pose, body mesh recovery): registered, experimental

- `gem-x-body@1`: `pose/models/gemx` (PyTorch portable and a hand-written MLX `portable_mlx`, fp32 / fp16; own SOMA
  body model), golden: the port's own CPU float32 output (`tools/golden/gemx.py`, self-reference since 2026-12-08; the earlier Mac run of NVIDIA's code with `py-soma-x` 0.3.3: network on MPS float32, SOMA
  and camera on the CPU, OpenCV 4.10).
- Against that reference (scikit-image `camera.png`, one box, M1 Pro), max over the output: fp32 CPU, MPS and MLX
  keypoints 0.0013 px, joints 3 um, vertices 3 um; fp16 MPS keypoints 0.072 px, vertices 0.15 mm; fp16 MLX keypoints
  0.105 px, vertices 0.21 mm.
- Survey (2026-12-02, synthetic 1080x1920 with 15 person boxes, warm, golden checks pass for ours; peak = process
  footprint):

  | code | dtype | call | first call | peak footprint |
  | --- | --- | --- | --- | --- |
  | NVIDIA's code (MPS, SOMA on CPU) | fp32 | 2.23 s | 5.7 s | 7.3 GB |
  | NVIDIA's code (MPS, SOMA on CPU) | fp16 autocast | 2.25 s | 5.9 s | 7.3 GB |
  | fastforks MPS | fp32 | 2.20 s | 4.8 s | 6.5 GB |
  | fastforks MPS | fp16 | 1.99 s | 3.5 s | 4.5 GB |
  | fastforks MLX | fp32 | 2.34 s | 2.7 s | 5.0 GB |
  | fastforks MLX | fp16 | 1.92 s | 2.0 s | 3.2 GB |

  Warm, fp32 is level with NVIDIA's code; the gain is memory, first call and fp16.
- After the table: MLX makes the person crops on the GPU (bit-exact): fp16, old and new alternating in one process,
  2045 -> 1919 ms. The rows are not re-measured: the machine was shared and warm times moved by up to 15 %. The same
  crop on MPS (`cuda.prepare`, bit-exact there) gave no gain (2174 / 2185 ms), so MPS keeps the NumPy crop.
- MLX rows re-measured with the GPU crop and the DINOv3 RoPE / SwiGLU kernels (2026-12-03, same input, golden checks
  pass): fp32 2.10 s, first call 2.40 s, peak 5.0 GB; fp16 1.71 s, first call 1.78 s, peak 3.3 GB. The golden mean
  went 0.00045 -> 0.00052 in fp32 and 0.022 -> 0.014 in fp16.
- Open: CUDA golden, speed rows and validation; Metal kernels of its own (only the DINOv3 ones). The weights are public
  (NVIDIA Open Model License; backbone under the DINOv3 License).

## NLF-L (pose, 3D joints): registered, experimental

- `nlf-l@1`: `pose/models/nlf` (PyTorch portable and a hand-written MLX `portable_mlx`, fp32 / fp16; the 24 SMPL
  joints), golden from the author's code (`tools/golden/nlf.py`: CPU, network float32). Noncommercial weights.
- CUDA (RTX 5060 Ti, 2026-12-03): deviation from the CPU fp32
  run on the golden input: fp32 0.13 px / 0.32 mm max, fp16 0.33 px / 0.8 mm. Synthetic 360x640 (5 people) / 1080x1920
  (15), warm ms, peak alloc MB:

| | dtype | 360x640 ms | MB | 1080x1920 ms | MB |
| --- | --- | --- | --- | --- | --- |
| author's code | float32 | 71.7 | 671 | 225.7 | 995 |
| author's code (half network) | float16 | 39.2 | 359 | 107.2 | 534 |
| portable | float32 | 54.5 | 636 | 151.1 | 760 |
| portable | float16 | 22.0 | 313 | 59.2 | 441 |
| compile | float16 | 23.5 | 384 | 46.0 | 429 |
| TensorRT, network only | float16 | 9.7 | 582 | 32.7 | 732 |

- No kernels yet: 6.5 of 18.7 ms (fp16 network) are elementwise ops around the convolutions; a fused EfficientNetV2
  conv + SiLU / residual / SE epilogue is the open kernel task (profile in the results folder).
- Open: Mac golden file not re-checked on CUDA (reference is our CPU run).
- Against that reference (scikit-image `camera.png`, one box, M1 Pro), max over the 2D joints: fp32 CPU 0.008 px, MPS
  0.047 px, MLX 0.033 px; fp16 MPS 0.57 px, MLX 0.15 px (3D joints 0.6 mm, translation 0.2 mm). MLX imports no torch.
- M1 Pro 16 GB, synthetic 1080x1920 frame with 15 boxes, warm median (`tools/speed_survey.py`), process footprint.
  The author's code is the pipeline of `tools/golden/nlf.py` on MPS with one change (float64 made float32: MPS has
  none), timed with the same protocol; its TorchScript release is not used (it bundles an AGPL detector).

| | dtype | warm ms | first call s | peak MB |
| --- | --- | --- | --- | --- |
| author's code, MPS | float32 | 1035 | 2.06 | 3589 |
| author's code, MPS | float16 | 973 | 1.89 | 2284 |
| fastforks PyTorch, MPS | float32 | 1013 | 1.29 | 2412 |
| fastforks PyTorch, MPS | float16 | 902 | 1.11 | 2114 |
| fastforks MLX | float32 | 526 | 0.60 | 1768 |
| fastforks MLX | float16 | 413 | 1.34 | 1184 |

- On MPS the author's code differs from ours on that input by 0.07 px mean, 1.3 px max (fp32) and 0.36 px mean, 6.1 px
  max (fp16; synthetic content, low-confidence joints). A chunk of 16 crops would make fp32 on MPS 7 % faster for 1 GB
  more memory, so fp32 stays at 8.
- Open: CUDA golden and speed, kernels.

## Known gaps that wait for a release

- Original 0.2.0 limitations and measured 0.2.1 follow-up: [KNOWN_BROKEN_0.2.1.md](KNOWN_BROKEN_0.2.1.md).
- The `dpt_fused` build `48e0065bb7cf` for `sm_120` is not on Hugging Face yet; kernel builds are uploaded at
  release time.
- The `romav2` build `bb29839cee98` (fused depthwise conv) is not on Hugging Face yet; local copy in
  `wt-roma-dw/build/kernels` on the Ubuntu box.
- The `gsraster` build `be9d99ba7071` (ReSplat rasteriser + exact kNN) is not on Hugging Face yet; local copy in
  `wt-p39knn/build/kernels` on the Ubuntu box.
- Licence questions still open: the Depth Anything V2 Metric B / L weights and Distill-Any-Depth L.
