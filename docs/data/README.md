# Measured data behind the model pages

`tools/gen_docs.py` renders the "Measured" tables of the model pages, [overview](../overview.md) and
[benchmarks](../benchmarks.md) from the JSON-lines files here. The numbers are copied as measured, never recomputed. The
measuring scripts are not part of this repository; the protocols are described below.

## Accuracy: `<task>_eval.jsonl`

One file per task (`stereo`, `depth`, `classification`, `segmentation`, `detection`, `promptable_segmentation`,
`features`, `multiview`, `pose`, `flow`, `matching`, `matting`, `tracking`, `interpolation`, `retrieval`, `calibration`,
`restoration`), one JSON object per model, tier and dataset. Measured in the 2026-11-05 campaign
(`tools/acc_collect.py` builds the files from the raw output of the `tools/eval_*.py` scripts; the older 2026-10-27
stereo / depth rows were replaced: they predate this repository's history and the current protocol).

| key | meaning |
|---|---|
| `ref`, `task`, `dataset`, `n` | model id, task, dataset key (below), images / pairs / instances evaluated |
| `tier` | how the model ran: `upstream` (the authors' code, fp32), `upstream16` (the authors' own precision option, else `torch.autocast` float16), `upstreamac` (autocast float16 also where the authors have an option), `upstreamhalf` (`.half()` on the authors' modules and inputs), `portable32` (fastforks portable, float32), `portable`, `kernels` (card default dtype) |
| `column` | the docs column the row fills: `original fp32`, `original fp16`, `portable`, `kernels`; `null` = a tier the docs do not show (`portable32`, `upstreamhalf`, `upstreamac` of earlier runs) |
| `mode` | `upstream` (original fp32), `upstream-fp16` (the chosen fp16 original), `portable-fp32`, `portable`, `kernels`; unchosen fp16 variants keep their tier name |
| `dtype`, `how`, `note` | precision, how it was obtained (`fp32`, `authors flag`, `autocast`, `half`), details |
| `selection` | on the `original fp16` rows: why this variant (below) |
| `metrics` | the task's metrics (below); stereo / depth / flow rows also carry them flat (`bad`, `epe`, `rel_absrel`, `rel_d1`, `fl_all`) |
| `ms_per_img`, `peak_alloc_mb`, `peak_reserved_mb` | mean time per image (pair) after the first, peak torch memory, of the eval run |
| `error` | the row failed; the only accepted failure is fp32 running out of memory (`OOM, <size>`) |
| `commit`, `gpu`, `torch`, `date`, `command` | fastforks commit (`git log -1 -- src`), where, when, the eval command |

"original fp16" is `upstream16`: the authors' own precision option where the code has one, else `torch.autocast`
float16, shown as measured (also where it loses accuracy against fp32).

Datasets and metrics (all pixels, card default options, uint8 CUDA inputs unless stated):

- Stereo: `bad` (% of pixels with an error above `bad_thr`), `epe`. ETH3D two-view training (27 pairs, bad > 1 px),
  Middlebury 2014 trainingH (15 pairs, bad > 2 px), masks and thresholds of the RAFT-Stereo evaluation code
  (`_BAD_THR` in `tools/gen_docs.py`).
- Depth: `rel_absrel`, `rel_d1` after scale and shift alignment. NYUv2 test (654) and iBims-1 (100) from the MoGe
  evaluation set, left images of ETH3D two-view training (27) and Middlebury 2014 trainingH (15), depth from the
  ground-truth disparity. `met_absrel`, `met_d1`: the depth of metric models as it is, in metres; Metric3D and DA3 metric
  get the data set's intrinsics for it (they only rescale the depth). Marigold's initial
  noise comes from a seeded CPU generator in fastforks and a CUDA generator upstream (different noise draws).
- Classification: `top1`, `top5` (%), ImageNet-1k val, a seeded random subset of 5000 images (seed 0), each model's
  own preprocessing.
- Sexual NSFW classification: all 211 images in the official UnsafeBench Sexual test category, with 150 unsafe and 61
  safe labels. FalconsAI uses its default top-1 prediction. Balanced accuracy averages the unsafe and safe recall.
  [UnsafeBench dataset](https://huggingface.co/datasets/yiting/UnsafeBench).
- Edges: boundary ODS, OIS and AP (%) on all 200 BSDS500 test images or the first 75 by filename. Scores use Berkeley
  correspondence at 0.0075 of the image diagonal, without thinning, across 99 thresholds. AnyLine uses its
  1280-pixel detect short side. Its reference retains the original Lanczos resize and uses the authors' float layer blend.
- Segmentation: `miou`, `aacc` (%), ADE20K val, every 4th image (500), single scale at the card's size. Sapiens
  (Goliath body parts, no ADE20K classes): COCO val2017 persons instead (the images of the detection subset with a
  non-crowd person), `person_iou` = IoU of "any body part" against the union of the person masks (crowd regions
  ignored), the primary metric.
- Detection: `box_map` (and `mask_map` for Mask R-CNN), COCO val2017 every 10th image (500), pycocotools.
- Pose: `keypoint_ap` (OKS AP, pycocotools), all COCO val2017 images (5000; 6352 people), top-down on the ground-truth
  person boxes (non-crowd, at least one labelled keypoint), no flip test; whole-body models scored on their 17 body
  keypoints. Dataset key `coco-val2017-every1-keypoints-gtbox`. Ground-truth boxes score higher than the detector
  boxes of the papers' headline numbers, flip test (which the papers use) scores higher than this.
  The whole-body models (DWPose, RTMW) also have `body_ap`, `foot_ap`, `face_ap`, `lefthand_ap`, `righthand_ap`,
  `hands_ap` (mean of the two hands) and `whole_ap` (all 133 points) on the same boxes, dataset key
  `coco-wholebody-val-every1-gtbox`: the COCO-WholeBody v1.0 annotations and sigmas, OKS over the person's area, one
  score per person (mean of the keypoint scores above 0.2), as mmpose's `CocoWholeBodyMetric`; measured with
  `tools/eval_coco.py --task wholebody`.
- Promptable segmentation: SAM / SAM 2 `miou_best` (the candidate with the best predicted IoU of three) and
  `miou_single`, one interior point per non-crowd instance of the same 500 COCO images. SAM 3 (concept prompts):
  `box_map` / `mask_map`, one text prompt per COCO category present in the image, threshold 0.5; dataset key
  `coco-val2017-every10-text` (same images, another benchmark). INSID3 (in-context): `miou` on one-shot episodes, 3
  (reference, target) pairs per COCO class drawn with seed 0 from the val2017 images whose class covers >= 2 %, the
  class's non-crowd instances as one mask, foreground IoU summed per class and averaged over the 80 classes; dataset
  key `coco-val2017-oneshot-k3`.
- Features: kNN `top1` (k = 20, cosine, similarity-weighted) of the CLS feature at 224x224, ImageNet val split into two
  seeded disjoint subsets (10000 memory, 5000 test).
- Optical flow: `epe` (mean over pairs of the per-pair mean end-point error, px) and `fl_all` (% of all valid pixels,
  pooled over the pairs, with an error > 3 px and > 5 % of the ground-truth magnitude), KITTI 2015 training (200
  pairs, frames `_10` -> `_11` of `image_2` at full size, `flow_occ` ground truth), as in the RAFT / SEA-RAFT evaluation
  code; dataset key `kitti2015-train`, measured with `tools/eval_flow.py`. Variants fine-tuned on KITTI carry the
  dagger. MPI Sintel train is not measured (not on the measuring machine).
- Dense matching: `auc5`, `auc10`, `auc20` (%), relative-pose AUC at 5 / 10 / 20 degrees on MegaDepth-1500 (1500
  pairs of scenes 0015 and 0022, glue-factory's `pairs_calibrated.txt`), dataset key `megadepth1500`, measured with
  `tools/eval_matching.py`. Card options 800 / 1024 (upstream's `mega1500` setting), both directions per pair (two
  calls), 5000 matches drawn by upstream's balanced sampling (certainty > 0.05 counts as 1, then 1 / KDE density), the
  intrinsics scaled to a 1200 px long side, OpenCV `findEssentialMat` (RANSAC, 0.5 px over the mean focal length,
  confidence 0.99999) and `recoverPose`; the error of a pair is the larger of the rotation and translation-direction
  errors, 5 seeded runs per pair. `ms_per_img` is the median time of a pair's two calls.
- Matting: `mae`, `max_fbeta` (beta^2 = 0.3, the best of 256 thresholds) of the alpha against the binary masks of
  DIS5K's validation split (DIS-VD, 470 images, each at its own size), dataset keys `dis-vd` and `dis-vd-every2`
  (every 2nd image), measured with `tools/eval_matting.py`; `ms_per_img` includes the resize to and from 1024 x 1024.
- Point tracking: `aj` (average Jaccard), `delta_avg` (share of visible points within 1, 2, 4, 8, 16 px) and `oa`
  (occlusion accuracy), %, averaged over the videos of TAP-Vid DAVIS in the "query first" protocol (30 videos; one
  query per track at its first visible point), frames resized to 256 x 256 with PIL Lanczos before the model as
  tapnet's `evaluation_datasets.py`, errors at 256 x 256; dataset keys `tapvid-davis-first` and
  `tapvid-davis-first-every3` (every 3rd video), measured with `tools/eval_tracking.py`. `ms_frame` is the mean time
  per frame.
- Frame interpolation: `psnr` (dB) and `ssim` of the middle frame, rounded to uint8, against the true one, on DAVIS
  2017 trainval 480p: frames 0 and 2 -> 1 and 20 and 22 -> 21 of each of the 90 videos (`davis2017-triplets180`),
  measured with `tools/eval_interpolation.py`; `ms_per_pair` is the median time of a call. Vimeo-90K and UCF101, the
  papers' sets, are not used: they are not available locally.
- Retrieval: `r1`, `r5` (recall@1 / @5, %): a query counts as found when one of its 1 / 5 nearest database images
  (cosine similarity of the descriptors, exact search) is within 25 m; St Lucia (the VPR-datasets-downloader split:
  1549 database, 1464 query images, 640 x 480, UTM positions in the file names), dataset keys `st-lucia` and
  `st-lucia-every5` (every 5th query against the full database), measured with `tools/eval_retrieval.py`; `n` =
  queries, `ms_per_img` the median time of one image.
- Calibration: `roll_auc1` ... `vfov_auc10` (AUC of the absolute roll / pitch / vertical-FoV error up to 1 / 5 / 10
  degrees, %, as GeoCalib's `siclib` eval with `min_error=1`); LaMAR2k (GeoCalib's release: 2000 images, 1920 x 1440,
  ground truth in `images.csv`), dataset keys `lamar2k` and `lamar2k-every10`, measured with
  `tools/eval_calibration.py`; `median_err_deg` = median roll / pitch / vFoV error, `ms_per_img` the median time of one
  image.
- Restoration: `psnr` (dB) and `ssim` on the Y channel (BT.601) of the output, rounded to uint8, against the HR image,
  `scale` px border cropped, on the 100 DIV2K validation images from the official bicubic LR images (`div2k-val-x4`,
  `div2k-val-x2`, the model's scale), one pass without tiles, measured with `tools/eval_restoration.py`; `ms_per_image`
  is the median time of a call. Deblurring / denoising / deraining (RGB PSNR / SSIM, no crop, as the NAFNet / Restormer
  code; deraining on Y as Restormer's MATLAB script): GoPro test (1111 frames, `gopro-test-everyN`), SIDD validation
  (1280 256 x 256 crops, `sidd-val`), Rain100L / Rain100H (`rain100l`, `rain100h`); Restormer's GoPro images at full
  size, NAFNet's too (both padded internally). `-everyN`: every N-th image in sorted order.
- Face detection: `ap_easy`, `ap_medium`, `ap_hard`, WIDER FACE val box AP (IoU 0.5, the official toolkit's code via
  libfacedetection.train, scores normalised over the set), every 4th image in the ground truth's order (807 images,
  `widerface-val-every4`), each image at its own size, score threshold 0.02, NMS IoU 0.45; measured with
  `tools/eval_widerface.py`.
- Multiview: `absrel`, `d125` (% within 1.25) on DTU scans 1, 9, 24, 33, 75 (reference view 24 + 7 sources, 640x512),
  median-scaled for uncalibrated models; calibrated MVS also `mae_mm`, `le2mm`, `le4mm`. `n` = scans.

## Speed: `speed.jsonl`

Speed and peak memory per model id, mode and input size. `mode` is `upstream` (the original code, shown as "original"),
`upstream-default` (the original code at its own default precision where that is not the card's), `portable` or `kernels`.

| key | meaning |
|---|---|
| `ref`, `mode`, `input` | model id, mode, `HxW` of the network input |
| `scene` | the image or `synthetic` |
| `ms` | median time |
| `peak_alloc_mb`, `peak_reserved_mb` | peak torch memory, when recorded |
| `load_s`, `first_call_s` | startup times, when recorded |
| `protocol`, `gpu`, `torch`, `date`, `note` | how, where and when it was measured (`torch` = `null`: not recorded) |
| `commit` | fastforks commit of the measurement, empty where it predates this repository's history; `upstream` rows name the card's upstream pin |
| `source` | measurement log the numbers were copied from; empty in this repository |

Sources of one family may differ in commit, date and torch version; each row of a "Speed and peak memory" table states its
own. Stereo `portable` and `kernels` rows are one variant per family at KITTI 2015 375x1242 and Middlebury trainingH
Motorcycle 994x1482. Depth rows use the Middlebury image 1482x994 as a uint8 CUDA tensor, and Depth Anything V2 on the
fused-DPT kernels at network size 518x770. Peak memory of the older stereo `upstream` runs was not recorded.

Rows of 2026-11-05 (`tools/speed_original.py`, HITNet / CREStereo `tools/eval_foreign.py --speed`) time the original in
the precision the accuracy tables use: `upstream-default` = fp32, `upstream` = the chosen "original fp16" (above), with
`tier`, `dtype` and `how`; `commit` = the upstream pin, `ff_commit` = the fastforks commit; peaks over the first and the
timed calls, `peak_first_*` of the first call alone.

## torch.compile and TensorRT: `speed_compile.jsonl`

Rows of `tools/speed_check.py run --modes compile tensorrt` (`side` = `lib`): `mode` `compile` (portable +
`torch.compile`, `compile_s` = cold first call) or `tensorrt` (fp16 engine: `onnx_export_s`, `engine_build_s`,
`engine_mb`, `device_mb` = engine device memory, `torch_peak_alloc_mb` / `torch_peak_reserved_mb` = torch-side peaks (`peak_alloc_mb` / `peak_reserved_mb` = device_mb + these; rows before 2026-11-12 hold the torch-side peak in `peak_*` and have no `torch_peak_*`), `net_input` where the engine input differs from `input`). A row with
`fails` records the observed failure or a documented input constraint. The latest row per model id, mode and input
size counts. `engine_dtype` =
`float32` marks an fp32 engine (the portable model loaded with `dtype="float32"`), recorded where the fp16 engine
misses the golden tolerance (`golden_fp16` / `golden_fp32`: mask-logit error against the golden, relative mean / p99).
`backend_part` describes a timed call that accelerates selected stages or uses an isolated benchmark setup.
`compare_to_original: false` suppresses a site speed ratio when the timed scope differs from the original call.
`standalone_build: true` identifies a test outside the public TensorRT exporter. Its failure can coexist with a
card that marks the public exporter unavailable.
`nvml_peak_mb` is device telemetry for the full measured process. Use it when the engine's memory and PyTorch's
memory cannot be separated, and state which models are resident in the measurement notes.
`export_and_build_s` records the combined setup time when it was measured through the public TensorRT exporter.

Rows with `side` = `upstream` and `mode` = `upstream-tensorrt` are a like-for-like extra that the docs tables do not
show: a TensorRT fp16 engine built from the original network (`da3mono-large`). `timed` says what one call covers,
`net_input` the resolution the original runs its network at, and `note` the ONNX export route.

Rows with `side` = `upstream` and `mode` = `upstream-network-default` (fp32) / `upstream-network` (the authors'
autocast) time the pose originals' network alone (`tools/speed_original.py --part network`): the crops of all person
boxes are made by the original's own pipeline before the timing and passed as one batch; the decode is not timed.
`timed` says what one call covers. The `speed.jsonl` original rows of the same models include crop and decode, as the
library's call does; these rows separate the two. The website shows them, the docs tables do not.

Rows with `mode` = `portable-sections` / `kernels-sections` split one fastforks pose call (bench input, 15 people) into
its steps, each timed on its own with the device synchronised before and after: `crop_ms` (the GPU crops of all boxes),
`network_ms` (the network on the crops; with `network_has_decode` the kernels' CUDA graph of network + decode) and
`rest_ms` = `ms` − crop − network (decode, the mapping back to the image, input conversion). The website shows them
as notes under the speed rows and adds crop + rest to the TensorRT engine time (which covers the network only) as an
estimated full call; the docs tables do not show them.

## Load option measurements: `speed_options.jsonl`

Speed and peak memory of a model loaded with a specific option (`options`, e.g. `{"long_side": 1008}` of Depth
Anything 3; the original runs with the same `process_res`). Rows as in `speed_compile.jsonl` (`side` = `lib`: modes
`portable`, `kernels`, `compile`, `tensorrt`; `side` = `upstream`: `upstream-default` = fp32, `upstream` = the
authors' autocast), same protocol, `net_input` = the network resolution where recorded. The model pages show paired weight-streaming rows with explicit `stream=false` and
`stream=true` values. The resident controls for the November 14 comparisons come from the original survey in
`56bdbcaa^:docs/data/speed.jsonl`, measured before these families switched to streaming by default.

## Resolution experiments: `experiments_resolution.jsonl`

One-off measurements, not shown in the docs tables (`ref` and `dataset` as in `<task>_eval.jsonl`, same datasets,
same protocol and timing as `tools/eval_stereo_depth.py`, which the scripts import; kernels mode, float16). One row per
model, dataset and `setting`:

- `da3mono-large` with `setting.long_side` = 504 (default), 756, 1008 or `"native"` (the longer side of each image, so no
  resize before the network; `long_side_values` lists the values used). Metrics as in `depth_eval.jsonl`
  (`rel_absrel`, `rel_d1`) plus the edge metrics defined in the script's docstring, at the GT size on the aligned
  prediction: `edge_band_absrel` (AbsRel within 2 px of a GT depth jump > 10 % between 4-neighbours) and `edge_f1` (F1
  of the jump maps, 1 px tolerance; `edge_prec` / `edge_rec`). NYUv2 has no such jumps, so its edge metrics are `null`;
  ETH3D's GT is a sparse laser scan, so its edge F1 is not meaningful.
- `crestereo-eth3d` with `setting` = `{scale, iters}`: the stereo pair is resized by `scale` (bilinear, back to uint8),
  the disparity resized back (bilinear) and divided by `scale`; `iters` is the card option (default 20). `epe` / `bad`
  are means over images (`bad_thr` 1 px on ETH3D, 2 px on Middlebury trainingH = half resolution), `epe_small` /
  `bad_small` and `epe_large` / `bad_large` are pooled over the pixels with GT disparity below / at least 64 px at the
  original scale (`n_px_*`; ETH3D has none above 64). `ms_per_img` includes the resizes.
- The iterative stereo networks MonSter, MonSter++ and DEFOM-Stereo with `setting.iters` = 8, 12, 16, 24 and 32 (default)
  at `scale` 1. `ms_per_img` is the mean of the second call of each pair, so the one-time cost of a new size is left out.

`peak_*_mb` is the largest allocated / reserved memory of one call (cache emptied before each call). The scripts are
`tools/exp_da3_longside.py` and `tools/exp_crestereo_scale.py` (`python tools/<script> <out dir>` writes `rows.jsonl`);
the `dpt_fused` kernel binary came from a local build (build id `48e0065bb7cf`). The DA3 script changes `long_side` on
one loaded model and first checks that this is bit-equal to loading with that `long_side`.

## Relative pose: `relative_pose_eval.jsonl`

`fastforks.matching.estimate_pose` against the usual CPU solvers on the same matches (the table on the RoMa v2 model
page). Written by `tools/eval_pose.py --matches DIR --method opencv|usac|poselib|portable|kernels [--jobs N] [--stop N]`,
one row per run; every row says where its numbers came from.

- Matches: RoMa v2 (`romav2`, kernels mode, bfloat16, kernel build `romav2@1c8e19405d40`) on MegaDepth-1500, 5000
  matches per pair sampled 5 times (`tools/eval_matching.py match`), saved once and read by every solver.
  `matches_sha256` (SHA-256 over the sorted `.npz` files, first 16 hex digits) pins the exact matches; `matches` is the
  directory's name. Pose AUC@5/10/20 (`auc5`, `auc10`, `auc20`) over all `n` = 5 x `n_pairs` poses. `threshold` (px) is
  each solver's best: 1.0 for PoseLib and ours (the `estimate_pose` default), 0.5 for OpenCV and USAC.
- Throughput rows (no `--stop`, 1500 pairs): `pairs_per_s` is wall-clock over all poses. CPU solvers run one pair per
  call in `jobs` single-threaded processes; the GPU solver takes `batch` pairs per call. `ms_per_pair_single` (CPU) and
  `ms_single_pair_median` (GPU) are the median time of one pair alone.
- Single-core rows (`jobs` 1, `--stop 300`): the first 300 pairs only, for the per-pair time; their AUC is over that
  subset.
- Trust fields: `commit` (the checkout that ran, `src_dirty` true if `src` or `tools` had uncommitted changes),
  `versions` (torch, OpenCV, NumPy, PoseLib), `cpu_model`, `gpu`, `loadavg_1min` (1-minute load average when the run
  started: CPU throughput depends on other work on the machine; the rows here are from runs started at about 2 or below), `kernel`
  (kernels rows: the RANSAC binary loaded, by file name = build, SHA-256 prefix, and `local build` = not yet published,
  read from `FASTFORKS_KERNEL_PATH` and checked against the manifest), `command` (paths reduced to file names), `date`.

## Devices: `devices.toml`, `speed/<slug>.jsonl`

`devices.toml` lists the measured devices (slug = vendor + model + memory, e.g. `rx-7900-xtx-24gb`; fields described
in the file). Exactly one is the reference (`reference = true`, the RTX 5060 Ti): its rows are `speed.jsonl` above, its
tables `docs/benchmarks.md`, and only its rows are a regression floor (`tests/test_speed_floor.py`,
`tools/speed_check.py`, `tools/merge_check.py`). Supplemental comparisons with a different input or precision
from the standard benchmark can set `regression_floor: false` on that row and still appear in the tables.
Every other device is a survey: rows in `speed/<slug>.jsonl`, a
generated page `docs/devices/<slug>.md`, and **no floor**: a slower survey row never fails a check. A device with
`hidden = true` keeps its rows (still checked) but gets no page, nav entry or column until the flag is removed.

A survey row has the keys of `speed.jsonl` plus:

| key | meaning |
|---|---|
| `device` | the slug; must match the file name |
| `task` | the model's task (`stereo`, `depth`, ...) |
| `dtype` | `float32`, `bfloat16` or `float16`: every row names its compute dtype |
| `status` | `ok`, `unsupported` (the card does not offer this mode / dtype on the backend), `failed` (it ran and raised; `error`), `oom` |
| `protocol_id` | the timing protocol class; cross-device tables compare only equal ids. `warm-median`: median of warm, synchronised calls after warm-up |
| `memory_kind` | `torch-peak` (`peak_alloc_mb`, `peak_reserved_mb`; CUDA, ROCm) or `process-footprint` (`peak_footprint_mb`, the process's peak physical footprint; MPS and MLX, unified memory). Kinds are never compared |
| `load_s`, `first_call_s` | the load call and the first call at the input (s): on MLX the first call exports, translates and tunes the graph (see docs/plans/mlx-sweep.md, cold start) |
| `load_peak_footprint_mb` | optional: the process's peak footprint after the load, before the first call (MiB) |
| `second_shape_s`, `second_shape_input` | optional: one first call at a second, synthetic input size (3/4 of `input`, multiple of 32), after the timed calls: what a new image size costs a running model |
| `golden` | optional: `pass`, `fail` or `skip`, the golden check (`tests/test_golden.py::test_gpu`) of the same loaded model on this device; `golden_mean` / `golden_p99` (error), `golden_msg` (why skipped), `golden_error`. A `fail` row keeps its time but is never a table's fastest |

An `ok` row has `ms` and its memory fields; any other status has no `ms` and a `note` or `error`. `ref`, `mode`,
`dtype`, `input` are unique per file. `tools/gen_docs.py` checks every row and fails on a bad one.

Adding a device:

1. On the device: `uv run python tools/speed_survey.py detect` prints a `devices.toml` entry for its GPU; paste it
   (`backend` = `cuda`, `rocm`, `mps` or `mlx`; `match` = the GPU name the tools record; edit the slug if you
   like). A Mac gets two entries, one per backend: `detect` prints the PyTorch MPS one, `detect --mlx` the Apple MLX
   one (`load(..., device="mlx")`; slug `...-mlx-...`). They are separate devices because the same ref, mode and dtype
   exists on both, and the two pages side by side are the comparison.
2. Add `docs/devices/<slug>.md` to the Benchmarks section of `mkdocs.yml` (`gen_docs.py` refuses a page missing there).
3. `... speed_survey.py list --device <slug>` shows the jobs (`*` = cross-device subset); `... prepare --device
   <slug>` downloads their weights (and on CUDA the kernel binaries for this GPU) and checks them; `... run --device
   <slug>` measures every ref of the floor at its task's standard input, in each mode and dtype the card validates for
   the backend (the rest become `unsupported` rows), runs the golden check on the loaded model, and merges the rows
   into `speed/<slug>.jsonl`. `--subset` = only one variant per family; `--only REF ...` a part; rows already there
   are skipped unless `--force`; `run` is offline (`FASTFORKS_OFFLINE=1`) unless `--online`.
4. `uv run python tools/gen_docs.py` writes the page (hand-written text outside its markers is kept) and the
   "Other devices" / "Across devices" block of `docs/benchmarks.md`.

On CUDA / ROCm the worker is `tools/merge_check.py`'s, i.e. the floor's own (`tools/speed_check.py`: first call, 3
warm-up, peak reset, median of 3 rounds x 5), so a survey time and the reference time of the same input are measured
the same way. MPS has its own worker (4 warm-up, median of 5; process footprint), which also measures MLX. There
`first_call_s` is the call right after the load. On MLX the inputs are in memory before it (an unrecorded run of the
same job saves them), because a load leaves Metal starting on background threads and any work in between shortens the
first call; the worker also runs a full garbage collection before the load. Torch is imported before: a program that
does not import it otherwise pays that import (about 0.5 s) in its first MLX call with `outputs="torch"`. Rows
record the environment (`gpu`, `torch`; on NVIDIA `arch`, `cuda`, `driver`, `power_limit`, `clocks`,
`throttle_reasons`; on a Mac `gpu_cores` and `os`, as the chip name does not say how many GPU cores it has; on an MLX
device also `mlx`).

An MLX device lists only the families with an MLX port (card `[modes.portable] mlx_dtypes`), in each mode and dtype
the card declares there; a port without MLX kernels gets one `unsupported` kernels row. `python tools/mlx_tune.py`
runs the MLX golden gates, the micro-benchmarks of the MLX tunables and this survey on the Mac it is started on
(`survey --mps` also re-measures the same refs through PyTorch MPS; `ratios` prints MLX against MPS per ref).

On a Mac (Apple silicon only; an Intel Mac is refused): the MPS allocator is capped at the recommended working set
(about 75 % of RAM), so a model that needs more is an `oom` row instead of swapping, and before each job the run waits
until 15 GiB (`FASTFORKS_MIN_FREE_GB`) are free on the system disk (macOS swaps there). `match` must equal the chip name exactly ("Apple M1" is
not an M1 Pro). The Metal kernels compile on the device at first use (`torch.mps.compile_shader`): nothing to
download, `prepare` fetches only weights.

### Runbook: a rented NVIDIA GPU

Rented time is paid by the minute, so everything that is not a measurement happens before or after it.

1. Before: on the Mac, nothing to build. Have the goldens ready to copy (`FASTFORKS_GOLDEN_PATH`, about 200 MB) and
   a Hugging Face token if the gated families (DINOv3, SAM 3) are wanted.
2. On the box (any CUDA image with a driver >= 570; a persistent volume for the cache saves the downloads next time):

       git clone <repo> fastforks && cd fastforks && git checkout <branch>
       uv sync                                      # the same lock as the reference
       rsync -a mac:/Volumes/Daten/fastforks-golden/ ~/golden/ && export FASTFORKS_GOLDEN_PATH=~/golden
       uv run python tools/speed_survey.py detect   # paste into docs/data/devices.toml, add the page to mkdocs.yml
       uv run python tools/speed_survey.py prepare --device <slug>   # downloads; exit 1 = a file is missing
       nvidia-smi -q -d CLOCK,POWER | head -40      # what the rows will record; lock clocks only where the host allows

3. Measure, subset first (about 10 min), then the rest (about 1 h for every ref) in the same file:

       uv run python tools/speed_survey.py run --device <slug> --subset
       uv run python tools/speed_survey.py run --device <slug>

   A kill or a lost connection loses at most the job in flight; the same command continues. Use `tmux` or `nohup`.
4. After: copy `docs/data/speed/<slug>.jsonl` (and the `devices.toml` entry) back, then `uv run python
   tools/gen_docs.py` and `mkdocs build --strict` on the Mac. Check the rows: `golden` `fail` cells say a mode is
   wrong on this GPU, and `throttle_reasons` other than none / idle say a time is not the GPU's best.

### Runbook: a rented AMD GPU

`tools/rocm_survey.py` checks the portable models in a ROCm container: it keeps the image's PyTorch, then downloads,
measures and deletes one model at a time. By default it takes one variant per family with weights up to 0.5 GB (163
models, about 21 GB of downloads on 2026-12-27). On [Salad](https://docs.salad.com/container-engine/reference/amd-gpus.md)
(consumer Radeons):

1. Deploy one replica of `rocm/pytorch:rocm10.2.0_ubuntu24.04_py3.12_pytorch_release_2.14.0` on one AMD class, with
   the command `python3`, `-c`, `import time; time.sleep(2147483647)`.
2. In its terminal, a first look at five models, then the rest (the same command continues a stopped run):

       apt-get update && apt-get install -y git
       git clone --depth 1 -b dev/v0.5.2 https://github.com/kleinicke/fastforks && cd fastforks
       python3 tools/rocm_survey.py --limit 5
       python3 tools/rocm_survey.py --skip-install

3. Copy `~/ff-rocm/results.jsonl` and the new `devices.toml` table back before stopping the group: its disk is lost.

If the tool reports that PyTorch crashes, its message has the fix (seen on an RX 7900 XTX: the host's WSL library was
older than the image's ROCm).

Salad runs containers under WSL2, so the device entry is hidden and its times are not those of native Linux. No Hugging
Face token goes on such a machine; the gated families are left out.

### Runbook: a Modal GPU

`tools/modal_survey.py` does the steps above on [Modal](https://modal.com). Weights, goldens and the Middlebury scene
go onto a `fastforks-survey` volume from a CPU container, so the GPU is billed only for checking and measuring:

    uvx modal setup                                                # once: browser login, writes ~/.modal.toml
    uvx modal run tools/modal_survey.py::upload --src /Volumes/Daten/fastforks-weights   # once: gated weights, ~8 GB
    uvx modal run tools/modal_survey.py::prefetch                  # CPU only, about 110 GB the first time
    uvx modal run tools/modal_survey.py::main --gpu L4 --subset    # then without --subset for every ref

`upload` copies local weight folders into the volume (files already there are skipped), so the gated families (DINOv3,
SAM 3, VGGT-Omega) need no Hugging Face token on Modal; everything else downloads inside Modal, which is faster than
an upload from home.

The rows go to the volume as they are measured, and a preempted run resumes from them. At the end the entrypoint copies
`docs/data/speed/<slug>.jsonl` and the `devices.toml` entry into this checkout. Then continue with step 4.
`--detach` keeps a run going after you close the terminal, and `::fetch` copies its rows later.

## `plain.toml`

One plain-language sentence per model family, shown on the model pages.
