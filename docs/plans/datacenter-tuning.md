# Datacenter tuning notes

Options that were noted while tuning on the RTX 5060 Ti (sm_120, GeForce) and could pay on datacenter GPUs
(A100 / L40S / H100 class), collected per model family. Nothing here is built or measured on those GPUs unless a
bullet says so; numbers quoted are from the 5060 Ti, and anything a source only suggests is marked as uncertain.

Already built and measured for full-rate cards (A10, L4, L40S, A100): [full-rate-gpus.md](full-rate-gpus.md). The
surveys themselves: [device-survey.md](device-survey.md) and [OTHER_GPUS.md](../OTHER_GPUS.md).

## What the existing plans already cover

- **Full-rate fp32 accumulation** (`full-rate-gpus.md`): GeForce runs fp16 tensor-core maths with fp32 accumulation at
  half rate, data-centre and workstation cards at full rate, so the fp16-accumulate kernels gain less there. The
  class is decided from the device name (`half_rate_fp32_acc`, `FASTFORKS_ACC=fp16|fp32` overrides it).
- **Shipped for those cards**: `DptFused` takes the tanh GELU and larger tiles (cfg 4) on full-rate cards. Depth-pro on
  the L4 went from 564 to 484 ms and on the A10 from 367 to 349 ms in the lab (experiment 4).
- **Not pursued there**: new large-warp tiles and cuBLASLt (cuBLASLt "stays an option only for Hopper").
- **Open there, Hopper / Blackwell datacenter (sm_90, sm_100)**: the binaries use sm_80-style `mma.sync`, without
  wgmma or TMA. The plan is to run the GEMM shoot-out on an H100 first; if the gap to cuBLAS is large, use cuBLASLt
  or a CUTLASS 3.x kernel with an epilogue visitor tree there.
- **Surveys** (`device-survey.md`, `OTHER_GPUS.md`): the A100, A10, L4, L40S and RTX PRO 6000 pages are speed
  surveys checked against the golden outputs. The survey numbers mix kernel builds; a full re-run is planned.
  An H100 is not among the surveyed cards.

## Fused projection tiles on the RTX 5060 Ti

On a 36-SM GeForce SM120, `dpt_fused` and `vit_gemm` use the same wave calculation for
FP16 accumulation. The count is the number of 128-row by 128- or 64-column blocks
rounded up to a multiple of the SM count, divided by that count. For example, 865 rows by
1536 outputs give 84 wide blocks (three waves) or 168 narrow blocks (five waves). The
narrow blocks win for that projection. At 865 by 1024, two wide waves beat four narrow
waves for a deep reduction. Projections with at most 64 outputs avoid wasting half a block.
Tiny grids keep the existing 64-row tile.

The Linux sweep took shapes from 37 kernels-mode workloads. For each of 275 configurations,
compare tile indices 0 through 4 on the same FP16 inputs, bias and epilogue, then time CUDA
graph replays with events in alternating order. All five produced identical values. The new
rule changed 24 choices. The median time reduction across those operations was 9.4%.
An additional 629 nearby shapes and 1,021 distinct randomized configurations checked the
boundaries. On wide matrices with a partial last column, require K of at least twice the
output width. Some shallower cases lost time despite the lower wave count.

End-to-end improvements are smaller. Over interleaved calls with graph replay disabled,
Depth Anything 3 Large went from 16.25 to 16.08 ms and its nested Giant/Large variant from
54.30 to 53.61 ms at 994x1482. All 14 affected models matched the previous outputs on the
benchmark input and its horizontal flip. No new binaries or startup measurements are needed.
Keep the existing rules on integrated GPUs, full-rate cards and other GPU configurations.

## Optical flow: RAFT, SEA-RAFT

- **Tensor-core (mma) correlation lookup for large channel counts.** It would read f1 once per 8-pixel tile; the
  report expects it to help most on H100 / B200 at 1080p and above, where the lookup dominates. Not built. Source:
  agent report, 2026-11-09/10 (RAFT `kernels` runner).
- **Persistent fused update iterations** that keep the hidden state in shared memory, removing about 10 launches per
  iteration (the SEA-RAFT summary words it as running all 12 update iterations inside one kernel). Not built.
  Source: agent report, 2026-11-09/10.
- **Batching pairs into one pass.** The kernels runner takes a batch pair by pair (a B=2 batch matches single calls
  exactly). Batching would use a big GPU better. Not built. Source: agent report, 2026-11-09/10.
- **FP8 encoders on sm_90 and newer.** Not built; accuracy effect unknown. Source: agent report, 2026-11-09/10.
- **Turning CUDA graphs back on where the GPU outruns the host's launches.** On the 5060 Ti a whole-forward graph
  saves only 0.1-0.3 ms (about 0.5-2 %) because the pass is GPU-bound from KITTI size up, so there is no
  `SmallShapeGraphs` and no `cuda_graphs` option. Source: agent report, 2026-11-09/10.
- Measured for reference (5060 Ti, 12 iterations, kernels vs portable fp16): raft-large 20.9 vs 43.8 ms at 440x1024
  and 82.8 vs 294.6 ms at 1088x1920 (peak 367 MiB vs 8388 MiB); raft-small 11.7 vs 23.1 ms at 440x1024.
- All four RAFT and three MemFlow variants now build at 1080 × 1920 on the 16 GB RTX 5060 Ti with
  TensorRT 11.4. Pooling groups queries into channels during export. This avoids the previous 19.5 GiB
  autotuning request. The engines still use 12,416–12,698 MiB. RAFT Large took 154.97 ms and 12,672 MiB
  with TensorRT and 66.64 ms and 375 MiB with kernels.
- In the resized KITTI comparison described under GMFlow, RAFT Large averaged 6.102 px endpoint error
  with portable FP16, 6.100 with portable FP32, 6.027 with kernels and 6.176 with TensorRT. The mean
  hides substantial variation. For pair 56, TensorRT increased the error by 15.18 px over portable FP16.
  MemFlow also had a 10.17 px increase on pair 104. Check representative pairs before switching backends.
- SEA-RAFT: no datacenter notes of its own were found beyond the RAFT-era ones above (the same ideas were
  repeated in the summary of that work).

## Pose estimates with ViTPose, RTMPose, DWPose and RTMW

- On Linux with Torch 2.14.1+cu130 and an RTX 5060 Ti, 3,329 additional configurations across 28 RTMPose,
  DWPose and RTMW variants qualified for automatic CUDA graph replay. The median speedup over eager kernels
  was 1.97× for the final eight calls and 1.60× over 15 calls including capture. Median peak allocation
  increased by 17 MiB (32 MiB maximum). At 720p with one Torch thread and planar CUDA uint8, RTMPose T took
  2.27 to 0.80 ms for one person and 2.29 to 1.26 ms for ten people.
- Test each person count at 480p, 720p and 1080p with planar and interleaved uint8 and contiguous float32 CHW
  images and contiguous CUDA float32 boxes. Change photos and coordinates between calls. Check exact results
  on two streams and both execution orders. Require at least 5% savings in both time measures across all
  nine size and layout combinations on the target runtime. Repeat on the target GPU before extending defaults.
- Related, from the RTMDet card (the usual detector in front of RTMPose): batching is the headroom. See the
  detection section.

## Feature backbones: SigLIP 2, CLIP, Perception Encoder, C-RADIO

- **`fp32_accumulate` option.** All four cards carry it, default off: every GEMM in the `kernels` mode goes through
  cuBLAS with fp32 accumulation (the portable precision, inside the CUDA graphs). On GeForce it costs 15-40 %
  (half-rate fp32 accumulation); on full-rate cards it should cost almost nothing, but this is untested and the
  cards say "to be measured on data-centre GPUs". Measured on the 5060 Ti: CLIP-L mean error drops from 0.022 to
  0.0126, about the portable level; for `clip-h14-378-dfn5b`, the outlier with the largest kernels error, it cuts the
  error by roughly a factor of 10. A per-device default (on for full-rate cards) is the open question. Sources:
  `src/fastforks/features/models/{clip,siglip2,perception_encoder,c_radio}/card.toml`; agent report, 2026-11-09/10.
- **CUTLASS fp16-accumulate mainloop with fp32 promotion every K-chunk.** A middle way between the fast GEMMs and
  fp32 accumulation. Needs a kernel rebuild. Not built. Source: agent report, 2026-11-09/10.
- **Small-row dispatch.** At small row counts inside CUDA graphs, cuBLAS (fp16 accumulate) plus a torch epilogue beat
  the fused GEMM; at 1025 rows and more the fused GEMM was 1-3 % faster. Where that crossover lies on a datacenter
  GPU is not measured. Source: agent report, 2026-11-09/10.

### Detector replay with one or two Torch threads

On Linux with PyTorch 2.14.1+cu130, an RTX 5060 Ti and the native allocator,
1,710 additional input and runtime combinations qualify for automatic CUDA graph
replay across 25 detectors. These cover one Torch thread with `OMP_NUM_THREADS`
unset and two with `OMP_NUM_THREADS=2`. FastForks leaves those settings unchanged.
D-FINE, DEIM, RT-DETRv2, RT-DETRv4 and three small RTMDet models use kernels mode.
Table Transformer uses portable FP16.

The median reduction was 38.4% over 15 calls including capture and 52.0% after
warm-up. Each run alternated three images, included transfers for host inputs
and checked a second CUDA stream. The trials used both run orders twice, first
with explicit selection and then through normal dispatch. Peak allocations rose
by up to 32 MiB and reserved memory by up to 156 MiB. Use `model.release_graphs()`
to release cached graphs.

| 720 × 1280 float RGB on CUDA, one Torch thread | Eager, warm (ms) | Replay, warm (ms) | Reduction over 15 calls |
|---|---:|---:|---:|
| D-FINE S | 8.262 | 2.429 | 49.0% |
| RT-DETRv2 S | 5.342 | 2.614 | 31.5% |
| RTMDet S | 3.778 | 2.493 | 19.3% |
| Table Transformer detection | 6.832 | 2.933 | 45.3% |
| Table Transformer structure | 7.156 | 3.852 | 36.2% |

The larger RTMDet models stay eager on these runtimes. Their warm savings did
not recover capture cost over 15 calls. Four host-image combinations on two
threads also stayed eager after falling below 5% savings in one run order.

### Feature extraction with one or two Torch threads

On Linux with PyTorch 2.14.1+cu130, an RTX 5060 Ti and the native allocator,
475 additional combinations of checkpoint, size, layout and thread settings qualify
for automatic CUDA graph replay. These measurements cover one Torch thread with
`OMP_NUM_THREADS` unset and two with `OMP_NUM_THREADS=2`. FastForks leaves the thread
settings unchanged. The existing eight-thread results still apply.

Each trial alternated three images over 15 synchronized public calls. Both run orders
included capture, and host inputs included the upload. A second run through the normal
profile selection checked the outputs after replay and on another stream. Across the
475 accepted profiles the median reduction was 39.0% over 15 calls and 55.8% after
warm-up. At peak, graph runs used up to 64.6 MiB more allocated memory and 86 MiB
more reserved memory. Call `model.release_graphs()` to release the cached graphs.

| 224 × 224 float RGB on CUDA, one Torch thread | Eager, warm (ms) | Replay, warm (ms) | Reduction over 15 calls |
|---|---:|---:|---:|
| BioCLIP | 3.163 | 1.399 | 41.9% |
| DINOv2 ViT-S/14 | 2.796 | 0.869 | 48.4% |
| DINOv3 ViT-S/16 | 2.319 | 0.809 | 47.8% |
| DINOv3 ViT-L/16 | 5.052 | 3.005 | 24.3% |
| SigLIP 2 B/16 256 | 3.473 | 1.475 | 44.4% |

Warm times average the two run orders, using the median of the final eight calls
in each. DINOv2 ViT-B/14 with registers stays eager for single-threaded 224-square
BCHW uint8 because the capture cost exceeded the savings in one order.

## Portable classification on Linux CUDA

EfficientViT-B2, HGNetV2-B4, EfficientNet-B0, MobileNet-V2 and ResNet-50 qualified for 735
automatic replay settings on the RTX 5060 Ti 16 GB with PyTorch 2.14.1+cu130 and the native allocator.
The 420 FP16 settings cover four input sizes from 224 × 224 to 1080 × 1920. FP32 qualifies for
315 settings. ResNet-50 FP32 stays eager at every size and HGNetV2-B4 FP32 stays eager at full HD.

The two trials used disjoint sets of three COCO photos. Each alternated eager and replay order, timed
15 synchronized calls including capture and checked held outputs and a second stream. All seven input
layouts and all three desktop thread settings had to save at least 5% in both total and warm time.
Across qualifying settings median time fell 47.7% in total and 67.0% warm. Median peak allocated memory
rose 28 MiB and reserved memory rose 56 MiB in the second trial with matched single-stream starts.

| FP16, 224 × 224 float32 BCHW, eight threads | 15 eager calls (ms) | 15 calls including capture (ms) |
| --- | ---: | ---: |
| EfficientViT-B2 | 172.63 | 63.94 |
| HGNetV2-B4 | 70.76 | 32.78 |
| ResNet-50 | 49.94 | 25.66 |

## Classification: ConvNeXt (and the other `fvm_conv` families)

The measurements below are from an RTX 5060 Ti. Datacenter suggestions are untested; profile on the target GPU.

- **Single-image graph replay.** For 90 classifiers on Linux with Torch 2.14.1+cu130 and the native allocator,
  5,198 additional combinations of model, input size, layout and thread settings passed both measurements.
  One Torch thread with OMP unset and two with OMP_NUM_THREADS=2 each added 2,599 combinations. Median speedup
  was 2.70× warm and 1.91× over 15 calls including capture. Median peak allocation increased by 32 MiB.
  Eight host-input combinations failed the timing margin and stay eager. The profiles cover four CUDA layouts,
  writable and read-only NumPy RGB, and Pillow RGB. They require the measured provider, weights and kernel builds.
  Use `model.tune_cuda_graphs_for(image)` to check a different Linux CUDA workload on an idle GPU.
- **Batching.** Batch 1 is launch bound on datacenter GPUs (about 100 launches per call). A graph per batch size exists
  up to 2^20 input pixels; raise that limit and re-measure the two row thresholds (cuBLAS for GEMMs of up to 600 rows,
  cuDNN depthwise conv for maps of up to 256 rows), which are tuned for the 5060 Ti. Source:
  `src/fastforks/classification/models/convnext/card.toml`.
- **TF32 / fp32 accumulation** may have a smaller relative cost on datacenter GPUs, but no measurements are
  available. On the 5060 Ti it did not improve top-1 accuracy, and an fp32-accumulate second GEMM for wide layers
  was slower (Large 3.45 to 3.88 ms). Source: same card.
- **bf16** has no fused conv kernels. **INT8** belongs to a TensorRT export. Source: same card.

- **ConvNeXt as a feature backbone** (`features`, `convnext_*.fb_in22k`) runs the same trunk
  (`src/fastforks/shared/convnext_trunk`), so the points above apply unchanged. The maps of stages 1-3 (strides 4, 8,
  16) are computed anyway; returning them needs a multi-scale output in the features API. Not built.

## Detection: RTMDet

- **Batching.** The net is convolutions only, so batching is where the headroom is: one graph per batch size
  (decoding and NMS are per image already). Not built. Source: `src/fastforks/detection/models/rtmdet/card.toml`.
- **TF32** buys nothing over fp16 and shifts boxes (cuDNN's default TF32 convolutions are already 3.1 px off on
  the S variant against the CPU golden; float32 without TF32 is within 0.002 px). Source: same card.
- **bf16** has no fused conv kernels. **FP8 / INT8** needs calibration and moves box AP, so it belongs to a TensorRT
  export, not to the `kernels` mode. Source: same card.
- Larger graphs are already done (the whole network plus decoding is one graph). Measured on the 5060 Ti: the
  kernels path went from about 95 to 20 ms and from 5-7 GB to under 1.2 GB at the same mAP (the report text this
  comes from is abridged; see `docs/models/detection.md` for the rows). Source: agent report, 2026-11-09/10.

## Depth: Depth Anything V2 (incl. Metric and Distill-Any-Depth), Marigold, DPT-based models

- **Larger batches.** The kernels path is tuned for batch 1. Source: agent report, 2026-11-09/10 (Depth Anything V2
  Metric / Distill-Any-Depth).
- **FP8 GEMMs on sm_89 / sm_90 and newer; bf16 or TF32 on A100.** Not tried; accuracy effect unknown. Source: same
  report.
- **CUDA graphs around the whole call.** Not tried for these models. Source: same report.
- **Fused sigmoid option in `head_dot`** for the metric head. Not worth it on the 5060 Ti: the separate sigmoid pass
  costs about 0.02 ms (metric-S 4.67 ms against DA2-S 4.64 ms). Source: same report.
- **Per-card tiles and GELU** for the DPT GEMMs: built, see `full-rate-gpus.md` and
  `src/fastforks/kernels/dpt_fused/__init__.py` (`DptFused.full_rate`, `DptFused.gelu`). The Metric and Distill
  variants share the DA2 network and get the same 1.7x over portable (S 4.63-4.67 ms, B 10.8 ms, L 31.7-31.9 ms
  kernels at 994x1482). Their tolerances come from 5060 Ti measurements only and may be tight on other GPUs.
- **Marigold: launch-bound on fast cards.** The channels-last group-norm helper keeps the launch count low (7 with
  SiLU) because on fast cards (L40S) the kernels forward is launch-bound; on the full-rate A10 the layout copies of
  `F.group_norm` made kernels slower than portable. Survey row on the L40S: 140 ms portable, 128 ms kernels (1.1x,
  [l40s-44gb.md](../devices/l40s-44gb.md)). Whether graphs or fewer launches would help further is uncertain. Source:
  `src/fastforks/depth/models/marigold/net/fast.py`.
- MoGe: no notes of its own. The `full-rate-gpus.md` survey mentions MoGe-2-vits at +4 % (L4) and +20 % (L40S) in
  kernels mode, called one-off small-model noise there.

## Stereo: FoundationStereo and the other stereo families

- No datacenter-specific notes found. Related facts in the cards:
  - CreStereo, HITNet and IGEV++ cards note that default TF32 convolutions in float32 change outputs against the CPU
    (about 0.06-0.2 px mean at 720x1280; HITNet matches the CPU to 0.00002 px with
    `torch.backends.cudnn.allow_tf32 = False`). Any TF32 option on datacenter GPUs would have to be checked against
    the goldens. Sources: `src/fastforks/stereo/models/{crestereo,hitnet,igev_plusplus}/card.toml`.
  - DEFOM-Stereo runs its Depth Anything V2 branch in bf16 because the DPT refinenet1 activations exceed the fp16
    range, and TensorRT cannot build its bf16 deconvolution. Source:
    `src/fastforks/stereo/models/defom_stereo/kernels/inference.py` and `net/dpt.py`.

## Promptable segmentation: EfficientViT-SAM

All numbers below are from the RTX 5060 Ti (the tuning of `efficientvit_sam`, 2026-11-10); nothing here was run on
an A100, L40S or H100.

- **Batch of prompts.** The image embedding is cached, so many prompts on one image only repeat the prompt decoder.
  It is GPU-bound from about four prompts on: about 1.5 ms and 52 MiB reserved per prompt in float32 (16 prompts 24.7 ms,
  64 prompts 98.4 ms with 3.3 GB reserved). A CUDA graph only removes launch overhead (1 prompt 4.02 -> 1.46 ms,
  4 prompts 6.06 -> 5.41 ms, 64 prompts no change), so the family captures graphs up to 4 prompts
  (`GRAPH_PROMPTS` in `model.py`). On a faster GPU the crossover moves up; raise it after measuring there.
- **fp16 prompt decoder.** Not adopted: under autocast one prompt is slower (4.09 -> 6.03 ms), but 16 prompts take
  24.8 -> 18.2 ms and 64 prompts 98.7 -> 72.9 ms with 2342 -> 1837 MiB peak, at a mask-logit error of 0.0015 mean /
  0.006 p99 relative. Worth it for automatic mask generation (a 32 x 32 point grid = 1024 prompts) once the masks'
  thresholded IoU is checked on COCO.
- **Low-resolution masks for dense prompting.** The 256 x 256 logits are upscaled to the image size per prompt; for
  point grids, filter by `iou_scores` first and upscale only the kept masks. Not built.
- **Batch of images.** The encoder is convolutions plus linear attention with fixed shapes (512 or 1024 input), so it
  batches without changes to the kernels; the runner takes one image per call. On 80 GB cards the XL1 encoder (13 ms
  per image here, under 1 GB) is the candidate for a batched `embed`. Not built.
- **Whole-encoder graph.** Dropped on `kernels` (L0 2.11 -> 2.07 ms, XL1 11.99 -> 11.72 ms: the fused kernels leave
  few launches). It would halve the `portable` encoder (L0 7.0 -> 3.7 ms), but `portable` stays plain torch.
- **Wide 1x1 convolutions.** Fused linear 1x1 convolutions from 1024 input channels run through cuDNN with float32
  accumulation instead of the fp16 kernel: this is an accuracy fix (L2 mask-logit error against the golden 0.20 -> 0.016 relative mean; portable 0.013), not a
  speed choice, and applies on every GPU.
- **TensorRT.** Two separate causes, both found on the RTX 5060 Ti with TensorRT 11.4 (2026-11-10).
  (1) NaN: the ONNX exporter's rewriter (onnxscript 0.7.2) removed the scalar `+ 1e-15` of the linear attention's
  division as a no-op, so 0 / 0 gave NaN in the engine and in ONNX Runtime alike (not an fp16 overflow). Fixed in the
  family: the epsilon is a one-element tensor (`tensor_eps` in `fast.py`), torch output bit-identical. A general fix
  (keep tiny scalar constants, or check for them) would belong in `_core/export.py`; other families were not
  checked for the pattern (`mvsanywhere` also records an all-NaN engine, cause not verified).
  (2) Accuracy: the fp16 engine is then finite but outside the golden tolerance for all five variants (mask logits,
  relative mean, tolerance in brackets: L0 0.012 (0.015, but `iou_scores` 0.017 against 0.0037), L1 0.053 (0.017),
  L2 0.165 (0.025), XL0 0.014 (0.0081), XL1 0.018 (0.0052)). The cause is the same as for the `kernels` mode: fp16
  accumulation in the wide 1x1 convolutions. With the 1x1 convolutions from 1024 input channels cast to float32 in
  the ONNX graph (15 to 57 convolutions) L1, L2 and XL0 pass and L0 and XL1 miss by under 10 %; from 256 channels L0,
  L2 and XL0 pass and L1 and XL1 miss on `iou_scores` by about 13 %. Engine time is that of the fp16 engine (L0 2.4 ms,
  XL1 17.4 ms at the golden size). A float32 engine passes for all five (mean 0.0006 to 0.008) and is what
  `speed_compile.jsonl` records: 5.6 ms (L0) to 38.4 ms (XL1) for the encoder at 1024 x 1024, slower than `kernels`
  for the whole call (4.4 to 15.3 ms). A mixed-precision engine needs an export option that marks layers as float32
  and a golden check of the engine in `tools/speed_check.py` (it only checks for NaN today). Not built.

Source: `src/fastforks/promptable_segmentation/models/efficientvit_sam/` (`model.py`, `fast.py`, `card.toml`).

## Promptable segmentation: HQ-SAM

All numbers are from the RTX 5060 Ti (2026-11-10); nothing here was run on a datacenter GPU.

- **Same encoder as SAM.** The ViT encoder is SAM's and takes 92 to 98 % of the call (ViT-B 34 of 37 ms, ViT-H 141
  of 144 ms on `kernels`), so the family follows SAM for the encoder; a batched `embed` for 80 GB cards is not built
  (one image per call). The HQ head adds about 1.2 ms to the embedding: two small transposed-convolution stacks, on
  the first global-attention block's output and on the final embedding, computed once per image and cached.
- **Prompt decoder graph.** Kept: a CUDA graph per prompt layout takes one prompt from 4.4 to 2.6 ms (a box 4.7 ->
  2.8 ms); the decoder is launch-bound at one prompt. The bound of 4 prompts (`GRAPH_PROMPTS`) is EfficientViT-SAM's
  measurement of the same decoder, not re-measured with the HQ convolutions; in steady state the graphs cost about 100 MiB
  allocated and 190 MiB reserved, and a capture doubles the reserved peak of that call (4 prompts: 2.3 against
  1.2 GB). In a workload that mixes prompt counts the reserved pool grows by 3 to 4 GB (see below). On a faster GPU
  the crossover moves up.
- **Many prompts.** The embedding and the HQ feature are cached, prompts only repeat the decoder. The decoder is
  memory-heavy per prompt, as upstream: it upscales the embedding and runs the HQ convolutions at 256 x 256 per prompt
  in float32. Measured on ViT-B with `kernels`: 4 point prompts 1.2 GB reserved, 20 prompts 3.7 GB, 60 prompts
  10.0 GB (about 165 MiB per prompt, transient; 250 MiB stay allocated). On COCO (up to 52 instances per image, one
  call per image) the peak is 4.5 GB allocated / 10.4 GB reserved on `portable`, 4.6 / 14.7 GB on `kernels` (the
  graphs' pools and the capture add to the reserved pool) and 4.7 / 8.6 GB for the original. Decoding the prompts in
  chunks would bound this and is the first thing to build for automatic mask generation; an fp16 decoder was not
  tried. Not built.
- **TensorRT.** The fp16 engine of the encoder (with the HQ feature output) builds and matches the golden through the
  model's own prompt path (mask-logit error relative mean B 0.0012, L 0.0017, H 0.0009), 28 / 68 / 125 ms.

Source: `src/fastforks/promptable_segmentation/models/sam_hq/` (`model.py`, `fast.py`, `fused.py`, `card.toml`).

## Promptable segmentation: MobileSAM

All numbers are from the RTX 5060 Ti (2026-11-10); nothing here was run on a datacenter GPU.

- **Launch-bound encoder.** The TinyViT-5M encoder takes 6.5 ms on `portable` and 5.1 ms on `kernels` (fp16,
  1024 x 1024), torch.compile 4.8 ms and the TensorRT fp16 engine 5.0 ms; the full call with one point is 10.5 /
  6.9 / 6.2 ms. With 5 M parameters the encoder is small kernels and launches, so a faster GPU gains little per image.
  Not built: a CUDA graph over the whole encoder (the prompt decoder already replays one, as EfficientViT-SAM) and a
  batched `embed` (several images per call), which would fill an 80 GB card; both are the first things to try there.
- **Prompt side.** The prompt encoder and mask decoder are SAM's (`shared/sam_prompt`), with EfficientViT-SAM's CUDA
  graph per prompt layout (up to 4 prompts). On COCO the prompts cost 8.5 ms per image (all instances) against
  5.6 ms for the embedding on `kernels`, so for many prompts the decoder dominates; chunked or fp16 decoding is
  not tried.
- **Memory.** 183 MiB allocated at 1920 x 1080 on `portable`; the COCO peak (up to 52 prompts per image) is 1.9 GB
  allocated / 4.0 GB reserved on `kernels`, set by the decoder.

Source: `src/fastforks/promptable_segmentation/models/mobile_sam/` (`model.py`, `fast.py`, `card.toml`).

## Cross-cutting

- **Batching.** The `kernels` paths are tuned for batch 1, which is launch-bound on datacenter GPUs. This is the most
  repeated note (ConvNeXt, RTMDet, Depth, RAFT). A graph per batch size, and re-measured thresholds, are the usual
  follow-up. Nothing is measured on a datacenter GPU.
- **TF32.** Noted as no gain over fp16 (ConvNeXt, RTMDet) and as shifting outputs (RTMDet boxes, stereo
  disparities); the library's own fold check disables it (`src/fastforks/_optimize/fold.py`). A100 is the card named
  for it; untested.
- **bf16.** No fused conv kernels exist for it (ConvNeXt, RTMDet). Suggested for A100 for the DPT models; untested.
- **Larger CUDA graphs.** Already done for RTMDet (whole network plus decoding); suggested for the whole call in
  Depth; for RAFT a graph pays only where the GPU outruns the host's launches.
- **FP8 / INT8 via TensorRT.** FP8 GEMMs on sm_89 / sm_90 and newer are suggested for Depth and RAFT encoders;
  RTMDet and ConvNeXt say FP8 / INT8 belong to a TensorRT export, because they need calibration and move accuracy.
- **Half-rate vs full-rate fp16 accumulation.** On GeForce, fp32 accumulation runs at half the fp16-accumulate rate,
  so our fp16-accumulate kernels gain most there; datacenter and workstation cards run both at full rate. The L4
  cuBLAS test showed 48-50 TFLOPS with fp32 accumulation against 48-52 with fp16 (error 0.009 against 0.149 vs an
  fp32 reference). Consequences already shipped: tanh GELU and larger tiles on full-rate cards. Suggested, not
  built: an `fp32_accumulate` default per device for the feature backbones, and fp32-accumulate variants of the
  `dpt_fused` tiles. Source: `full-rate-gpus.md`, `src/fastforks/_core/kernels.py`.
- **Hopper / Blackwell.** All kernel libraries ship sm_90 and sm_100 binaries, but they use `mma.sync`, not wgmma
  or TMA. cuBLASLt or CUTLASS 3.x for those cards is the open item in `full-rate-gpus.md`.
- **Where tuned numbers are stored.** Per-family notes live in card comments (`card.toml`) and in agent reports; this
  file is the collection point.

## Full images with tiled restoration

On Linux with an RTX 5060 Ti 16 GB, native allocation and PyTorch 2.14.1+cu130,
240 kernels-mode FP16 configurations qualified. We timed complete calls to
`model(frame, tile=side)`, including edge tiles, 32-pixel overlap, blending
and capture. Both arms use the same tile geometry. These comparisons do
not establish which tile size gives the best quality or whether tiling is
faster than a single untiled pass.

The paired trials ran 15 calls on three changing photos in both execution
orders, releasing graphs between arms. We retested automatic dispatch with
three different photos and checked retained results and a second stream.
The exact input signatures cover contiguous float32 BCHW and interleaved
uint8 CHW on CUDA with one or eight Torch threads and OMP unset, or two
threads with OMP set to two. Median time per image over 15 calls fell 58.1%.
The median increase was 0.38 MiB in peak allocated memory and 36.5 MiB in
peak reserved memory. A fresh stream can also allocate a 32 MiB matrix
multiplication workspace with either execution mode. We repeated the affected
Restormer tests with the same warmed streams on both sides.

Examples below use the mean time per image across both 15-call trials in
milliseconds, with eight Torch threads and float32 BCHW input.

| Model | Input | Tile | Eager | Replay | Extra peak allocated |
| --- | --- | ---: | ---: | ---: | ---: |
| NAFNet GoPro | 1080 × 1920 | 128 | 2958 | 659 | 0.18 MiB |
| NAFNet SIDD | 1080 × 1920 | 128 | 2795 | 728 | 0.18 MiB |
| NAFNet SIDD | 1080 × 1920 | 256 | 586 | 287 | 0.33 MiB |
| Restormer SIDD | 1080 × 1920 | 128 | 5464 | 1746 | 31.81 MiB |
| Restormer Derain | 1080 × 1920 | 192 | 2114 | 1158 | 31.98 MiB |
| Restormer Deblur | 1080 × 1920 | 192 | 2135 | 1159 | 31.98 MiB |
| RealPLKSR NomosWebPhoto ×4 | 720 × 1280 | 128 | 1757 | 811 | 0.09 MiB |

## Restoration patches, segmentation, matting and detection

On the RTX 5060 Ti 16 GB with Linux and PyTorch 2.14.1+cu130, 474 more
configurations across nine variants qualified for automatic replay. There
are 432 kernels and 42 portable configurations. Trials used the native
allocator with one or eight Torch threads and OMP unset, or two threads
with `OMP_NUM_THREADS=2`. Each entry pins the exact weights, mode, FP16
precision, input layout and size, host settings and loaded kernel builds.

Each comparison alternated three real images over 15 synchronized public
calls, starting with released graphs. Warm latency is the median of the last
eight calls. We repeated both execution orders through automatic dispatch.
The selected cases saved at least 5% on both metrics in both orders of each
sweep. Retained outputs and a second stream matched eager inference exactly.
InSPyReNet kernels now capture the network directly. The second cache from
the portable runner previously survived release. All InSPyReNet kernels
numbers below use the corrected single cache.

Across qualified configurations the median reduction was 43.0% over 15
calls including capture and 60.9% warm. Median peak allocated memory rose
16 MiB and peak reserved memory rose 75 MiB. Individual examples below use
eight Torch threads, kernels mode and contiguous float32 BCHW inputs. Times
are medians across the four trials, in milliseconds.

| Model | Input | Warm eager | Warm replay | 15 eager | 15 including capture | Peak allocated change |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| NAFNet GoPro | 128 × 128 | 13.13 | 2.28 | 198.21 | 80.30 | +0.09 MiB |
| NAFNet SIDD | 128 × 128 | 12.93 | 2.66 | 194.72 | 84.79 | +0.09 MiB |
| Restormer SIDD | 128 × 128 | 25.09 | 6.55 | 378.10 | 211.39 | +48.03 MiB |
| InSPyReNet Fast | 480 × 640 | 28.41 | 10.04 | 429.89 | 197.73 | +16.42 MiB |
| DETR R50 COCO | 480 × 640 | 6.62 | 5.08 | 100.28 | 89.33 | +16.00 MiB |
| HRNet W48 FCN ADE20K | 512 × 512 | 9.19 | 5.88 | 138.60 | 118.94 | +1.50 MiB |

Patch measurements apply to repeated direct calls at the measured size.
A full-resolution restoration request can have a very different cost.

## Portable image encoder replay

On an RTX 5060 Ti 16 GB with Linux, PyTorch 2.14.1+cu130 and the native
allocator, 1,512 configurations across 21 variants qualified for automatic
replay. The policy checks the model revision, weight hashes, precision,
layout, input size and host settings. It also checks timm 1.0.30 for encoders
that use it. Tests covered one and eight Torch threads with OMP unset and two
threads with `OMP_NUM_THREADS=2`. The admitted square sides range from 224 to
512 pixels and vary by model, precision and host.

Each trial alternated three COCO images over 15 synchronized public calls,
including capture, and used the final eight for warm latency. Both execution
orders ran twice, first with a local tuning result and then through automatic
dispatch. All seven layouts had to save at least 5% on both metrics in both
orders in each sweep. Separate checks compared retained outputs and a second
CUDA stream against eager inference. Outputs matched exactly. Releasing
the graphs freed the extra live allocations.

Across qualifying configurations the median reduction was 29.1% over 15
calls and 47.7% warm. Median peak allocated memory rose by 48.75 MiB and
peak reserved memory by 57 MiB. The following examples use FP16 inference
with contiguous 224 × 224 float32 BCHW inputs and eight Torch threads.
Times are medians across the four trials, in milliseconds.

| Encoder | Warm eager | Warm replay | 15 eager | 15 including capture |
| --- | ---: | ---: | ---: | ---: |
| DINOv2 ViT-S/14 | 3.07 | 1.31 | 46.49 | 28.82 |
| DINOv3 ViT-S/16 | 3.63 | 1.18 | 54.96 | 28.55 |
| CLIP B/16 OpenAI | 3.46 | 2.28 | 52.41 | 44.16 |
| SigLIP 2 B/16 256 | 3.45 | 2.31 | 52.22 | 44.07 |

Streamed encoders and hidden-state requests bypass this replay path.
Depth Anything V2 also supports local tuning, but the pilot at 480 × 640
did not show consistent savings that justified an automatic default.

## Portable top-down pose replay

On Linux SM120 with an RTX 5060 Ti 16 GB, PyTorch 2.14.1+cu130, eight Torch threads,
`OMP_NUM_THREADS` unset and the native allocator, 2,484 portable profiles across 37
variants qualified for automatic replay. Each profile matches the model revision,
weights, FP16 or FP32 precision, image layout, resolution and exact box count.
The captured stage runs the network and decoder. Sampling the crops and mapping
keypoints back to the image stay eager.

We alternated three COCO images (139, 285, 632) with different CUDA FP32 boxes
over 15 synchronized public calls. Each selected person count passed at 480 × 640,
720 × 1280 and 1080 × 1920 with planar and interleaved uint8 CHW and contiguous
FP32 CHW inputs. Both trial orders ran twice, first with a local profile and then
through the default dispatch. Outputs matched exactly, including retained results
and calls on a second stream. ViTPose Plus Small FP32 stays eager after a
0.000122-pixel discrepancy that also occurred between eager calls.

| Portable FP16, 720 × 1280 planar uint8, one person | Eager warm (ms) | Replay warm (ms) | Eager 15 calls (ms) | Replay 15 calls including capture (ms) |
| --- | ---: | ---: | ---: | ---: |
| RTMPose T | 4.332 | 1.810 | 65.925 | 34.862 |
| RTMPose M | 5.570 | 2.166 | 84.099 | 41.766 |
| HRNet W32 | 17.395 | 3.976 | 262.603 | 91.889 |
| ViTPose Plus Small | 4.796 | 1.696 | 73.187 | 35.043 |

Each profile uses the median of four trials, with the last eight calls of each
trial providing its warm median. Across selected profiles the median time savings
were 31.9% over 15 calls and 41.8% warm. The median increases in peak allocated
and reserved memory were 10.8 and 52 MiB respectively. Use `model.release_graphs()`
to release the retained graph. Unmeasured configurations stay eager unless
calibrated locally.

## Pose: RTMO

Measured on RTX 5060 Ti only; these suggestions are untested on datacenter GPUs. RTMO finds people without
a separate detector. Full-call timings include letterboxing, person filtering/NMS, and coordinate decoding.
The kernels backend optimizes the CSPDarknet backbone; neck and head remain torch. Try graph capture for
neck/head after measuring its share of total time. Check person counts around the 0.1 score threshold as well
as coordinates: fp16 score changes can change detection membership. Original-code rows include mmpose's CPU
OpenCV preprocessing and decode; compare full-call time and peak memory, not only backbone throughput.

## Classification: TinyViT

The CUDA path uses fused convolution kernels and replays a CUDA graph while batch x height x width is at most
1,048,576 pixels. This threshold is inherited from ConvNeXt, not tuned per device. The RTX 5060 Ti measurements
cover batch one; there are no datacenter measurements. On faster GPUs, first measure graph versus eager execution
across batch sizes before changing the threshold. The fixed crop makes a graph key a batch size; its four-entry
cache can retain memory for several batches, so report reserved as well as allocated memory.

Source: `src/fastforks/classification/models/tinyvit/model.py` and the family rows in `docs/data/speed.jsonl`.
## RTMW whole-body pose

The PAFPN neck and two-scale SimCC head increase memory traffic. Batch detected people into crop buckets,
then compare CUDA graphs and compiled/exported raw-network paths at the deployment's actual person count.
RTMW-X384 uses fp32-accumulating wide convolutions and depthwise kernels: half accumulation produced large
SimCC peak flips on confident joints. Retain this accuracy check when tuning tensor-core recipes on other GPUs.
The current recipe matches portable throughput on the 5060 Ti; larger GPUs may benefit from fused fp32
accumulation and epilogues. Accuracy rows evaluate the first 17 COCO body joints with GT boxes, without flip test;
whole-body/face/hand accuracy requires the corresponding datasets and is not claimed by those rows.

## RTMPose model zoo

Halpe, hand, face and animal checkpoints reuse the existing CSPNeXt/SimCC kernels. Batch the appropriate
object boxes and tune crop buckets for the deployment's distribution; hand/face/animal models use square crops.
Halpe26's COCO rows score only the first 17 body joints. Hand, face and AP-10K goldens establish upstream
parity on the fixture, not task accuracy on unstaged datasets. The S-Halpe fixture contains an out-of-frame
knee with competing edge peaks; preserve real-image accuracy comparisons when changing accumulation precision.

For S-Halpe26, knee 13 in the first (upper-body) golden crop has y-bin 511 at the crop edge, with bin 460
only 0.51% below it in upstream fp32. Folded fp16 swaps those peaks; the point is outside the observed body.
Measured portable mean/p99 is 1.322/25.604 px and kernels 1.413/27.364 px. Its initial per-mode bounds are
1.5 times those measurements rounded up to two significant figures, without changing the family bounds.
On the same 500 COCO images, original fp32/fp16 score 71.44/71.30 AP and portable/kernels 71.36/71.24.
No golden hash, input or output was changed for this calibration.


## Classification: SHViT

CUDA measurements cover portable float16 at batch one on the RTX 5060 Ti, with native 224 crops (S4: 256).
No dedicated kernels runner or datacenter measurements exist yet. Measure throughput at larger batches and profile
the convolution and single-head attention portions separately before choosing fusions or graph-cache limits.

Source: the SHViT rows in `docs/data/speed.jsonl` and `docs/data/speed_compile.jsonl`.

## HGNetV2

Only the RTX 5060 Ti has been measured. The portable path folds BatchNorm and uses channels-last fp16
convolutions; B0-B6 run at native 224. Measure larger batches on the target GPU before changing precision
or adding aggregation-block fusions. Compare the existing compile and TensorRT rows as well as originals,
and preserve the measured mean/p99 bounds 0.0080/0.033. No datacenter speed claim is made here.

## RF-DETR Keypoint Preview (2026-11-11)

Pinned Apache-2.0 preview, 40.7M parameters, 576 x 576 input. The original FP32 / authors native FP16
(inference with compile=False, dtype=float16, inplace=True) full-call times at the standard 1080p scene are
29.45 / 19.28 ms; portable 18.278 ms; kernels 9.476 ms. The custom path packs DINOv2 QKV and uses
fastbb's fp32-accumulating flash attention, then replays the authors' export forward in a fixed-input CUDA graph.
Resizing/normalization and dynamic person filtering remain outside capture. Graph replay, changed input sizes,
output lifetime and explicit release are tested. No new binary or reduced-precision accumulation was introduced.

On full COCO val2017 (5000 images), portable scores 71.82 keypoint AP and kernels 71.79.
On the same every-tenth-image subset (500), original FP32/native FP16 score 72.69/72.89, portable 72.87
and kernels 72.81. All tiers evaluate top 100 query/class pairs, retain the person class, use threshold zero,
no NMS or GT boxes, and preserve uncertainty-fused person confidence and per-joint findability.

The original CPU FP32 eval fixture passes at atol 1e-4. Initial mean/p99 keypoint drift is
0.0479/0.1108 px portable and 0.0792/0.2130 px kernels; per-mode bounds are 1.5x rounded up to two
significant figures. During initial fixture creation, the reference helper was corrected to call eval():
the public upstream predictor does this itself; its bare constructor stays in training mode and activates
13 query groups. Only the new uncommitted reference fixture was corrected, with the first fixture retained
in scratch for audit. No existing golden or revision changed.

torch.compile measures 7.995 ms for the full portable call; TensorRT measures 4.283 ms for the raw
576 x 576 module, including resize/normalization but excluding confidence fusion and person filtering.
TensorRT raw query slots may reorder: compare decoded people rather than equal array indices.
A decoded single-person fixture gives score 0.77647 vs 0.77667 and at most 0.2813 px drift on confident
joints at 576 px; full-dataset TensorRT accuracy has not been measured.

Vendored computation stays pinned. Local compatibility edits remove unused training builders and import-time
JIT aliases, use cycle-free positional/export method overrides, and keep optimized parameter-only paths
from bypassing fastforks class overrides. Transformers and torchvision remain explicit optional dependencies.
## StarNet

StarNet selects CNN optimization explicitly: timm calls its convolutional units `Block`, a name also used by
transformers. The portable runner folds BatchNorm; kernels reuse the existing convolution fusions and bounded
small-batch CUDA graph cache. On another GPU, measure batch scaling across the shared HACC pixel threshold,
convolution epilogues and depthwise kernels before changing dispatch. RTX 5060 Ti measurements do not establish
datacenter performance.
## EfficientFormerV2

RTX 5060 Ti measurements cover the native 224 crop. Profile feature-map attention, learned bias tables,
strided depthwise convolutions and BatchNorm folding on the target GPU before proposing new fusions.
The fp16 golden errors are larger than for the simpler CNNs, so compare dataset accuracy and the original
FP32/FP16 results before changing precision. Compile/TensorRT rows are separate measured alternatives;
no datacenter performance is inferred from the consumer GPU.
## EfficientFormer

RTX 5060 Ti measurements cover the native 224 crop. The shared folding pass clears FX proxies left in
forward attention-bias caches so later traces cannot reuse nodes from a different graph; real tensor
cache entries remain intact. Profile pooling/MLP blocks and the final attention blocks on the target GPU
before adding kernels. Compare original FP32/autocast FP16, portable, compile and TensorRT rows without
inferring datacenter performance from this consumer GPU.

## CoAtNet

Validate the native 224 and 384 crops separately: convolution and attention proportions vary across
timm rw variants. The RTX 5060 Ti portable FP16 goldens have worst mean/p99 absolute errors
0.00157/0.0068, with bounds 0.0024/0.011. Profile MBConv and relative-position attention on the target
GPU before adding a dedicated kernels runner; no datacenter performance is inferred here.
## FocalNet

Profile focal modulation, depthwise convolutions and gated sums separately on the target GPU.
Compare small and large receptive-field variants at their native 224 crop before choosing fusions;
no dedicated kernels runner or datacenter measurements exist yet.
## DaViT

Profile spatial window attention and channel attention separately on the target GPU, including
the depthwise position convolutions. Check batching and layout conversion costs at the native 224 crop
before choosing fusions; no dedicated kernels runner or datacenter measurements exist yet.
## SegNeXt

Profile strip convolutions and the matrix-factorisation decoder separately at 512x512 and 1024x2048.
Keep the documented seeded NMF basis and matching preprocessing when comparing the original and portable
paths. No dedicated kernels runner or datacenter measurements exist yet.

The large variant has FP16 golden logit mean/p99 error 0.0871/0.312; measured bounds are
0.14/0.47. Keeping only the NMF bases or decoder in FP32 barely changes this error; full FP32
reduces it to 0.002718/0.010204. Across 500 ADE20K images per variant, portable FP16 mIoU
differs from the seeded original FP32 by at most 0.01 percentage points (large: both 48.88).
## Flow: NeuFlow v2

- The portable implementation uses autocast convolutions and cross-attention with float32 matching, correlation
  and upsampling. There is no custom-kernel path: the existing kernels do not implement its LeakyReLU(0.1)
  convolutions and single-level radius-four lookup with 128 channels.
- For datacenter GPUs, measure batching before adding launch optimizations. A fused correlation lookup and
  convolution epilogues with the correct LeakyReLU slope are candidates, requiring fresh golden and accuracy
  checks. No datacenter measurements or custom-kernel speed claims are made here.

NeuFlow v2's explicit singleton-head SDPA fixes the ONNX translator's 3D-query rejection. CPU and GPU A/B outputs are identical on the measured inputs; warm portable speed does not improve. All three 1080p TensorRT engines now build and run (about 65 ms, 8532 MiB total device memory); numerical engine parity is checked separately. The torch allocator alone excludes TensorRT's memory, so use the rows' device_mb.

TensorRT numerical check on the stored 384x512 golden inputs (all outputs finite):

| checkpoint | mean error vs CPU (px) | p99 (px) | max (px) |
|---|---:|---:|---:|
| neuflow-v2 | 0.0018181 | 0.0078912 | 0.0347252 |
| neuflow-v2-sintel | 0.0016701 | 0.0075026 | 0.0180321 |
| neuflow-v2-things | 0.0017063 | 0.0072393 | 0.0194032 |

These are TensorRT measurements; the portable golden bounds remain 0.0014 mean / 0.0067 p99. Re-running portable KITTI2015 after the attention-shape fix reproduces all three pre-fix EPE and Fl-all scores exactly.

## Flow: GMFlow

The nine GMFlow checkpoints use FP16 for the encoder and transformer projections in kernels mode.
The image batch goes directly into channels-last FP16 storage. Self-attention packs Q, K and V into one
projection and cross-attention packs K and V. The first MLP projection uses `vit_gemm` with FP16 accumulation
and exact GELU. This can change predictions. Matching coordinates and flow stay in FP32.

On the Linux RTX 5060 Ti 16 GB, latency fell by 3.7–7.5% at 1080 × 1920 and 4.7–10.4% at 375 × 1242
between `d1399f873` and `1a682b936`. Each timing is the median of three five-call medians on the same input.
Peak allocation fell on all nine 1080p runs. The reserved pool on scale-one Things rose from 700 to 738 MiB.
On all 200 native KITTI 2015 training pairs per model, the largest change in mean endpoint error was 0.0028 px.
The largest single-pair change was a 0.15445 px reduction on pair 30 of the Things refinement model.

Each pair of timing rows uses the same scene and input shape. The two checkpoints with more than 4% timing
variation in a 375 × 1242 run were remeasured at both input sizes. For the native KITTI protocol, evaluate
all 200 training pairs at their original sizes, once on each revision.

```bash
python tools/speed_check.py run --only gmflow-scale2-things --sides lib --modes kernels --no-profile --check --out kernels.jsonl
python tools/eval_flow.py --refs gmflow-scale2-things --modes kernels --commit "$(git rev-parse HEAD)" --out native.jsonl
```

Fixed-shape ONNX export limits each global score block to 256 MiB and processes the local lookups in blocks.
The scale-two TensorRT 11.4 engines now build at 1080 × 1920. Dynamic dimensions retain the original graph and
can need more memory. Peak allocated memory below includes the engine outside PyTorch.

| Checkpoint | Kernels ms | Kernels MiB | TensorRT ms | TensorRT MiB |
|---|---:|---:|---:|---:|
| gmflow-scale1-mixdata | 160.38 | 545 | 190.436 | 3490 |
| gmflow-scale1-things | 160.378 | 545 | 190.888 | 3490 |
| gmflow-scale2-mixdata | 389.47 | 1249 | 426.02 | 7078 |
| gmflow-scale2-regrefine6-kitti | 692.875 | 1254 | 840.04 | 7080 |
| gmflow-scale2-regrefine6-mixdata | 692.833 | 1254 | 839.572 | 7080 |
| gmflow-scale2-regrefine6-sintelft | 692.841 | 1254 | 839.735 | 7080 |
| gmflow-scale2-regrefine6-things | 692.609 | 1252 | 839.768 | 7080 |
| gmflow-scale2-sintel | 389.563 | 1249 | 425.787 | 7078 |
| gmflow-scale2-things | 389.593 | 1249 | 425.485 | 7078 |

The TensorRT comparison uses a separate accuracy protocol. Resize the input pairs to 1080 × 1920, then
restore the predicted flow to its original resolution and units. See the resized KITTI table in the
[benchmark results](../benchmarks.md) for scores. To repeat a comparison with a trusted local engine, use
the same FastForks checkout and CUDA environment for all three steps.

```bash
python -c 'import fastforks; fastforks.load("gmflow-scale2-things", device="cuda", mode="portable").export_tensorrt("gm.engine", 1080, 1920)'
python tools/eval_flow.py --refs gmflow-scale2-things --modes portable --resize 1080x1920 --commit "$(git rev-parse HEAD)" --out portable.jsonl
python tools/eval_flow.py --refs gmflow-scale2-things --modes tensorrt --engine gm.engine --resize 1080x1920 --commit "$(git rev-parse HEAD)" --out engine.jsonl
```

### FlowSeek-T

- Three permissive Small-backbone variants; M/L use non-commercial Depth Anything weights and are excluded.
  Depth Anything runs at 518x518 independently of flow image size. The portable mixed-precision runner retains
  float32 motion bases, correlation, lookup and flow, and skips intermediate full-resolution predictions.
- RTX 5060 Ti at 1080p: portable 395 ms, compile 258 ms, TensorRT 168 ms. Original fp32 is about 651 ms;
  original autocast is about 458 ms. Retain those precision labels in comparisons.
- Compiled peak allocation is 6126 MiB. TensorRT uses about 11022 MiB total device memory; the 306 MiB
  PyTorch allocator reading alone excludes engine allocations and must not be presented as total memory.
- Profile the Depth Anything feature pass and the all-pairs correlation before a custom-kernel implementation.
  No datacenter or custom-kernel measurements have been made for this family.

The separate 384x512 TensorRT golden measurements below are engine errors against the CPU reference;
they do not replace or widen the portable GPU tolerances. All outputs were finite.

| Ref | Mean error (px) | p99 (px) | Maximum (px) |
|---|---:|---:|---:|
| flowseek-t | 0.0095678 | 0.0563846 | 0.1143160 |
| flowseek-t-things | 0.0054881 | 0.0248441 | 0.0673809 |
| flowseek-t-things-notartan | 0.0039970 | 0.0179773 | 0.0415233 |

On KITTI 2015 train, the fine-tuned checkpoint gives EPE 1.2604 in original fp32, 1.3596 in original
autocast and 1.3479 in portable autocast. The precision-dependent accuracy difference remains visible in
the comparison; faster mixed precision is not presented as equivalent to original fp32.

### GMFlow scale-one TensorRT numerical measurements

Both 384x512 TensorRT golden outputs were finite. These engine errors against the CPU reference are separate
from the portable GPU tolerances, which remain unchanged.

| Ref | Mean error (px) | p99 (px) | Maximum (px) |
|---|---:|---:|---:|
| gmflow-scale1-things | 0.0047006 | 0.0177909 | 0.0307865 |
| gmflow-scale1-mixdata | 0.0047868 | 0.0169592 | 0.0257974 |

### FlowFormer Small

The final runner preserves the full upstream cost encoder batching. A workspace-chunking prototype matched
CPU/small-image goldens but changed recurrent GPU results on KITTI and is not shipped. The final float32
runner exactly reproduces the original fp32 per-pair EPE and outlier counts across all 600 KITTI evaluations
(three checkpoints, 200 pairs each). Original float16 rows use ordinary autocast, not a native-half checkpoint.

Full-frame 1080p exceeded the RTX 5060 Ti 16GB memory in portable and original fp32/fp16 runs. No tiling,
resizing or backend substitution is hidden in these measurements. Compiler/export failure rows retain their
actual reason.

The matched 375x1242 measurements below complement the standard 1080p failure records. Memory is peak
PyTorch allocation except TensorRT, which uses total device memory because the PyTorch allocator excludes
engine allocations.

| Ref | Backend / precision | ms | MiB |
|---|---|---:|---:|
| flowformer-small-chairs | original fp32 | 351.590 | 3122 |
| flowformer-small-chairs | original autocast fp16 | 302.650 | 2382 |
| flowformer-small-chairs | portable fp32 | 351.288 | 3165 |
| flowformer-small-chairs | compile | 250.251 | 2438 |
| flowformer-small-chairs | tensorrt | 201.927 | 2006 |
| flowformer-small-sintel | original fp32 | 352.160 | 3122 |
| flowformer-small-sintel | original autocast fp16 | 302.970 | 2382 |
| flowformer-small-sintel | portable fp32 | 350.805 | 3165 |
| flowformer-small-sintel | compile | 250.379 | 2438 |
| flowformer-small-sintel | tensorrt | 201.921 | 2006 |
| flowformer-small-things | original fp32 | 352.130 | 3122 |
| flowformer-small-things | original autocast fp16 | 303.130 | 2382 |
| flowformer-small-things | portable fp32 | 350.814 | 3165 |
| flowformer-small-things | compile | 250.211 | 2438 |
| flowformer-small-things | tensorrt | 201.968 | 2006 |

Separate 384x512 TensorRT golden measurements against the CPU reference follow. All outputs were finite;
these engine-specific errors do not replace or widen the portable GPU tolerances.

| Ref | Mean error (px) | p99 (px) | Maximum (px) |
|---|---:|---:|---:|
| flowformer-small-chairs | 0.0142278 | 0.1124696 | 0.4211054 |
| flowformer-small-things | 0.0315576 | 0.1156455 | 0.2334595 |
| flowformer-small-sintel | 0.0250801 | 0.0983355 | 0.2195258 |

## Classification: FastViT T8 / T12

Measured on the RTX 5060 Ti at batch one, native 256 crops: kernels 0.70 / 0.78 ms, portable fp16 3.67 / 3.74 ms.
Portable is launch-bound (about 1 ms of CUDA time per call, 241-297 launches) and slightly slower than the
reparameterized fp32 original (3.07 / 3.61 ms); the gap is in `speed_allowlist.json` as open. Untested for
datacenter GPUs: CUDA graphs for portable at small batches, and the kernels runner at batch > 1.

Source: the FastViT rows in `docs/data/speed.jsonl` and `docs/data/speed_compile.jsonl`.

## Pose: HRNet W32 / W48

Measured on the RTX 5060 Ti, 1080x1920 frame, one person box, flip test on: kernels 9.8 / 15.5 ms (384:
19.4 / 33.9), portable fp16 20.3 / 32.0 ms, TensorRT 5.2 / 9.5 ms, original mmpose fp32 176 / 200 ms.
Portable is launch-bound (four parallel branches of small convs plus the fuse layers), about 2x slower than
kernels; TensorRT is fastest. Untested for datacenter GPUs: CUDA graphs for the portable crop batch.
The 384 variants show argmax flips on flat heatmaps under fp16 (p99 up to 3.2 px), which set the golden p99 bound.

Source: the HRNet rows in `docs/data/speed.jsonl` and `docs/data/speed_compile.jsonl`.

## Matching: RoMa v2

Measured on the RTX 5060 Ti, 768x1024 pair, card options 800 / 1280, bf16: kernels 412 ms, portable 552 ms,
torch.compile 576 ms (first call 254 s), TensorRT 353 ms (engine build 109 s + ONNX export 76 s), original bf16
741 ms and fp32 1412 ms. Peak reserved: kernels 2944, portable 3160, original bf16 10124 MiB.
On CUDA the eval BatchNorms are folded (VGG and refiner depthwise convs), the VGG runs channels-last and the
refiners' 1x1 convs run as GEMMs with the bias in the epilogue (-17 % vs the unfolded NCHW path). Since 2026-11-14
the kernels mode runs the refiner blocks' depthwise 5x5 conv + bias + ReLU as one `romav2` kernel (bit-identical to
cuDNN's three ops, 3.5x faster than cuDNN's depthwise conv alone): kernels 407 -> 354 ms, on par with TensorRT. TensorRT has no bf16 ConvTranspose: the export rewrites the DPT head's stride == kernel deconvolutions as a
1x1 conv + DepthToSpace. Untested for datacenter GPUs: a fused depthwise conv + bias + ReLU (cuDNN's
`cudnn_convolution_relu` made the whole call 1177 instead of 412 ms on sm_120 for these depthwise shapes).

Source: the RoMa v2 rows in `docs/data/speed.jsonl` and `docs/data/speed_compile.jsonl`.

**RTX 3090 (sm_86, GeForce, rented 2026-11-14), same pair and options.** Survey rows, golden pass
(`docs/data/speed/rtx-3090-24gb.jsonl`): kernels 298 ms (peak 1883 MiB allocated / 2340 reserved), portable 560 ms
(1965 / 2356). Lab numbers of the same session: original bf16 without its `fused_local_corr` extension 445 ms
(9863 / 12356 MiB); settings turbo 46 ms, fast 75 ms, base 110 ms; `matches(5000)` 0.45 ms; `estimate_pose` 4.3 ms
with kernels and 42 ms portable; the whole chain 302 ms. Stages of the kernels run: DINOv3 80, matcher 49, VGG 50,
refiners 45 / 41 / 33 ms. The GPU is busy the whole call, so nothing is left on the host side.

- **Fused depthwise 5x5 conv + bias + ReLU, measured.** An exact fused kernel (Triton prototype, output bit-identical)
  took 16 ms off the call (5.5 %). Shipped as the CUDA kernel `romav2_dw5_bias_relu_bf16` (2026-11-14, -13 % on the
  5060 Ti); not re-measured on the 3090.
- **`PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`** lowers peak reserved by 376 MiB at the same speed.
- **Rejected on this card:** `cudnn.benchmark` (no gain), cuDNN's conv + ReLU (3.2x slower, as on sm_120), TF32
  (5.6 ms for a changed output).
- **Not measured, estimates only:** RoPE and layer scale fused into the DINOv3 blocks (15 to 20 ms guessed), the fp32
  heads in bf16, `grid_sample` fused into the local correlation, bias and activation in the GEMM epilogue.

Source: the 2026-11-14 Marigold V2 RTX 3090 measurement folder (`roma_exp/`) on the Ubuntu box
(scripts and logs; `dwtriton.py` is the fused depthwise prototype).

## Point tracking at 480 × 854

The CoTracker3, TAPIR and TAPNext comparisons use 24 frames and 256 queries for every TensorRT engine.
Earlier timings for CoTracker3 Offline, TAPIR, BootsTAPIR, TAPNext and TAPNext++ used the export example
with eight frames and 16 queries. The spatial size alone cannot identify that difference. Check both
`frames` and `queries` when comparing runs.

For all six checkpoints, average Jaccard on the 30 fixed DAVIS clips changed by less than 0.02 percentage
points between portable FP16 and TensorRT. Individual predictions can differ substantially. On TAPNext++,
the largest shift for a point both engines marked visible was 364 px. For points labeled visible by DAVIS,
the largest shift was 9.26 px or less. Some points that both engines classified as
occluded also moved hundreds of pixels. See `numeric_check` in the timing rows for the per-engine statistics.

To score the exact plan used in a timing run, add `--save-engines plans` to `tools/speed_check.py run`.
Pass the file named after the timing row's `engine_sha256` to `tools/eval_tracking_trt.py`. Use a trusted
local plan and the same CUDA and TensorRT environment for both steps. Allow about an hour for the first
24-frame TAPNext build on an RTX 5060 Ti. The per-frame graph is expensive to export, but in a paired
trial it used 356 MiB less memory and ran in 251 ms versus 305 ms for a whole-clip graph.

### Track-On history in kernels mode

On SM120 with FP16 accumulation and the default 20 × 20 support grid and 72-frame
history, the decoder skips projections and MLPs for unfilled history slots. It keeps
each query's mask and pads the attention keys and values in their original positions.
Simply shortening the attention sequence changed the softmax reduction and moved
some predicted points. Small projection batches also changed rounding. Custom
history and grid sizes keep the original decoder.

| 24 frames, 256 queries, RTX 5060 Ti | Before (ms) | After (ms) | Before (MiB) | After (MiB) |
|---|---:|---:|---:|---:|
| Track-On2 | 819.0 | 633.3 | 907 | 872 |
| Track-On-R | 804.4 | 618.4 | 907 | 872 |

These measurements include the entire tracking call. Once the history fills, the
decoder returns to full-window attention, so longer clips save a smaller fraction.
Tracks and visibility matched bit for bit in 51 cases per model, including all 30
fixed DAVIS clips, delayed prompts, single frames and clips longer than the history.

### Track-On standalone TensorRT head

The fixed TensorRT stage predicts final offsets and visibility. Queries are
independent in this head, so a partially active set can be padded to the measured
656 points (256 prompts plus 400 support points) and trimmed on return. The
decoder selects patches and updates its recurrent state in portable PyTorch.
Full-call timings on the RTX 5060 Ti include all 24 frames at 480 × 854.

| Model | Portable ms / MiB | Kernels ms / MiB | Portable with TensorRT head ms / MiB |
|---|---:|---:|---:|
| Track-On2 | 1112.6 / 1030 | 633.3 / 872 | 1087.9 / 1122 |
| Track-On-R | 1105.0 / 1030 | 618.4 / 872 | 1090.7 / 1122 |

The head saved 14–25 ms over portable FP16 and added 92 MiB. Prefer kernels on
this GPU. Run `tools/trt_debug/track_on_head.py` with `build`, `check`, `time`,
`portable` and `davis` in separate processes using the same model and directory.

On 30 DAVIS clips with 40,287 comparisons per checkpoint, the head changed zero
visibility decisions for Track-On2 and one for Track-On-R. Maximum displacement
for points visible in both predictions was 0.27 px and 0.11 px respectively.
Earlier encoder trials moved some visible points by 315 px and 126 px despite
similar average Jaccard. Even replacing only the feature pyramid moved some
visible points by 32 px and 100 px. Neither upstream stage is used in these timings.

### Correlation windows in tracking and flow

A 9 × 9 search window contains nine distinct x and nine distinct y coordinates.
Normalize those 18 values before expanding them to 81 pairs. AllTracker keeps
the half-precision windows in their original layout and appends the motion
encoder's three zero channels before the concatenation. This avoids converting
the whole result to float32 and back. The two trackers matched every track and
visibility value on the 30 fixed DAVIS clips, the synthetic input and seven
shorter or differently sized sequences each.

For optical flow, splitting the axes costs more at small sizes. Eager CUDA calls
use it from 524,288 samples per level. The smaller RAFT Small and half-resolution
Spring trials at 384 × 1248 kept the original grid. Tracing and export also keep
the original grid. Across 20 flow checkpoints, 1080p portable call time dropped
by 0.9–3.6% in paired trials. All measured flows matched bit for bit at both
test sizes and on an additional 375 × 1242 image pair. NeuFlow V2 used FP32 for
this test because its FP16 path already gathers the four neighbours directly.

### AllTracker refinement windows

On the RTX 5060 Ti, TensorRT 11.4 runs the four refinement steps of each 16-frame
window. Portable PyTorch encodes frames, groups queries by their start frame, passes
state between windows, handles two-frame flow and samples the tracks. The numbers
below measure the full call on 24 frames at 480 × 854 with 256 queries.

| Model | Portable ms / MiB | Earlier kernels ms / MiB | Current kernels ms / MiB | Standalone TensorRT windows ms / MiB |
|---|---:|---:|---:|---:|
| AllTracker | 400.0 / 853 | 229.1 / 936 | 190.6 / 842 | 227.8 / 1658 |
| AllTracker Tiny | 339.0 / 841 | 224.9 / 898 | 186.4 / 841 | 168.1 / 1743 |

Kernels now save 37 ms over the TensorRT window on AllTracker. On Tiny the
TensorRT window saves 18 ms but uses 902 MiB more peak memory. TensorRT memory
includes resident engine allocations. Export and build took about 51–53 seconds.

Each engine changed 14 of 40,287 post-prompt visibility decisions on the 30 DAVIS
clips. Average Jaccard changed by less than 0.01 percentage points. The maximum
displacements for points both versions marked visible were 1.87 px for AllTracker
and 3.51 px for Tiny. Some labeled points both versions marked occluded moved
36.01 px and 57.59 px respectively.

Run `tools/trt_debug/alltracker_window.py` with the same model and directory for
the `build`, `portable`, `time` and `davis` steps. The engine is specific to the
checkpoint, fixed window and hardware. Keep the engine local and load only trusted
plans. The public tracker still accepts query groups dynamically.

## MatAnyone decoder

On the Linux RTX 5060 Ti with Torch 2.14.1+cu130, commit `784175efa` pools
the decoder features and logits separately before joining them. This avoids
expanding the full-resolution features to float32 at each recurrent step.

The public kernels benchmark at 1080 × 1920 took 459.369 ms for one masked
image, including the default first-frame refinement steps. Peak allocation
was 1,421 MiB and peak reserved memory was 1,564 MiB. To repeat the measurement,
run `python tools/speed_check.py run --only matanyone --sides lib --modes kernels --no-profile --check --out kernels.jsonl`.

A separate comparison against `6d07b3032` used six calls per version in
alternating groups with replay disabled. At 1080p the median went from
495.37 to 458.05 ms for one image and 1,218.14 to 1,150.78 ms for a ten-frame
clip. At 288 × 512 the image and clip medians changed by less than 1 ms.
The alpha, decoder logits and recurrent state matched exactly at those two
sizes, 337 × 595 and 720 × 1280.

## BEN2 decoder attention and RoMa v2 refinement

Linux SM120, RTX 5060 Ti 16 GB, PyTorch 2.14.1+cu130, commit `29c886db1`.
Reproduce the warmed synthetic medians with `python tools/speed_check.py run --only ben2 romav2 --sides lib --modes kernels --no-profile --check --out kernels.jsonl`.

| Model | Input | Kernels median (ms) | Peak allocated (MiB) | Peak reserved (MiB) |
| --- | --- | ---: | ---: | ---: |
| BEN2 | 1080 × 1920 | 54.224 | 693 | 1032 |
| RoMa v2 | 768 × 1024 pair | 327.194 | 1582 | 1696 |

BEN2 uses `attn128` for the decoder's single-head cross-attention on Linux SM120.
On the same machine, `52170bfc3` took 57.400 ms at 693 MiB allocated and
1030 MiB reserved. The kernel changes rounding. On DIS-VD (470 images) MAE
went from 0.04031347 to 0.04031350 and maximum F-beta from 0.899951 to 0.899952.
On AIM-500 the unknown-region MSE went from 0.03829059 to 0.03829073.
The largest per-pixel alpha difference across the two sets was 0.0213 on a 0–1 scale.
The other CUDA targets retain their previous attention implementation.

RoMa v2 keeps the original projection tile sizes and writes each tile directly
to its destination. It computes the original four confidence channels and carries
only overlap through refinement. In a separate alternating comparison on three
MegaDepth pairs, the default 800 and 1280 stages took 328.61 ms together with
the rest of the public call, down from 333.02 ms. Peak allocation with the three
pairs resident fell from 1657.49 to 1647.84 MiB. Warps and overlap were identical
across eight size combinations.

## Florence-2

On the RTX 5060 Ti with Linux, PyTorch 2.14.1+cu130, Transformers 5.19.0
and the native CUDA allocator, commit `3fe0291ba` replays the decoder
one token at a time. Beam search still runs in Transformers. The graph
keeps one shape and refreshes the source projections on every request.
Vision-only capture took longer over 15 calls and stays off by default.

| Default caption, 480 × 640 | Median (ms) | Peak allocated (MiB) |
| --- | ---: | ---: |
| Transformers FP32 | 129.45 | 1148 |
| Transformers FP16 | 98.99 | 656 |
| Portable FP16 | 99.52 | 662 |
| Kernels FP16 | 58.13 | 787 |

The input is synthetic CUDA RGB. Each call includes conversion, encoding,
three-beam generation and parsing. The reference produced 14 new tokens.
The median covers three rounds of five calls after warmup. In a separate
paired test, 15 consecutive calls including capture took 926–996 ms
with decoder replay and 1485–1495 ms without it.

The original is reproducible with `python tools/bench_florence2.py --dtype float16`
or `--dtype float32`. To reproduce both FastForks modes, set
`PYTORCH_CUDA_ALLOC_CONF=backend:native` with eight Torch threads and run
`python tools/speed_check.py run --only florence-2-base --sides lib --modes portable kernels --no-profile --out rows.jsonl`.

For a rendered table with a pre-encoded image, repeated three-beam
`<OCR_WITH_REGION>` generation took 1458–1460 ms with replay and
3627–3629 ms without it. This excludes image encoding. On a photograph
and the table, all 15 task prompts in greedy and three-beam modes matched
the original FP16 tokens and structured results. Output length, input
device and search settings affect timing. Use `cuda_graphs=False` at
load time to avoid retained decoder buffers.

## Table Transformer and DeepForest

On the RTX 5060 Ti with Linux and PyTorch 2.14.1+cu130, commit `ca321ecdb`
adds CUDA backends using shared convolution kernels. Table Transformer
also uses a GPU resize and measured graph replay. DeepForest runs eagerly.

| Detector | Portable (ms) | Kernels (ms) | Portable peak (MiB) | Kernels peak (MiB) |
| --- | ---: | ---: | ---: | ---: |
| tatr-detection | 2.867 | 1.739 | 109 | 99 |
| tatr-structure | 4.003 | 2.478 | 117 | 104 |
| tatr-structure-v1.1 | 3.993 | 2.482 | 117 | 104 |
| deepforest-bird | 21.726 | 9.752 | 224 | 174 |
| deepforest-tree | 22.217 | 10.199 | 224 | 174 |

The input is a synthetic 800 × 1344 image. Timings use the median of three
five-call rounds after warmup and memory is peak allocated. Replay depends
on the measured host configuration. Set `PYTORCH_CUDA_ALLOC_CONF=backend:native`
with the stock eight threads on this host. With expandable segments the
three Table Transformer kernels timings were 5.59, 5.83 and 5.84 ms.

The five original Mac files were unavailable. The pins now refer to
independent Linux CPU runs of the upstream implementations with one thread
(`tools/golden/table_transformer.py` and `tools/golden/deepforest.py`).
The file digests differ. Without the Mac files we cannot attribute that
difference to serialization or numerical changes. The test inputs, thresholds
and tolerances are unchanged. The new digests are in the two families'
`golden.toml` files.

The [reference dataset](https://huggingface.co/datasets/fastforks/reference-outputs/commit/72151147381a7183e3c95ef32f085292059821d0)
contains the three table references and DeepForest tree. The bird archive
includes a third-party drone photograph whose redistribution terms are
unclear. Rebuild that file locally with
`OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python tools/golden/deepforest.py deepforest-bird`
with `FASTFORKS_GOLDEN_PATH` set.

| Reference | Previous Mac SHA-256 |
| --- | --- |
| deepforest-bird@1 | `5d7f8f77b7db464517fc728b89a103bdca69b95032ac69688a5f82a60aa7855e` |
| deepforest-tree@1 | `ad4550cbc06f59a7f0a9e75a504d39ace9aae70c4c40543cda708cd89b52cb05` |
| tatr-detection@1 | `84228f25fc0974328befc32aca6b78657c0adbb5bc0a97447a0bd700f88d6e6b` |
| tatr-structure-v1.1@1 | `2f5afc532141523437896a278c28beb3d59773f52141177f4753e57824426232` |
| tatr-structure@1 | `c8407d4127d3fb51badb97b1f17f383cada1041e9239992f9dad33dded3c874a` |

## Sapiens2 surface normals

On Linux with Torch 2.14.1+cu130 and an RTX 5060 Ti, commit `e45e6c60b`
releases each previous decoder map before pixel shuffle. The kernels path
also adds the convolution bias while writing the final pixel layout.

| Variant | Input | Kernels median (ms) | Peak allocated (MiB) | Peak reserved (MiB) |
| --- | --- | ---: | ---: | ---: |
| sapiens2-normal-0.4b | 1024 × 768 | 78.707 | 1268 | 1460 |
| sapiens2-normal-0.4b | 2048 × 1536 | 79.757 | 1295 | 1520 |
| sapiens2-normal-1b | 1024 × 768 | 188.458 | 3339 | 3546 |
| sapiens2-normal-1b | 2048 × 1536 | 190.114 | 3366 | 3526 |

Reproduce the warmed synthetic benchmarks with
`python tools/speed_check.py run --only sapiens2-normal-0.4b sapiens2-normal-1b --sides lib --modes kernels --no-profile --check --out kernels.jsonl`.

In a separate paired comparison with `8e42f79d4` on three photos resized
to 2048 × 1536, peak allocation above the warmed baseline fell from 489 to
393 MiB in both modes and on both variants. Kernels latency fell from 81.84
to 80.03 ms on 0.4B and from 192.02 to 190.43 ms on 1B. These are averages
of two median timings per version, with five calls per baseline trial and
the last eight of 15 calls per updated trial. Outputs matched exactly.
Replay remains off by default here. It took longer over the first 15 calls
including capture.

## Lineart and Lineart Coarse

On Linux with Torch 2.14.1+cu130 and an RTX 5060 Ti, commit `e9e559bab`
uses CUDA for conversion to 8-bit levels and for area resizing when changing
the order of operations cannot change rounding. At 720 × 1280, half-level ties
can round differently, so the two variants keep the original area reduction.

| Variant | Input | Kernels median (ms) | Peak allocated (MiB) | Peak reserved (MiB) |
| --- | --- | ---: | ---: | ---: |
| Lineart | 1024 × 1024 | 5.245 | 94 | 146 |
| Lineart | 1080 × 1920 | 9.189 | 160 | 224 |
| Lineart Coarse | 1024 × 1024 | 5.288 | 94 | 146 |
| Lineart Coarse | 1080 × 1920 | 9.201 | 160 | 224 |

Reproduce the warmed synthetic benchmarks with
`python tools/speed_check.py run --only lineart lineart-coarse --sides lib --modes kernels --no-profile --check --out kernels.jsonl`.

A separate paired comparison against `434cfdeff` used three photos, two
15-call runs per version and the last eight calls of each run for warm latency.
At 1080 × 1920, Lineart went from 9.93 to 9.26 ms and Lineart Coarse from
9.94 to 9.26 ms. At 2160 × 3840 both saved about 1 ms. The outputs were
identical across the seven tested kernels-mode sizes. CUDA graph replay
remains off for these inputs because the first 15 calls took longer with capture.

## FILM frame interpolation

On a Linux RTX 5060 Ti with Torch 2.14.1+cu130, commit `964d88603` uses RAFT's
vectorized 2×2 average pooling for large channels-last feature maps. The decoder
packs warped RGB, flow and padding into short bands before writing the 16 adjacent
channels together. This avoids five passes over widely spaced addresses.
Neither change requires a new binary.

| Input | Kernels median (ms) | Peak allocated (MiB) | Peak reserved (MiB) |
| --- | ---: | ---: | ---: |
| 480 × 854 | 39.309 | 584 | 672 |
| 1080 × 1920 | 181.309 | 1961 | 2612 |

These are single-frame public calls with the synthetic benchmark pair. Run
`python tools/speed_check.py run --only film --sides lib --modes kernels --no-profile --check --out kernels.jsonl`
to repeat the three rounds of five timed calls at each size.

In a separate comparison against `139f1c0f2`, alternating the two versions
for 16 timed calls each, median 1080p latency fell from 196.39 to 182.16 ms.
Peak allocation above the loaded models and prepared inputs was 1,821 MiB
for both versions. The predicted frames matched exactly at five sizes and
three interpolation times. These measurements cover the RTX 5060 Ti only.

## MemFOF at 1080 × 1920

The KITTI and Sintel checkpoints double the height and width before computing flow. On an RTX 5060 Ti,
TensorRT 11.4 built a plan using the flattened correlation matrix but asked for 16,148 MiB just to create
its execution context. Keeping the original single-head matrix layout brought this down to 11,193 MiB.
Large fixed FP16 exports store the two correlation pyramids in FP16 and sample their four neighbours
with FP32 coordinates and interpolation. Eager inference and dynamic profiles keep the original behaviour.

| Checkpoint | Kernels ms | Kernels MiB | TensorRT ms | TensorRT MiB |
|---|---:|---:|---:|---:|
| memfof-kitti | 938.774 | 3309 | 961.022 | 11454 |
| memfof-sintel | 938.910 | 3309 | 960.275 | 11454 |

At this size kernels saves 21–22 ms and requires less than a third of the memory of TensorRT.
The resized KITTI protocol above gave high absolute endpoint error for both backends. On the KITTI
checkpoint, portable FP16 averaged 34.134 px and TensorRT 34.137 px. On the Sintel checkpoint the
corresponding means were 17.323 and 17.280 px. Use the separate native-resolution table for accuracy
on unscaled inputs.

On Linux SM120, the kernels runner splits the 32,400-key attention reduction into 15 products
and sums them in FP32. Processing 4,096 query rows at a time bounds the partial products to 60 MiB.
The recurrent updates reuse the same attention matrix. Recomputing it with SDPA used less memory
but took 1,878 ms in the KITTI checkpoint trial.

Compared with `a0130adb5`, latency dropped from 1,036.55 and 1,037.71 ms to 974.285 and 975.306 ms.
Both versions peaked at 3,822 MiB allocated and 4,096 MiB reserved. At 375 × 1242 the original
aggregation remains active. Across the 200 resized KITTI pairs, mean endpoint error increased by
0.00032 px for the KITTI checkpoint and 0.00264 px for Sintel. The largest single-pair change was
0.127 px on pair 63 for Sintel. To repeat the accuracy run, use `tools/eval_flow.py` with
`--refs memfof-kitti,memfof-sintel --modes kernels --resize 1080x1920` on both revisions.

The subsequent refinement change in `6ffeec1ea` packs context, local motion and global motion
once per update. Only the hidden state changes between blocks. Aggregation still sees the original
FP32 flow channels. Across the four checkpoints, 20 comparisons with the previous implementation
gave exactly equal flow tensors, including odd sizes and batches of two. Peak allocated memory
for KITTI and Sintel fell from 3,822 to 3,309 MiB and reserved memory from 4,096 to 3,496 MiB.
For Spring the median fell from 216.488 to 208.071 ms and peak allocation from 755 to 621 MiB.

## Omni-DC at 994 × 1482

On the RTX 5060 Ti, kernels latency fell from 319.16 ms (`f85ecf030`) to 245.86 ms (`c02da01bb`).
Peak allocated memory fell from 2,650 to 2,607 MiB and reserved memory from 4,066 to 4,052 MiB.
These measurements include the depth prompt, iterative solver and propagation.

PVT residual values reached 29 million in the test input, beyond the range of FP16. Keep that
stream in FP32 and convert only the attention and MLP branches after LayerNorm. In the first
two ResNet stages, cuDNN accumulates the fused convolution, bias, skip addition and ReLU in FP32.
The FP16-accumulating alternative took 232 ms in a trial, but its maximum depth change on iBims-1
was 37 cm, compared with 5 cm for the selected path. Recheck this tradeoff on full-rate devices.

The 164 NYUv2 and 100 iBims-1 images retained the same rounded AbsRel and delta1 scores.
To repeat the measurements on both revisions, run

```sh
python tools/speed_check.py run --only omni-dc --sides lib --modes kernels --no-profile --check --out kernels.jsonl
python tools/eval_prompt_depth.py --ref omni-dc --tiers kernels --out depth.jsonl
```

## MoGe 3 sparse refinement

Kernels mode on an RTX 5060 Ti, measured before (`fa292765f`) and after (`c9b3c74d0`) changing
the lifetime of the sparse pooling buffers and gathering upsampled features into a fresh buffer for the skip sum.

| Input | Latency before / after (ms) | Peak allocated before / after (MiB) | Peak reserved before / after (MiB) |
| --- | --- | --- | --- |
| 518 × 770 | 142.44 / 139.78 | 1,302 / 1,172 | 1,404 / 1,348 |
| 994 × 1482 | 140.30 / 137.80 | 1,313 / 1,183 | 1,430 / 1,374 |

These are synthetic inputs. Real scenes with more occupied voxels require more work. For example, before
the change ten Middlebury images resized to 994 × 1482 took 169 to 202 ms. With normals enabled, depth,
points, mask, intrinsics and normals matched their respective baselines exactly in portable and kernels mode
on those ten images, a synthetic input, 654 NYUv2 test images and 100 iBims-1 images.

To repeat the speed measurement on both revisions, run

```sh
python tools/speed_check.py run --only moge-3-vitl --sides lib --modes kernels --no-profile --check --out kernels.jsonl
```

## Shared MVSplat and DepthSplat window attention

Both models use the same shift for self-attention and cross-view attention within a block.
Grouping the input once lets the projections keep that layout and the neighbor lookup copy
whole windows. The shift mask follows the same neighbor order as the keys.

Kernels mode, eight views, RTX 5060 Ti. The before and after revisions are `aabc42d6c` and
`7b2e5ab7c`. With the benchmark's default expandable segments, peak allocation was unchanged.
Reserved memory depends on the allocator and the order in which it sees the allocations.

| Model | Input per view | Before / after (ms) | Allocated (MiB) | Reserved before / after (MiB) |
| --- | --- | --- | --- | --- |
| MVSplat | 512 × 640 | 110.67 / 107.60 | 1,169 | 1,428 / 1,430 |
| MVSplat | 336 × 518 | 81.49 / 79.15 | 905 | 1,008 / 1,108 |
| DepthSplat Small | 512 × 640 | 77.50 / 75.87 | 681 | 746 / 826 |
| DepthSplat Small | 336 × 518 | 58.44 / 56.79 | 541 | 666 / 586 |

In a separate eager comparison on 22 DTU scans, the depth, confidence, camera data and all
five Gaussian fields matched exactly. Each model ran on three reference views per scan with
two, four and eight views per call. The median two-view time fell from 31.19 to 28.03 ms for
MVSplat and from 30.37 to 27.22 ms for DepthSplat Small.

To repeat the eight-view benchmark on each revision, run

```sh
python tools/speed_check.py run --only mvsplat-re10k depthsplat-small-re10k --sides lib --modes kernels --no-profile --check --out kernels.jsonl
```

## Tiled cost maps for MVSplat and DepthSplat

At the default network size, many depth candidates sample the same source pixels.
The CUDA kernels runners can compute dot products once and bilinearly sample those
scalar values for each depth. They use 16 MiB blocks for at least four views and up to
4,096 feature pixels per view. Smaller view counts and larger feature maps retain the
fused warp. DepthSplat also retains the warp when FP32 matrix multiplication uses
reduced precision. Portable mode keeps the previous block dimensions and reduction order.

The table reports the eight-view benchmark above on the RTX 5060 Ti, comparing
`59c83c0f3` with `1b12a2b02`. Peak allocation stayed constant. The allocator reserved
4 to 12 MiB more.

| Model | Input per view | Before / after (ms) | Allocated (MiB) | Reserved before / after (MiB) |
| --- | --- | --- | --- | --- |
| MVSplat | 512 × 640 | 107.46 / 88.64 | 1,169 | 1,428 / 1,440 |
| MVSplat | 336 × 518 | 79.06 / 63.67 | 905 | 1,108 / 1,116 |
| DepthSplat Small | 512 × 640 | 75.83 / 71.62 | 681 | 826 / 836 |
| DepthSplat Small | 336 × 518 | 56.79 / 53.01 | 541 | 586 / 590 |

Interpolating dot products changes rounding. Across 22 DTU scans and three camera
selections per scan, the change in mean absolute depth error was below 0.0005 mm
for each model at four and eight views. Individual predicted depths moved by up to
16.83 mm for MVSplat and 3.48 mm for DepthSplat. All ten output tensors matched
exactly in 132 two-view kernels comparisons and 132 portable comparisons across
two, four and eight views.

A separate rendering check compared held-out image PSNR before and after the change.
It used the same PyTorch Gaussian renderer with each model's spherical harmonic degree
on 264 DTU pairs and 96 pairs from two RealEstate10K videos. The largest absolute
change was below 0.004 dB. This checks sensitivity to the optimization on those scenes.

## ReSplat point transformer

ReSplat now processes 8,192 points at a time through LayerNorm and both MLP projections.
The existing `vit_gemm` kernel applies the first bias and exact GELU in the projection.
The second projection rounds to FP16 before the residual addition. Folding the residual
into the second projection saved a little more time but changed the predicted Gaussians.

The RTX 5060 Ti results below compare `be71fdf88` to `33b7f85f1` with eight views in kernels
mode. Both peak allocated and peak reserved memory stayed unchanged.

| Model | Input per view | Before / after (ms) | Allocated (MiB) | Reserved (MiB) |
| --- | --- | --- | --- | --- |
| ReSplat Small | 512 × 640 | 332.54 / 303.19 | 1,180 | 1,310 |
| ReSplat Small | 480 × 640 | 296.57 / 270.30 | 1,089 | 1,210 |
| ReSplat Base | 512 × 640 | 1,213.85 / 1,074.39 | 4,369 | 5,014 |
| ReSplat Base | 480 × 640 | 1,114.73 / 987.15 | 4,068 | 4,594 |

All ten tensor outputs matched exactly across 34 paired calls. Each model ran on five
synthetic inputs with two to eight views, two RealEstate10K scenes and five DTU scans
with both four and eight views. To repeat the timings on each revision, run

```sh
python tools/speed_check.py run --only resplat-small-dl3dv resplat-base-re10k --sides lib --modes kernels --no-profile --check --out kernels.jsonl
```

## Linux desktop release verification, 2026-12-19

Checked 569 affected variants in kernels mode on an RTX 5060 Ti. The 27 updated libraries
include one additional CUDA 12.8 compatibility build for `fvm_conv`. All 196 replacement files
passed their size, SHA-256 and CUDA target checks. Each of the 119 Linux x86-64 shared objects
in the release requires at most glibc 2.34. The other GPU architectures were inspected with
`cuobjdump`. Timing and numerical checks here ran on sm_120 only.

The existing desktop replay profiles retain their workload and host restrictions with the new
kernel build IDs. We retested 18 inputs across ResNet-50, EfficientViT-B2, HGNetV2-B4,
DINOv2-S/14, DINOv3-S/16 and D-FINE-S. Both execution orders matched eager output across
changing images and a second stream. This sample does not remeasure every profile.

The previous Mac-generated NLF-L and BioCLIP vision reference files were unavailable locally
and from the reference dataset. The replacement files were reproduced byte for byte in two
independent Linux CPU runs using the original implementations, the existing inputs and the
versions in each family's `golden.toml`. CUDA portable and kernels passed with unchanged
tolerances. The old hashes differ and a numerical comparison to the missing files was
impossible. These three fixtures remain local. Reproduce them with `tools/golden/nlf.py`
and `tools/golden/timm_features.py`.

| Reference | Previous SHA-256 | Reproduced Linux SHA-256 |
| --- | --- | --- |
| `bioclip-2@1` | `7b23fdcd35d84f5811ee741b2c085e91b5013a66794a9e16107c738682b3a37b` | `6ed2969f21de7f8e4f7fad03c9c57d15a7ea3a3797693d36fae9f48ef000cd75` |
| `bioclip@1` | `4cec3e742636ecba53f1685fe5b39c0a36780ecb1838de3c8a2047a8ef362617` | `6b2e9839f1597f0aebb45cc4b03fae2e8aa067ee665e0b26dd92e2c096b70750` |
| `nlf-l@1` | `ea3fe0d9c07b69b5dd56d61b9ecdc37382d6f73359c5e8f7c513159cd626021a` | `caaa752416557129f93956164db8e2e97b89f01dbd73cc72e5999bb25258df33` |
