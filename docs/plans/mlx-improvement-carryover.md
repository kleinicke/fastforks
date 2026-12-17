# MLX improvements and where they carry over

One row per trick found while tuning a hand port. "Applied" is where it is in; "Candidates" is what is still to try
(a carry-over is worth trying even where the net is already faster than the graph). Measure with an in-process
interleaved hand/graph bench (min of N), not `mlx_core_ab.py quick`, which drifts by 15 %+.

| # | Improvement | Found on | Gain | Applied | Candidates / status |
|---|-------------|----------|------|---------|---------------------|
| 1 | Read weights at use in strip kernels instead of copying them into per-thread register arrays (large arrays spill) | segnext strips | 6-7x kernel, nets 0.78-0.88x | segnext | Checked all other Metal kernels: remaining per-thread arrays are 4-16 floats (blend weights, ransac solvers), too small to spill. Only recheck a kernel if a new one copies a big weight tensor. |
| 2 | Narrow layer norm through the shared `row_layer_norm` (`ops.auto_layer_norm`: rows <= `ROW_LN_MAX`, C not a multiple of 256, dtype matches) instead of `mx.fast.layer_norm` | segformer | b0 fp16 1.24x -> 0.96x | segformer, 86 hand-port `mlx_net.py` files, libnet `_norm` | davit_tiny fp16 1.13x -> 1.01x, davit_small 0.96x, clipseg 0.99x -> 0.75x, prompt-depth-s ~4 % |
| 3 | Same fix in `libnet.mlx_cnn._norm` (default path) | davit | see #2 | davit, swin, tinyvit, convnext, efficientformer, all libnet users | efficientformer_l1 0.88x, convnext_tiny 0.94x after |
| 4 | fp32 islands only where proven needed (channel-attention k^T v in fp32) | davit | correctness | davit | fp16 matmul tried: no speedup (kept fp32) |
| 5 | Gather by flat per-pixel index (`mx.take` on `[b h w, C]`) instead of `take_along_axis`, which broadcasts an int32 index over every channel (a copy as big as the features, per tap and plane) | cas-gwcnet-gc | volume transient several GB at 994x1482 | cas_gwcnet | Any hand port that warps features with `take_along_axis` over a channel axis (grep). |
| 6 | Big pair / volume: run stage by stage (`mx.eval` per hypothesis plane, per stage, per strip of a big im2col conv, per slab of a transposed 3-D conv), compile only the 3-D aggregation | cas-gwcnet-gc | fp16 994x1482 peak 6550 -> 3500 MB, 0.92x time vs graph | cas_gwcnet (above 1 M pixels) | Other stereo ports with a lazy whole-forward `mx.compile` and big volumes: igev, raft-stereo, c-fast-foundationstereo, defom, loma. `mlx_graph.EAGER_STRIPS` + `mlx_stereo._by_rows` are the shared hooks. |
| 7 | Exact halo in `_conv_transpose3d_phases` slabs (1 row for k3 s2 p1, was 2): a slab computed 5 input rows to keep 1 | shared | transposed-conv transient 3.0 -> 1.4 GB | FoundationStereo family, cas_gwcnet | bit-identical |
| 8 | Run the lw-detr projector in the run dtype (output cast to float32 only after it) instead of fp32 on cast features | lw-detr-large | fp16 800x1344 peak 582 -> 361 MB, 0.83x | lwdetr | Other detectors whose neck/projector is forced to fp32 for no proven reason. |
| 9 | `mx.eval` the normalised pixels (and each blur axis pass) before the towers start | owlv2 | transient 389 -> 190 MB (b16) | owlv2 | Any net whose big pre-processing graph stays lazy into the backbone. |
| 10 | Bounded async queue in the encoder (`async_eval(t)`, then `mx.eval(prev)`) and staged radial head (`mx.eval` per up-stage / rcu) | unik3d | fp16 994x1482 transient 1680 -> 488 MB, 0.97x | unik3d | Other big ViT + conv-head nets that queue every block. |
| 11 | Banded im2col convs: a conv whose im2col matrix exceeds a bound runs in output-row bands (halo, eval per band) | mmseg (pspnet, deeplabv3), dav2 head | pspnet-r101 fp16 916 -> 472 MB; any2full-l 835 -> 443 MB (+3 % time) | mmseg, shared dav2 head (eager use only) | Nets with dense fallback convs at full resolution; not inside `mx.compile`. |
| 12 | Staged head: `sync` hook in the shared Depth Anything head, `mx.eval` after trunk, each branch and fuse stage, out1, resize | any2full-l | fp16 994x1482 transient 1343 -> 443 MB, ~1.05x | any2full | Depth Anything V2 / Video / BridgeDepth users of the shared head (default `sync` is a no-op, so unchanged); try passing `sync=mx.eval` when not compiled. |
| 13 | Eval each wide head convolution on its own instead of all queued in one evaluation (im2col transients add up) | raft-stereo | fp32 994x1482 call peak 2982 -> 1958 MB, 0.98x | raft_stereo context heads | Any hand port ending in several wide 3x3 heads under one `mx.eval`. |
| 14 | Eval a big float32 VGG map per stage and band its full-resolution 3x3 convs (im2col bound 256 MB) | loma (shared dedode) | b128 fp32 768x1024 call peak 2855 -> 1778 MB, 0.89x | dedode `_Vgg` / `_Conv3` (eager only) | DeDoDe, DaD, romav2 users of the shared VGG. |
| 15 | One compiled iteration is one evaluation and keeps all its transients: compile it in parts and `async_eval` each, waiting only for the part before (`mlx_stereo._queue`); run the context encoder before the volume exists | igev-stereo | 1024x1504 MLX peak fp32 3851 -> 3142, fp16 2114 -> 1616 MB; warm 0 to +0.8 %; same fused kernel libraries (gputrace names); bit-identical | `igev_blocks.mlx_stereo.MlxIgevUpdate` (IGEV-Stereo, GREAT-IGEV: fp32 3859 -> 3224-3301, fp16 2118 -> 1648-1671; 480x640 fp32 +49 MB) | Selective-IGEV (loop holds the peak): parts tried and not enabled, see "Tried and rejected". IGEV++: the geometry stage held it; the medium / large volume merges now run before the hourglasses and the full volume is dropped after the small range (2026-12-05); its update in parts not enabled (see "Tried and rejected"). MoCha: not measured stage by stage (own loop, already context first). Monster family: applied (2026-12-05): MonSter's head and mixed update queued in parts, RT-MonSter++'s stages queued below 600k pixels. |
| 16 | MLX's implicit GEMM is slow at some output widths: a float16 128 -> 96 channel 3x3 convolution takes 14.8 ms at 256x376, as 64 + 32 channels 8.1 ms, bit-identical (`mlx_blocks.split_conv`) | igev-plusplus | float16 call -9 to -14 % (four such convs per update) | IGEV++ | IGEV-Stereo, Selective and GREAT have 64 there. 127 channels (the motion encoder's last conv) is faster alone as 64 + 64 but slower in the call (fp32 +38 %), left. float32 96: no gain. Other nets with a float16 3x3 of 96 outputs from 128 inputs in a loop: measure in the whole call. |

## Checked, no action (in-process interleaved, hand/graph min)

prompt-depth-s fp16 1.01, loma-b64 fp32 0.86, recover-cx fp16 0.99, c-fast-foundationstereo fp16 ~0.97, rf-detr-m 1.00,
deit-base fp32 0.98, tiny_vit 0.96, realesrgan-anime 0.84, swin2sr-x2 0.74, swinir-m-x2 0.74, deeplabv3plus fp16 0.91.
shvit-s4 fp16 1.04: GroupNorm1 in fp32 on tiny maps, noise-level, accepted.

## Still to do

heavier-peak group left (
mobile-sam fp32, efficientvit-sam, rtmw-l, raft-stereo, retinaface, loma-b128; any2full-l still 443 vs graph 231 MB); siglip2 (features task); defom, da3.

## Tried and rejected

- SegFormer-b0 fp32, what set the peak (2026-12-05, M1 Pro, 512x512 net input): with a wait after every step the net
  peaked at 60 MiB (107 at a 1024x2048 image; a stage-1 block), unwaited at 99-108 (180-202): the one step in flight
  and the next were two whole high-resolution blocks. Applied (CHANGELOG): the blocks of the first two stages as two
  compiled functions, attention and Mix-FFN, with a `_step` between (`PARTS_STAGES = 2`); same fused and custom kernel
  names (gputrace, 11 and 11). Net alone 74-85 MiB, 0.92x time. Rejected: a lower `SYNC_BYTES` (1024x2048 fp32 net
  125-152 MiB, but 4-11 % more net time). The `logits=True` call peak is the full-resolution logits (1.5 GiB at
  1024x2048), unchanged.
- igev-stereo fp32 994x1482, what holds the peak (2026-12-05, M1 Pro): one evaluation keeps all its transients, and the
  compiled iteration was one evaluation, so the Winograd temporaries of the 1/4 GRU's two wide 3x3 convs (384 -> 256,
  384 -> 128 channels), the motion encoder and the disparity head were alive together (3.8 GB); the context encoder,
  run after the volume and lookups existed, was 3.6 GB. Fixed by row 15 (still above the graph's 2005 MB). Rejected on the way (fp32 peak, warm time):
  an uncompiled iteration with banded GRU convs 2488 MB, 1.38x; `MLX_MAX_OPS_PER_BUFFER=1` 3.2 GB, 1.16x; waiting
  (`mx.eval`) between 3 or 4 parts 2.2-3.0 GB, 1.28x and worse; splitting only the first GRU convs off 2.7 GB, 1.12x.
- Not enabled (trade-off): more evaluation points in the context stage lower the fp32 call peak from 3142 towards the
  loop's 2817 MB, about +30-40 ms (+0.8 %) for each point.
- Selective-IGEV update in queued parts (row 15; 2026-12-05, M1 Pro, `selective-igev-sceneflow`, 1024x1504 pair,
  variants interleaved in one process, outputs bit-identical, warm median against the single compiled iteration). Not
  enabled: no split stayed within 1 % in float32. float32 (peak 4116 MB): 3298-3742 MB at +2.1 to +4.3 % (separate
  small / gates / hidden parts 3298 at +2.1 and +4.0 %; small GRU evaluated without a wait 3524 at +2.3 and +2.6 %;
  both gates then both hidden parts 3594 at +2.7 and +4.3 %); the disparity step apart from the coarse GRUs 3123 at
  +7 %; waiting for the part two back +9 % (3604 MB). float16 (2257 MB): 1864-2001 MB at +0.8 to +2.9 %, 1720 MB at
  +7 %. 480x640 (12 rounds): float32 1987 -> 1560 MB at 0.99-1.00x, float16 1040 -> 814 MB at +1.6 %. The context
  encoder first alone is free (0.999x) and leaves the peak, which the loop holds.
- IGEV++ update in queued parts (`MlxIgevUpdate`, context first), on top of the geometry change (2026-12-05, M1 Pro,
  `igev-plusplus-sceneflow`, 1024x1504, interleaved): peak float32 4336 -> 3615 MB and float16 2615 -> 2398,
  separate processes 480x640 1980 -> 1513 and 1198 -> 764; bit-identical, same fused kernel names. Not enabled: warm
  median +2.4 % float32 and +2.6 % float16 against the original. The code is the subclass change alone: move the
  selective weights from the constants to the lookups and override `_fine`.
- MonSter family, what holds the peak (2026-12-05, M1 Pro, `monster-mix-all`, original code, MiB per stage at 1024x1504
  float16 / float32: DINO 1798 / 3525, right features + monocular head 3451 / 6601, left features 2829 / 5658, volume
  2152 / 4108, loop 3370 / 6367, up-sampling + REMP 3118 / 5864). Applied: head queued stage by stage (unbanded: the
  banded head differs by up to 2e-2 px and costs 3.2 %), mixed update in two queued parts, wait after the loop (the
  last part was still in flight under the up-sampling: 2014 -> 1709 MiB at 480x640 float16, free). The two parts
  raise 736x960 a little (without them float16 2287, float32 4402 MiB) and help 480x640 float16 (1971 -> 1748) and
  1024x1504 float16 (3307 -> 2996, 0.97x). What is left is mostly the DINO trunk (1798 / 3525 MiB at 1024x1504, 3137
  at 480x640 float32) and the update loop.
- Not enabled for MonSter (trade-off): float32 480x640 with the queued head and split update 3755 -> 3351 MiB at +1.8 %
  (hence the 600k-pixel floor; with the monocular map evaluated first 3137, the DINO floor, at +2.7 %); `mx.eval`
  instead of the queue in the head, or after each split update, 1690 MiB (float16 480x640) at +1.3-1.4 %.
- RT-MonSter++ (same day): below the sync thresholds the whole network up to the 1/4 lookups was one evaluation.
  Waiting at every stage for all sizes: float16 480x640 524 -> 297 MiB at +9 %, float32 855 -> 448 at +10 %,
  float16 1024x1504 1286 -> 1241 at +6 %. Queueing float16 1024x1504 raises the peak (1286 -> 1503), so it stays one
  evaluation between 600k and 3M pixels.

## Left as measured exceptions (2026-11-30)

All are within 1.1-1.3x of the graph's peak with the hand port equal or faster in time, or tiny in absolute terms:
mobile-sam fp32 (348 vs 284 MB; the convolutional stage's 336 MB compiled is the floor), efficientvit-sam fp32
(0.81x time, peak 2375 MB at 1024^2 after the per-block change), igev-stereo fp32 (above, still over the graph's), igev-plusplus fp32
(4170 vs 3729 MB, 0.89-0.93x), defom (1.03 fp16 / 1.07 fp32 time at 994x1482: banded uncompiled iteration), c-fast-foundationstereo.
Fixed or checked since: segformer-b0 fp32 (below, 2026-12-05), loma fp32 (row 14), disk-lightglue fp16 (re-measured 0.40x time, peak 826 vs graph 974 MB: the
survey row was drift), totalsegmentator-total-3mm (256 MB cache: first call 2.9 -> 0.5 s, warm 492 vs MPS 522 ms; its
route in `apple_mlx.json` is only updated by the next survey).

## Kernels mode

`mode="kernels"` only changes conv-heavy CNN ports (Winograd 3x3, depthwise and pool Metal kernels). Transformer
hand ports ignore it, so kernels equals portable there and any survey difference is drift (15 %+). Judge kernels
vs portable only with `km.py`-style interleaved runs; keep kernels only where it wins on a conv-heavy net.

## MLX slower than MPS, hand port at parity with the graph (2026-11-30 audit)

Rows where the survey has MLX portable more than 3 % slower than MPS, checked against the A/B tables:
realesrgan x2/x4/anime fp16 and fp32 (hand 0.92-1.00x graph; fp16 `kernels` mode ties MPS: x4plus 2047 vs 2066 ms, peak
2337 vs 2466 MB; fp32 conv is the floor: 5184 vs 3022 ms), realplksr-nomoswebphoto-x4 (already stepwise with Winograd and
row GEMMs; 0.9x the graph), span-x2 (kernels fp16 63 vs MPS 74 ms). These nets are conv-bound, so the gap to MPS is the
Metal conv implementation, not the port; they stay MPS-routed (`apple_mlx.json` has no entry) until a survey shows a
5 % gain. No change made.

## fp16 pass (2026-11-30, in-process interleaved, 994x1482)

- siglip2 big ViTs (weights >= 512 MB): compiled whole forward (`COMPILED_MIN_WEIGHTS`), g16-384 154 -> 151 ms with a lower peak.
- defom fp16: the per-step sync starts at `SYNC_PIXELS_FP16` (3 M pixels) instead of 600 k: 9.7 -> 7.9 s, peak 4361 -> 3709 MB.
- fast-foundationstereo / c-fast fp16: `STRIP_MB` 256 -> 64 in the hourglass head and patch strips: peak 2162 -> 1497 MB
  (graph 1833), 2551 -> 2469 ms (graph 2634). Smaller strips (32) gain nothing more.
- mvsanywhere fp16: 441 vs graph 470 ms, peak 866 vs 767 MB. The peak is the antialias resize of all views in `_prepare`
  (a per-view eval or an eval of the encoder's tail did not lower it); accepted: far below its fp32 row (1854 MB).
- cas-gwcnet-gc-sceneflow fp16: 2882 vs graph 3278 ms (0.88x), peak 3424 vs 2651 MB, below the MPS row's 8420 MB; MPS is 2731 ms,
  so the route stays on MPS until a survey shows a gain.
- Re-measured fp16 hand vs graph (in-process, interleaved, hand first): dfine-l 48 vs 55 ms (peak 249 vs 274 MB), rf-detr-l 45.6 vs 45.1
  (177 vs 190), rtdetrv2-l 55 vs 64 (270 vs 259), rtmo-l 55 vs 67 (401 vs 414), gmflow-scale2-sintel equal (3290 ms, 1998 MB),
  romav2 equal (3400 ms, 2675 MB), aliked-flexglue 729 vs 1090 ms (815 vs 1038), omni-dc 1950 vs 3250-3340 (2957 vs 3657),
  cotracker3-online 1221 vs 1459 (340 vs 492), resplat-small 1608 vs 2095 (996 vs 1079). All at or ahead of the graph; no change.
- Kernels vs portable (fp16, interleaved): mvsplat-re10k equal (501 ms), teed equal, segformer-b5 equal (243 ms),
  foundationstereo-vit-s equal (15.03 s): the survey gaps were drift. hrnet-w48-fcn kernels 165 vs portable 195 ms but
  peak 519 vs 301 MB; portable stays the default, kernels is a speed option.
- rf-detr-keypoint-preview fp16 1080x1920: hand 61.8 ms / 260 MB vs graph 64.8 ms / 229 MB (faster, slightly heavier).
- nnU-Net family fp16 at 200x200, hand vs graph: nninteractive 1.86 s / 2452 MB vs 3.54 s / 4300 MB; nnfoundation-cnn
  2.16 s / 2252 MB vs 3.2-3.5 s / 5017 MB; totalsegmentator-total-3mm 500 ms / 2058 MB vs 800 ms / 3783 MB.
  All ahead of the graph in time and peak. Nothing left to re-check in the fp16 pass.
- Targeted re-survey (2026-12-01, MLX device, 9 refs: the fp16-pass changes; a full re-survey was skipped as too long): routes
  regenerated with `tools/gen_auto_mode.py`. fast-foundationstereo now auto-routes to MLX fp16; siglip2-g16-256 and
  siglip2-so400m14-224 lose their MLX route (MPS is not beaten by 5 % with the cold first call). Stale MLX cache pruned
  (146 files, 36.9 GB). CUDA box: reachable (RTX 5060 Ti) but at 99 % disk and nothing CUDA-side changed (MLX-only files), so no run.
- First-call cost (2026-12-01, deim-s-coco 800x1344): the hand port's first call is ~0.1 s when Metal's OS shader cache is
  warm (any input shape, any process), 1-9 s when it is not (cProfile: ~0 s Python tracing, all inside the compiled call).
  The graph translation (`FASTFORKS_MLX_GRAPH=1`) is 3.1-3.5 s even warm. The survey's `first_call_s` therefore measures
  the machine's shader-cache state: re-running 24 unrouted refs twice (warm cache expected) still recorded 6-9 s for deim-s
  (the cache is evicted between models), so only siglip2-so400m14-224 gained a route. The cold rule in `gen_auto_mode.py`
  (`COLD_MPS_COLD`, `COLD_MPS_WARM`) blocks ~20 refs where MLX is 10-70 % faster warm (deim-*, parseq, lingbot-depth, resplat-small,
  mm-grounding-dino, omni-dc, gfpgan, rmbg, pidinet, prompt-depth-s...). Open: why the cache is evicted, and whether to relax the rule.
  Also: `import torch` still happens at load for families whose `model.py` imports it at top level (dfine): ~0.5 s of the load.
- First-call cost, diagnosis (2026-12-05, M1 Pro, MLX 0.32.4): the slow calls are `mx.compile`'s fused elementwise
  kernels, built from source (`Compiled::eval_gpu` -> `newLibraryWithSource`, about 0.25 s per library of a few ops;
  the process waits). The same model run again and again stays fast; after other fused libraries were added the OS had
  often dropped them (see "Source libraries lost from the Metal cache" below), while custom `metal_kernel` sources and
  metallib pipelines stayed fast. Weight reads and imports
  cost the same cold and warm. Fresh process cold / repeated: gwcnet-gc 6.5-9 / 0.8 s, s2m2-s 7 / 0.9 s, inspyrenet
  5-7 / 1.3 s. `mx.disable_compile()` removes it (0.9-1.35 s cold) but costs warm time (+4% gwcnet, +15% inspyrenet,
  +42% s2m2) and peak (s2m2, inspyrenet +26-35%), so the lever is fewer distinct sources: Python floats and size-1
  arrays from outside the trace are written into the source (one library per value); shapes and larger captured arrays
  are not. Open: count the distinct libraries per model and find other per-block constants (HGNetV2 and PP-OCRv5 affine
  blocks are done).
- Follow-up (same day): fixed the concatenation volume (`x >= i` per disparity: 48 libraries in gwcnet-gc; psmnet and
  cfnet share it), InSPyReNet's size-1 attention gains and thresholds, and BiRefNet's per-level size ratios and mean
  factor. Never-built first call, float16: gwcnet-gc 11.3 -> 0.6 s, inspyrenet 6.6 -> 1.7 s, birefnet-lite 2.7 -> 1.4 s.
  To measure, add one random constant per process (module level, not per trace) to the affected expression in both
  versions. Detector used: `mx.export_function` of every compiled function, counting distinct size-1 constants per
  primitive; a sweep of one ref per family (image, stereo and flow inputs) showed no other large per-block set: the
  rest looked like constants of the algorithm (GELU coefficients, fixed scales). s2m2-s has few constants (about 28),
  so its cold time is the number of distinct fused kernels itself. Pose, tracking, multiview and prompt-input models: swept in the next bullet.
- Sweep of the rest (same day, one ref per family, fp16). Never-built first call, float16, M1 Pro, in seconds; all
  outputs bit-identical in float16 and float32, warm time and MLX peak unchanged unless noted. alltracker-tiny 9.2 ->
  7.4, cotracker3-online 8.3 -> 4.9, locotrack-s 7.7 -> 7.1, rtmpose-t 4.9 -> 3.9, rtmdet-nano-person 4.0 -> 2.5,
  mvsplat 5.7 -> 4.2, u2netp 2.7 -> 1.4, hed 2.3 -> 1.0, drct-x4 4.7 -> 3.7, codeformer 9.3 -> 7.4, ben2 7.7 -> 5.0,
  convnextv2-base 2.2 -> 1.4, focalnet-tiny 2.2 -> 1.4, shvit-s1 3.3 -> 2.4, efficientformer-l1 3.4 -> 2.8, s2m2-s
  15.0 -> 14.0, cas-gwcnet-c 9.7 -> 8.2, raft-stereo 6.4 -> 5.7, dlnr 4.2 -> 3.5, psmnet 4.2 -> 3.3, ema-vfi-small-t
  4.7 -> 3.8 (peak +2 MiB), cfnet 9.3 -> 8.3, pidinet 3.0 -> 2.3, igev-stereo 5.6 -> 4.9, igev++ 6.4 -> 5.7,
  great-igev 7.6 -> 7.0, defom 51 -> 50 libraries (time within noise), monster and monster++ 9.2 -> 8.1,
  rt-monster++ 13.5 -> 12.2, nmrf 9.0 -> 7.3 (peak within 1.7 MiB), bridgedepth 10.9 -> 9.2 (same), aanet 6.9 -> 5.7
  (peak +0.3 MiB), las2-s 4.9 -> 4.2.
  - The recurring sources: `mx.mean` over a level-dependent size (use `_core.mlx.fixed_mean`), a per-level Python
    scale or offset (use `mx.full(shape, value)` or an index array), a learned one-channel bias (a size-1 array).
  - Nothing worth fixing: hrnet-w32, mediapipe face and hand, retinaface, rf-detr-keypoint, sam-3d-body,
    sapiens2-pose, vitpose-plus-small, yunet, tapir, tapnext, depthsplat, resplat, patchmatchnet, triposr, pi3,
    mvsanywhere, mapanything-apache, anysplat, vggt-1b, clipseg, edgetam, efficientvit-sam, mobile-sam, sam-vit-b,
    sam2.1-tiny, sam-hq-vit-b, grounding-dino-tiny, owlv2, nninteractive, matanyone (no duplicate sources). Small and
    left: nlf-l (2 of 22), rtmo-t (1 of 13), s2m2's remaining constant pairs.
  - Not swept then: lingbot-map, depthfm, lotus, marigold, megaflow, seedvr2, stablenormal, vggt-omega (next
    bullet); totalsegmentator-v3-total-small-3mm failed in the sweep script (followed up below). CodeFormer takes
    only the aligned 512x512 crop, so only the batch size changes shapes: no new-size cost (M1 Pro, first call at
    another batch size minus warm at it: fp16 B=2 +1, back to 1 -7, B=4 +5 ms; fp32 +3, -1, +7 ms; first call after
    load 434 vs 192 ms warm fp16, 406 vs 333 fp32). CUDA was not run.
- Second sweep (2026-12-05, M1 Pro, float16): the SD2 networks (marigold, marigold normals, lotus, depthfm,
  stablenormal) built a group-norm library per channel width and epsilon; fixed in `shared/sd2/mlx_net.py` (never-built
  first call 7.8-8.3 -> 3.4-4.0 s, CHANGELOG). Nothing worth fixing (no duplicate sources beyond two custom gathers):
  megaflow (27 libraries), lingbot-depth (7), lingbot-map (26), vggt-1b (24, one more at the second size tried,
  0.24 s), vggt-omega-1b-512 (21), seedvr2-3b (4 at load, 4 at the first call; 7b not run). None imported torch. Their
  load times (0.9-3 s) are reading the cached weights from the external disk: 0.1-0.2 s with the file in the page cache
  (megaflow, vggt-omega, lingbot-map, lingbot-depth, marigold, stablenormal).
- Open after the 2026-12-04/05 run (new-size delay, cold start; M1 Pro):
  - flowformer-small (fp16): the first size large enough for MLX Winograd costs extra;
    `half_wino_f32=mf.UNFUSED_CASTS` removes it for about 1 % slower warm calls (not enabled). Re-measured 2026-12-06
    (new process per sequence, uint8 NumPy pair, fp16, 20 or so sizes from 128x192 to 1000x1000, M1 Pro loaded by other
    jobs): first call at a new size over its warm best is 0-86 ms (typically 5-40; first call of a process 60-190, the
    Metal device and kernel loads), no size-dependent stall left. One single 480x640 first call took 1349 against 636 ms
    warm in the very first run of the session and never again (3 repeats 641-724, a lone 480x640 process 735 / 659):
    a one-time system shader-cache miss. `UNFUSED_CASTS` gave outputs `np.array_equal` at 320x448 to 1080x1440, warm
    within noise, but nothing left to remove; one run of it showed MLX peak 1222 against 1032 MiB at 1080x1440 (a
    repeat 1032). Not enabled; no change. FlowSeek has it since
    2026-12-05 (maintainer's choice): peak +2 % at 720x960, +7 % at 1080x1440; unfusing only one side saves little.
  - raft-stereo (fp16): 20-55 ms on a new or revisited size is MLX buffer re-allocation; a 6000 MB cache limit helps
    but keeps about 2.2 instead of 1.5 GB.
  - big-lama (2026-12-05): matrix products now cover power-of-two sides and up to features 288 x 480 / area 74000
    (`_by_matrices`). Larger images (above about 2300 px high, 3840 px wide or 4.7 MP) still build MLX FFT
    pipelines: there the matrices cost warm time (features 256 x 384 +2 %, 500 x 75 +7 %). The decoder (ConvT
    upsampling) holds the peak memory, not the Fourier units.
  - Torch still imported on MLX: nninteractive only (nnfoundation 2026-12-05 and totalsegmentator v2 refs 2026-12-06 no longer do). The
    splat families (mvsplat, depthsplat, resplat, anysplat), triposr, mapanything and matanyone no longer do (2026-12-05).
  - CUDA was not run for any of the run's changes.
- Cold start outside Metal compilation (2026-12-05, M1 Pro, new process, warm conversion and shader caches, compiled
  bytecode, NumPy outputs; nine small refs: dav2-s, rtdetrv2-s, yolox-s, segformer-b0, u2netp, dinov2-s, rtmpose-t,
  span-x4, xfeat): 0.27-0.31 s to the first result. Interpreter 20 ms, numpy 30, `import fastforks` 28, task 11-19
  (matching 41), `mlx.core` 43, load 15-24, first call 106-155 (warm 4-56). Done (CHANGELOG): `load` parses one card
  file, `urllib.request` and Pillow are lazy (11-24 ms; xfeat 0). No repeated weight or source hashing showed in the
  load profiles, and none of the nine imports torch. Not changed:
  - first call over warm (about 95-120 ms): the first `mx.eval` starts the Metal device (about 38 ms) and each cached
    custom kernel pipeline is loaded then (about 33 ms for the first).
  - default torch outputs add about 0.5 s (importing torch for the result tensors): 0.78-0.85 s in total.
  - a first run after source changes converts the weights again (0.75-1 s load, torch imported).
- Cold start follow-up (2026-12-05, M1 Pro, MLX 0.32.4, same nine refs; CHANGELOG):
  - Done: `runtime.warm_device()` evaluates one addition on a thread during the first MLX load: 14-36 ms less to the
    first result (medians of 9). `colmap` imports the stereo geometry at use (xfeat load 112 -> 88 ms).
  - Not enabled: also warming the second one-off, about 37 ms at the first matrix product (the first custom kernel
    pays about 35 ms too, and after a matrix product under 1 ms). Adding a 16 x 16 product to the thread: it ran
    60-87 ms, past the end of most loads, and totals were equal or up to 6 ms worse than with the addition alone
    (medians of 7). It could pay off where loads are long.
  - `mx.clear_streams()` on a second thread breaks other threads' `new_thread_unsafe_stream` streams in MLX 0.32.4
    ("There is no Stream(gpu, 2) in current thread"): never call it from a helper thread.
  - Stress, no crash and no changed output: 20 s each of new warm-up threads in a loop (about 5000-15000 per run)
    beside repeated calls (rtdetrv2-s, span-x4, xfeat, rtmpose-t, dav2-s) and repeated loads (rtdetrv2-s, span-x4,
    xfeat).
  - Seen on the way, the same with and without the thread: calling a loaded MLX model in a forked child segfaults
    (since refused with an error, see "Process edges"); a first `fastforks.load` inside an `atexit` handler raised
    (fixed, see there).
  - Not run: other Mac generations, MLX 0.31, CUDA.
- TotalSegmentator follow-up (2026-12-05, M1 Pro):
  - `v3-total-small-3mm` runs on MLX (float16 and float32; five volumes of different shapes and spacings). No v3 ref
    has a local golden file, and `test_golden.forward(m, ref, None)` asserts "volume goldens store their volume and
    spacing": a sweep that takes its input from the golden fails there (inferred; the sweep script is not in the
    repo). `mode="kernels"` raises BackendUnavailableError by design.
  - `total-3mm` peak: the "1.64x" was stale (before this follow-up, 200^3 noise: footprint fp16 2774 vs MPS 2738 MB,
    fp32 3570 vs 4819). Still reduced: `_band_conv` kept all bands of a convolution in one graph; `mx.async_eval` every
    second band gives 1889 MB and 467 instead of 523 ms (sync `mx.eval`: 1.89 GB, no faster; head in depth slabs in
    `_accumulate`: 0.1 GB less for 7-25 % more time, rejected).
  - TotalSegmentator 3: the peak was `_Sums.add`'s float32 temporaries (fused now, CHANGELOG). Not enabled (trade-off):
    `_SUMMED` 32 / 16 depth planes (before the fused add, `v3-total-small-3mm`: 488 -> 535 / 603 ms, footprint
    3.15 -> 2.45 / 2.16 GB).
  - First call: no extra cost for a new input size (the first call at a new size equals warm). New process: torch import
    0.5 s (alone 154 MB footprint against 41 MB without it), other imports 0.12 s, load 0.1-0.2 s, first call 0.05-0.15 s
    over warm with the kernels cached. Torch stays: `volume._nnunet`, `volume._mlx` and the TotalSegmentator model
    module are written on it, so removing it is a port of the volume glue, not a contained change.
- Memory over long varying-size runs (2026-12-06, M1 Pro, MLX 0.32.4, one process per ref, 200 calls (raft-small 750)
  cycling 12-15 sizes of 96x128..432x576, random uint8 input; RSS / active / cache / peak MB at call 25 -> 200):
  no leak, no code change.
  - rtdetrv2-s-coco 410 -> 409 / 40.1 -> 40.1 / 128.2 -> 129.4 / 160 -> 161 (cache limit 128 MB);
    depth-anything-v2-s 350 -> 353 / 48.4 -> 48.8 / 130 -> 131 / 485;
    segformer-b0-ade20k 295 -> 299 / 6.8 / 128 -> 130 / 51 -> 56;
    xfeat 324 -> 327 / 2.7 / 128 / 181 -> 228 (one new size at call 150, none after);
    span-x4 411 -> 405 / 4.4 / 513 / 125 -> 136 (limit 512);
    igev-stereo-sceneflow 369 -> 322 / 24.3 / 505 -> 516 / 546 (limit 512);
    tapnext (4 frames) 666 -> 620 / 381 / 262 -> 262 / 1684 (limit 256).
  - Active memory is flat for all seven (at most +0.4 MB over 175 calls: depth-anything-v2-s). Cache memory stays at
    or under the model's `cache_mb` limit. Only `raft-small` creeps: RSS 365 -> 399 (call 200) -> 411 (call 750),
    cache 301 -> 343 of its 1024 MB limit, active 2.2 flat, peak 54: decelerating allocator growth inside the limit
    (by 750 calls +0.03 MB per call), not a held array; not changed.
  - Python caches after the runs: all shape-keyed ones are `lru_cache` with a bound (`pil_taps` 16, `antialias_weights`
    64, span `_steps` 4); sizes seen: `pil_taps` 16, `antialias_weights` 22 (tapnext). `mx.compile` retraces per
    shape are held by MLX itself (not counted; RSS stayed flat for the compiled refs). Not run: other families, CUDA.
- New-input-size sweep (2026-12-05, M1 Pro 16 GB; first call at a new size minus a warm call at it, kernel libraries
  cached). Surveys of about 100-200 refs (one variant per family, weights up to 2.6 GB); most extras are 50 ms or less.
  Fixed: antialiased bicubic in NumPy (`antialias_host`) and `grounding-dino` host tables (CHANGELOG). What is left:
  - Measurement: on small models any idle gap of 20 ms or more before a call costs it up to 40-50 ms (`hrnet-w32`: 80-90
    instead of 39 ms at a repeated size), so keep the GPU busy right before the new-size call; single-sample extras of
    +/-60 ms are mostly this.
  - Allocation-bound (a size seen before pays the same after another one): `sea-raft-s` 32 / 29 ms new / revisited
    (revisit 24-28), `nafnet-gopro` 19-22 (18), `raft-stereo-eth3d` (revisit 65-89). Not changed.
  - First time on the machine only (a second process at the same never-seen sizes does not pay it):
    `monster-mix-all` 176 ms against -3, `loftr-outdoor` once up to +500 ms at a wide size (392x872: 773 against 275
    warm; the next process 284, and other never-seen wide sizes no stall). No custom Metal kernel key is new at those
    sizes (both models), so it is inferred to be MLX's own pipelines in the system's shader cache. Not changed.
  - `mx.compile` retraces per shape (2026-12-05 follow-up; new processes, medians, MLX peak over the sizes):
    - `nmrf`: fixed for the masks (CHANGELOG): the shifted-window masks are copies of their four window types. 12 new
      sizes around 480x640, fp16: extra 28 -> 19 ms, MLX peak 1416 -> 1328 MB. The rest is mostly the retrace (about 13 ms)
      and the `einsum` tracing of `_window_scores` (3-4 ms). Rejected: running it eagerly (warm 215 -> 254 ms).
      `bridgedepth` has a similar `_shift_mask`: not changed. `bridgedepth-sf`, fp16: its host work and upload for
      both masks at a new size is about 3 ms at 480x640, 7 ms at 720x1280 and 13 ms at 1088x1920 (0.25-0.6% of a call),
      and `mlx_net.py` is a conversion source.
    - `big-lama` (extra median 27 ms, 14-42 ms, MLX peak 334-675 MB over 7 sizes, fp16): not changed. Rejected: one
      compiled block shared by the 18 equal blocks, weights as inputs. The trace fell from about 15 to 2 ms, but the
      blocks' evaluation in the same call got slower: 16 sizes, first call at a new size 283 / 290 -> 277 / 285 ms
      (noise), 24 sizes, median extra 20 -> 26-34 ms, MLX peak 644 -> 662-678 MB in two of four runs, and a reconversion.
    - `ppocrv5-mobile` (extra 12-50 ms, median 20, 7 sizes, MLX peak 454-736 MB): not changed. The traces are about 13 ms
      (detector 3, 2.2-2.5 per recognizer width, 4-5 widths per image), the rest allocation and NumPy; without compile
      warm calls are slower (368 against 303 ms at 520x696), and shapeless compile does not fit the shape arithmetic in
      the reshapes and the output shapes of the custom depthwise kernel.
  - Rejected: caching `mlx_conv.reflect_pad`'s index arrays (40 pads in one compiled function, new sizes: 27.6 ->
    25.1 ms; at most about 5 ms on `big-lama`).
  - `_aa_taps` (antialiased resize taps): fixed 2026-12-06 (CHANGELOG). It built a dense `[out, in]` matrix per axis
    (0.6 to 9 ms at a new size); `_window_taps` now writes the taps from the filter windows, byte-identical to
    `_taps(antialias_weights(...))` (476 axis-size pairs plus `test_window_taps_are_the_dense_matrix_taps`): 0.2-0.5 ms.
  - Re-measured 2026-12-06 (M1 Pro, loaded by other jobs, so the extras are only indicative): the new-size delay of
    `raft-stereo-eth3d`, `sea-raft-s`, `nafnet-gopro` and `nmrf-sceneflow` is not Python work. A cProfile of a new
    size minus the same size warm shows the extra only inside the evaluations (raft-stereo `_iteration` / `_trunk`,
    sea-raft `run`, nafnet `_step`) and, for nmrf, about 9 ms of `mx.compile` retrace in its `__call__`: buffer
    allocation and retrace, with no table to move to NumPy or cache. Not changed (no safe cut found).
- Large-input sweep (2026-12-05, M1 Pro 16 GB, uint8 NumPy images, 3000x4000 against 720x1280, warm calls; features,
  classification, retrieval, detection, depth, segmentation, pose, promptable segmentation, matting, OCR). Fixed
  (CHANGELOG): Pillow's input resize (NumPy loop / gather per tap), OWLv2's blur, Grounding DINO's input resize. Checked,
  not changed:
  - `features` with `size=None` (the default) keeps the image resolution: `siglip2-b16-256` takes 22.5 s at 3000x4000
    (grid 188x250 = 47000 tokens, 20.5 s of it in the blocks, MLX peak 1759 MiB) against 0.28 s at 720x1280 (3600
    tokens) and 0.10 s with `size=256`. Global attention is quadratic in the tokens; MLX's fused attention already runs
    at 3.8-3.9 TFLOP/s (GEMM 4.7), a chunked softmax and matmul by hand was slower (18 against 11 ms at 3600 tokens,
    205 against 120 at 12288). MPS not measured.
  - Networks that run at the image's own size by design: `yunet-n` 12 -> 121 ms (MLX peak 101 -> 1194 MiB),
    `retinaface-mobilenet0.25` 14 -> 142 ms (47 -> 527), `ppocrv6-tiny` 21 -> 843 ms (387 -> 2352; on a noise image,
    whose 11500 components cost 0.73 s of Python in `ocr._host.components`; fixed, see "OCR components").
  - Outputs at the image's size: `segformer-b0` labels 34 -> 234 ms (176 ms is the fused resize + argmax of 150
    classes), `moge-2-vits-normal` 276 -> 652 ms (resize of its maps and the NumPy post-processing at 12 MP).
  - The other refs: at most about 130 ms more than at 720p, mostly the NumPy float conversion of the image and the
    resize (process footprint up to about 1 GB higher). DepthFM's Pillow resize moved to the GPU in the follow-up
    below.
- Large-input follow-up (2026-12-05, the refs left over; 3000x4000 uint8 NumPy). Fixed (CHANGELOG): top-down pose
  (crops from the uint8 levels), IS-Net (the full-size upload freed before the network), UniDepth V2 / UniK3D (one
  kernel for the input rows and for the output resize), and the uint8 deinterleave of interleaved RGB images through
  Accelerate. `metric3d-vit-large` (+67 ms, MLX peak +660 MiB): rejected evaluating the stages of `restore` and the
  normals (separate processes: peak 2698 -> 2451 MiB but 1493 -> 1508 ms, the sync costs about 23 ms; async variants
  saved no peak). UniDepth: rejected `lerp2` per map (peak 1535 -> 1902 MiB, the slices copy the maps) and evaluating
  the input early (higher peak). `lingbot-depth` (at one aspect ratio: +65 ms, MLX peak +100 MiB, process footprint
  +650 MB): not changed; no evaluation point lowered the peak, the output resize is a dense matmul of 23 ms, the rest
  is the float32 conversion (17-23 ms), upload and input resize. The depth task converts uint8 images to float32 because
  its results keep the image for point-cloud colours (also used by multiview and fusion): keeping uint8 would save
  about 100 MiB of MLX peak and 20 ms on a 1 s UniDepth call, not done (prototyped 2026-12-06 and
  rejected, see "Host image conversion" below). `depthfm-v1` (`long_side=640`, same network
  size at 960x1280 and 3000x4000: 4.93 against 5.33 s): fixed, Pillow's resize on the GPU (CHANGELOG; 546 against
  36 ms alone); at its native size a 12 MP image makes this Mac swap, not measured.
- The float32 conversion of uint8 images stays in NumPy: Accelerate's `vImageConvert_Planar8toPlanarF` multiplies by
  1/255 and is not bit for bit (378 of the 768 values of a 256-level test).
- Cold start with warm caches (2026-12-05, M1 Pro, fp16, new process, NumPy outputs, about 190 refs: the smallest cached
  variant per family under 700 MB, each run twice, the second counted): no swept ref imported torch, torchvision,
  transformers, timm, scipy or diffusers. Import 0.12-0.15 s, load mostly 0.02-0.1 s, first call about 0.05-0.2 s over
  the warm call; the long totals are warm-dominated (`cellpose-sam` 3.4 s, warm 3.2) except `sam-3d-body` (load 0.9 s,
  weights on the external disk). Not covered: volume, refs over 700 MB, gated or missing weights, `depthsplat` and
  `mvsplat` (need `depth_range`). Fixed: Pillow was imported with the OCR and stereo APIs. Checked, not changed:
  - The Winograd weight transform (`kernels/conv_mlx/ops.py` `weights`) was float64 NumPy at the first call: `vgg16`
    12 convolutions 117 ms, `raft-stereo-eth3d` 49 / 90 ms, `codeformer` 44 / 81 ms. Fixed for float16 kernels with an
    exact Metal kernel (float16 values are multiples of 2^-24, so the integral `kron(G, G)` sums fit int64): now
    64 / 57 / 31 ms, of which about 35 ms in `vgg16`
    is the process's first custom pipeline. Bit for bit equal to the float64 route, signed zeros included; no cache
    layout change (`efficientvit-sam` converts once again, `ops.py` is in its conversion sources). Rejected: 64-bit
    division in Metal (emulated, 4x the rest of the kernel; 32-bit long division steps instead). float32 and bfloat16
    kernels stay in NumPy (their sums do not fit int64). Not measured: the kernel's first compile on an empty shader
    cache.
  - float16 Winograd weights are rounded once (2026-12-05). The golden `realplksr-nomoswebphoto-x4` failed on MLX in
    fp16 (p99 0.001820 against 0.0018, mean 0.000450) from 28d6c9b67 (exact float64 GEMM) on; before it 0.001795 /
    0.000448, a pass with almost no room. The exact value was rounded to float32 and then to float16: a float32 tie
    could land on the float16 midpoint and go to the farther neighbour (11 of 20.8 M entries of this net; the old
    float64 einsum's own error happened to avoid them). Both routes now round once (NumPy: float64 -> float16; the
    Metal kernel: round to odd at 24 bits before the cast): p99 0.001788, mean 0.000446. The p99 stays close to the
    bound: one-step changes of 11 correctly rounded weights give 0.001788-0.001805 (6 seeds). `efficientvit-sam` converts
    once again (`ops.py` is in its conversion sources).
  - realplksr golden margin, analysed (2026-12-06), nothing changed: the margin is thin in fp16 only. MLX fp32 (portable
    and kernels) is at mean 0.000000 / p99 0.000001 of the golden (cpu_atol 1.4e-06 scale); fp16 is mean 0.000446 of
    0.00047 (5 % room) and p99 0.001788 of 0.0018 (0.7 % room), both modes. The tolerance is the fp16 GPU bound, so the
    error is fp16 rounding spread over the 12 blocks, not one op. Attribution by monkeypatched variants (fp16 weights,
    golden fp32): output / residual add of the tail in fp32 0.000437 / 0.001775; the whole tail conv in fp32 with fp32
    weights 0.000431 / 0.001753; the whole residual stream kept in float32 between blocks (fp16 only inside the convs)
    0.000438 / 0.001775. Each is about 2 % of the error, so no single stage (pixel shuffle is a reshape, GroupNorm
    statistics and scale are already float32, the 17 x 17 row GEMMs accumulate in the GEMM's float32) carries it; the
    rest is the rounding of fp16 activations between convs, which any fp16 port has. The variants that help cost an
    fp32 stream (double the activation bytes) or an fp32 tail conv at 4x16 output channels for 2 % of the margin, and
    still sit 2.5 % under the p99 bound, so none was kept. Tolerances untouched.
  - Source libraries lost from the Metal cache also hit small models, and a sweep that runs each ref twice back to back
    hides it: `parseq-tiny` and `ppocrv5-mobile` first call 0.09 s right after a run of itself, 0.35 s after a process
    that built one new library, 0.57-1.1 s after more of them. Cause found, nothing changed in fastforks: it is the
    state of this Mac's Metal cache. Non-bundled processes (every uv / venv Python) share
    `$(getconf DARWIN_USER_CACHE_DIR)com.apple.metal`, whose `32024/libraries.data` holds 1.1 GB after the port work
    (probably at its size limit; inferred from the sizes of the file and its predecessor). Seen there: a process that
    adds N new source libraries loses about N of those added last by earlier processes (`parseq-tiny`: always its last
    fused library, an int / bool one of the refine pass; replacing it would only make another one the last). The same
    Python under a bundle id of its own (a launcher with an embedded `Info.plist`, so an empty cache), M1 Pro, fp16,
    first call, shared -> own cache: `parseq-tiny` 0.09 -> 0.044 s, `ppocrv5-mobile` 0.09 -> 0.038 s, `yolox-tiny`
    0.094 -> 0.052 s, `vgg16` 0.093 -> 0.052 s, and nothing was lost after another process added a library. So the
    cold-start numbers measured with the shared cache here carry about 40-50 ms of it. Not checked: an own cache that
    has grown large. Rejected: `mx.disable_compile()` (0.095 s after a loss, but warm `parseq-tiny` 13 -> 17 ms,
    `ppocrv5-mobile` 10 -> 13 ms). Method: interpose `-[MTLDevice newLibraryWithSource:options:error:]` with
    `DYLD_INSERT_LIBRARIES` and time each call. The earlier `yolox-tiny` 0.11 -> 0.19 s after such a process did not
    show again after one new library (0.093 s).

## Torch-free volume tasks (2026-12-05)

nnFoundation is an array runner (`volume/models/nnfoundation/{mlx,params}.py`; `Plan` and the plans.json reader moved
to the torch-free `volume/_plan.py`, `VolumeEncoder` has a NumPy path). Features bit for bit on CNN fp32 / fp16 and
ViT fp16 over NumPy dtypes and several shapes and on torch CPU / MPS inputs. M1 Pro 16 GB, 128^3, new processes
interleaved with the old code (swap in use, another busy process): start to first NumPy result CNN fp16 1.65 -> 0.96 s
(quiet runs 1.50-1.54 -> 0.82-0.87), fp32 2.18 -> 1.19 s, ViT fp16 18.6 -> 17.3 s; footprint -160 to -170 MB. Warm
unchanged. The per-call MLX peak of the CNN depends on how far the banded convolutions have run (fp32 1175 / 1309 /
1443 MB, fp16 588 / 722 / 856 MB, the same values before and after): compare many calls, not one.

- The input normalisation in NumPy is bit for bit torch's only with a float32 *division* by the std (600 random shapes
  and scales, 192^3); multiplying by the reciprocal differs in most cases and was rejected. It is about 3 ms slower on
  192^3 than torch's.

## Torch-free SAM 3 image prompts (2026-12-05)

`promptable_segmentation/models/sam3/{mlx,params}.py`. Every public output bit for bit the torch-boundary runner's
(fp32 / fp16: text, exemplar, mixed and empty box sets, uint8 / float / torch CPU / torch MPS inputs, embeddings,
batches, video with point / box / mask prompts); ROI weights, input resize and mask upsampling also compared directly.
M1 Pro 16 GB (swap in use, other CPU-heavy processes), new processes interleaved with the old code, medians: see the
CHANGELOG. The conversion sources changed, so `sam3` reconverts once.

- Position encoding and RoPE tables: NumPy `sin` / `cos`, libm `sinf`, Accelerate `vvsinf`, float64 then rounded, and
  MLX on CPU or GPU each differ from PyTorch's float32 (Sleef) by 1 ULP in some entries; all rejected. PyTorch computes
  them once at conversion (`mlx_net.tables`), so a first load and every `load(weights=...)` need PyTorch. Their cache
  key holds `net/sam3.py`'s hash: an edit there rebuilds them (with PyTorch) once.
- Not torch-free yet: `video` (frame resize in `model.prepare`, `video.prefetch`, `video_instances`, result tensors).
- nnInteractive still imports torch (TotalSegmentator v2 refs do not since 2026-12-06, see below): its glue (`volume/_nnunet.py`, `_resample.py`, `_post.py`,
  the model modules; over 200 `torch.` uses) is the network's whole host side and needs a port of its own.

## Process edges (2026-12-05)

- `atexit`: `concurrent.futures.thread` registers a threading exit hook at import, which Python refuses once shutdown
  began, so `fastforks/__init__.py` imports it (about 0.9 ms under `-X importtime`; every load imported it before).
  Pools take no `submit` then: `read_images`, `_decoded` and `write_tiff` fall back to the calling thread. Rejected:
  importing the pool lazily at each use, because torch itself imports `ThreadPoolExecutor`, so torch outputs still failed.
- `fork`: MLX cannot be made to work in a child of a process that had imported `mlx.core` (raw MLX segfaults the same
  way, even after only the import), so `_core/forked.py` records it in an at-fork hook and model loads / calls raise.
  Not detected: a fork before `import fastforks` ran (analysis 2026-12-06: the missed case is parent `import mlx.core`,
  `fork()`, child then `import fastforks`; the hook is not registered in the child, so `mlx_lost` stays False and MLX
  segfaults as in raw MLX. No cheap reliable detection: at `import fastforks` time `"mlx.core" in sys.modules` is true
  both for an inherited import and for a child that imported it itself after the fork (which works), and for a plain
  user script; MLX records no pid; `multiprocessing.parent_process()` only covers multiprocessing children, not
  `os.fork` or DataLoader-less pools, and still cannot tell inherited from fresh imports. Any heuristic would raise
  false errors on working setups, so nothing was changed. Recommendation: keep it a documented limit (import fastforks
  before forking, or use `spawn`); revisit only if MLX exposes a fork-safe marker). Not guarded: MLX entry points that are not models (e.g. matching
  geometry on MLX). Seen, not fastforks': in such a child PyTorch CPU can segfault too (parent only
  `import mlx.core`, child `Conv2d(3, 64, 3)` on 1x3x640x640: signal 11; with only NumPy imported it runs). Use `spawn`.

## Cold-start sweep (2026-12-05)

PyTorch blocked by a `sys.meta_path` finder (block only `torch`; blocking `find_spec` of `torchvision` and others breaks
`registry.require`), MLX, NumPy outputs, warm conversion caches. The `dfine` case (torch at the top of `model.py`) was
already gone: `dfine-n-coco` imports neither torch nor PIL. Earlier per-ref sweep: no torch. Task workflows (batches,
saves, `run_many`, pairs, search, tracking, multiview, OCR, SAM 2.1 point / box) torch-free except:

- Fixed: depth `intrinsics=` imported torch (and `.ply` / `.las` saves of NumPy depth results failed outright).
- Done 2026-12-06: calibrated `rig=` stereo calls and `run_many` (`stereo/geometry/{xp,host,remap_mlx}.py`; one camera
  math for torch and NumPy through `xp.ops`; see torch-free.md).
- Done 2026-12-06: `stereo.from_photos` with NumPy outputs, MLX models and a sparse matcher (see torch-free.md). Open:
  a 1080p calibrated pair was about 25 ms (9%) slower warm than with torch tensors (`_call` copies CHW to HWC for each of
  the two models, NumPy clip and depth). The copies now run in row bands on threads (`image.interleaved`: 12.4 -> 2.3 ms
  per call; las2-s@1 + aliked-lightglue, calibrated 279.6 -> 270.9 ms); the rest of the gap is not re-measured against
  torch. Dense matchers still need torch (`MatchingResult.matches`).
  Profiled 2026-12-06 (new process, M1 Pro, synthetic 1080p calibrated pair, las2-s@1 + aliked-lightglue, `max_size`
  1280, warm best of 3, 267-274 ms): matcher 141-144, stereo model 98, `_downscale` (two antialias resizes + copy back)
  12-16, `to_rgb_pair` 2-3, `interleaved` 2.4, `_rig` 0.1; the remaining ~10 ms is `verify` and the clip. The
  copy/convert stages left are about 17-21 ms in all (6-8%), nearly all the resize. Tried: both photos as one batch
  in one `antialias_bilinear` (outputs bit-identical; isolated 12.2 -> 6.0 ms) but in the full call the stage stayed
  13.2 ms and peak RSS rose 583 -> 691 MB, so not kept. No change made.
- Remaining, a port of its own, not done: nnInteractive. TotalSegmentator (2026-12-06): v2 refs torch-free, bit for bit (total-3mm fp16, new process 2.9 -> 2.3 s, RSS 430 -> 206 MB); v3 cubic, 839 safetensors, user weights, multi-fold, mirror still on torch. `example_inputs()` returns torch tensors on purpose (export helper).
- A first conversion still needs torch for most families (e.g. `segformer-b0-ade20k` on a cache miss).

## OCR components (2026-12-05)

Rendered text pages (Arial on white / a noisy gradient, 3000x4000, 53-82 lines): `ocr._host.components` cost 67 ms of
a 0.7-0.9 s call, nearly all in `np.pad` / `np.diff` / two 2-D `np.nonzero` over the whole map; on noise (92000
components) 4.9 s in Python loops. Now: skip empty rows, one `flatnonzero` of the run boundaries, joins by
`searchsorted` and min-hooking with pointer jumping, one `reduceat` for all rows: about 2 ms and 0.12 s, same lists
(checked against the old function on 4000 random masks, snakes and the pages' own maps). Numbers: CHANGELOG.

- Left, on the same pages (3000x4000, 53 lines, instrumented): the recogniser (about 240 ms including its wait), the
  detector, and `line_crops` (about 76 ms: float64 crop coordinates on the CPU, which Metal lacks, plus the GPU
  sampling). The torch / CUDA route's labelling (`ocr._runner.components`) was not touched.


## Segmentation labels at large sizes (2026-12-06)

- `mlx_seg` resize-and-argmax: candidate classes per 16 x 16 output tile (numbers: CHANGELOG). Kernel alone on
  `segformer-b0` logits, M1 Pro, two steps: 3000x4000 170 -> 20 ms, 720x1280 13.3 -> 2.2 ms; one step: 12.3 -> 6.8,
  1.75 -> 1.08 ms. 32 x 8 tiles were equal on real logits and worse when the output is smaller than the scores. Noise
  logits (every class a candidate): two steps +7-13 %, one step 150 classes 1.5 -> 2.5 ms. Past 2048 classes every class
  is walked (threadgroup memory).
- Rejected: returning the labels through a NumPy view of the int32 output before the int64 conversion (12 MP: 3.3 ->
  2.4 ms).
- Left on a 3000x4000 `segformer-b0` call (about 113 ms): the NumPy float32 conversion of the uint8 image and its
  upload (about 40-50 ms), the network, the kernel (about 20 ms) and the int64 labels.

## MoGe on large images (2026-12-06)

- `mlx_bilinear.resize_pixels` (MoGe's output maps) and `params.finish` in row bands (numbers: CHANGELOG). At 4 and 7
  channels the kernel was `mlx_bilinear.resize` bit for bit on every MoGe network size tried (resolution levels 0, 5,
  9, 12 image shapes, M1 Pro); one channel differs (matrix-vector rounding, up to a few ulp), and so did a 200 x 200
  to 700 x 900 resize at several channels (not a MoGe size). Other callers of `resize` were left alone for that reason.
- Resize alone, 720 x 960 x 7 maps: 3000x4000 143 -> 5.5 ms, 720x1280 33 -> 1.1 ms.
- First call with a never-built kernel and new input sizes in the same process: as fast or faster than before.
- Left on a 3000x4000 call (about 407 ms; 274 ms at 720x1280): the NumPy float32 conversion of the image (about 45 ms),
  its upload and the dense antialias matrices of the input resize (about 40 ms more than at 720p), and `finish`. A
  sparse input-resize kernel would round differently from the dense matrices: not done.

## OCR line crops (2026-12-06)

- `_mlx_host.line_crops`: coordinates on a pool of 4 threads from 2^19 crop pixels, one int16 `[3, P]` buffer
  (numbers: CHANGELOG). 53 full-width lines (6.5 M crop pixels), `line_crops` alone: 66.6 -> 31.5 ms.
- Rejected, measured: computing the coordinates in row bands in one thread (slower at 1-4 rows, equal at 8-16); the
  int16 buffer interleaved `[P, 3]` (the strided narrowing writes ate the saved concatenation).
- Not tried: coordinates in float32 pairs on the GPU with a CPU fallback near the 1/32-pixel rounding boundaries.

## Host image conversion (2026-12-06)

- `_core.image._unit_float`: integer images of 2^21 values or more are converted to float32 in 4 row bands on threads
  (numbers: CHANGELOG). Alone, 3000x4000 uint8: 15.8 -> 4.9 ms; inside a model call the gain was 32-38 ms.
- Rejected, measured: one `np.divide` pass in place of `astype` + `/=` (no faster); Accelerate's deinterleave and then
  the division (slower, with or without threads).
- Rejected, prototyped: uint8 levels through to the depth runners (`uint8_input`), a table lookup after UniDepth's row
  gather. Outputs bit-identical, but `unidepth-v2-vitl14` at 3000x4000 had the same MLX peak (1414.7 MiB: the upload
  is not alive at the peak) and the same warm time within the noise (1057-1075 against 1068-1080 ms). The earlier
  estimate of 100 MiB no longer holds. It would also have needed uint8 handling in `DepthResult.save`, multiview and
  fusion.

## Face detectors on large images (2026-12-06)

- `retinaface/mlx.decode`, `yunet/mlx.decode`: per image, only the anchors / cells passing the score threshold
  (numbers: CHANGELOG). Compared with the full decoding on real and random head maps at 5 sizes: bit-identical.
- Left at 3000x4000 (about 105 ms): the networks at the image's own size (about 80 ms) and the host input. MLX peak
  (527 / 803 MiB) is the network's.
- Survey of the same day (720x1280 -> 3000x4000, warm ms, MLX peak MiB), nothing else changed: `u2netp` 26 -> 69,
  127 -> 228; `lineart` 87 -> 124; `teed` 15 -> 50, 156 -> 324; `pidinet` 89 -> 126; `mlsd` 40 -> 81; `yolox-tiny`
  18 -> 51 and `rtmdet-tiny-coco` 24 -> 62, peaks unchanged (all with the threaded host conversion in).

## Torch-free SAM 2.1 video (2026-12-06)

- What imported torch on a warm cache: `sam2/mlx.py` `track` (`torch.from_numpy` of the tracker's arrays), `prefetch`
  from `sam2/video.py` (now `sam2/lookahead.py`), and for SAMURAI `shared/box_kalman` (`isinstance` against the lazy
  torch; now `arrays.is_tensor`). The tracker (`mlx_video.py`) and the video modules' skeleton were torch-free already.
- Test: `test_torch_free.py::test_sam2_video_without_torch` (with torch against import blocked, bit-equal); the SAM 2.1
  video and SAMURAI goldens run in `test_mlx_without_torch` too.
- The public API tracks forward from frame-0 prompts only; there is no reverse or later-frame refinement to port.
- Cold start numbers: CHANGELOG. Warm speed (12 frames 480x640, new processes interleaved with the old source) and
  MLX peak unchanged: about 242 ms per frame for one object, 620-655 ms for four, 664 / 1461-1469 MiB. Single
  runs on a busy machine varied by up to 30 %.
- Still torch: a first conversion. (`restoration.remove` and SAM 3 `video` followed on 2026-12-06.)

## Torch-free `restoration.remove` (2026-12-06)

- Done: `restoration/remove_host.py` (NumPy) when the flow model and LaMa are MLX array runners; details in
  torch-free.md. `masks`, `boxes` and `text` prompts torch-free. M1 Pro, 12 frames 240x320, `masks=`, new process,
  median of 3: 2.94-3.18 -> 1.69-1.85 s, max RSS 641-643 -> 427-435 MB. Outputs identical to the old path on CPU
  tensors; against MPS tensors 0.2 % of the uint8 values differ by 1 (the old path's MPS arithmetic).
- Done 2026-12-06 (below): `pose.track_poses` / `anonymize` torch-free. Open: the torch path of `remove_objects` leaks a global
  `set_outputs("numpy")` into its flow call (it fails with `.dim()`) when MLX is not used.

## Torch-free `segment_instances` (2026-12-06)

- What imported torch with MLX models and NumPy outputs: `as_frames` / `Clip` (`isinstance` against the lazy torch), the
  detector input (`Clip` was made for `det.device`, not the array runner's `HOST`), `ByteTracker` (`.detach().cpu()`, tensor
  results), `FrameTracks.both` / `clip_boxes` / `query` and the label-map code in `video_instances.py`. With NumPy outputs the
  old code failed on `.detach` of a NumPy detection.
- Now NumPy inside, tensors at the end for torch outputs; `ByteTracker.outputs` (default: `get_outputs()`) picks the
  container. `pose.track_poses` and `pose.anonymize` followed (`track_clip(outputs="numpy")` with array runners; see torch-free.md).
- Test: `test_torch_free.py::test_segment_instances_without_torch` (list and batch frames, hold 0 and 5, bit-equal to a
  process with torch, tensors checked there too). Output equal to the torch route on a 8-frame 240x320 clip (18 arrays).
- Cold start (new process, load + call, median of 5): 4.38 -> 3.73 s, max RSS 853 -> 702 MB. Dominated by the two model
  loads and first-call kernel compiles; the call itself is unchanged.
- No conversion cache layout change (no converter or port source edited).


## Large-input survey, second set (2026-12-06)

- M1 Pro 16 GB, MLX device, fp16 default, uint8 NumPy noise-gradient images, one new process per ref and size; first
  call, warm (best of 2), MLX peak since load (MiB), process max RSS (MiB). Swap stayed at 2.2 GB, disk at 20 GiB free.
  1024x1536 / 2048x3072 / 4000x6000:

| ref | first (s) | warm (ms) | MLX peak | max RSS |
|---|---|---|---|---|
| depth-anything-v2-s | 0.64 / 0.64 / 0.69 | 68 / 80 / 131 | 571 / 661 / 999 | 486 / 972 / 2052 |
| zipdepth-base | 1.42 / 0.60 / 0.62 | 12 / 18 / 53 | 168 / 294 / 767 | 473 / 1007 / 2819 |
| birefnet-lite | 0.92 / 0.96 / 1.01 | 370 / 373 / 398 | 556 / 576 / 614 | 541 / 1055 / 2464 |
| ben2 | 1.78 / 1.44 / 1.55 | 795 / 813 / 898 | 1636 / 1646 / 1744 | 563 / 1085 / 2282 |
| inspyrenet-fast | 0.82 / 0.75 / 0.76 | 99 / 111 / 161 | 396 / 485 / 548 | 632 / 1128 / 2491 |
| segformer-b5-ade20k | 0.32 / 0.72 / 0.77 | 158 / 174 / 234 | 347 / 361 / 528 | 1022 / 1019 / 2399 |
| nafnet-gopro, one pass | 2.18 / skipped / skipped | 1531 | 3229 | 615 |
| restormer-deblur, one pass | 4.69 / skipped / skipped | 3276 | 5857 | 324 |
| nafnet-gopro, `tile=512` | 2.13 / 6.75 / 25.6 | 1535 / 6108 / 24998 | 811 / 850 / 990 | 636 / 1378 / 3227 |
| restormer-deblur, `tile=512` | 4.37 / 15.7 / not run | 3804 / 15116 / - | 1162 / 1245 / - | 568 / 1314 / - |

- Everything that resizes to a fixed network size (depth, matting, segformer) is flat to sublinear in pixels; the extra
  is the host image and output resize (max RSS about 2.0-2.8 GB at 24 MP, a few hundred ms at most). zipdepth-base
  has the steepest MLX peak (168 -> 767 MiB, 24 MP output maps), still small. No swap, no outliers there.
- Outliers: the full-resolution restorers in one pass. nafnet-gopro 3229 MiB and restormer-deblur 5857 MiB at only
  1.6 MP (about 2 and 3.7 KB per pixel, against 6 MB of input and output): 2048x3072 would need about 13 and 23 GB, so
  both were not run beyond the medium size. `tile=512` is the existing mitigation: peak flat at 0.8-1.2 GB, time linear
  in pixels (nafnet 1.53 -> 6.1 -> 25.0 s, restormer 3.8 -> 15.1 s), at the cost of the overlap compute
  (restormer 3.28 s one pass against 3.80 s tiled at 1.6 MP). Not changed: an automatic tile above some area would
  change the output (blend instead of one pass), so it cannot be bit-identical; the one-pass OOM message already names
  `tile=512`, but on MLX nothing raises before the machine swaps. Open: whether MLX one-pass restoration above about
  2 MP should raise (or tile, as an opt-out default) instead of allocating.
- Follow-up (2026-12-06, one-pass peaks, M1 Pro, fp16, 1024x1536, outputs compared with `assert_array_equal` on 2 inputs
  and on a 700x900 `tile=512` + one-pass pair): nafnet-gopro 3229 -> 2293 MiB, warm unchanged (1509-1522 vs 1506-1524 ms,
  best of 5 interleaved x3), bit-identical. The TLC box means (float32 cumsums, ~10 full-size maps live) run in channel
  bands (`_local_scores`, 96 MB). Banding with an extra sync after the gated map and the scores reached 1981-2059 MiB
  but cost +2.4 % warm: not kept. restormer-deblur stays 5857 MiB: stepwise (synchronised) probes peak at only 3833 MiB;
  the 5857 is two steps overlapping in the depth-1 `_step` pipeline. Making large steps wait for themselves (>= 64 / 128 /
  256 MB outputs) gives 3833 / 4303 / 4303 MiB but costs +36 / +29 / +24 % warm (3240 -> 4414 / 4177 / 4021 ms; a
  3 GB buffer cache still +19 %), so no edit. Banding the MDTA over pixel rows would change the float32 gram summation
  order of `token_gram`, so it cannot be bit-identical.
    Second attempt (2026-12-06): channel-banding the FFN hidden map or the qkv/depthwise stage is bit-identical but costs
    +5-7 % warm with `slice_update`/`concatenate` assembly and only drops the peak below 5 GB with a sync per band (+9 to
    +52 %); one extra depth-1 `_step` mid-block is already +5 %; folding the residual with `addmm` is faster (-4 %) but
    not bit-identical and raises the peak. No float32 full-resolution copies exist to remove. Left as is.

## One-pass peak survey, refs not covered before (2026-12-06)

- M1 Pro 16 GB, MLX device, fp16, uint8 NumPy noise-gradient input 1024x1536, one new process per ref, first call then
  warm (best of 2); MLX peak since load (`mx.get_peak_memory`, includes the output the call returns as float32 NumPy
  after `np.asarray`), process max RSS. 512x768 runs first, peak extrapolated by area (x4) before the full size; hat-s-x4
  (3075 MiB at 512x768, about 12 GB extrapolated, 9.3 s warm there) was skipped. Swap 2.1 GB and disk 22 GiB free
  throughout. Peak / (1024*1536) in KB per pixel:

| ref | output | first (s) | warm (ms) | MLX peak (MiB) | KB/pixel | max RSS (MiB) |
|---|---|---|---|---|---|---|
| span-x2 | 2048x3072 | 0.99 | 440 | 2326 | 1.51 | 757 |
| realesr-general-x4v3 | 4096x6144 | 1.30 | 737 | 2439 | 1.59 | 1625 |
| nafnet-sidd | 1024x1536 | 1.83 | 1289 | 2840 | 1.85 | 734 |
| realplksr-nomoswebphoto-x4 | 4096x6144 | 9.64 | 9101 | 3271 | 2.13 | 1645 |
| swinir-m-x2 | 2048x3072 | 20.4 | 19697 | 3588 | 2.34 | 842 |
| swin2sr-x2 | 2048x3072 | 24.3 | 23515 | 4006 | 2.61 | 848 |
| dat-light-x4 | 4096x6144 | 6.68 | 6050 | 4216 | 2.75 | 1609 |
| restormer-sidd | 1024x1536 | 4.05 | 3222 | 5857 | 3.81 | 399 |

- restormer-derain has the same architecture and the same 512x768 peak as restormer-sidd (1616 MiB, 4.21 KB/pixel), so
  it was not run at full size; both are the known Restormer one-pass peak (5857 MiB, same as restormer-deblur, see the
  follow-up above; tried twice, left). nafnet-sidd has no TLC, 2840 MiB, 1.85 KB/pixel, below the flag.
- Outliers above about 2 KB/pixel: restormer-sidd (known, 3.81), dat-light-x4 (2.75), swin2sr-x2 (2.61), swinir-m-x2
  (2.34), realplksr (2.13). The x4 refs return a 302 MB float32 output (plus the input and host copies), the x2 swin
  refs 75 MB, so the model-side share is lower than the figure; none shows the 3.7 KB/pixel lazy-graph shape of
  Restormer, the windowed-attention peaks scale evenly with area (swinir 1044 -> 3588 MiB for 4x area is 3.4x), and the
  warm times (6 to 24 s) make an eval-checkpoint trial expensive to prove under 2 %. Nothing edited, no CHANGELOG entry.
  Open if wanted: a `_step`-style checkpoint between the DAT/SwinIR residual groups (one block in flight) measured
  against the 2 % warm limit.
- Done (2026-12-06), bit-identical, warm not slower: the floor was whole-map conv tails and one-step DAT blocks, not the
  groups. Group and body tails run in row bands with a halo (`banded`, 64 MB bands, a separate `_JOIN` step; fusing the
  concat into the add left the peak unchanged), the block input is donated through a one-element list, and DAT blocks
  are split into steps (spatial `attend(step=True)` chunks, channel qkv / q,k / attention / branches / output / FFN).
  Peaks (MiB) / warm (ms, best of 3): swinir-m-x2 3588 -> 2998 / 19460 -> 19220-19330; swin2sr-x2 4006 -> 2982 /
  23500 -> 22980-23100; dat-light-x4 4213 -> 3148 / 6350-6540 -> 6070-6130. Tried and not enough: scheduling depth
  constants alone (MAP_DEPTH 0, BAND_DEPTH 1) no change; DAT mixer/FFN split only no change; DAT spatial split only
  3856 MiB at +1.9 % warm. The DAT floor now is about 2.9 GB of persistent maps.

## Batch of 4 against 4 serial calls (2026-12-06)

Survey, nothing edited: is `model(batch of 4)` ever slower per image than 4 serial B=1 calls, or heavier than about
4x in peak memory? M1 Pro, `device="mlx"`, float16 (xfeat: float32, the only dtype), one fresh process per ref, a
`[4, 3, H, W]` tensor of the shifted synthetic bench image against four `[1, 3, H, W]` calls, best of 3 after 2
warm-ups, `mx.get_peak_memory()` per call (the largest over the timed calls). Batched/serial is the time ratio (below
1 is a gain from batching); memory is batched peak over serial peak (4.0 would be linear).

| Ref (task) | Size | 4 serial (ms) | Batch 4 (ms) | Time ratio | Peak B=1 / B=4 (MiB) | Memory ratio |
| --- | --- | --- | --- | --- | --- | --- |
| depth-anything-v2-s (depth) | 266x350 | 234.3 | 209.3 | 0.89 | 482 / 1094 | 2.27 |
| moge-2-vits-normal (depth) | 252x336 | 1017.5 | 989.6 | 0.97 | 1887 / 2789 | 1.48 |
| dfine-n-coco (detection) | 480x640 | 43.6 | 11.8 | 0.27 | 61 / 60 | 0.99 |
| rf-detr-n-coco (detection) | 384x384 | 70.2 | 18.0 | 0.26 | 96 / 96 | 1.00 |
| resnet50.tv2_in1k (classification) | 224x224 | 25.8 | 15.8 | 0.61 | 76 / 156 | 2.05 |
| convnext_tiny.fb_in1k (classification) | 224x224 | 26.7 | 17.1 | 0.64 | 74 / 131 | 1.77 |
| dinov2-vits14 (features) | 224x224 | 26.5 | 18.0 | 0.68 | 56 / 88 | 1.56 |
| segformer-b0-ade20k (segmentation) | 480x640 | 53.5 | 55.1 | 1.03 | 51 / 175 | 3.43 |
| nafnet-gopro (restoration) | 256x256 | 183.9 | 182.2 | 0.99 | 344 / 344 | 1.00 |
| restormer-deblur (restoration) | 256x256 | 587.3 | 587.3 | 1.00 | 373 / 373 | 1.00 |
| rtmpose-t (pose) | 256x192 | 10.3 | 4.0 | 0.38 | 26 / 26 | 1.00 |
| vitpose-plus-small (pose) | 256x192 | 31.6 | 7.5 | 0.24 | 57 / 55 | 0.97 |
| yunet-n (face detection) | 480x640 | 11.4 | 2.9 | 0.25 | 33 / 33 | 1.00 |
| raft-small (flow, pair) | 256x320 | 136.9 | 135.5 | 0.99 | 19 / 19 | 1.00 |
| sea-raft-s (flow, pair) | 256x320 | 156.1 | 155.9 | 1.00 | 100 / 100 | 1.00 |

- No ref is more than 10 % slower per image batched (worst: segformer-b0, +3 %, noise level) and no peak is above
  4x B=1 (worst: segformer-b0 at 3.4x, a 175 MiB peak). Nothing to fix; nothing edited.
- Time ratio 1.00 with the memory ratio 1.00 (NAFNet, Restormer, RAFT-small, SEA-RAFT-S) means the batch runs as one
  image at a time (peak is one image's); that costs nothing against serial calls, a batched kernel would only be a
  gain, not a fix.
- The 0.25 to 0.27 ratios of the detectors and pose models are not an effect of batching alone: their time depends on
  the number of detections (host-side decoding), and the single-image bench frame differs from the shifted copies. A
  random `[4, 3, 480, 640]` D-FINE-n call measured 34 ms batched against 12.4 ms for one image (8.5 against 12.4 ms
  per image).
- Not measured: xfeat and the LightGlue matchers (the matcher takes image pairs, no float16), models above 640x480.


### Why the four run one image at a time, and why it stays (2026-12-06)

Cause, not deliberate: `Runner.batch` defaults to 1 (`_core/runner.py`), and none of the four MLX runners
(`nafnet/mlx.py`, `restormer/mlx.py`, `flow/models/raft/mlx.py`, `flow/models/sea_raft/mlx.py`; `MlxFlow.batch = 1`
says "one pair per call") sets `batch = None`, so `Model._batched` splits a batch into B calls. No comment or doc gives
a memory reason. Checked by calling the network directly with a `[4, 3, H, W]` array (random input, M1 Pro, best of 3
after 2 warm-ups, `mx.get_peak_memory()`), 4 serial calls against one batched call:

| Net | dtype | 4 serial (ms) | Batch 4 (ms) | Time ratio | Peak 1 / 4 (MiB) | Equal to per-sample |
| --- | --- | --- | --- | --- | --- | --- |
| nafnet-gopro 256x256 | float16 | 188.4 | 168.1 | 0.89 | 301 / 566 | no (max 38.0 on noise) |
| nafnet-gopro 256x256 | float32 | 223.5 | 248.4 | 1.11 | 444 / 1001 | no (max 0.031) |
| restormer-deblur 256x256 | float16 | 604.7 | 561.4 | 0.93 | 347 / 1107 | no (max 0.0044) |
| raft-small, sea-raft-s | float16 | - | - | - | - | the nets raise: batch 1 hard-wired |

- NAFNet and Restormer take a batch, but a batched call is not `np.array_equal` to the per-sample one (the batched
  GEMM / conv kernels reduce differently), the float16 NAFNet gain is 11 % and the float32 one is a loss, Restormer's
  is 7 % at 3.2x the B=1 peak. The bar (bit-equal, >= 10 % in every dtype, peak <= 4x) is not met; `batch = 1` stays.
- RAFT and SEA-RAFT build their coordinate grids, correlation lookup, `reshape(1, ...)` and the flow upsampling for
  one pair (`flow[0]`, `mx.zeros((1, h, w, 2))`), so a batch fails with a concatenate shape error; batching them would
  be a rewrite of the lookup, with no gain expected (launch-bound kernels are already large at 256x320).
- Nothing edited in `src`.
## Host share of small MLX calls (2026-12-06)

M1 Pro, fp16, uint8 NumPy 480x640 (smooth gradient plus noise, so detectors find nothing at their default threshold and
OCR finds no text: the post-processing share is a floor), new process each, warm best of 10 / cProfile of 10 calls
with `mx.eval` wrapped. "net wait" is the time inside `mx.eval` (GPU wait; the stepped networks overlap their graph
building with it); "host" is the rest of the call: input conversion and resize, graph building and uploads, decoding.

| ref | warm ms | net wait ms | host ms (share) | where the host time goes |
| --- | --- | --- | --- | --- |
| yolox-tiny | 10.3 | 4.5 | 5.8 (56 %) | `cv2_linear_host` 2.6 (int32 gathers), graph building 1.0, `ascontiguousarray` 0.54, decode 0.75 |
| rtmdet-tiny-coco (before) | 18.3 | 11.6 | 6.7 (37 %) | nonzero 1.5 + sigmoid 1.35 over 8400 x 80, contiguity copy 1.3, decode 0.6, graph building 1.1 |
| rtmdet-tiny-coco (after) | 16.0 | 11.6 | 4.4 (28 %) | sigmoid + nonzero 0.9 -> see CHANGELOG |
| yunet-n | 3.2 | 1.8 | 1.4 (44 %) | uint8 -> float32 input 0.4, graph building 0.5, decode 0.2 |
| retinaface-mobilenet0.25 | 3.9 | 2.6 | 1.3 (33 %) | input 0.4, graph building 0.9, decode 0.24 |
| mobilenetv4_conv_medium | 4.8 | 1.7 | 3.1 (65 %) | bicubic `antialias_host` 1.3 (GPU kernel plus its sync, bit-exact torch filter), input 0.4, `np.array` copies |
| pplcnet-doc-ori | 3.2 | 0.6 | 2.6 (81 %) | bilinear `antialias_host` 0.9 (two float32 matmuls), input 0.4 |
| u2netp | 22.6 | 20.5 | 2.1 (9 %) | input 0.4, graph building 1.5 |
| segformer-b0-ade20k | 13.7 | 11.3 | 2.4 (18 %) | input 0.4, graph building 1.4, fused resize + argmax 1.7 |
| teed | 6.9 | 6.0 | 0.9 (13 %) | network launch only |
| ppocrv5-mobile (noise, no text) | 7.0 | 0 (inside `np.array`) | most of it is waiting in `np.array` | `det_input` 0.5, `line_crops` 0.3, boxes 0.2 |

Not run: `xfeat` (portable MLX is float32 only), `rtmpose-m` / `hrnet-w32` (top-down: need person boxes).
Fixed: RTMDet (above). Not changed: the antialias resizes of the classifiers (the bilinear rounding and bicubic kernel
are the bit-exact contract), `cv2_linear_host` (horizontal pass first would save at most 0.6 ms of 10 on yolox-tiny),
yolox's NHWC copy (0.54 ms, same peak trade-off as RTMDet's).

### Round two: detectors, pose, OCR, depth, segmentation with real inputs (2026-12-06)

Same method; inputs are the goldens' real photos (400x600 street scene with 6-9 objects, 512x512 person / face, 132x551
text image with 12 lines), uint8 NumPy, fp16, new process, warm best of 10, cProfile of 10 calls. "net wait" is the
time inside explicit `mx.eval` calls (the OCR, depth and top-down refs wait inside `np.array` instead). Host = warm -
net wait, a rough upper bound (graph building included).

| ref | warm ms | net wait ms | host ms (share) | where the host time goes |
| --- | --- | --- | --- | --- |
| yolox-s (before) | 20.8 | 9.6 | 11.2 (54 %) | `cv2_linear_host` 5.5, sigmoid of all 8400 x 80 1.4 + float32 copies, NHWC copy 1.3 |
| yolox-s (after) | 16.4-16.6 | 9.9 | 6.6 (40 %) | `cv2_linear_host` 3.5, NHWC copy 1.3, decode of the kept cells only |
| dfine-n-coco | 11.1 | 7.1 | 4.0 (36 %) | graph building 1.9, stable `argsort` of all 300 x 80 logits 1.6 |
| rf-detr-n-coco | 17.6 | 13.7 | 3.9 (22 %) | `argsort` of 300 x 91 logits 1.8, backbone graph building 1.1 |
| rf-detr-seg-n-coco | 24.2 | 19.4 | 4.8 (20 %) | mask `upsample` 1.5, `argsort` 0.5 |
| lw-detr-tiny-coco | 18.9 | 14.0 | 4.9 (26 %) | `np.array` copies 1.0, graph building 0.6, `argsort` 0.5, `clip` 0.5 |
| rtmo-t | 11.2 | 6.7 | 4.5 (40 %) | `letterbox` 1.6 (cv2 resize), contiguity copies 0.9 |
| rtmpose-t (1 person box) | 3.0 | 2.5 | 0.5 (17 %) | nothing above 0.1 ms |
| retinaface-mobilenet0.25 (1 face) | 3.8 | 2.4 | 1.4 (37 %) | graph building 0.8, `astype` 0.3, decode 0.2 |
| ppocrv5-mobile (12 lines) | 36.5 -> 34.7 | in `np.array`: 19.4 | 17.1 -> 15.3 (47 %) | `crop_quads` 5.1, rec `argmax` 3.7, `cv2_linear_host` 3.4 -> 2.0, `min_area_rect` 1.0 |
| zipdepth-base | 9.3 | in `np.array`: 8.5 | 0.8 (9 %) | nothing |
| segnext-mscan-t-ade20k | 22.5 | 19.5 | 3.0 (13 %) | graph building 2.9 |

Fixed (both host-only, bit-identical, CHANGELOG): YOLOX's decode on the kept cells only (as RTMDet) and
`cv2_linear_host` (horizontal pass once per source row either vertical tap reads; `np.take` for the row gathers).
Not changed, below 25 % avoidable: the RT-DETR-family top-k (stable `np.argsort` on all queries x classes, 1.6-1.8 ms
= 10-14 % of dfine-n / rf-detr-n; an `argpartition` plus a tie-exact sort would be bit-identical but only pays on the
smallest nets), OCR `crop_quads` (5 ms = 14 %, per-line warps), RTMO letterbox. Not run: `xfeat` (float32 only),
`mediapipe-face-landmarker` (no face golden input to use).

### Round three: instance segmentation, promptable, trackers, matchers, depth, classifiers, OCR (2026-12-06)

Same method and inputs (goldens' real 400x600 / 512x512 photos, uint8 NumPy, fp16, new process, warm best of 10,
cProfile of 10 calls with `mx.eval` wrapped). Host = warm - net wait (graph building included). Trackers got 8 frames of
the 512x512 photo shifted by 2 px and 6 queries.

| ref | warm ms | net wait ms | host ms (share) | where the host time goes |
| --- | --- | --- | --- | --- |
| mask-rcnn-r50-fpn-3x-coco (before) | 216.1 | 82.2 | 133.9 (62 %) | greedy NMS 82 (n x n overlap matrices, 5 RPN levels x 1000 boxes), `np.array` 24, stable `argsort` of the RPN objectness 14 |
| mask-rcnn-r50-fpn-3x-coco (after) | 151.9 | 82.4 | 69.5 (46 %) | NMS 21-26, `np.array` 24, `argsort` 14 (see CHANGELOG) |
| mobile-sam (1 point) | 60.4 | 46.0 | 14.4 (24 %) | PIL bilinear to 1024 4.7 (bit-exact contract), `encoder_input` 2.5, output copies 4 |
| sam2.1-hiera-tiny (1 box) | 113.3 | 107.0 | 6.3 (6 %) | nothing above 1.5 |
| tapnext (8 frames 512x512) | 940 | in `__call__` | < 5 % | GPU bound |
| depth-anything-v2-s | 65.4 | 64.2 | 1.2 (2 %) | nothing |
| hed | 58.7 | 60.5 (profile) | ~0 | nothing |
| isnet-general-use | 97.2 | 83.2 | 14 (14 %) | spread, nothing above 1.5 |
| megaloc | 34.1 | 32.5 | 1.6 (5 %) | nothing |
| resnet18.tv_in1k | 4.5 | 3.3 (in `np.array`) | 1.2 (27 %) | `antialias_host` 0.7 (bit-exact filter, as round one) |
| wd-vit-tagger-v3 | 46.0 | 39.3 | 6.7 (15 %) | output copies, `antialias_host` 0.2 |
| parseq-tiny (80x600 line crop) | 8.1 | 7.8 | 0.4 (5 %) | nothing |
| parseq-tiny (whole 871x1774 page, unrealistic) | 19.7 | 9.6 | 10 (50 %) | PIL bicubic 6.3, planar -> HWC copy 4.8 |
| loftr-indoor | 446 | 226 + 149 in `np.array` | small | GPU bound |
| dedode-v2-b | 1247 | 1244 | 0.3 % | GPU bound |

Fixed (host-only, bit-identical, CHANGELOG): the shared greedy NMS (`pose/_host.nms`, behind `detection._nms_host`):
each kept box against the boxes still alive, not an n x n matrix: the 10 NMS calls of a Mask R-CNN call 82.6 -> 25.8 ms,
warm 216 -> 152 ms. The one-stage detectors and face / pose runners keep few boxes per class and are unaffected.
Not changed: the RPN's stable `np.argsort(-obj)[:1000]` per level (14 ms = 9 % of Mask R-CNN; `argpartition` plus a
tie-exact sort would be bit-identical, below the 20 % bar), MobileNet-SAM's PIL resize (the contract), the classifiers'
`antialias_host`, parseq's page-size input. Not run: `xfeat` (float32 only), `efficientvit-sam` (no cached weights
here), `alltracker` / `locotrack` / `cotracker` (the same GPU-bound shape as tapnext at 512x512), `mediapipe-*` (no
golden input), `lightglue` / `aliked` keypoint and mutual-NN host steps (only `loftr` and `dedode` were measured, both
GPU bound).

### Round four: matchers, trackers, MediaPipe (2026-12-06)

Same method and inputs as round three (goldens' real 384x512 pairs; the trackers' golden queries on `tests/synth.clip()`
100x150 x 6 frames, and 8 frames of 512x512 where noted; uint8 NumPy, new process, warm best of 7-10). cProfile alone
overstates the host share here: an `np.asarray` of an MLX array and a blocking `mx.async_eval` are GPU waits that
cProfile books to the NumPy call or the caller. So each row also gives the main-thread CPU time of one call
(`time.thread_time()`), which counts only work the Python thread did (graph building and kernel encoding included, the
GPU wait not), and the share is that over the warm time.

| ref | warm ms | main-thread CPU ms (share) | NumPy / Python part | verdict |
| --- | --- | --- | --- | --- |
| mediapipe-face-landmarker (1 face, fp32) (before) | 12.7 | 8.9 (70 %) | `warp` 7.2 (letterbox + landmark crop: four 3-plane fancy gathers per crop), tflite wait 5 | fixed |
| mediapipe-face-landmarker (after) | 9.9 | - | `warp` about 4.4 (see CHANGELOG) | -22 % |
| mediapipe-hand-landmarker (no hand in the photo) | 6.8 -> 6.0 | - | the letterbox `warp` 1.4 -> 1.1 | fixed with the above |
| aliked-lightglue (fp16) | 117 | 21 (18 %) | maps / keypoints / describe 4.5 (4 %), rest is graph building inside `mx.eval` | below bar |
| aliked-lightglue (2000x1500 pair) | 162 | 40 (25 %) | `_blur_matrix` Python loops 2 x 1.2 ms per image, rest graph building | below bar (4 %) |
| disk-lightglue (fp16) | 300 | 15 (5 %) | nothing above 1 ms | below bar |
| aliked-flexglue (fp16) | 730 | 39 (5 %) | `mx.async_eval` of the ConvNeXt blocks 61 ms per image (queue back-pressure, GPU) | below bar |
| xfeat (fp32) | 9.9 | 3.7 (37 %) | graph building 1.6, keypoint ranking (`flatnonzero`, partition, `argsort`) 0.5, `sample_bicubic` weights 0.4, mutual NN 0.2 | below bar (about 1 ms NumPy) |
| xfeat (2000x1500 pair, long side 1600) | 82 | 16 (19 %) | `resize_long`'s `_blur_matrix` 6 ms (7 %), the rest GPU | below bar |
| xfeat-lighterglue (fp32) | 66 | 13 (20 %) | graph building of the 9 layers, `_dense_maps` 1.6 | below bar |
| alltracker-tiny (fp16, 6 frames) | 3110 | 108 (3 %) | the thread is blocked in `mx.async_eval` / `mx.eval` | GPU bound |
| alltracker-tiny (8 frames 512x512) | 3955 | - | as above (profile: 76 % "host" is that blocking) | GPU bound |
| locotrack-s | 60 | 4.3 (7 %) | nothing | GPU bound |
| cotracker3-online / -offline | 224 / 199 | 8 / 5 (4 / 3 %) | nothing | GPU bound |

Fixed (host-only, bit-identical, CHANGELOG): the MediaPipe `warp` (`mediapipe_face/host.py`, shared by face and hand):
row gathers from a window of just the pixels the crop reads, one weight per value, same operations and order; 608
random crops equal as bytes, model outputs equal as bytes, face 12.7 -> 9.9 ms warm, MLX peak unchanged.
Not changed (below the 10 % bar of avoidable NumPy work): `shared.lightglue.mlx._blur_matrix` rebuilds its antialias
matrix in a Python double loop on every call (n x n dense matrix, 1.2 ms for 1500, 5.9 ms for 4000 samples; 3-7 % of a
call at 2000x1500, nothing at 384x512 because no downscale happens): an `lru_cache` on `(n, f)` would be a free
bit-identical win if wanted, but the dense n x n matmul (not bit-reproducible by a 3-tap sum without a check per
size) is the larger cost; FlexGlue's `async_eval` wait is the ConvNeXt on the GPU; XFeat's remaining NumPy is under
1 ms. Not run: `yolo-seg` and `rtmdet-ins` (no such model in this repository, no weights cached), `locotrack` /
`cotracker` / `alltracker` at 512x512 beyond alltracker-tiny (the same blocked-thread shape), `mediapipe-hand-landmarker`
with a hand in the frame (no hand golden image; the crop is covered by the random-crop comparison).

### Round five: the small items round three and four left (2026-12-06)

Each item is checked against the old code in the same process (`np.array_equal` on every output, the golden input plus
random / flipped images), warm best of 15, MLX peak from `mx.get_peak_memory()` after a reset.

| item | before -> after warm ms | MLX peak | bit-identity | verdict |
| --- | --- | --- | --- | --- |
| `lightglue.mlx._blur_matrix` cached by `(n, f)` (`resize_long`, 2000x1500 -> 1024) | 10.0 -> 6.3 | 64-89 -> 91 MB (the cache keeps about 25 MB resident; the peak of one call is the same within noise) | equal to the uncached resize on 4 sizes | done |
| RPN stable `argsort` (Mask R-CNN fp16 / fp32; Faster R-CNN fp16 / fp32) | 153.4 -> 140.9 / 178.4 -> 160.0; 150.5 -> 137.1 / 175.9 -> 157.8 | 406 / 811 and 401 / 800 MB unchanged | boxes, scores, labels, masks equal on 5 images; `top_k_stable` equal to the stable argsort on 3000 random arrays (ties, signed zeros, NaN, inf) | done |
| RT-DETR family top-k (`dfine-n-coco` fp16 / fp32) | 11.1 -> 9.3 / 13.1 -> 11.8 | 63 / 113 MB unchanged | outputs equal on 5 images | done |
| RF-DETR top-k (`rf-detr-n-coco` fp16 / fp32; LW-DETR shares the change, not timed) | 17.9 -> 15.9 / 19.3 -> 18.2 | 101 / 164 MB unchanged | outputs equal on 5 images | done |
| PP-OCR `crop_quads` (`ppocrv5-mobile`, `ppocrv5-server`) | 36.2 -> 33.0, 110.0 -> 107.2 (the crops alone 6.4 -> 3.2) | 123 / 250 MB unchanged | crops equal as bytes, golden page + 300 random pages (and chunk 1000); detections and texts equal | done |

The top-k is `detection._nms_host.top_k_stable`: `np.partition` for the k-th largest value, then a stable sort of only
the candidates at or above it, so equal scores keep the ascending-index order of the full stable sort (a NaN in the
input falls back to the full sort). The device-side `mx.argsort` of the RT-DETR / RF-DETR two-stage selection
(`_rtdetr_mlx._select`, `rfdetr/mlx_net.py`) is a GPU sort and untouched. `crop_quads` packs each pixel into one
uint32 when the image is not much larger than the crops' taps (otherwise the old per-tap gather, batched over all crops),
and the 16 taps are one gather plus an int32 `einsum`: the sums are exact integers, so the order does not matter.


## Round six: SAM 3D Body backbone on MLX (2026-12-06)

`sam-3d-body-dinov3-h@1`, MLX fp16 portable, golden photo with its one box, warm cache, M1 Pro: warm call 1657 ms best
(1712 median of 5), MLX peak 2328 MB; deviation from the golden: vertices max 0.00056 (mean 7e-5), keypoints_3d max
0.00051 (mean 1e-4). About three B=1 backbone passes (about 1.43 s of the 1.66 s). The run stopped on the swap guard
(swap grew to 3.9 GB of 5.1 GB) before any change; findings below are measurements only, no code changed.

| part of one backbone block (B=1, 1029 tokens, 14.76 ms) | ms | verdict |
| --- | --- | --- |
| qkv / proj / w12 / w3 GEMMs | 2.5 / 1.0 / 6.5 / 3.5 | 3.3-4.2 TFLOPS fp16, near the M1 Pro peak |
| RoPE kernel + `mx.fast.scaled_dot_product_attention` | 1.8 | fused already (about 3 TFLOPS) |
| LayerNorm (each) / SwiGLU kernel | 0.23 / 0.42 | residuals, casts, norms, SwiGLU together under 9 % of a block |
| per-pass overhead outside the 32 blocks | about 7 ms | below bar |

- Nothing in attention, norms, LayerScale (folded into the weights) or the fused RoPE / SwiGLU kernels reaches the 10 %
  bar. A GEMM epilogue with the residual add is not available through `mx.addmm`.
- Crop batching: B=3 costs 454 ms per crop against 478 ms at B=1 (about 5 % per crop). The two hand crops are two
  sequential `Pipeline.features` calls; one B=2 call would save at most about 25-50 ms of 1657 (1.5-3 %), needs a
  restructure (both hand crops before the first hand decode) and its bit-identity is unchecked. At 15 boxes the chunks
  are `CHUNK=8` (`params.py`); larger chunks gain at most the same 5 % per crop and raise the peak. Not done.


## Round seven: cold start and new-size delay of the body models (2026-12-06)

`sam-3d-body-dinov3-h@1`, `gem-x-body@1`, `nlf-l@1`: MLX, fp16, warm conversion cache, `set_outputs("numpy")`, torch not
imported, golden photo (512x512 uint8, its one box), fresh process per row, M1 Pro. "New size" is the same photo cut to
512x448 after a warm call; "2 boxes" a second, shifted box on the same image (GEM-X, NLF; not run for SAM 3D Body, whose
three passes per person would pass the 4 GB footprint). Loads are with the conversion files in the page cache; read cold
they cost 0.3-2.7 s more (the file reads, which are the floor).

| model | load before -> after (s) | first call (s) | warm (s) | new size first call | 2 boxes first / warm | MLX peak (MB) / max RSS (MB) | verdict |
| --- | --- | --- | --- | --- | --- | --- | --- |
| sam-3d-body-dinov3-h | 0.71-0.83 (1.18 once) -> 0.24 | 1.68-1.72 -> 1.64-1.65 (warm 1.57) | 1.570 -> 1.569 | 1.57 (no delay) | - | 2207-2220 -> 2208-2225 / 2900 -> 2290 | done |
| gem-x-body | 0.42 -> 0.23 | 0.225 -> 0.216-0.235 (warm 0.151) | 0.151 -> 0.151 | 0.151 (no delay) | 0.278 / 0.259 (+19 ms over warm of B=2) | 1854-1863 -> 1854 / 2091 -> 2033 | done |
| nlf-l | 0.096 (0.42 page-cold) | 0.113-0.148 (warm 0.040) | 0.040 | 0.041 (no delay) | 0.073 / 0.067 | 382 / 366 | below bar |

What the load was made of (cProfile, warm page cache):

- SAM 3D Body, 0.70 s: reading the two cache files 0.34 s, of which 0.28 s the 694 MB MHR file (the 660 MB dense
  pose-corrective output layer, almost all zeros), and `host._BlockLayer.__init__` 0.22 s (a `!= 0` scan of those 660 MB
  and the block gather). Now the conversion cache stores the layer as its blocks (`_BlockLayer.tables()`, 49 MB file,
  layout `mhr-v2`) and `from_tables` rebuilds it; the dense weight is never read again. Load 0.24 s (0.13 s weights read,
  0.06 s imports, the rest the two sparse rigs), max RSS 2.9 -> 2.3 GB.
- GEM-X, 0.45 s: the SOMA rig 0.20 s (`soma_rig.read_template` 0.11 s of regex / `np.array` over the USD text, the
  rest `build`), the three cache reads 0.10 s, imports 0.08 s, `Fitter` / `Body` 0.03 s. The rig now comes from the
  conversion cache (`soma-rig-v1`, tagged with the hash of `soma_rig.py` and of SOMA's template and twist files, 15
  arrays plus the twist's 10; dtype and bytes round trip equal). The earlier "about 4 s" of rig preparation is the
  regressor solves cached in `0bb263a8a`; what was left was this 0.2 s.
- NLF-L: only the 236 MB read (0.1 s warm); nothing host-side.

Bit-identity (old code against new, fresh processes, `fastforks.set_outputs("numpy")`): SAM 3D Body, all 25 result arrays of
the golden call and of the 512x448 call equal as bytes in 3 runs; GEM-X: the rebuilt `Rig` equals `soma_rig.load`'s in
every field (dtype, shape, bytes) and 16 of 17 result arrays are equal as bytes in every run. `vertices` is not
reproducible even by the unmodified code: two runs of the old code differ at 0.07 % of the values by one ulp (max 6e-8
m), because the final `.at[].add` scatter of `mlx_soma.correctives` is an atomic add; the new code differs from the old
by the same amount as the old from itself. Warm times and MLX peaks unchanged (table).

Not changed (below the bar, or not host work):

| item | what it is | verdict |
| --- | --- | --- |
| first call 1.65 -> 1.57 s warm (SAM), 0.22 -> 0.15 (GEM-X), 0.13 -> 0.04 (NLF) | the first backbone / EfficientNet evaluation: Metal pipeline states for each kernel shape, 5 % (SAM), 33 % (GEM-X), 70 % (NLF) of the first call; MLX does not store them across processes, and a warm-up forward moves the cost into `load` (nothing to overlap it with once the weights are read) | below bar |
| new image size | the crops are a fixed 256 / 512 px, the image only reaches the GPU crop (GEM-X) or the host crop (SAM, NLF): no delay (0 to 2 ms) | none to fix |
| new box count (GEM-X B=2, NLF B=2) | a new batch shape: +19 ms (GEM-X), +6 ms (NLF) over the warm call | below bar |
| SAM 3D Body remaining load | 0.24 s: weights 0.13 s (file read), imports 0.06 s | floor |

The superseded conversion file `sam-3d-body-dinov3-h-r1-352e271a6c42-mhr-v1-f32.safetensors` (694 MB) is still in
`$FASTFORKS_CACHE/mlx/pose/sam3dbody/` (`FASTFORKS_MLX_CACHE_KEEP=1` was set); the first load with the new code converted
`mhr-v2` (6.4 s once, needs torch) and the GEM-X rig file. A user's cache needs this one-time reconversion.

## Round eight: load-time survey of every cached MLX model (2026-12-06)

Method: every variant with a current conversion cache file under `$FASTFORKS_CACHE/mlx` (553 listed, 313 measured), one
fresh process each, `fastforks.set_outputs("numpy")`, fp16 where the model has it, warm page cache, the second of two
process runs taken; the load wall time includes the `mlx` import (about 0.04 s). A guard on `convert_cached` made a
cache miss a skip, so nothing was converted or downloaded. 240 variants were skipped (cache file of the current source
hash missing: rtmpose-v1 25, rtdetr-v4 17, rfdetr-detection-v2 9, grounding-dino-v1 8, cnn-repvit-v1 7, fastacv-v1 6,
selective_igev-v1 6, others) or have a chosen-dtype file over 2.2 GB (siglip2-g16-384, anysplat, vggt, pi3,
lingbot-map, mapanything, sam3 detector, sapiens2, gem-x f32). No source was changed in this round.

Almost all measured models sit at the floor: 0.02 to 0.10 s, of which 0.04 s is the `mlx` import and the rest the lazy
file read. Outliers (load minus file read, file read at about 2 GB/s):

| model | load | file | what the time is | verdict |
| --- | --- | --- | --- | --- |
| totalsegmentator-v3-total-small | 0.81 s | 133 MB | `import torch` 0.45 s (top-level in `model.py`), 5 fold reads 0.22 s, Winograd weights 0.19 s | torch is needed at call time (cubic resample, `F.interpolate`): a lazy import only moves the cost to the first call |
| nninteractive | 0.74 s | 205 MB | same: top-level torch, Winograd weights | same |
| totalsegmentator-v3-total / -3mm / -6mm / -small-3mm | 0.61 to 0.79 s | 27 to 312 MB | same as v3-total-small | same |
| siglip2-b16-256-text / l16-256-text | 0.55 / 0.59 s | 0.75 / 1.76 GB | `Tokenizer.from_file` about 0.5 s (262k-entry vocabulary, Rust, holds the GIL) | a background thread gave no overlap (tried, reverted); bit-identical but no win |
| totalsegmentator-total (v2, torch-free) | 0.25 s | 0.16 s read | 5 nets: `weights3d` / `weights` 0.21 s of 0.26 s `_net` time (180 calls, one `mx.eval` each, host float64 or GPU transform) | candidate: transform once at conversion (store Winograd-domain weights) or batch the evals; touches `kernels/conv_mlx/ops.py`, which forces reconversion of every model using it, so not done offline here |
| lineart | 0.12 s | small | `mlx_net.__init__` 0.10 s, `mlx` import 0.045 s | first-load overhead, below bar |
| densenet121.tv_in1k | 0.12 s | small | `libnet/mlx_cnn` classic conv prep 0.09 s | below bar |
| aanet-sceneflow | 0.09 to 0.16 s | small | mlx import 0.046 s, thaw 0.014 s | noise |

Fixed: none (no outlier is both avoidable and cheap to verify offline). Best next step: store the Winograd-domain
weights of the 3D nets in the conversion cache (saves about 0.2 s on the totalsegmentator and nnInteractive loads, at 4x
the file size for those layers), and make the v3 torch import lazy only if a path without torch is ever added.

## Round nine: interpolation, matting, depth, tracking host share (2026-12-06)

No source changed: nothing found. Method as round four: MLX fp16 portable, `set_outputs("numpy")`, uint8 NumPy input
(400x600 gradient plus noise; trackers: `tests/synth.clip` 8 frames 256x256, 3 queries; ViTMatte a disk trimap,
MatAnyone a disk mask), fresh process, warm best of 5-7, main-thread CPU from `time.thread_time()` (graph building and
kernel encoding included, GPU wait excluded), cProfile of 5 calls.

| ref | warm ms | main-thread CPU ms (share) | where the CPU goes |
| --- | --- | --- | --- |
| rife-4.26 | 14 | about 1.6 (11 %) | `np.pad`, `astype` 0.2 each; nothing above 0.3 |
| ema-vfi-small / film / gimm-vfi-r | 60 / 386 / 1117 | under 3 % | GPU bound |
| u2netp / isnet-general-use / inspyrenet-fast | 23 / 114 / 98 | 2.7 (12 %) / 6.5 (6 %) / 12 (12 %) | graph building of the stepped blocks |
| birefnet-lite / ben2 / vitmatte-s / matanyone | 264 / 817 / 51 / 476 | 25 (10 %) / 39 (5 %) / 4.4 (9 %) / 57 (12 %) | graph building, stepped `mx.eval` waits |
| depth-anything-v2-l, distill-any-depth-s, da3mono-large, midas-beit-l-512, metric3d-vit-l, zoedepth-nk, unidepth-v2, video-depth-anything-s, moge-2-vitb, pointdit-b, lotus, marigold-normals, depthfm | 74 to 3211 | 2 to 7 % | GPU bound; `zipdepth-base` 9.2 ms, 1.3 CPU (14 %) |
| tapir / bootstapir / locotrack-b / track-on2 / tapnext-pp | 110 / 171 / 78 / 706 / 1045 | 19 / 13 / 28 / 10 / 4 % | graph building (21 / 22 / 22 / 70 / 43 ms); the eval-bound `_block` / `frame_features` hold the rest |

No NumPy / cv2 hot spot in any of these: the top `tottime` entries are the blocking `mx.eval` calls (stepped,
memory-bounded pipelines; they were chosen to cap the peak). The remaining CPU is MLX graph building, which only
`mx.compile` of the block functions could cut (risk to peak memory and bit-identity, not a host-array fix; tapir /
locotrack-b at 20 ms of 78-110 ms would be the first candidates).

First call and new input size (400x600 first, then 360x640 and 432x640 / 380x500 / 720x1280 for the interpolators):
no per-size delay in any of them. The first call costs 50 to 100 ms over warm in the depth models (Metal pipeline
states, plus positional tables 6-48 ms from `dinov2_table` / `bicubic_host`, rebuilt once and then reused) and does not
repeat at a new size; the interpolators show 0 to 15 ms at a new size. A first call of 1 to 3 s (ema-vfi-small, track-on-r)
was the cold file read of the weights, not host work (the second process was 100 ms / 760 ms).
Not run: models needing a second input of real data (`prompt-depth-anything`, `any2full`, `omni-dc`, `lingbot-depth-dc`:
depth prompts), `depth-pro`, `da3-giant` (memory), `alltracker` / `cotracker` (round four).

## Round ten: `mx.compile` of the tracker blocks (2026-12-07, no change)

Trial: cut the 20 ms of MLX graph building in `tapir` / `locotrack-b`. Setup as round nine (fp16 portable, 8 frames
256x256, 3 queries, fresh process, 9 warm calls, `time.thread_time()`). Baseline `tapir`: warm min 110-119 ms, CPU
19.4 ms, MLX peak 461 MB; `locotrack-b`: 80 ms, CPU 21 ms, peak 454 MB.

- `tapir` mixer block as one `mx.compile`d function with the weights as inputs (the 12 equal blocks share one trace;
  `_tconv` and `_gelu` were already compiled, the `mx.eval` between blocks kept so the peak holds): outputs
  `np.array_equal`, peak 461 MB unchanged, but warm and CPU did not move (3 interleaved pairs, min 112.0 / 111.8 /
  110.9 against 114.2 / 110.5 / 109.9 ms; CPU 19.4 against 19.4 ms). Reverted.
- Why nothing is left: the elementwise pieces of both nets are already compiled; the CPU that remains is the per-sample
  `channel_stats` / conv / pad dispatch of the stepped backbone `_block` (`mx.eval` inside, so it cannot be compiled
  without losing the per-group memory cap) and the per-iteration grid sampling. `locotrack-b`'s profile shows
  `frame_features` 56 ms per call (mostly the blocking evals), `track` 11, `encode` 5; no repeated pure-graph block
  outside the stepped ones. Not tried: compiling across the `mx.eval` steps (the peak would rise, see rows 15 / "parts").

## Round eleven: restoration, segmentation, promptable, flow, stereo, classification, retrieval, edges (2026-12-07)

Method as round nine (MLX fp16 portable, `set_outputs("numpy")`, uint8 NumPy input from the RAFT golden's 384x512 photo
(restoration 128x192 and 768x1024, stereo 256x384 with the golden pair, SAM-family one centre point), fresh process,
warm best of 7, `time.thread_time()` for the main-thread CPU, cProfile of 5 calls, then the same call at a size 16 px
smaller for the new-size delay). About 110 variants measured.

| family | warm ms | main-thread CPU (share) | verdict |
| --- | --- | --- | --- |
| flow (raft-small / large, sea-raft-s, gmflow, memflow, memfof, flowseek-t, neuflow-v2, recover-mn, flowformer, megaflow) | 35 to 5836 | 3 to 19 ms (1 to 12 %) | graph building; `waft-a1` 53-58 ms (15-17 %) is `cspnext.run` / `mlx_vit.__call__`, blocking evals |
| stereo (22 nets) | 12 to 1200 | 1.6 to 45 ms (3 to 28 %) | the 20-28 % ones (`fast-acvnet`, `aanet`, `rt-monster-plusplus`, `hitnet`) are 3 to 10 ms of graph building / `mx.eval` waits |
| segmentation (13) | 12 to 1214 | 1 to 21 ms (1 to 19 %) | graph building; segformer / bisenet new size +13 / +18 ms, see below |
| restoration (12 SR / deblur nets, 128x192) | 12 to 551 | 2 to 93 ms (4 to 19 %) | `swin_sr` `run` (hat-s 93 ms, drct 48) is kernel encoding, not host work; at 768x1024 `np.clip` of the x4 output is 25 ms of 596 (4 %) |
| promptable (sam-vit-b, sam2.1 small / base+, edgetam, sam-hq-vit-b, mobile-sam, clipseg) | 27 to 370 | 2.5 to 16 ms (4 to 22 %) | `embed` / `predict` evals; MobileSAM as round three |
| classification (17), retrieval (megaloc, boq), edges (6) | 3 to 74 | 1.1 to 6 ms | floor of 1.5-2 ms (`antialias_host`, `np.array`); share only high because warm is 3-5 ms |

Not run: `big-lama` (needs a mask), `gfpgan` / `codeformer` (512 px minimum, face inputs), `psmnet` (241 px minimum),
`efficientvit-sam` (float32 only, no float16 run), `insid3` (reference-image API), `seedvr2`, the features family.

Found and fixed (host-only, bit-identical): the new-size delay of the models that call `shared.mlx_aa._aa_matrix`. It
ran one Python iteration per output row (`arange`, filter, two `w.sum()`), 2.5 to 6.8 ms per axis, 5-7 ms of an 18 ms
first call at a new size for `bisenet-face-parsing` (the profile: `_aa_matrix` 5 ms, 2048 `sum` calls). Now the rows
of equal window length (two or three groups per call) are one 2-D block, the same elementwise weights and the same
last-axis sums; 3856 cases `np.array_equal` against the old function (230 size pairs, align_corners, scales, bilinear and
bicubic), 0.2 to 2.1 ms per axis, bisenet new size 18.7 -> 14.6 ms, warm and MLX peak unchanged. The copies in
`sam2/mlx_video.py` and `sam3/net/mlx_tracker.py` (`aa_matrix`, bilinear only, per-size once) were left alone: a second
family would have to import the shared function and list it in `uses`, for a one-time 2-3 ms.

No first-call or new-size delay above 15 ms remains in these families beyond the Metal pipeline warm-up (30 to 90 ms of
CPU on the very first call, repeating in no later call); the 1-6 s first calls (`s2m2-s`, `raft-stereo`, `megaflow`) are
cold weight reads, not host work (`megaflow` 5.8 s warm is GPU).


## Round twelve: peak memory, small weights and large peaks (2026-12-07, no change)

Survey from the M1 Pro speed rows (`docs/data/speed/apple-m1-pro-mlx-16gb.jsonl`, fp16 portable, peak footprint minus
load footprint), then re-measured in-process (`mx.get_peak_memory` after `mx.reset_peak_memory`, 3 warm calls, MLX active
weights after load, outputs hashed). Families already audited (stereo, flow, restoration, TotalSegmentator) skipped.

| model | input | weights MB | peak MB | warm ms |
| --- | --- | --- | --- | --- |
| film | 1080x1920 | 93 | 5063 | 2440 |
| ema-vfi | 1080x1920 | 126 | 3613 | 1315 |
| gimm-vfi-r | 1080x1920 | 39 | 2767 | 10420 |
| resplat-base-re10k | 8 views 256x256 | 426 | 4917 | 10570 |
| depth-pro | 994x1482 | 1809 | 4508 | 4365 |
| nnfoundation-cnn | 200x200 | 172 | 2938 | 2247 |

Tried, outputs bit-identical (`np.array_equal` / same digest), all rejected on warm time (limit 1.5 %):

- film: the lazy graph per stage peaks at extract 4443, flows 5063, fuse 2466 MB; evaluating every conv gives 2529 /
  3434 / 1855. Evaluating the finest sub-levels of `_extract` (peak of that stage 4443 -> 2842, whole call unchanged)
  cost +2 %; evaluating the first layer of the finest predictors and the warped features in `_flows` gave 5063 -> 4690
  MB at +1.5 % (3 interleaved pairs, 2440 -> 2477); both +2.5-3.5 %. `async_eval` in place of `eval`: no peak change.
- resplat-base: the peak is `LowresAttn`'s 3x3 conv in the refinement (256 -> 256 channels over 8 x 256 x 256 pixels:
  im2col transient 1.9 GB, every other stage <= 4.0 GB). One view per evaluated band: 4917 -> 4205 MB, +1.4 / +1.9 /
  +1.4 % warm (10570 -> 10736); two views per band: 4394 MB, +1.2-1.4 %. Without an evaluation per band MLX keeps all
  the bands' im2col buffers (no gain). Not kept.
- depth-pro (ViT-L at 1536 px, 2.7 GB above weights) and nnfoundation-cnn were not tried: no staged tail found in the
  first look, nnfoundation is the audited nnU-Net family; ema-vfi / gimm-vfi-r were left (peak below 3x weights + 3 GB
  of 1080p maps).

## Round thirteen: GPU time of gimm-vfi-r, film, ema-vfi (2026-12-07, no change)

Per-stage `mx.eval` timing at 1088x1920 fp16 (M1 Pro, warm; scripts not kept). Result: all three are bound by MLX's
convolution throughput; no non-fused attention, slow gather, fp32 upcast or copy was found that is worth a kernel.

- gimm-vfi-r 10.4 s: `_final` (full-size decoder, 8 row bands) 6.7 s, RAFT 1.95 s (20 steps x 93 ms), flow at t 0.93 s
  (context / residual encoders 0.52, splat 0.22, SIREN 0.19), encoders 0.5, init decoder + updates 0.32. In `_final`
  the 27 resblocks cost 5.35 s; per band (170 rows) a resblock is 212 ms, of which the three 256 -> 256 3x3 convs
  are 3 x 56 ms (6.9 TFLOP/s, about the chip's ceiling), the two 64-channel side convs 17 ms, the two concatenations
  9 ms (a `slice_update` instead is 3.5 vs 4.6 ms: about 0.15 s in all, not tried end to end). RAFT's step is also
  GEMM-bound (GRU 1 x 5 / 5 x 1 convs 11.8 ms at 3.6 TFLOP/s; the correlation windows kernel 23 ms of 93).
- gimm-vfi-r with `conv_mlx` Winograd F(4,3) (bias + PReLU + residual fused) for the nine 256 -> 256 convs of the
  three resblocks: warm 10.46 -> 8.96 s (-14 %), but max abs diff 0.133 (mean 0.0045, 44.5 dB) against the direct
  conv output and the call peak 2901 -> 3093 MB. Rejected (accuracy and memory); F(2,3) was slower than the direct conv
  on a 256 -> 256 band (56 vs 53 ms).
- film 2.45 s: extract 0.51, flows 0.84 (predictors 0.82), fuse 1.13 s. Per-conv rates: the big fuse convs run at
  3.5-3.8 TFLOP/s, the finest predictors' first convs (64 -> 32 at 1088x1920, 192 -> 64 at 544x960) at 1.2-2.4 TFLOP/s
  (0.22 + 0.19 s). Tried in isolation: one conv on the concatenated pair (slower: 188 vs 171 ms, the concat itself
  costs), Cout padded 32 -> 64 (no gain). Only a hand-written implicit-GEMM kernel for narrow Cout could win about 0.1 s.
- ema-vfi 1.32 s: the backbone is 0.6 s eager (conv stages 0.16, attention blocks 0.04-0.06 s each at 256 / 512
  channels); the windowed attention core itself is 7.5 / 4.2 ms per block, the rest of a block is the linears (flop
  bound). Nothing for `mx.fast.scaled_dot_product_attention`: the motion branch shares the attention weights (one
  product against `[v, cor]`), so a fused kernel would need the probabilities twice.

## Round fourteen: cold-start / load time (2026-12-07)

Method as round eight: one fresh process per variant (`mode="portable"`, `device="mlx"`, fp16 else default dtype), second
of two runs, warm page cache, `mlx_cache.file_name` guarded so a missing current-hash file is a skip (nothing converted,
nothing downloaded; files over 2.2 GB skipped). 625 refs: 343 measured, 272 skipped (stale or no cache file), 10 big.
Nothing but the six TotalSegmentator v3 / nnInteractive refs imports torch (top-level in `model.py`, needed at call time).

Slowest (load s): seedvr2-7b 2.7 and -3b 0.54 (`mlx_weights` reads of the streamed blocks from disk: I/O floor),
totalsegmentator-v3 x5 0.56-0.73 and nnInteractive 0.64 (torch import, round eight), siglip2 b16 / l16 text 0.48 / 0.53
(tokenizer, round eight), ppocrv6 medium / small / tiny 0.33 / 0.22 / 0.17 (new: see below), totalsegmentator-total 0.21
(Winograd weights, round eight, needs `conv_mlx/ops.py`), loma-g 0.18 (724 MB file read, 0.13 s in `_read_cached`: floor),
sam-3d-body 0.17 and gem-x-body 0.16 (floors, round seven), pi3 / megaflow / depth-pro 0.12-0.13 (file read of 1.9 GB).
Everything else is 0.02-0.11 s.

Done: `ppocrv6` was the one family that converted its weights on every load (profile: 801 `swin._cast` calls 0.2 s, 52
reads of the parameter files 0.17 s cold); it now uses the conversion cache (see CHANGELOG). 0.17 / 0.22 / 0.33 ->
0.057 / 0.064 / 0.075 s, outputs equal as bytes, peak unchanged, no torch. Left: the 272 refs without a current-hash file
could not be measured offline (rtmpose-v1, rtdetr-v4, rfdetr and others as in round eight).


## Round fifteen: the 272 refs without a current-hash cache file (2026-12-07)

Of round fourteen's 272 unmeasured refs, all have their upstream weights on disk (offline, nothing downloaded); 123 are
under 150 MB. Each of the 123 was loaded in two fresh processes (`mode="portable"`, `device="mlx"`, fp16 else default
dtype): the first converts and writes the cache file, the second is the cached load.

Second-process load: 0.017-0.089 s for all 123 (slowest: deim / dfine m, n, s 0.077-0.089, rf-detr-seg 0.055, selective-igev
0.053, shufflenet 0.066, coatnet 0.064, hgnetv2 0.06). None above 0.1 s, none imports torch. First load (conversion): 0.3-3.8 s;
dominated by importing torch (and `transformers` for lw-detr, cProfile of lw-detr-tiny: 1.8 s of 4.9 s under
`transformers` import, the rest torch / torchvision / scipy imports): lw-detr 2.8-3.8, rf-detr 3.0, tiny_vit_21m_512 3.3,
coatnet 1.7-2.6, convnext / fastvit / focalnet 2.1-2.3, most others 0.6-2.0. That is a one-time cost per cache entry and
needs torch to read the checkpoints, so no code change: no win this round. The other 149 refs are over 150 MB and were
not measured. The 124 measurement cache files (4.7 GB) were deleted by hand afterward. Swap stayed at 3.3-3.4 GB used.

## Round sixteen: per-op GPU hunt in the depth-anything-v2 head (2026-12-07, no change)

Per-stage `mx.eval` timing of the DPT head, fp16 portable, 518x700 (M1 Pro, warm best of 5; scripts not kept).

| stage | dav2-s ms | dav2-l ms | rate (l) |
| --- | --- | --- | --- |
| encoder | 41 | 369 | GEMM bound |
| fuse3 / 2 / 1 / 0 | 0.5 / 0.9 / 1.9 / 6.1 | 1.1 / 4.1 / 11.5 / 36.8 | unit convs 6.6 TFLOP/s |
| out1 conv (3x3) | 2.6 | 15.3 | 4.6 TFLOP/s |
| bilinear up h / w (full size) | 1.6 / 3.2 | 7.3 / 13.5 | bandwidth, gathers |
| out2 conv (Cout 32) + ReLU | 3.0 | 15.6 | 1.7 TFLOP/s (s: 2.2) |
| out3 (fp32, 32 -> 1) | 0.9 | 1.0 | |

Found: the head's gather-based `resize` is the only stage far from the chip: portable 58.4 / 480 ms against 53.8 / 456
ms with the `dpt_mlx` Metal kernel (compiled forward; 8 % / 5 % the kernels runner already has). Tried, all rejected:

- `a + (b - a) * t` as an `mx.compile`d function: bit-identical and 25 % faster eager (resize 20.3 -> 15.3 ms at
  296x400x128 -> 518x700), but the engine's forward is already compiled, so the three operations are fused there:
  full engine 58.6 -> 59.4 ms (s), 468 -> 464 ms (l), no gain.
- One pair-gather per axis: same as two gathers. Resize per axis as a matmul with the interpolation matrix (fp16, fp32
  accumulation, max abs diff 0.006 on unit-variance data): faster for C >= 64 (H pass 3.1 -> 1.5 ms, W pass 6.6 -> 3.6
  at 148x200x256) but slower for C = 32 at the W pass (2.6 -> 5.1); summed over the head about 9 ms of 468 (dav2-l, 1.9 %)
  and about 1 ms of 58 (dav2-s), below the 3 % bar, and not bit-identical.
- out2 conv (the narrow-Cout 3x3, 1.7 TFLOP/s) as one GEMM to 9 x 32 channels plus shifted adds: 14.3 ms against 14.7 for
  `mx.conv2d` at Cin 128, 9.6 against 2.8 at Cin 32 (the 208 MB intermediate); no gain.

Not looked at: rtdetr, rtmpose (depthwise already in `graph_mlx`), the sam-vit-b decoder. Swap stayed at 2.6-2.8 GB.

## Round seventeen

Per-stage `mx.eval` timing of the decoders and heads not yet covered (M1 Pro, fp16, warm; scripts not kept).

Win: RT-DETRv2 / D-FINE / DEIM `_select` ran the box head on all 8400 memory rows and then took the top 300; it now runs on the gathered rows (bit-identical, `np.array_equal`, batch 2). rtdetrv2-l 51.4 -> 49.9 ms (-2.8 %), rtdetrv2-s 24.1 -> 23.7 (-1.8 %), dfine-m 28.0 -> 26.9 (-3.7 %); peak unchanged. rtdetrv2 is borderline against the 3 % bar, D-FINE / DEIM clear it. The decoder layers are latency bound (about 1.2 ms each, msda 0.35).

Not wins:

- RF-DETR: `_two_stage` is already gather-first, decoder layers already async-pipelined.
- fast-acvnet (384x1248, 107 ms): `concat_stem` conv3d (1,24,96,312,32 -> 16) 15.7-17.4 ms at 1.1 TFLOP/s (16 %). Depth taps folded into channels + conv2d 15.6, three conv2d summed 17.8, K-chunked fold 15.5, plain GEMM N=16 same time as N=32; `mlx_stereo._wino3d` 106.6 vs 107.0 ms total, peak 893 -> 1026 MB, max diff 58. All rejected.
- raft-small (448x1024, 87 ms): 12 iterations x 4.8 ms (corr 1.0), fnet 10.2, cnet 6.5. The per-iteration `mx.eval` costs most. `async_eval` -5 % but peak 190 -> 271 MB (large 197 -> 355); eval every 2 iterations 87.0 -> 84.1 ms at 448x1024 but at 1088x1920 peak 452 -> 772 MB with no speedup. Reverted.
- rtmw-x-384 (batch 4, eager 151.6 ms): head 42.6 ms, `final_layer2` (24x18x960 -> 133, 7x7, fp32 by design) 19.7 ms at 1.1 TFLOP/s; fp32 GEMM with huge K is 33 ms against 7.4 fp16. Padded Cout, grouped split-K (3x slower), chunked sums, per-tap GEMM (17.9) and im2col (82) no better. Needs a custom fp32 kernel or an fp16 head (card rules it out). rtmpose-m head 2.4 of 18 ms.

ViTPose head and SAM / SAM 2 prompting: see "Tried and left".

## Cold start re-measured (2026-12-08, no change)

M1 Pro 16 GB, float16, one process at a time. Never built = every source library forced new (a dylib that swizzles
`newLibraryWithSource:options:error:` and prefixes a random comment); evicted = the next run of the unchanged source
after that one; filled = the run after. First call in s, never built / evicted / filled (warm): s2m2-s 12.8 / 8.0 /
1.45 (1.41), rt-monster-plusplus 12.1 / 4.6 / 0.64 (0.57), mvsplat-re10k 3.9 / 2.6 / 0.57 (0.51), las2-s 4.2 / 2.5 /
0.16 (0.12), ppocrv6-medium 5.4 / 2.6 / 0.92 (0.88), ppocrv5-mobile 4.6 / 1.8 / 0.29 (0.21), ppocrv5-server 4.3 / 2.3 /
1.25 (1.19), mocha-v2 9.4 / 6.0 / 5.0 (5.0), recover-rn 1.8 / 0.73 / 0.39 (0.36), unidepth-v2-vitl14 2.2 / 1.3 / 0.97 (0.94).

- The 200-380 ms "filled cache" extras of recover-rn, unidepth and ppocrv5-server did not reproduce (30-60 ms): they
  were partly evicted libraries.
- Never built, library compiles are most of the first call: an `mx.compile` library takes about 0.22 s (MLX's preamble
  and some twenty kernel variants each), a custom kernel about 0.045 s. Most fused libraries here hold one or two ops.
  No exact duplicate sources. Constant-only duplicates: only s2m2's two pairs (0.4 s of 12.8, left again).
- Custom template variants: `graph_dwconv` by channel count (13-18 libraries in ppocr, las2, mocha; 0.6-0.8 s never
  built). Not changed: the shared hot kernel of many families, and by the 2026-12-05 finding custom sources stay cached,
  so only the very first run on a machine would gain.


## Tried and left (2026-12-08, M1 Pro 16 GB)

- Unfolded 3 x 3 GEMM (`shared/mlx_unfold.py`) on other ports (2026-12-09, M1 Pro 16 GB). Micro-benchmark, float16,
  median of 8 after 2 warm-ups, `mx.conv2d` ms / unfolded ms (ratio above 1: unfolded wins):

  | map (pixels) | channels in -> out | conv2d | unfolded | ratio |
  | --- | --- | --- | --- | --- |
  | 64x48 (3072) | 256 -> 256 | | | 0.99-1.13 |
  | 64x48 | 384 -> 384 / 512 -> 512 / 768 -> 768 | | | 1.20 / 1.24 / 1.27 |
  | 64x48 | 1024 -> 1024 | 17.9 | 13.6 | 1.31 |
  | 64x48 | 1536 -> 1536 | 50.5 | 35.5 | 1.42 |
  | 64x48 | 1024 -> 128 / 1024 -> 64 | 2.53 / 1.40 | 2.67 / 1.72 | 0.95 / 0.82 |
  | 44x76 (3344) | 1024 -> 1024 / 1024 -> 2048 | 19.5 / 39.9 | 15.0 / 29.4 | 1.30 / 1.36 |
  | 64x64 (4096) | 384-768 channels (Winograd) | | | 0.68-0.83 |
  | 64x64 | 1024 -> 1024 / 1536 -> 1536 | 36.3 / 99.4 | 18.1 / 47.4 | 2.01 / 2.10 |
  | 96x64 (6144) | 1024 -> 1024 / 1536 -> 1536 | | | 1.43 / 1.44 |
  | 80x60 (4800) | 1024 -> 1024 | 33.5 | 20.9 | 1.60 |
  | 96x96 (9216) | 1024 -> 1024 / 1536 -> 1536 | 37.5 / 108.6 | 40.0 / 109.3 | 0.94 / 0.99 |
  | 128x96 (12288) | 256-1536 channels | | | 0.43-0.85 |

  Crossover: unfolded wins up to 3072 pixels from 384 channels in and 256 out, and up to 6144 pixels from 1024 channels
  in and out (no Winograd there); it loses from about 4000 pixels with up to 768 channels (MLX's Winograd), on 9216+
  pixels, with narrow outputs, and its 9x input memory is capped at 192 MiB (`worth`). Traced `mx.conv2d` of 62 ports
  (fp16 portable, survey inputs; compiled graphs count once per trace; monster, foundationstereo, lingbot-map, pi3,
  resplat, seedvr2, restoration, SD2-based and tracking ports not traced: large maps, outside the rule). None reaches
  the 3 % bar: `metric3d-vit-large` 2.1 % (six 1024 -> 1024 convs on 44x76, 19.5 -> 15.1 ms each), `da3-large` 0.6 %,
  `hrnet-w48-fcn` 0.5 %, `sapiens2-normal-0.4b` 0.4 % (its 128x96 768 -> 2048 conv is 82.6 vs 77.6 ms, outside the rule),
  `unidepth` / `unik3d` 0.4 %, `mvsanywhere` 0.3 %, `omni-dc` 0.2 %, the rest 0 %. Sapiens2 seg / pose and Sapiens
  heads have no 3 x 3 (per-phase transposed-conv GEMMs, 1 x 1); mmseg / UPerNet / DeepLab, SAM neck, maskformer pixel
  decoder, flow and stereo ports have 256-channel or Winograd-sized maps. Not wired, nothing re-measured; the helper
  keeps the Sapiens2 head (bit-identical to the inline version it replaced).

- First-load (miss) phases of `sapiens2-seg-1b`, `megaflow`, `s2m2-xl`, `sapiens-seg-1b-goliath`, `sam-vit-h`
  (2026-12-09, M1 Pro 16 GB, external disk capped at about 0.84 GB/s). Every miss has a floor of read time plus write
  time; they are near it already. Sapiens2: read about 7 s, convert ~1 s beyond the read, write about 4 s. Kept: the
  cache write on a background thread (`_core/mlx.py`, CHANGELOG): the write overlaps the first call (MLX's save
  releases the GIL), -2.5 to -4 s per miss. Tried and left (done later with `np32`, see above): skipping the float64 copy in `swin_sr.mlx_net.arr` for
  Sapiens2 (`.float()` instead of `.double()`, bit-identical, 493 arrays): about 1 s of the non-write part, but inside
  the noise of the miss (4 sync pairs 11.1-12.7 s vs 9.9-11.7 s with one 20 s outlier from disk contention) and it
  would rebuild the swin_sr caches once; not worth it. MegaFlow's `put` casts float64 to float32 the same way: no gain
  expected (read bound), unchanged. The `mmap`ed tensors make `np.ascontiguousarray` time page-fault disk reads, so a
  per-tensor profile shows the read, not the cast. A scratch cache's first weights locate SHA-verifies the file
  (1.9-2.7 s); a real cache has the stamp, so ignore that in a fresh-dir measurement.

- First call and new-size call of the optical-flow / multi-frame ports (2026-12-09, M1 Pro 16 GB, float16, filled
  conversion and shader caches, new process per run, a priming run first, then synthetic `bench_inputs`; each size timed
  twice in one process). The 6.5 s first call of `megaflow` at 768x1024 is the call itself, not a delay: warm 6.40-6.46 s,
  first call 6.55 / 6.63 / 6.78 s (+0.1 to +0.35 s). Phases of a call (eval after each stage, 768x1024): DINOv2 blocks
  1.58 s, aggregator 3.92 s, update iterations 0.64, CNN 0.12, rest 0.2; the first call adds the host tables (DINO
  position table 0.05, position embeddings 0.04, rope 0.004) and about 0.1-0.2 s of first-use work in the stages (CNN
  +0.01). A new size costs nothing extra (576x768 first = warm 6.07 s; 640x1280 4.13 s and 1088x1920 6.06 s first = warm
  to 0.01 s apart): `sized_compile` traces and the Metal pipelines are shared across sizes; only the tables are rebuilt
  per grid (0.03-0.05 s dino, 0.025-0.04 s pos). `TABLES = 8` holds one grid size (seven entries each), so alternating
  between sizes rebuilds them on every call (+0.1 s); widening it is below the 0.5 s / 15 % bar, not changed. Same check,
  first minus warm / first call at a new size minus warm: `waft-a1` +0.03 / 0, `memfof-sintel` +0.05 / 0, `memflow`
  +0.03 / 0, `flowformer-small-things` +0.01 / 0, `ema-vfi` +0.03 / 0, `romav1` +0.07 / 0, `track-on-r` +0.06 / 0,
  `tapnext` +0.02 / 0. The survey's large `first_call_s - warm` of these rows (memfof +2.3 s, waft-a1 +1.1 s, film, cotracker3,
  track-on-r) is the shader-library eviction of the previous model (`waft-a1`'s first run after another model: 2.6 s,
  the next 1.39 s). Nothing to fix; the large warm time of `megaflow` (aggregator 3.9 s at 768x1024) is the open lead, not
  a first-call one.

- Fused q/k norm + rotary (`mlx_vit.norm_rope_qkv`, 2026-12-09, M1 Pro 16 GB, float16). Headroom of the unfused chain in
  a block: DA3-giant 6-9 %, DA3-large 7 %, VGGT 10-18 %, Sapiens2-1b 8 % (kernel alone 0.4-1.4 ms vs 2-12 ms; 20-40 %
  slower than `rope_qkv`, the price of the norm statistics). Kept: DA3, VGGT-1B, VGGT-Omega, LingBot-Map (CHANGELOG).
  Later the same day (4 interleaved pairs, M1 Pro 16 GB, float16): also kept for `pi3` (-4.1 %, peak -14 %; the earlier
  rope_qkv-only trial of its decoder blocks, -0.7 %, missed that the 36 trunk blocks have the q/k LayerNorm), `anysplat` (-3.9 %),
  `pointdit-l-512` / `-b-512` (-6.8 % / -6.4 %, peak -7 % / -28 %, `rms=True`: the compiled float32 chain still paid, unlike
  Sapiens2's; the earlier "expected below the bar" note was a guess). Out: `flexglue` (interleaved-pair rotary), `romav2` (bf16-rounding
  matcher rotary, see below), `marigold-v2`, `seedvr2` (interleaved), `sam2` / `sam3` / `sam3dbody` (no `mlx_vit` block rope), `nnfoundation-vit`
  (rope_qkv only, -1.8 %), `eomt`, `track-on`, `insid3`, `dinov3`, `vjepa2`, EVA02 / PE (already on `rope_qkv`, no qk norm).
  Not kept: Sapiens2-1b 1024x768 (RMSNorm of q/k, bfloat16 rotation, grouped k/v heads; kernel modes `rms`, `bf16` and
  GQA exist and are unit-tested, the block wiring was reverted): 3.29 -> 3.25 s, -1.2 % median over 4 pairs (the
  `mx.compile`d block already fuses the chain), peak +0-2 %. `pointdit` was not wired at first (guessed gain below the bar; measured later, see above). A thread-serial kernel (one thread per head) was correct but 3x slower than one thread
  per rotary pair with threadgroup-memory statistics.
- Fused `rope_qkv` for the other RoPE ViT ports (2026-12-09, M1 Pro 16 GB, float16, new process per run, interleaved
  old / new, 10 warm calls each; the V-JEPA 2 change applied elsewhere). Kept: Perception Encoder and the EVA02
  `libnet` classifiers (see the CHANGELOG). Not kept, below the 3 % bar: `pi3` 336x518 7.61 -> 7.56 s (-0.7 %, only
  the decoder blocks reach the kernel, 1 trace; output 90 dB below signal, peak equal); `vggt-omega-1b-512` 5.88 -> 5.81 s
  (-1.3 %, peak equal, 66 dB); `romav2` descriptor 768x1024 5.39 -> 5.31 s (-1.4 %, peak 2413 -> 2488 MB, +3 %; the matcher's
  bf16-rounding rotary cannot fuse bit for bit); `nnfoundation-vit` 192^3 13.17 -> 12.94 s (-1.8 %, peak +1.6 %, 66.5 dB;
  the table is concatenated to the kernel's full-head split). Cannot reach the kernel, no change: `vggt-1b`, `lingbot-map`
  (aggregator trunk) and the `vggt-omega` trunk apply the q/k LayerNorm before the rotation (identical times and peak
  to the digit with the flag forced on; Depth Anything 3, `pointdit` and Sapiens2 likewise: qk norm or a bf16 rotate), and
  `marigold-v2`, `seedvr2` rotate interleaved pairs (the kernel splits the head in halves). Lead: a norm + rope kernel
  would cover the qk-norm group (DA3, VGGT, LingBot-Map, Sapiens2); `pe-core-g14-448` / `pe-spatial-g14-448` not measured
  (swap), the change applies to them too. SAM 2 / SAM 3 / GEM-X / SAM 3D Body: no `mlx_vit` block rope of their own.

- First-load phases after the checkpoint read-ahead (2026-12-09, cold, scratch cache): `sapiens2-seg-1b` 12.0 s, of it 4.2 s `mx.save_safetensors` to the external disk and about 5 s the f64 -> f32 -> f16 cast of the Swin tables in `swin_sr/mlx_net.py` (`swin.arr` / `derived` via `.double()`); left, it is hashed into the Sapiens2 cache keys (a change rebuilds every cache). `megaflow` 8.0 s (write 2.5 s, `np.ascontiguousarray` 2.6 s in `mlx_flow.put`), `s2m2-xl` 4.3 s, `sam-vit-h` 5.1 s, `nnfoundation-vit` 6.1 s, `sapiens-seg-1b-goliath` 10.2 s (write 3.5 s). `clip-h14-dfn5b` is 5.3 s since the lazy twin (its survey row of 17 s is stale), `pe-spatial-g14-448` 36-37 s (was 52 s; swap-bound, 6 GB peak). `loma-g`: weights missing, not measured.
- Multi-file first loads (2026-12-09, M1 Pro 16 GB, float16, scratch cache, new process per run, external disk 0.84 GB/s).
  Stable Diffusion 2 ports (`shared/sd2/mlx_net.load`; marigold, marigold-normals, lotus, stablenormal, depthfm), phases of
  a `marigold-depth-v1-1` miss before the change (18.5 s): torch import 0.6 (overlaps nothing), text encoder 5.7 (1.36 GB
  mapped f32 file, faulted in with small reads, 2 tokens of compute), UNet `prepare_unet` 6.9 (3.46 GB), VAE 1.2, cast
  `_store` 1.4, `mx.save_safetensors` 2.5 (1.85 GB write), first call 2.9. `convert_cached` read ahead only single-file
  variants, so none of it overlapped. Fixed: `read_ahead_weights(ctx, 2, 0, 1)` in the builder (one thread, files in
  consumption order): 18.5 / 18.2 / 18.9 -> 10.9 / 10.4 / 10.1 s (3 interleaved pairs), `depthfm-v1` (ckpt + VAE) 12.1 /
  10.7 / 10.4 -> 8.1 / 7.7 / 7.8 s; cache arrays bit-identical (770 compared). What is left: 5.2 GB / 0.84 = 6.2 s of
  read floor, cast 1.3, write 2.5. Not tried: overlapping the cache write with the read (needs the whole converted dict
  first), a text encoder without torch (the hand-written CLIP text tower would change the cache layout and the torch
  import stays for the default outputs anyway). Cached load 0.13 s (lazy), first call 2.9 s = reading the 1.85 GB
  weights at 0.84 GB/s (as the longest cached loads below). `marigold-v2-depth` has no conversion (single 9 GB NF4 file
  opened lazily, torch-free): load 0.12-0.23 s, nothing to do. lotus / marigold-normals / stablenormal raw weights are not
  on this Mac (their golden tests cannot run here): same loader, so the same fix applies; not measured.
- `clip-h14-dfn5b` survey row re-measured (2026-12-09, filled caches, priming run first): load 0.16 s (was 17.1 / 18.1 s,
  the eager twin and conversion of 12-07), first call 0.135 s float16 (0.293 s), 107.1 ms warm; float32 0.23 s / 0.154 s,
  127.4 ms. It did not stay stale after one run, so no shader-eviction effect to chase.
- Longest cached loads (2026-12-09, M1 Pro 16 GB, float16, filled conversion cache on /Volumes/Daten, new process per run,
  per-phase timing of `_read_cached`): all at the external disk's read speed, no code change. `pe-core-g14-448` (3.76 GB)
  4.55 s, of it `mx.load` 0.002 s (lazy), `mx.eval` of the weights 4.51 s, nothing else (peak 3.58 GB = the weights); a
  second run right after 2.0 s (page cache). `dd bs=8m` of the same-size `pe-spatial-g14-448` file: 844 MB/s, and `pread`
  with 1 / 4 / 8 / 16 threads, 8-16 MB chunks, on another cold file: 843 / 844 / 843 / 842 MB/s, so the volume is capped
  at about 0.84 GB/s whatever the queue depth and parallel reads cannot help. Same ratio (load s = file GB / 0.84):
  da3nested-giant-large-1.1 3.77 s (3.1 GB), stablenormal-turbo 3.10 (2.5), c-radio-v3-g 2.91 (2.4), sam3 2.16 (1.7),
  dinov3-vith16plus 2.05 (1.7), romav2 1.74 (1.4); siglip2-l16-256-text 2.70 s is 2.12 read + 0.57 tokenizer (round
  eight); seedvr2-7b 6.1 s is the 4 GiB resident share read from the original bf16 file and cast (streamed rest: per
  call). The survey's 50-60 s `load_s` of pe-*-g14 / sapiens2 / siglip2-g16 are first loads that convert (torch import,
  checkpoint read, cache write) plus swap, not the cached load. Not changed: a smaller file (fp8 / 4-bit weights) would
  change the outputs.
- New-size and first-call delay, 14 models: with a filled shader cache nothing worth fixing; further sizes cost the same
  as warm (about 0.05 s). Left unexplained: da3-giant-1.1 +0.4 s, sam3 +0.2 s on the first call.
  Explained (2026-12-09, filled shader and conversion caches, one new process per run, float16, per-stage timing):
  the extra is `import torch` (0.4-0.8 s) inside the first call, in the default `outputs="torch"` conversion of the
  results (`_core/outputs.py` -> `arrays.to_torch`), not the model. da3-giant-1.1 994x1482, load 0.14-0.5 s: first
  call 1.2-1.8 s with torch not yet imported, 0.77 s with torch imported before (warm 0.64), 0.70-0.85 s with
  `FASTFORKS_OUTPUTS=numpy` (torch never imported). sam3 1024x1024 text prompt, load 0.2 s: first 2.2-2.4 s (torch
  imported in the call), 1.61 s with torch preloaded and 1.59 s with numpy outputs (warm 1.55). What is left over
  warm is the first `mx.eval` (Metal device and pipeline loads, +0.09 s da3, +0.05 s sam3) and the size tables (da3
  0.04-0.06 s on the first call, 0.024-0.03 s at every new size: embedding, RoPE and position tables, one conv2d);
  weights are already evaluated at load, `sized_compile` traces in about 10 ms, nothing to move. Not changed: a
  torch-free default would change the API, `outputs="numpy"` already avoids it. Further sizes: +0.07 s (da3), 0 (sam3).
  Fixed (2026-12-09): `arrays.preload_torch()` at the end of an MLX load starts a daemon thread that only does
  `import torch` (outputs torch, torch installed, not yet in `sys.modules`; never for numpy outputs). Interleaved, new
  process per run, 5 runs: da3-giant-1.1 first call 1.23 -> 0.83 s (load 0.19 unchanged, load + first call 1.42 ->
  1.02 s), sam3 2.08 -> 1.69 s (1.88 total), depth-anything-v2-s 0.60 -> 0.52 s (load 0.07). Starting the thread at
  the beginning of the first call instead of at load gave the same first call (0.83 / 1.69 s), so it stays at load.
  The surveys import torch in the worker before the load, so their `first_call_s` rows cannot show this and were not
  re-measured.
- First-call gap sweep after the background torch import (2026-12-09, M1 Pro 16 GB, float16, new process per run, run
  twice: the first run after another model's evicts shader libraries and is discarded; the survey's `first_call_s -
  warm` ranking (cfnet, nmrf, bridgedepth, cotracker3, llmdet, film, triposr, rt-monster, mvsplat and
  foundationstereo-vit-s kernels rows, video-depth-anything-s; kernels rows of 2026-11-21/25 are stale) is mostly that
  eviction: with filled caches the first call minus warm is 0.01-0.11 s everywhere (nmrf-sceneflow +0.09, cfnet
  +0.01, bridgedepth-sf +0.11, video-depth-anything-s +0.03, cotracker3-offline +0.08, llmdet-large +0.10, film 0,
  triposr +0.09, mvsplat-re10k kernels +0.05, foundationstereo-vit-s kernels +0.1, rt-monster-plusplus kernels
  +0.06; small models yolox-tiny / shvit / focalnet / zipdepth 0.04-0.05) and a first call at 3/4 of the size equals
  warm. Found and fixed: `hrnet-w48-fcn-ade20k` kernels, 189 `conv_ops.weights` calls each ending in `mx.eval` (0.7 ms
  of GPU round trip; 139 ms of host time in the first call): lazy, first call 0.225 -> 0.178 s (CHANGELOG). The same
  without the eval for every caller made `raft-stereo-eth3d` kernels 2-3 % slower warm (2.36 -> 2.42 s), so it is a
  flag only `mmseg` uses; `shared/mlx_convcore` showed nothing to gain (`vgg16` first call 0.05 s either way), `fcn-r101`
  unchanged. Left, not fixed: `pe-core-g14-448` (3.8 GB float16, load 4.6 s) first call 0.3-1.1 s against warm 0.25
  s, varying run to run (0.3 / 0.7 / 0.75 / 0.5 in the same state; trace 10 ms, a first call at 112x112 costs 0.21 s
  and the next size +13 ms, so not pipelines or tracing; a touch of every weight before the call gave 0.33-0.57 s):
  looks like the weights' residency / page state on this memory-tight Mac, not code; the survey's 60 s load and 6.9 s
  float32 first call are swap.
- MegaFlow aggregator (2026-12-09, M1 Pro 16 GB, float16, 768x1024, 3472 tokens per frame, 6944 global). Block times alone
  (frame / global): 64.5 / 90.2 ms with `fused=True` against 69.1 / 94.5 ms before; per piece (frame): qkv GEMM 9.6 ms
  (4.5 TFLOP/s), SDPA 25.7 (3.85 TFLOP/s; global 51.2), proj 3.4, fc1 / fc2 12.6 each, GELU 1.35, norms 0.4, q/k norm
  + rope kernel 0.9. The aggregator is 15.5 TFLOP at 3.9-4.0 TFLOP/s, the same rate as the DINOv2 blocks (4.2), so it
  is GEMM / SDPA bound near the ~4.4 ceiling; the only slack was the unfused q/k norm + rotation (-0.22 s per call).
  Kept (CHANGELOG): 6.38 -> 6.14 s (-3.8 %, 4 interleaved pairs), peak 3863 MB equal, 70.5 dB. No other attention
  kernel exists in the repo for fp16 D = 64 (`mlx_core.attention` forwards to the same fast SDPA), so nothing else
  left in the aggregator; the remaining lead is the DINOv2 / aggregator GEMM rate itself.
- SAM 3D Body, both hands in one backbone call and one decoder pass (float16, one person): 1563 -> 1514 ms (-3 %), MLX
  peak +3 to +6 %. Not built.
- GIMM-VFI-R, concat / slice_update lead: about 2 % of the residual blocks (the gain there was the Winograd decoder).
- SAM / SAM 2.1 clicks on an embedded image (720p, float16, about 6.5 ms): the prompt encoder is 0.1 ms, the mask
  decoder about 5 ms of GPU time; new point or box counts cost no recompile. `mx.compile` of the decoder gains 3-4 % for
  one prompt (13 % for eight, but compiles per shape); keeping layer 0's image projections per embedding would be about
  8 %. Neither built. Only the mask resize + threshold on large images was worth it (CHANGELOG).
- FILM, narrow-output convs (1080x1920, call float16 2.4 s / float32 3.6 s): `conv_mlx.direct` for the finest
  predictor's 64 -> 32 pair (fp16 85 -> 58 ms each alone) and the 3 -> 64 stem, with bias / LeakyReLU / sum fused: whole
  call -3 to -4 % (fp16 2441 -> 2337 ms, fp32 3620 -> 3502), MLX peak unchanged, outputs move by rounding. Below the 5 %
  bar, not kept. A simdgroup-matrix implicit GEMM was no faster than `mx.conv2d`; the Winograd forms raise the peak
  (`conv3x3`) or gain nothing on 64 -> 32 (`wino`). The rest of the call is wide convs at 3.5-4 TFLOP/s or more.
- ViTPose head (`vitpose-plus-small`, 15 people, call float16 61 ms / float32 70 ms; head 13 ms, of it the second
  transposed conv 9.5, DARK 2): that conv as the first one's GEMM + overlap-add, three people at a time, is 1.8-2.6 ms
  faster alone but in the whole call 61.6 -> 60.1-60.4 ms fp16 and nothing in fp32, MLX peak +20-50 MiB; not kept
  (`plus-large`: the head is under 4 % of the call). One graph or `mx.compile` for the blocks: same time, peak higher.
  People count 1-48: time linear, first call at a new count the same as warm (P=1: +8 ms).
- IGEV++ float32 rows, 7.9 s (2026-11-26) vs about 9 s (12-08): not shown to be a regression. The five checkpoints share
  one network, and rows recorded at one commit (59ec22c18, portable) range from 7.2 to 9.8 s. Compare float32 changes only
  with interleaved runs; not re-measured.
- GIMM-VFI-R again (736x1280, float16, call 3.82-3.89 s, peak 2165 MB; per stage: encoders 0.25 s, RAFT 0.90 (20 x 42 ms:
  corr windows 10, GRU convs 19 at 3 TFLOP/s, rest 13), flow at t 0.47 (cnn encoders 0.24, SIREN 0.11), init decoder 0.08,
  updates 0.09, `_final` 2.2 s: the nine wide convs per band run at the 4.4 TFLOP/s `mx.matmul` ceiling, the four bands
  recompute 19 % halo rows). Not kept: every other 3x3 conv with 16+ channels on the F(4,3) kernel (alone 1.3-3x faster
  than `mx.conv2d`: 64 -> 64 side convs 6.9 -> 3.8 ms, 64 -> 32 24 -> 7.4), outputs as close to float32 as before
  (80.5 -> 80.8 dB). Whole call by group, interleaved: encoders `ce` +0.8 %, peak +1.0 GB; `rc` -1 %, +390 MB;
  `fd.u` +0.3 %, +530 MB; 64-channel side convs -2 %, +136 MB; init decoder -2 %; RAFT + updates -0.5 %; best set
  (side + init + RAFT + updates) -3.0 / -3.4 % (med / min), peak +6 %: not clear enough. The kernel adds a residual after
  its activation, so the resblock's `c5` and the last lateral stay unfused. Band size: 2^17 / 1.5 x 2^17 / 2^18 / 2.5 x 2^18
  px 3.87 / 3.78 / 3.88 / 3.78 s, peak 1801 / 1801 / 2095 / 2572 MB (1.5 x 2^17 would lower the peak 14 % and is within
  noise on time; not changed). RAFT GRU as one explicit GEMM: at most 1 ms of 42 per step.
- Ranking of the survey rows against MPS (2026-12-09, M1 Pro 16 GB, matched mode and dtype): MLX is slower than MPS only
  for the conv-bound Real-ESRGAN / SPAN / retinaface rows and for stale or noisy kernel rows; the memory excess rows are
  mostly survey artifacts. Checked and left: `igev-plusplus-middlebury` kernels float16 7.75 s (survey row, 12-09): a
  new-process run now gives kernels 5.43 s, portable 5.44 s (the other four checkpoints 5.4-5.6 s), so the row was
  noise. `dinov2-vitl14-reg` float16 peak 2138 vs MPS 1566 MB: a cache-hit run now has 799 MB at load and 850 MB after
  the calls (the row included a conversion). `sapiens2-normal-1b` peak 6147 vs 4677 MB: same, 3160 MB at load, 4681 MB
  after the calls with a filled cache, equal to MPS (the row's load peak 4787 MB was a conversion). The Sapiens2
  backbone is at the matmul ceiling (block 69.4 ms = qkv 9.7 + SDPA 15.4 + proj 3.4 + w12 25.7 + w3 12.9 + SwiGLU 2.1 ms,
  all GEMMs at 4.5 TFLOP/s, SDPA 3.8), so only the head (0.52 s of 3.2 s) had slack: see the CHANGELOG (the two 3 x 3
  convs on the 64 x 48 map as unfolded GEMMs, 151 -> 56 ms and 50 -> 29 ms; kept). The taps / unfolded form is slower
  than `mx.conv2d` for maps of 12k pixels and more (128x96, 768 -> 2048: 81 vs 76 ms, 256x192, 512 -> 1024: 43 vs 106
  ms; MLX's conv wins by Winograd there), so `IM2COL_PIXELS = 4096` keeps it to the two layers on the token grid.
- `realplksr-nomoswebphoto-x4` float16 512x512 peak (1843 MB vs MPS 1368), 2026-12-09: the peak is the buffer cache the
  runner asks for (`CACHE_MB = 1024`; MLX's own peak is 871 MB), a time / memory trade, not a leak. Warm / process peak
  by cache limit (float16, new process): 1024 MB 904 ms / 1890 MB, 896 MB 934 / 1827, 768 MB 950 / 1824, 640 MB 956 /
  1764, 512 MB 1138 / 1660, 256 MB 1161 / 1390. The cliff below 640 MB is the working set of the Winograd transients;
  `FF_BAND_MB` 48 / 96 (smaller transformed bands, mx peak 801 / 871 MB) did not move it (640 MB: 1080 / 957 ms, 512 MB:
  1121 / 1145 ms). 640 MB would be -6.7 % peak for +5.8 % time: not taken (neither equal speed nor a clear win).
- Cold start / new-size ranking, conversion-cache miss and hit (2026-12-09, M1 Pro 16 GB, float16; the external volume had
  20 MB free, so scratch caches and pytest temp went to the internal disk, with `stamps/` copied so the checkpoint hash
  stamp was not recomputed: without it `sam-vit-h` spent 3.05 s of 5.8 s hashing the 2.5 GB file once). Hit: every load
  is at the disk's 0.84 GB/s read floor, first call minus warm 0.01-0.11 s with filled caches (rows above), nothing
  to do. New size: `romav2` portable float16 survey row (second shape 5.86 s vs 5.44) was noise: it resizes to a fixed
  internal size, 768x1024 / 576x768 / 480x640 all 5.30-5.37 s, first call +0.09-0.11 s (the first run after another
  model +0.6 s = evicted libraries and a cold file). Miss, `sam-vit-h` (cProfile of the load, 2.4 s warm page cache,
  async write 1.0 s after): `np.ascontiguousarray` of the float64 copy `arr` made of each tensor 1.0 s, `convert` 0.27,
  torch import 0.35, the rest the checkpoint. Fixed: float32 tensors go over directly (`mlx_sam_heads._numpy`), see
  the CHANGELOG. Same pattern in the shared helpers and the large ports: fixed with `np32` (`_core/np_checkpoint.py`),
  bit-identical, see the CHANGELOG (also the `swin_sr` `arr` skip tried below). Open: ports under 1 GB, and the converters whose
  float64 is load-bearing (BN folds, matmul / einsum of two tensors, `* python_float` scaling: zoedepth, metric3d scale,
  DAv2 head, video_depth_anything, the `mlx_swin_net.np64` family): float32 there is not bit-identical.
- float64 copies in ports under 1 GB (2026-12-09, M1 Pro 16 GB, float16, new process per run, scratch cache with copied
  stamps, so each load is a conversion-cache miss): `clipseg` (577 MB, 17 `.double().numpy()` calls) with `np32` on every
  tensor but the float64 bicubic position table: `fastforks.load` miss 1.23 / 1.22 / 1.25 s before, 1.18 / 1.19 s after
  (3 runs each, one cold-page-cache outlier at 2.3 s discarded): -0.05 s (-4 %), under the 0.3 s bar, not kept. The float64 copy
  costs 0.1-0.4 s per GB only when the file is not in the page cache, which a first load pays anyway as read time.
  `megaloc` (873 MB, one `.double()` on the aggregator only), `waft_stereo` (LoRA merge, load-bearing) and the remaining
  small ports therefore stay as they are; the lead is closed.

### Dead ends found while ranking MLX vs MPS (2026-12-09, M1 Pro 16 GB)

- GEMM with M = 196-200 tokens costs the same as M = 256 (K = 1024, N = 4096: 0.482 vs 0.474 ms; 1024 x 1024: 0.166 vs 0.180 ms); the transposed form `W^T @ x^T` gains nothing. Odd token counts are not a ViT cost.
- SDPA head dims 72 and 96 are already fused and fast (H = 16, L = 196: 0.091 ms at D = 72, padding to the next fused size 0.096 ms plus the copies): no attention fix there.
- CodeFormer (portable float16, 512 x 512, 227 ms) is conv-bound by block: the 64-channel 512 x 512 ResBlocks (enc 14.8 ms each, gen 25 / 17 ms) and the Up at 512 (25.8 ms) run at 2.3-3 TFLOP/s, the fuse blocks at ~5; `kernels` (185 ms) already beats MPS (195 ms).
- Won: V-JEPA 2 `fused=True` (`rope_qkv`), 48.8 -> 45.0 ms (see CHANGELOG). Its siglip2-l16 sibling (same size and token count) is 44.8 ms, so the remaining gap to it is closed.

## MLX golden sweep 2026-12-09

Every `tests/test_golden.py::test_mlx` ref plus the MLX test files, run on dev/v0.4.2 at ec094f052 after the day's shared-file
changes (np32, `norm_rope_qkv`, unfolded Sapiens2 conv, async cache write, the `_taps` removal), M1 Pro 16 GB, one process at a time.

- `test_mlx`: 625 refs collected, 582 ran against a local golden: 580 passed (every mode and dtype the card declares), 2 not
  run (below), 43 skipped (no golden file in `FASTFORKS_GOLDEN_PATH`). `test_mlx_graph_switch[yolox-tiny]` (`--slow`) passed.
  No numeric regression in any of the 580.
- Skipped, no golden file on this Mac (NOT run, so the day's changes are unverified there): `cellpose-sam`, `clip-*-openai-text`
  (3), `docling-figure-classifier`, `edgetam`, `llmdet-*` (3), `lvface-*` (4), `mediapipe-*` (2), `mm-grounding-dino-large`,
  `pplcnet-doc-ori`, `ppocrv6-*` (3), `rtdetrv4-*` (4), `sapiens2-{normal,pose,seg}-{0.4b,1b}` (6, among them the unfolded-conv
  `sapiens2-normal`), `siglip2-{b16,l16}-256-text`, `totalsegmentator-v3-*` (5), `triposr`, `uvdoc`, `vjepa2-vitg/vitl-fpc64-256`,
  `zipdepth-base(-npu)`. Their unit tests (`test_*sapiens2*`, `test_mlx_validated`) pass.
- Not run, stale local golden: `gem-x-body@1` (golden.toml re-pinned in 3d4a5bc92, 2026-12-08) and `sam-3d-body-dinov3-h@1`
  (05a412e7d, 2026-12-07): the files on the volume (2 Dec) fail the sha256 check against `golden.toml`. They need the
  re-generated goldens copied over; this is not a code failure.
- MLX unit tests (`tests/test_mlx*.py`, `test_*_mlx.py`, `--slow`, ~950 tests): all pass except two stale tests, fixed here:
  `test_omni_dc_mlx::test_bilinear_matrix_matches_torch` (5 cases; `mlx_net.bilinear_matrix` went with d0f4ec2d8, now
  `torch_cpu_np.linear_matrix`; dd59611fd) and `test_mlx::test_mlx_dinov2_engine_matches_torch` (2 cases; `dinov2.model._pos_embed`
  moved to `fast_vit.pos_table` in 7ccec06b2; 30a4b3fed). Test-only edits, no hashed source touched, no cache rebuild.
  `test_mlx_hand_shapes.py` alone takes 26 min (99 tests, CPU references); give it its own call.
- The hashed-source edits of the day rebuilt the conversion caches during the sweep (expected); `cache mlx --prune --dry-run`
  afterwards: 138 stale files, 119702 MB, not pruned.

## s2m2: fewer fused Metal libraries (2026-12-09)

Lead from the speed rows (`apple-m1-pro-mlx-16gb`, first call minus warm): the `s2m2` family tops the list (+1.95 to +2.46 s).
Cause: every distinct `mx.compile` fused element-wise group is a Metal library built from source (~0.25 s each, big
preamble); `s2m2-s` had 58. An `MTLDevice newLibraryWithSource` interposer (scratch, deleted) showed: first call with no
library built 12.6 s, after OS shader-cache eviction ~9 s, cache filled 1.4 s (994x1482, float16).
Kept: `tail` and `middle` run eagerly, only `_global_refine` stays compiled: 58 -> 44 libraries, never-built first call
13.3-13.8 -> 10.1-10.3 s, warm +2.2 % (interleaved, 3 rounds: 1.40 vs 1.43 s), peak unchanged (0.48 GB at 480x640, 2.04 GB at 994x1482).
Golden `-k s2m2` 4 passed; 21 s2m2 tests passed. The `mlx_net.py` edit rebuilds the s2m2 conversion cache once.
Dead ends: `refine_step` eager +5 % warm; `encoder` / `pyramid` / `transformer` eager no gain or slower; `middle` fully eager
(18 fewer libraries, -4.3 s never-built) +2.8 % warm at 994x1482 and a higher peak at 480x640. Folding constants (corr/16
into conv weights) to remove small singleton libraries not tried (minor).
Note: the re-measured survey rows run with a primed shader cache, so `first_call_s` ~ warm and no longer show the gain; the
re-measured warm values are 3-8 % above the old rows (shared Mac noise plus the ~2 %).
Generic lead: count the fused libraries per family (interposer on `newLibraryWithSource`) for the other families with a large
first call minus warm, and make the stages whose fused chains buy < ~2 % warm eager.

## rt-monster-plusplus: fewer fused Metal libraries (2026-12-09)

Same lead on the other families. Data (speed rows, first call minus warm, excluding s2m2): `foundationstereo-vit-s` (stale
2026-11-21 row), `pe-core-g14-448` (lazy-load effect, not libraries), `mvsplat-re10k` (stale kernels rows), `rt-monster-plusplus`
(+2.2 to 2.3 s), `memfof`, `bridgedepth`, `nmrf` (+1.9 to 2.1 s). Library counts with a scratch `newLibraryWithSource`
interposer that appends a nonce to the source (so the OS shader cache never hits; ~0.19 s per library), 994x1482 float16,
first call with none built / warm: `rt-monster-plusplus-mix-all` 67 libraries 12.5-13.2 s / 0.59 s, `bridgedepth-sf` 46 / 13.6 s /
3.3 s, `cfnet-sceneflow` (float32) 42 / 10.7 s / 3.0 s, `nmrf-sceneflow` 33 / 8.4 s / 1.3 s (one compiled whole forward: no stage to
split). Picked `rt-monster-plusplus` (most libraries, a long list of separately compiled stages).
Ablation (one stage eager, libraries): trunk `_dino` -3, `_mono` -3, stage 0 -4, `_motion_mix` -4, the rest 0 to -1.
Kept: trunk, stage 0 and `_motion_mix` eager: 67 -> 56 libraries, never-built first call 12.5 -> 9.8 s (float16), warm
(interleaved, 4 rounds of 7 calls, new process each) 994x1482 float16 0.609 -> 0.614 s (+0.8 %), 480x640 float16 0.1245 -> 0.1268 s
(+1.8 %), 994x1482 float32 0.869 -> 0.887 s (+2.1 %, 7 fewer libraries, little gain), MLX peak unchanged (1058 / 343 / 1311 MB).
Dead ends: everything eager (26 libraries, never-built first call 3.0 s, -10 s) is +4.8 % warm at 994x1482 float16 and +1-2 % at
480x640; trunk + mono + stage 0 + `_motion_mix` + `_up4` +2.2 %; `_right` / `_left` / `_context` / `_stage1` eager give no library
reduction (one or two more) and some warm cost. Not tried: `bridgedepth` / `cfnet` (46 / 42 libraries), a follow-up with the same method.
