# ComfyUI packs: release readiness (2026-11-27)

Linux (RTX 5060 Ti) is validated with real models through a stubbed ComfyUI: 276 cases (API/validation run), 141 pipeline
cases, 11 scene/volume cases; pack-vs-library load ratio median ~1.0, worst 1.26 (one 2.4 outlier, not reproduced).
Results: `dev-repo results 2026-11-27_comfyui_validation*.md`, `dev-repo results 2026-11-27_comfyui_scene_nodes*.md`.

## Open before a release

- Real ComfyUI run per platform: `comfyui-platform-tests.md` (Windows, macOS untested). Linux done in a real ComfyUI
  (7c78b56): all 25 workflows (w26 since added, checked in the stub run only) load in the UI and run via the API (017 `dev-repo results 2026-11-28_comfyui_thirdparty_compare.md`).
- TotalSegmentator (7 variants; `v3-total-single` is not cached yet) and marigold-v2-depth pass in kernels mode with the real cache (017
  `dev-repo results 2026-11-28_gaps.md`); the depth preview of log / affine depth is fixed (was near-constant gray). Marigold v2
  in its default stream mode needs ~10 GB host RAM.
- Sweep of the models that had never run through a node (017 `dev-repo results 2026-11-28_comfyui_sweep.md`): 296 cases, 287 ok,
  0 failed; 6 TotalSegmentator variants were not in its temporary cache (the 7 variants of the line above are cached in
  `the cold-storage cache copy (ff-cache-totalseg)`, read via `FASTFORKS_READ_CACHES`; the main cache holds only 2), 3 skipped (weights > 8 GB: marigold-v2-depth, seedvr2-7b).
- TotalSegmentator v3 variants now follow upstream 3.1.0 (cubic input resampling, trilinear logits back-mapping): Dice vs
  upstream 0.9994-0.9999, median 5.1 s vs 9.2 s per CT at 1.5 mm (017 `dev-repo results 2026-11-27_totalseg_v3.md`). Upstream's
  single-model `total` is being added.
- Geometry (017 `dev-repo results 2026-11-27_registration_vs_open3d.md`, `_pose_eth3d.md`): Register point clouds is 6.4x faster
  than Open3D on the GPU with higher recall but 2.9x slower on the CPU and needs the sensor origin as cloud origin;
  relative / absolute pose match PoseLib at AUC@5 (97.1 / 98.6) at 0.056 / 0.016 ms per pair, 0.5-0.6 points lower at AUC@1.
- Library risks from the reviews (`dev-repo results 2026-11-27_pipelines_review1.md`, `_review2.md`): `stitch` multiband memory at
  the 64 MP limit (before the fix 9.9 GiB allocated / 13.1 GiB reserved of 16 GiB; now windowed, bit-identical: 6.5 / 7.9 GiB, 7.1 s; feather 5.7 / 7.6); EXIF orientation: applied by the shared file decoder (v0.3.1); `measure` height is biased by depth
  noise and metric scale is only as good as the model (cup length 0.12-0.48 m across models); `fuse` auto bounds can be
  inflated by far background; keyframe gap can approach 2 x `max_gap`; connected components on a large CT can need
  several GB on the GPU.
- Decisions to confirm with the maintainer: units decided: `m` / `mm`, default `m`; GLB paths relative to
  ComfyUI's output folder for Preview 3D (Volume post-processing and Depth from two photos now also output
  `model_3d`); Stabilize `borders` is all zero in crop mode (documented, by design);
  document scanner (#7) approved, in progress (UVDoc / PP-LCNet ports, plus tapirscan code scanner). Adversarial
  review (017 `dev-repo results 2026-11-28_scanner_review.md`) fixed: page corners outside the photo, dark backgrounds,
  non-documents being turned, CJK lost in the PDF, PDF pages 2.6 x A4, and save into a missing folder. Still open
  (documented): one page and one column per photo, close-ups with cut corners, curved pages without `dewarp`,
  BiRefNet lite missing dense tables, small pages misread, 1D codes need about 2 px per bar.
- Video, locate and effect nodes (pipelines 3a, 3b, 4; reviews in `dev-repo results 2026-11-27_pipelines_review3a.md`,
  `_review3b.md`, `_review4.md`):
  - Re-measured with the real kernel cache (017 `dev-repo results 2026-11-28_gaps.md`): 5-40 % faster, no regressions.
  - Anonymize faces is best effort, not a guarantee. WIDER FACE val, share of faces masked >= 90 %: easy 0.891, medium
    0.869, hard 0.695, 10-16 px faces 0.48 (RetinaFace R50). No licence-plate detector exists. Profile faces and real
    video flicker were not measured. The docs and node tooltip say so.
  - Segment and track objects: `segment_instances` labels are uint8 (wider only when needed);
    SAM 2 video propagation is unused (the port takes prompts on frame 0 only), so it segments per frame; ByteTrack
    links by motion only and ignores the class (lindy-hop ID switches).
  - Track poses: smoothing has no confidence gating; OpenPose face output has 68 points where OpenPose writes 70.
  - Long clips (`dev-repo results 2026-11-27_longclips.md`, `dev-repo results 2026-11-28_remove_objects_speed.md`): Remove video
    objects holds frames on the CPU (kernels: 186 ms/frame at 480p x 200 frames, 0.67 GB GPU; 464 ms/frame at 1080p x
    120, 2.3 GB; was OOM); host RAM ~30 MB per 480p frame, 67 MB per 1080p frame; run time grows with frames x
    keyframes. All video and Parallax nodes have a progress bar and cancel between frames, Remove video objects also
    during its SAM / text mask stage; Parallax `frames` max is 60.
  - Localize: without `K` the camera is guessed (model camera by aspect ratio, 18 trial focal lengths); crops, zooms
    and other cameras need `K`. `ok` only means >= 12 inliers. aliked-lightglue fails on 2 of 6 rotated photos even
    with the true `K`.
  - Change detection `warp` mode flags false boxes under real parallax (small camera moves only).
  - Curate: text search is a library recipe (`retrieval.load("siglip2-b16-256-text")` + `model.search`, see `retrieval/curate.py`); the Curate node has no text field.
  - Remove video objects: shadows and reflections stay unless the mask covers them; no learned video inpainter
    (ProPainter, E2FGVI are non-commercial). Relight has no cast shadows or specular light.
- Real-data checks (017 `dev-repo results 2026-11-28_realdata_checks.md`): VO ATE 0.8-1.1 cm on TUM long sequences (6.2 cm fr1_room, no loop closure); BA reproduces COLMAP 1.59 px on garden; hand-eye only a surrogate (TUM mocap + VO), no real robot data on disk; Huber BA is slow at 139k points.
- Commit trailers: some agent commits carry the Opus co-author line instead of the Sonnet line (history only).
- New models of 2026-11-28 (RT-DETRv4, ZipDepth, EdgeTAM, V-JEPA 2, MM-Grounding-DINO/LLMDet, PP-OCRv6, DocumentFigureClassifier, LVFace), plus Cellpose-SAM, MediaPipe face, Sapiens2 (seg, normal, pose) and TripoSR: library level with goldens + speed/memory rows; only TripoSR has a node (w29); node checks done 2026-11-29 (dev-repo results 2026-11-29_comfyui_newfamilies.md; all run through existing nodes; nodes added since: Text query, Verify faces; V-JEPA 2 `video()` is the Video features node). Skipped: Depth Pro 2 (nc, new architecture), SLANeXt, PP-DocLayoutV3.

## Versus third-party ComfyUI packs (Linux, real ComfyUI, 2026-11-27)

Same input, same server, warm median of 10 (017 `dev-repo results 2026-11-28_comfyui_thirdparty_compare.md`). Outputs match
(masks IoU 0.97-1.0, depth r 0.96-1.0, upscale/interp PSNR 41-74 dB) except where the nets differ (MiDaS, mesh).

| step | theirs | warm ms theirs / ours | peak reserved MB theirs / ours |
|---|---|---|---|
| depth: DA V2 S / DA3 mono / MoGe-2 / VDA-S 32 f | kijai / native / native / yuvraj108c | 71/12, 77/20, 499/81, 3872/611 | 576/160, 320/**832**, 1856/1312, 12128/1728 |
| normals: Metric3D vit-L | controlnet_aux | 3475 / 151 | 3840 / 1472 |
| masks: BiRefNet / BEN2 / SAM 2 / SAM 3 | native / RMBG / kijai / native | 384/111, 552/89, 45/20, 621/108 | 3552/1184, 3008/1248, 544/384, 800/**1920** |
| video masks: SAM 2 8 f / MatAnyone 32 f | kijai / FuouM | 382/234, 2778/944 | 736/544, 1216/576 |
| upscale x4: ESRGAN / HAT | core | 1123/308, 3496/650 | 3168/320, 10496/1088 |
| interpolation: RIFE / FILM | Frame-Interpolation | 108/117 -> fixed, 86/64 (gaps run), 3972/370 | 480/384, 2336/864 |
| flow, tracking: GMFlow / CoTracker3 | controlnet_aux / s9roll7 | 2310/1241, 638/426 | 1600/736, 2112/832 |
| inpaint, faces: LaMa / GFPGAN / CodeFormer | Acly / facerestore_cf | 145/64, 206/32, 297/51 | 288/**512**, 1152/672, 1440/704 |
| preprocessors: edges, lines, pose, tagger | controlnet_aux / WD14 | 2-43x faster | lower, DWPose **416** vs 288 |
| multiview mesh, 8 views | native DA3-base (view 0 only) | 219 / **594** | 960 / **3456** (ours fuses 8 views) |

Slower or heavier (bold): the mesh does different work, RIFE was slower (eager per-pair calls; fixed, `dev-repo results 2026-11-28_gaps.md`),
LaMa and DWPose reserve more, DA3 / SAM 3 keep more weights resident than ComfyUI's model manager (whose first calls
take 11-15 s vs ours 0.5-1.4 s). MoGe-2 cold first call 5.1 vs 1.8 s. No third-party pack exists for matching, SfM,
stereo, stitching, volume, scanner, localize or change detection.
