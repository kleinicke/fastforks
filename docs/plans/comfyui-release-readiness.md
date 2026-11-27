# ComfyUI packs: release readiness (2026-11-27)

Linux (RTX 5060 Ti) is validated with real models through a stubbed ComfyUI: 276 cases (API/validation run), 141 pipeline
cases, 11 scene/volume cases; pack-vs-library load ratio median ~1.0, worst 1.26 (one 2.4 outlier, not reproduced).
Results: `results/2026-11-27_comfyui_validation*.md`, `results/2026-11-27_comfyui_scene_nodes*.md`.

## Open before a release

- Real ComfyUI run per platform: `comfyui-platform-tests.md` (Windows, macOS untested; Linux with a real ComfyUI too).
- Kernel binaries not on HF yet: the 17 libraries whose manifests changed since v0.3.0 (`tools/check_urls.py
  --kernels`: affine_silu, cfnet_volume, dpt_resize, ema_warp, gimm_splat, gmflow, group_silu, nafnet_gate, nf4,
  omni_cg, raft_flow, shift_windows, sr_norm, stereo_warp, tapnext_state, vggt_omega, vol_norm; 7 targets each). All
  119 files are built locally, byte-identical to the manifests, sm_120 goldens pass
  (`results/2026-11-28_kernels_local.md`); upload with that folder's `upload_kernels.py` (add-only) once the
  maintainer OKs it. Until then `auto` runs those families portable and 17 `test_volume` tests fail without `vol_norm`.
- Not run: six TotalSegmentator volume models (weights not cached) and marigold-v2-depth (9 GB, over the 8 GB cap).
- Library risks from the reviews (`results/2026-11-27_pipelines_review1.md`, `_review2.md`): `stitch` multiband memory at
  the 64 MP limit (~5-6 GB estimated, not measured); EXIF orientation not applied; `measure` height is biased by depth
  noise and metric scale is only as good as the model (cup length 0.12-0.48 m across models); `fuse` auto bounds can be
  inflated by far background; keyframe gap can approach 2 x `max_gap`; connected components on a large CT can need
  several GB on the GPU.
- Decisions to confirm with the maintainer: units decided: `m` / `mm`, default `m`; GLB paths relative to
  ComfyUI's output folder for Preview 3D; Stabilize `borders` is all zero in crop mode (documented, by design);
  document scanner (#7) approved, in progress (UVDoc / PP-LCNet ports, plus tapirscan code scanner). Adversarial
  review (017 `results/2026-11-28_scanner_review.md`) fixed: page corners outside the photo, dark backgrounds,
  non-documents being turned, CJK lost in the PDF, PDF pages 2.6 x A4, and save into a missing folder. Still open
  (documented): one page and one column per photo, close-ups with cut corners, curved pages without `dewarp`,
  BiRefNet lite missing dense tables, EXIF not applied, small pages misread, 1D codes need about 2 px per bar.
- Video, locate and effect nodes (pipelines 3a, 3b, 4; reviews in `results/2026-11-27_pipelines_review3a.md`,
  `_review3b.md`, `_review4.md`):
  - `msda` (Grounding DINO), `pose_warp` (RTMPose), `box_nms` (RetinaFace) are on HF (unchanged since v0.3.0); the
    earlier portable-only runs had an empty offline cache. Kernels vs portable: `results/2026-11-28_kernels_local.md`.
  - Anonymize faces is best effort, not a guarantee. WIDER FACE val, share of faces masked >= 90 %: easy 0.891, medium
    0.869, hard 0.695, 10-16 px faces 0.48 (RetinaFace R50). No licence-plate detector exists. Profile faces and real
    video flicker were not measured. The docs and node tooltip say so.
  - Segment and track objects: `segment_instances` labels are uint8 (wider only when needed);
    SAM 2 video propagation is unused (the port takes prompts on frame 0 only), so it segments per frame; ByteTrack
    links by motion only and ignores the class (lindy-hop ID switches).
  - Track poses: smoothing has no confidence gating; OpenPose face output has 68 points where OpenPose writes 70.
  - Long clips (`results/2026-11-27_longclips.md`, `results/2026-11-28_remove_objects_speed.md`): Remove video
    objects holds frames on the CPU (kernels: 186 ms/frame at 480p x 200 frames, 0.67 GB GPU; 464 ms/frame at 1080p x
    120, 2.3 GB; was OOM); host RAM ~30 MB per 480p frame, 67 MB per 1080p frame; run time grows with frames x
    keyframes. All video and Parallax nodes have a progress bar and cancel between frames, Remove video objects also
    during its SAM / text mask stage; Parallax `frames` max is 60.
  - Localize: without `K` the camera is guessed (model camera by aspect ratio, 18 trial focal lengths); crops, zooms
    and other cameras need `K`. `ok` only means >= 12 inliers. aliked-lightglue fails on 2 of 6 rotated photos even
    with the true `K`.
  - Change detection `warp` mode flags false boxes under real parallax (small camera moves only).
  - Curate: text search is not built (no features model with a text tower).
  - Remove video objects: shadows and reflections stay unless the mask covers them; no learned video inpainter
    (ProPainter, E2FGVI are non-commercial). Relight has no cast shadows or specular light.
- Commit trailers: some agent commits carry the Opus co-author line instead of the Sonnet line (history only).
