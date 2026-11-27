# ComfyUI packs: release readiness (2026-11-27)

Linux (RTX 5060 Ti) is validated with real models through a stubbed ComfyUI: 276 cases (API/validation run), 141 pipeline
cases, 11 scene/volume cases; pack-vs-library load ratio median ~1.0, worst 1.26 (one 2.4 outlier, not reproduced).
Results: `results/2026-11-27_comfyui_validation*.md`, `results/2026-11-27_comfyui_scene_nodes*.md`.

## Open before a release

- Real ComfyUI run per platform: `comfyui-platform-tests.md` (Windows, macOS untested; Linux with a real ComfyUI too).
- Kernel binaries not on HF yet (uploads wait for release prep): `vol_norm` (Volume; 17 `test_volume` tests fail on a
  machine without it), `raft_flow` (NeuFlow v2) and the `stereo_warp` / vggt-omega sm_120 fatbins. `auto` falls back to
  portable; the 17 failing tests must be skipped or the binaries uploaded before the full suite is run.
- Not run: six TotalSegmentator volume models (weights not cached) and marigold-v2-depth (9 GB, over the 8 GB cap).
- Library risks from the reviews (`results/2026-11-27_pipelines_review1.md`, `_review2.md`): `stitch` multiband memory at
  the 64 MP limit (~5-6 GB estimated, not measured); EXIF orientation not applied; `measure` height is biased by depth
  noise and metric scale is only as good as the model (cup length 0.12-0.48 m across models); `fuse` auto bounds can be
  inflated by far background; keyframe gap can approach 2 x `max_gap`; connected components on a large CT can need
  several GB on the GPU.
- Decisions to confirm with the maintainer: units `metres` / `millimetres` vs `m` / `mm`; GLB paths relative to
  ComfyUI's output folder for Preview 3D; Stabilize `borders` is all zero in crop mode (documented, by design);
  document scanner (#7) deferred (no UVDoc / PP-LCNet ports).
- Commit trailers: some agent commits carry the Opus co-author line instead of the Sonnet line (history only).
