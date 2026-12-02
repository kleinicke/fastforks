# ComfyUI: the remaining tasks and the pipelines

Status (2026-11-27): built on `dev/v0.3.1` (steps 0-7 done, unit-tested on Linux with stubs; see `comfyui-platform-tests.md` for what still needs a real run per platform). Not built: Detect to Segment loop, camera-input Multiview models. Possible library follow-up: `convert.read_depth` (depth files to metres) as a public reader. Branch `dev/v0.3.1`, worktree `wt-v031-comfy`.

## Where the pack stands

24 nodes cover 12 tasks (depth, normals, edges, matting, promptable segmentation, detection, pose, interpolation,
classification, segmentation, stereo, flow, tracking, restoration). Measured from the registry on this branch, 584
models, of which **no node can run 114**:

| task | models | why no node | what a node would take / give |
|---|---|---|---|
| depth with a depth prompt | 8 (Prompt Depth Anything, LingBot-Depth, OMNI-DC (nc), Any2Full) | they need `prompt_depth` (metric) | own node, raw depth from a file |
| features | 58 (DINOv2/v3, CLIP, SigLIP2, PE, RADIO, TIPS; 3 CLIP-DFN nc) | no embedding type | IMAGE (PCA of the patch grid) + `FASTFORKS_FEATURES` |
| matching | 17 (RoMa v1/v2, LoMa, LoFTR, ALIKED/DISK+LightGlue, DeDoDe, XFeat) | needs an image pair, returns points | IMAGE (match lines / warp) + JSON matches |
| multiview | 12; only 6 take images alone (VGGT x2, Pi3, MapAnything, AnySplat, LingBot-Map); 6 need cameras (+ depth range) | needs an image set | depth IMAGE batch, JSON cameras, PLY / scene folder |
| calibration | 2 (GeoCalib, AnyCalib) | no node | JSON intrinsics, gravity |
| retrieval | 2 (MegaLoc, BoQ) | no embedding type | ranked pairs (JSON), descriptors |
| OCR | 4 (PP-OCRv5, PARSeq) | no node | STRING texts, JSON boxes, IMAGE overlay |
| volume | 11; only the 8 TotalSegmentator give labels (nnFoundation: features, nnInteractive: 3D prompts, nc) | ComfyUI has no volume type | NIfTI path in / out |

## Structure

`integrations/comfyui/nodes.py` (2,116 lines) holds the loader, cache, licence gate, `_Node` and all 24 nodes. New
nodes go into one module per task group; existing nodes stay (no behaviour change, the 1,796-line test file stays valid).

```
integrations/comfyui/
  nodes.py            # core + existing nodes + _NODES registry
  nodes_vision.py     # Calibrate, OCR, Features (PCA map)
  nodes_geometry.py   # Match, Multiview, DepthCompletion
  nodes_sfm.py        # SfM (pipeline)
  nodes_volume.py     # Volume segment (TotalSegmentator, NIfTI in / out)
```

Wiring (from the review, all blocking if skipped):
1. Group modules import `_Node`, `common`, `load`, `each`, `takes` from `nodes.py`; `nodes.py` imports the groups at
   the **bottom**, after those names exist, and builds `_NODES` from `_BASE_NODES + group NODES` before `mappings()`
   runs (`unlisted`, `plain_title`, `readme_models` read the `_NODES` global).
2. The commercial pack's publish step copies a fixed file list (`integrations/comfyui-commercial/README.md`): change
   it to `cp ../comfyui/*.py` and add a test that every `.py` of `integrations/comfyui` is covered.
3. Multi-dropdown nodes (SfM: matcher + retrieval): `model_input`, `mappings`, `readme_models`, `VALIDATE_INPUTS` take a
   list of tasks per dropdown; `TASK = None` nodes are no longer assumed model-free. SfM must load through the pack's
   `load()` (licence refusal, cache, `make_room`), not let `sfm.colmap_database` call `matching.load` /
   `retrieval.load` itself: add a way to pass loaded models into `matching.sfm` (the library is ours to change).
4. One generic test over all nodes (extend `test_every_node_matches_the_library`) for the licence gate, instead of one
   test per node; update `test_pack_split`, the packs' `pyproject` descriptions and requirements (`pycolmap` for SfM,
   `nibabel` for Volume), after checking pycolmap wheels on Windows / Python 3.13 / Mac.

Types: IMAGE / MASK / STRING (JSON) and files under `folder_paths.get_output_directory()` (PLY, COLMAP folders,
NIfTI). No new custom types for now.

## Nodes

- **Calibrate** (2): JSON intrinsics, vfov; roll / pitch / gravity only where the model gives them (AnyCalib has none).
- **OCR** (4): STRING texts, JSON quads, IMAGE with the polygons drawn.
- **Features** (62: the 58 plus convnext_features and dinov3_convnext): IMAGE (PCA of the patch grid). No embedding
  output or Similarity node until something consumes it.
- **Stereo** (existing node): optional `calibration` file path (`read_calib` formats) giving metric depth and a PLY
  through `StereoModel(left, right, rig=...)`; not a new pipeline node.
- **Match** (17): image pair to match lines IMAGE + JSON points.
- **Multiview** (the 6 image-only models): depth batch, JSON cameras, PLY via `MultiViewResult.save` / `save_scene`.
  Camera-input models later.
- **DepthCompletion** (8): own node, raw metric depth from a file (npy / 16-bit PNG mm / EXR); the Depth node stays
  as is (an IMAGE is 0-1 RGB and Depth outputs normalised inverse depth, so wiring them gives wrong results).
- **SfM** (retrieval + matcher dropdowns): folder of image files in, unique output folder out (`database.db` must not
  exist), outputs model path + stats JSON; `OUTPUT_NODE`, frees ComfyUI memory first; a batch job of minutes with
  coarse progress and cancel between stages; no MLX. Delivers cameras, intrinsics and a sparse cloud, no dense stage.
- **Volume** (8 TotalSegmentator): NIfTI path in, labels NIfTI out (spacing / meta from the file).
- **Detect to Segment**: a per-detection loop over Detect's JSON (`convert.subject_boxes`, as Pose), union or per
  instance; small change to Segment.

Cut until a consumer exists: FASTFORKS_FEATURES, Similarity, a standalone Retrieve node (inside SfM), RelativePose,
nnFoundation / nnInteractive nodes.

## Build order

0. Groundwork (wiring 1-4 above), existing tests green.
1. Calibrate, OCR, Features.
2. Stereo calibration input.
3. Match, Multiview.
4. DepthCompletion.
5. SfM (the `matching.sfm` refactor for injected models and progress / cancel).
6. Volume.
7. Once at the end: README regeneration, `docs/comfyui.md`, 2-3 workflows in `make_workflows.py`, targeted tests, one
   real ComfyUI run (as `comfyui-windows-results.md`).

Rules (AGENTS.md): anything importing torch with a model runs in a `systemd-run --user -p MemoryMax=...` unit, GPU only
under the GPU lock; per step `review/cpu_tests.sh --light` plus the repo-wide rule tests (`tests/test_policy.py
test_contract.py test_docs.py ...`); full suites only at the release.
