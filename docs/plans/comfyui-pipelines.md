# ComfyUI: the remaining tasks and the pipelines

Status (2026-11-27): plan, nothing built yet. Branch `dev/v0.3.1`, worktree `wt-v031-comfy`.

## Where the pack stands

24 nodes cover 12 tasks (depth, normals, edges, matting, promptable segmentation, detection, pose, interpolation,
classification, segmentation, stereo, flow, tracking, restoration). Measured from the registry on this branch, 584
models, of which **no node can run 114**:

| task | models | why no node | what a node would take / give |
|---|---|---|---|
| depth with a depth input | 8 (Prompt Depth Anything, LingBot-Depth, OMNI-DC, Any2Full) | the Depth node has no depth input | optional `depth` IMAGE input on Depth |
| features | 58 (DINOv2/v3, CLIP, SigLIP2, PE, RADIO, TIPS) | no embedding type | IMAGE (PCA of the patch grid) + `FASTFORKS_FEATURES` |
| matching | 17 (RoMa v1/v2, LoMa, LoFTR, ALIKED/DISK+LightGlue, DeDoDe, XFeat) | needs an image pair, returns points | IMAGE (match lines / warp) + JSON matches |
| multiview | 12 (VGGT, Pi3, MapAnything, MVSAnywhere, AnySplat, splatting nets) | needs an image set, returns cameras + depth | depth IMAGE batch, JSON cameras, PLY file |
| calibration | 2 (GeoCalib, AnyCalib) | no node | JSON intrinsics, gravity |
| retrieval | 2 (MegaLoc, BoQ) | no embedding type | ranked pairs (JSON), descriptors |
| OCR | 4 (PP-OCRv5, PARSeq) | no node | STRING texts, JSON boxes, IMAGE overlay |
| volume | 11 (TotalSegmentator, nnFoundation, nnInteractive) | ComfyUI has no volume type | NIfTI path in, labels path out, slice preview |

## Structure

Today `integrations/comfyui/nodes.py` (2,116 lines) holds the loader, cache, licence gate, `_Node` and all 24 nodes.
Adding ~15 nodes there is the wrong direction. Proposal, no behaviour change to existing nodes:

```
integrations/comfyui/
  nodes.py            # core: load, cache, make_room, licences, _Node, helpers, _NODES registry (existing nodes stay)
  convert.py          # tensor <-> ComfyUI types (existing) + new drawing helpers (matches, boxes, PCA)
  nodes_geometry.py   # Calibrate, Match, RelativePose, Multiview, Retrieve   (task groups, one module each)
  nodes_text.py       # OCR
  nodes_features.py   # Features (PCA map, embedding), Similarity
  nodes_volume.py     # Volume segment (NIfTI paths), Volume slice preview
  pipelines.py        # nodes that run several fastforks calls: SfM, Stereo to point cloud, Detect + segment
```

Each group module exports `NODES = (("Key", Class, "Title ({pack})"), ...)`; `nodes.py` concatenates them into
`_NODES`, so `mappings()`, the commercial pack, the README generator and the dropdown/licence logic apply unchanged.
Class names stay `Fastforks<Key>` in both packs.
New ComfyUI types: `FASTFORKS_FEATURES` (like the existing `FASTFORKS_FLOW`); everything else uses IMAGE / MASK /
STRING (JSON) and files in ComfyUI's output folder (PLY point clouds and splats, COLMAP databases, NIfTI labels).

## Pipelines (multi-step nodes the library already has)

1. **SfM**: image folder to COLMAP database / sparse model (`matching.sfm`: MegaLoc pairs, LoMa/ALIKED matches, RANSAC,
   pycolmap). Outputs the model folder path and stats.
2. **Stereo to depth / point cloud**: `stereo.geometry` (rectify, disparity, metric depth, cloud) as one node from a
   pair plus calibration text; PLY out.
3. **Multi-view reconstruction**: images to cameras + depth + coloured cloud (VGGT / MapAnything) in one node.
4. **Detect, then segment / pose**: already chainable (Detect JSON feeds Pose); add a box output to Segment's input
   (`box` from Detect JSON) so SAM runs on every detection without text munging.
5. **OCR**: detector + recogniser is one model call; node returns text and boxes.
6. **Volume**: load NIfTI, segment, write labels, preview slice.

## Build order and checks

1. Skeleton (group modules, `_NODES` concatenation, no new node) with the existing test file green.
2. Depth `depth` input (8 models), Calibrate, OCR, Features: small, no new type except FEATURES.
3. Match, Retrieve, RelativePose, Multiview, then pipelines (SfM, Stereo cloud).
4. Volume (file-based).
5. After each group: `tests/test_comfyui.py` extended (inputs per model via `takes`, licence tags, both packs), README
   regenerated (`tools/gen_comfyui_readme.py`), `docs/comfyui.md` table, 2-3 workflows added to `make_workflows.py`.
   A real run in ComfyUI is checked as in `comfyui-windows-results.md`.

Test and run rules (AGENTS.md): everything importing torch with a model runs in a `systemd-run --user -p MemoryMax=...`
unit; GPU only under `gpulock`; `--light` tests per merge, full suite only at the release.
