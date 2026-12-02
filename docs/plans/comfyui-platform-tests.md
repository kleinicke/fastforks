# ComfyUI pack: what still needs a run on each platform

Status 2026-11-27. The new nodes (Calibrate, OCR, Feature map, Match, Multi-view, Depth completion, SfM, Volume, and the
pipeline nodes Stitch panorama, Stabilize video, Measure objects, Depth from two photos) are unit-tested on Linux with
stubs for ComfyUI and the models. On Linux they also ran in a real ComfyUI (see Linux); the rest is open.

## All platforms

- Run workflows w15 (SfM), w16 (Match), w17 (Volume), w18 (panorama + measure), w19 (stabilize + depth from two photos),
  w20 / w21 (mesh in Preview 3D (Advanced)) from `integrations/comfyui/workflows/` in a real ComfyUI (done on Linux).
- Stabilize on a long clip from a Load Video node (VideoHelperSuite): RAM of the uint8 frames, the output batch size,
  Cancel during the flow pass.
- Depth from two photos: the `.ply` under output/fastforks opens in MeshLab / Blender (colours, metric scale).
- Depth completion: read a 16-bit PNG (millimetres), `.tif`, `.npy` and `.npz` depth file; check the metres scaling.
- Volume: NIfTI in / out and a DICOM series folder (`nibabel`, `pydicom` path); labels keep spacing and orientation.
- Multi-view exports: PLY, COLMAP scene and nerfstudio scene open in their tools (MeshLab, COLMAP GUI, ns-train).
- Cancel (the Cancel button) between SfM stages; the mapper itself cannot be interrupted, so a cancel waits for it.
- Output names: `filename_prefix` rejects absolute paths and `..`; `unique_path` numbers folders `_00001`.

## Windows

- pycolmap wheel installs for the Python of the portable ComfyUI (3.12 / 3.13) and the SfM node maps a real folder.
- Long paths and paths with spaces or quotes (`"C:\\photos\\my set"`) in `images_folder`, `volume_path`, `depth_file`;
  `filename_prefix` of Depth from two photos.
- Folder / file names from `unique_path` stay valid (no characters Windows rejects, no trailing dot or space).

## Linux

- Real ComfyUI 7c78b56 (frontend 1.59.15, RTX 5060 Ti), 2026-11-27, 017 dev-repo results 2026-11-27_comfyui_real_run.md: all
  nodes load; w02, w05, w06, w09, w15-w21 run via /prompt; w20 also from the real UI. The `model_3d` mesh renders in
  Preview 3D (Advanced); `mesh_path` works in the deprecated Preview 3D (absolute subfolder in /view: check on Windows).
- pycolmap wheels exist for x86_64 only. On aarch64 the requirement marker skips it; the SfM node then says to install
  pycolmap by hand (build from source). Check the message.
- `incremental_mapping` and `global_mapping` both exist in pycolmap 4.2.1 (checked on Linux only).

## macOS

- pycolmap wheels exist for Apple silicon only (none for Intel Macs; the marker skips them).
- MLX backend with the new matchers and multi-view models, including the first-run compile times. The pipeline nodes
  have no MLX path (they say so); check they run on `auto` / `portable` (MPS).
- SfM `auto` on a Mac may load an MLX matcher or retrieval model although the node documents no MLX path: check what
  `auto` picks and that the error / fallback message is right.
- SfM on MPS memory: matchers load through the pack's cache; check `make_room` frees them before the mapper runs.

## Found by the Linux real-model run (2026-11-27, 017 dev-repo results 2026-11-27_comfyui_validation.md)

- Windows: path confinement (`resolve_path`) with drive letters, UNC paths, a different drive than ComfyUI's input
  folder, and junctions / symlinks inside the input folder (Linux keeps symlinks inside the input folder; check the same
  on Windows, where symlinks need developer mode).
- Windows / macOS: kernel fatbins per arch. Missing fatbins fall back to portable under `auto` on Linux; check the
  fallback message and that the node still runs on each platform's first run (offline and online).
- macOS: MPS / MLX pack-vs-library load ratio (Linux CUDA: median 1.01, worst 1.17), SfM and Volume peak memory on MPS.
- Windows / macOS: Volume NIfTI output and SfM `sparse/0` folder open in their tools from the output folder.

## Scene and volume nodes (Multi-view mesh, Video to 3D scene, Volume post-processing; v0.3.1)

- Run w17 (now with Volume post-processing), w20 (Multi-view mesh) and w21 (Video to 3D scene) in a real ComfyUI;
  check that the converted `labels_path` input of w17 takes Volume segmentation's path in the current frontend.
- TSDF fusion and marching cubes on MPS / MLX and on Windows CUDA: same mesh (vertex count within a few %) as Linux,
  fusion time, and the first-run time of the kernels; CPU fallback time of a 4-view scene.
- Large scenes: Video to 3D scene on a 1-2 min clip (200+ keyframes) on 16 GB unified memory (Mac) and an 8 GB Windows
  GPU. Linux numbers: VGGT window 24 peaks at 4.6 GB, window 48 at 6.5 GB; LingBot-Map on all 229 views of one scene
  needs 12 GB; writing a 229-view COLMAP scene takes 41-47 s. Check the depth maps in main memory and the cancel button
  between windows.
- GLB viewing: the y-up GLB opens upright in Blender, a glTF viewer (gltf-viewer.donmccurdy.com) and ComfyUI's
  Preview 3D / Load 3D nodes (they take a path relative to the output / input folder: check whether `mesh_path` can be
  wired in, else document it); PLY / OBJ colours in MeshLab; STL organ meshes in 3D Slicer line up with the CT
  (scanner RAS mm).
- Windows: mesh and scene folder names from `unique_path` (`video_scene_00001`, `organs_meshes_00001`) and label names
  with characters Windows rejects (`/`, `:`) in the STL file names.

## Scanner nodes (Scan document, Scan codes, w25; v0.3.1)

- Linux: w25 in a real ComfyUI with a phone photo of a page (LoadImage applies EXIF, so a sideways photo is upright),
  with `codes` on and off; uninstall tapirscan and check the Scan codes message names `pip install tapirscan`.
- Windows x64: the tapirscan wheel installs from the pack's requirements; Scan document on CUDA gives the same text and
  page size as Linux. Windows ARM: no tapirscan wheel (the requirement is skipped); Scan document without `codes` works,
  Scan codes fails with the install message, not a crash.
- macOS: tapirscan wheel on arm64; Scan document on MPS (no `mlx` entry) gives the same page and text as Linux; time
  of the first call (UVDoc, PP-LCNet, BiRefNet lite all compile or load).

## Video, locate and effect nodes (v0.3.1)

- Track and segment objects, Track poses, Anonymize faces, Remove video objects: a 100+ frame clip on a Mac (MPS) and
  an 8 GB Windows GPU; frames and masks are held in main memory (check a 1080p clip). No `mlx` entry for any of them.
- Localize photos, Change detection, Curate image folder: `pycolmap` is optional (own COLMAP reader); check it works
  with and without it on Windows and macOS, with a COLMAP folder made on another platform (binary files).
- Refocus, Relight, Parallax: result matches Linux visually (bokeh discs, shading direction); the LaMa fill of Parallax
  on MPS.
- Run w22, w23, w24 in a real ComfyUI; w23 needs the images `sfm_query.png`, `before.png`, `after.png` in `input/`.

## Calibration and photo-stack nodes (Calibrate camera from a chessboard, Merge photos, Mosaic flat scenes, w26; v0.3.1)

- Run w26 in a real ComfyUI with `board0..3.png`, `bracket0..2.png`, `flat0..2.png` in `input/`; check the
  calibration file (`fastforks_<camera|stereo|camchain>_<format>.yaml`) lands in the output folder and the JSON output names the RMS and the views used.
- Calibrate camera: real phone photos of a printed 9 x 6 board (portrait and landscape mixed: one size only, check the
  error message), a board seen in fewer than 3 photos (clear error, not a crash), CPU vs CUDA / MPS give the same
  intrinsics to 3 digits. Linux numbers: 3.9 ms/image batched on CUDA, 15 ms on the CPU.
- Merge photos: exposure brackets from a phone (EXIF-free, `method` fusion and hdr; the `.hdr` file opens in GIMP /
  Krita), a hand-held focus stack (`align = auto` uses similarity), a burst; the ghost / confidence mask preview; `align
  = none` runs without loading a model (check no download happens).
- Mosaic flat scenes: a whiteboard or document in 3-6 overlapping photos; a set where one photo does not overlap (left
  out: false in `used` of the info JSON, not merged misaligned).
- macOS (MPS) and Windows CUDA: same outputs as Linux within rounding; no `mlx` entry for Merge photos / Mosaic.
  Memory of a 6 x 12 MP stack (float32 frames on the device: about 0.9 GB): check on an 8 GB GPU and 16 GB unified.
- Cancel: checked once after the matcher loads, before the merge; a long stack or mosaic cannot be stopped mid-merge
  (check how long a 12-photo 12 MP mosaic blocks the queue).
