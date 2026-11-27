# ComfyUI pack: what still needs a run on each platform

Status 2026-11-27. The new nodes (Calibrate, OCR, Feature map, Match, Multi-view, Depth completion, SfM, Volume) are
unit-tested on Linux with stubs for ComfyUI and the models. Nothing below has run in a real ComfyUI yet.

## All platforms

- Run workflows w15 (SfM), w16 (Match), w17 (Volume) from `integrations/comfyui/workflows/` in a real ComfyUI.
- Depth completion: read a 16-bit PNG (millimetres), `.tif`, `.npy` and `.npz` depth file; check the metres scaling.
- Volume: NIfTI in / out and a DICOM series folder (`nibabel`, `pydicom` path); labels keep spacing and orientation.
- Multi-view exports: PLY, COLMAP scene and nerfstudio scene open in their tools (MeshLab, COLMAP GUI, ns-train).
- Cancel (the Cancel button) between SfM stages; the mapper itself cannot be interrupted, so a cancel waits for it.
- Output names: `filename_prefix` rejects absolute paths and `..`; `unique_path` numbers folders `_00001`.

## Windows

- pycolmap wheel installs for the Python of the portable ComfyUI (3.12 / 3.13) and the SfM node maps a real folder.
- Long paths and paths with spaces or quotes (`"C:\\photos\\my set"`) in `images_folder`, `volume_path`, `depth_file`.
- Folder / file names from `unique_path` stay valid (no characters Windows rejects, no trailing dot or space).

## Linux

- pycolmap wheels exist for x86_64 only. On aarch64 the requirement marker skips it; the SfM node then says to install
  pycolmap by hand (build from source). Check the message.
- `incremental_mapping` and `global_mapping` both exist in pycolmap 4.2.1 (checked on Linux only).

## macOS

- pycolmap wheels exist for Apple silicon only (none for Intel Macs; the marker skips them).
- MLX backend with the new matchers and multi-view models, including the first-run compile times.
- SfM on MPS memory: matchers load through the pack's cache; check `make_room` frees them before the mapper runs.
