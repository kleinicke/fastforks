# ComfyUI "Volume features (fastforks)" in a real web UI

Date 2026-12-07, base commit 067d34acd (dev/v0.4.1), GPU RTX 5060 Ti 16 GB, ComfyUI 0.46.0 (frontend 1.59.15), headless Chromium via Playwright.
Command: `python tools/comfyui_ui_check.py --phase cpu|gpu|compare` (servers in capped systemd units; GPU phase under `gpulock-low`). Raw: cpu.json, gpu.json, compare.json, server logs, shots/.

| Check | Result |
|---|---|
| node found by search; name, category fastforks, description, 3 outputs, 8 widgets | pass (filename_prefix lacked a tooltip: fixed; output tooltips added) |
| all 4 volume nodes + 70 Fastforks nodes load | pass |
| run (crop 96, nnfoundation-cnn, cuda fp16 portable) | pass, 3.8 s first, 0.87 s second |
| second run reuses cached model | pass (one "fastforks: loaded" line) |
| shapes/values vs direct Python API | pass: 6 levels [32,96,96,96]..[320,3,3,3], max abs diff 0.0004-0.005 (absmax 0.3-3.6), finite |
| memory freed | pass: per-server GPU 494 MiB after runs, 238 MiB after /free (128 idle) |
| errors readable: missing file, outside input, empty path, 2D, 4D channels, kernels without CUDA, weights missing | pass |
| error: text file as NIfTI | fixed (was raw nibabel "not a gzip file", now InputError "not a readable NIfTI file"); UI case not re-run, unit-verified |
| UI console errors | none from the pack (only stock ComfyUI 404s on a fresh base dir) |

Bugs fixed: nibabel error wrapping (`volume/_nifti.py`), missing prefix/output tooltips (`nodes_volume.py`). Added: example workflow segmentation-07_volume_features, validate case, test.
Nit: in GPU screenshots the Preview Any node is off screen; info JSON verified from /history.
