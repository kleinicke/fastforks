# Windows check before a release (about 1 h, one NVIDIA machine)

Why: CI runs on Ubuntu only. Kernels (DLLs), paths, the cache and process spawning behave differently on Windows.
Run in a clean venv (`py -3.12 -m venv v && v\Scripts\activate`), never in an existing environment. Note GPU, driver, Windows build.

1. Install (release candidate): `pip install fastforks` (or the wheel / `pip install git+...@<commit>`), then
   `python -c "import fastforks, torch; print(fastforks.__version__, torch.__version__, torch.cuda.is_available())"`.
   Expect: CUDA build of torch, no compiler needed. Record any wrong torch build or import error.
2. Portable vs kernels, one small model per family (first call, then second call; time both):
   ```python
   import torch
   from fastforks import depth, stereo, matching, segmentation, classification, detection

   m = depth.load("depth-anything-v2-s", mode="portable")
   k = depth.load("depth-anything-v2-s", mode="kernels")
   x = torch.rand(3, 518, 518).cuda()
   a, b = m(x).inverse_depth, k(x).inverse_depth
   print((a - b).abs().max())  # small (see the card's tolerance)
   ```
   Repeat with `stereo.load("igev-stereo-sceneflow")` (left, right), `matching.load("romav2")`,
   `segmentation.load("segformer-b0-ade20k")`, `classification.load("resnet50.tv2_in1k")`,
   `detection.load("rtdetrv2-s-coco")`, `sfm` (`matching.sfm.reconstruct(images, out)` on 5 images).
   Expect: `kernels` loads the DLL (first call downloads it), no traceback; a model without a Windows build falls back to
   portable with one warning under `auto` and raises a clear error under `kernels`.
3. fp16: `depth.load("depth-anything-v2-s", dtype=torch.float16)` twice; the second run must not download again.
   Corrupt-copy fallback: delete one byte of the cached fp16 file, load again -> fp32 fallback, no crash.
4. Cache and paths: set `FASTFORKS_CACHE` to a path with a space and a non-ASCII character (`C:\tmp\fäst fork`);
   load a model; check the cache has plain files (docs/dev_log.md: atomic replace with retries). Also run from a long path.
5. Process spawning: `python -c "import fastforks.depth as d; ..."` inside `if __name__ == '__main__':` with
   `torch.multiprocessing.spawn` / a DataLoader with `num_workers=2` that loads a model in the worker (spawn, not fork).
6. CUDA graphs: first-request deferral works; `cuda_graphs=False` also works. Run one model 20 times, no growth in VRAM.
7. Speed sanity: `python tools/speed_check.py <family>` (or time 20 calls) vs the Linux floor rows in docs/data/speed.jsonl;
   expect the same order of magnitude (Windows driver / display overhead). Report numbers, do not gate.
8. New networks of this release: run each one's docs example from the model page, one call, compare shape/dtype.
9. ComfyUI pack: `python tools/comfyui_validate.py plan` then `run --budget 600`, then one real workflow in ComfyUI
   (docs/comfyui.md Windows notes: junction instead of symlink, short paths).

Report: pass/fail per step, tracebacks verbatim, GPU/driver/Windows/torch versions.
