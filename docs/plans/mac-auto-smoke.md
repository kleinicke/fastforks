# Mac `mode="auto"` smoke sweep (2026-12-02)

Default call (`task.load(name)` then `model(image)`, no device or mode) on Apple silicon, so `auto` takes the MLX
port (fp16). Input: a 320x240 crop of `test_data/depth_scene/l_00_img.png` (a second shifted crop for pairs). First
call = load excluded, MLX export/compile included. Warm = best of calls 2 and 3. MPS = `FASTFORKS_MLX=0`,
`device="mps"` (PyTorch MPS, the route `auto` replaces). All outputs finite, torch tensors, no errors.

| model | family | auto first (ms) | auto warm (ms) | MPS first (ms) | MPS warm (ms) | warm auto/MPS | note |
|---|---|---|---|---|---|---|---|
| depth-anything-v2-s | depth | 136 | 60 | 745 | 78 | 0.77 | |
| moge-2-vits-normal | depth | 715 | 289 | 555 | 302 | 0.96 | |
| segformer-b0-ade20k | segmentation | 1241 | 20 | 343 | 33 | 0.61 | |
| rtdetrv2-s-coco | detection | 873 | 38 | 362 | 42 | 0.90 | |
| owlv2-b16 | detection (open vocab) | 665 | 283 | 831 | 394 | 0.72 | no boxes above the default threshold on this photo, boxes with `score_threshold=0` |
| realesrgan-x4plus | restoration | 2530 | 585 | 733 | 624 | 0.94 | 2.5 s first call |
| nafnet-gopro | restoration | 1819 | 58 | 512 | 122 | 0.48 | |
| aliked-lightglue | matching | 4553 | 86 | 1387 | 238 | 0.36 | 4.5 s first call |
| raft-small | flow | 564 | 35 | 1116 | 34 | 1.03 | MPS uses Metal kernels |
| rtmpose-m | pose | 2546 | 9 | 445 | 16 | 0.56 | 2.5 s first call |
| siglip2-b16-256-text | image_text | 454 | 36 | 56 | 37 | 0.97 | weights were not cached: 1.4 GB downloaded to the cache on /Volumes/Daten |
| igev-stereo-sceneflow | stereo | 2452 | 293 | 2688 | 308 | 0.95 | returned NumPy, see bug 1 |
| sam-vit-b | promptable seg | 711 | 342 | 1010 | 576 | 0.59 | |
| rife-4.25 | interpolation | 611 | 10 | 221 | 19 | 0.53 | |
| birefnet-lite | matting | 4144 | 343 | 1138 | 433 | 0.79 | 4.1 s first call |

No model is slower than MPS warm by more than 2x (worst: raft-small at 1.03, MPS there runs Metal kernels).
The first call is the cost: MLX is 3 to 6x slower than MPS on the first call for nafnet, rtmpose-m, realesrgan,
birefnet-lite, aliked-lightglue and segformer (1.2 to 4.5 s), then faster warm.

## Bugs

1. Fixed: on `auto` (and `device="mlx"`) stereo returned NumPy `disparity` / `confidence` although the docs and
   README say tensors, and `outputs="torch"` was ignored. `Model._finish` now converts the NumPy views of an array
   runner's plain call to tensors (`stereo.calibrated.host_views_to_torch`; on MPS stand-in: tensors on `mps`).
   `outputs="numpy"` and calibrated / `run_many` results are unchanged. Test: `test_stereo_host_views_become_tensors`.

## Left

- First-call latency of the MLX route (above) is by design; `FASTFORKS_MLX_PLAN_CACHE` helps repeat processes.
- The sweep ran `auto` and `mps` in one process, so the first MLX row also pays Metal's shader compile. Fresh-process
  rechecks: rtmpose-m first call 1493 ms in the first process, 570 ms in the next (Metal's on-disk shader cache);
  segformer-b0 599 / 580 ms. The 2.5 s numbers above are first-ever runs.
  Same recheck, second-run first calls: aliked-lightglue 972 ms (MPS 1387), birefnet-lite 1283 (MPS 1138),
  realesrgan-x4plus 1306 (MPS 733). So only the very first run on a machine is slow; later processes are within about
  2x of MPS on the first call and ahead of it warm.
