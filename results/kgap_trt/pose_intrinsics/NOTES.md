# Camera intrinsics input for SAM 3D Body and GEM-X Body Pose (LOG 194)

Base bd9d11403 (code uncommitted at measurement), RTX 5060 Ti, torch 2.14.1+cu130, 2026-12-06.

## API

`model(image, *, boxes=..., intrinsics=None)` on `pose` models whose runner sets `takes_intrinsics`. Those are
sam-3d-body-dinov3-h and gem-x-body, on both backends (PyTorch/CUDA and MLX).

- Accepted forms:
  - a `[3, 3]` K shared by all images;
  - `[B, 3, 3]`, one K per image;
  - for a list of images, a list with one K per image (same rule as `depth`).
- Validation is shared with depth through `_core.cameras.intrinsics_input`; the MLX/host path stays NumPy and
  torch-free. `InputError` is raised for:
  - a wrong shape or count;
  - fx or fy <= 0;
  - a last row that is not (0, 0, 1);
  - non-finite values;
  - a model without a camera input.
- Omitted: the old default camera, with bit-identical outputs (below).
  - SAM 3D Body: focal = hypot(H, W), centre principal point.
  - GEM-X: upstream's default camera.

## Use of fx / fy (as in the reference code)

- SAM 3D Body:
  - The CLIFF box condition and the translation depth use fx.
  - The ray map uses fx and fy separately (no skew).
  - The projection of keypoints and vertices to pixels uses the full K, skew included.
  - The mirrored left-hand pass sees the mirrored camera (cx -> W - cx, skew negated). Upstream reuses the
    unmirrored K; the two are identical for the default centred camera.
- GEM-X: the CLIFF features and the translation use fx; the projection uses the full K.
- Non-square pixels are passed through, but both networks were trained on square pixels.
- CUDA graphs stay on: K is copied into the captured inputs and is not part of the workload key.

## Checks

- CPU (`cpu_tests.log`, 3063 passed, 658 skipped):
  - Test files: test_pose_intrinsics (25 CPU tests), test_gemx, test_sam3dbody_boxes, test_pose_batch,
    test_torch_free, test_depth_models, test_depth_measure, test_geometry_cameras, test_policy, test_contract,
    test_docs.
  - Command: `review/cpu_tests.sh --light`.
- GPU (`gpu_tests.log`): `test_models_place_people_in_the_given_camera`, 4 passed (2 refs x portable / kernels).
  - The default K given explicitly equals the omitted one.
  - For another K: focal == fx, and the keypoints equal K (kp3d + t) / z.
  - Command: `FF_TEST_DEFAULT_CACHES=1 env.sh -m pytest tests/test_pose_intrinsics.py --slow -k given_camera`.
    The SAM weights are gated, so the test reads the machine's HF cache.
- Default outputs vs HEAD (`dump.py`, run once with `SRC=<HEAD worktree>/src` and once with the new code; `cmp.py`
  -> `head_default_ab.log`). Two calls each, all tensor outputs:
  - sam-3d-body kernels: bit-equal to HEAD.
  - sam-3d-body portable, gem-x portable and gem-x kernels: the differences from HEAD equal HEAD's own run-to-run
    noise (5.3e-5 vs 6.1e-5 px; 6e-8 vs 6e-8). These paths are not bit-reproducible on CUDA, even at HEAD.
  - The test therefore requires bit-equality only when a rerun is bit-equal.
- Speed and memory: no change to the default path. No kernel change, so no A/B timing.
