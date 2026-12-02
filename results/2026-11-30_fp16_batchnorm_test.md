# fp16 BatchNorm test redesign (tests/test_fp16_batchnorm.py)

Date 2026-11-30, GPU RTX 5060 Ti (kernels part only), base commit 35baed9de (branch dev/v0.3.1-clean), run cold-disk
while the accuracy queue shared the machine.

## Where the time went (old test: every golden ref x {portable, kernels}, all on CUDA, ~600 full loads)
- Per case, warm cache: kernels load median 0.7 s (mean 1.3 s); portable GPU load median 0.2 s.
- The total is a heavy tail: ~25 large BatchNorm-free ViT / transformer models (mapanything, vggt, sapiens, siglip,
  eva02, sam ...) cost 30-200 s each per mode; they hold no BatchNorm at all and are 64 % of the whole time.
- Check needs only: (a) BN running_var from the checkpoint, (b) whether the family folds it before the fp16 cast. The fold
  depends on `ctx.dtype`, not on the device.

## Design (new)
- portable: CPU, fp16 forced by patching `core_model.compute_dtype` (same fold code path as CUDA fp16), no CUDA needed.
- kernels: stays on GPU (its BatchNorm set and engines differ from portable), skipped where the kernels dtype is not fp16.
- both: skip a ref whose local checkpoint provably has no BatchNorm variance (safetensors header / mmap torch ckpt, key
  names only). Uninspectable checkpoints (TorchScript, .pt2, HF-cache loaders under the pytest cache isolation) are built.
- Rejected: raw-checkpoint-stats-only check (cannot see whether the family folds, i.e. loses the real bug), BN-tensors-only
  load (the fold lives in the family constructor), dedupe by architecture (no reliable key across 622 refs).

## Runtime, full ref set (622 refs), pytest `--slow`
| step | old | new |
|---|---|---|
| kernels (GPU, gpulock-low) | 2925 s (590 pass, 32 skip; measured before the prefilter, = old kernels work) | 1784 s (365 pass, 257 skip) |
| portable | not measured in full (GPU lock contention); old full suite: ~2.5 h for both modes | 2180 s on CPU (1 pass fixed afterwards, film TorchScript) |
| total | ~2.5 h (suite figure) | ~66 min |
Remaining cost: mapanything / vggt / sapiens-seg builds (140-190 s each per mode; their weights are loaded through the HF
cache, which the pytest cache isolation hides from `registry.weights`, so the prefilter cannot skip them).

## Mutation proof (CFNet `fold_batchnorms(self.net)` replaced by `pass`, restored with `git checkout`)
- old test, `-k cfnet` (GPU): `cfnet-sceneflow@1-portable` FAILED (kernels case passed: the kernels path does not use that line).
- new portable test, `-k "cfnet and not kernels"` (CPU): FAILED in 3.2 s, 6 BatchNorms with non-finite running_var.
- Unmutated: all pass (CPU run: 364 pass + film fixed; GPU kernels run: 365 pass, 0 fail).

## Commands
`pytest -q --slow --durations=0 tests/test_fp16_batchnorm.py -k "not kernels"` in `systemd-run --user -p MemoryMax=18G`
with CUDA_VISIBLE_DEVICES empty; kernels: same with `-k kernels` under `gpulock-low`. Raw logs: ~/.cache/ff_r5_tmp/tmp_fp16bn2{c,g}/pt.txt.
