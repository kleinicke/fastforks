# flowseek-t BasicBlock tail on cutlass_conv act 3; batched cnn_kernels.conv_fused (LOG 197, gated)

Base 410432088 (code uncommitted at measurement), RTX 5060 Ti, torch 2.14.1+cu130, 2026-12-06.

## Change

- `shared.cnn_kernels.conv_fused` (CUTLASS, cutlass_conv) takes a batch: one launch per image on `x[i]`, with the
  epilogue pointers (output, `out` / `out2`, `res`) offset per image. Before, it allocated a batch-1 output and
  convolved only image 0 of a larger batch; every caller gated on batch 1, so no result was wrong. `out` / `out2`
  must now have the input's batch size (`_check_dest` takes `n`). At batch 1 the launch arguments are unchanged.
- flowseek `Kernels`, gated: when the card lists `fvm_conv` and `cutlass_conv`, each BasicBlock's second conv runs
  `relu(r + relu(conv2 + b))` as one cutlass_conv act-3 launch per image (`r` = the block input or its 1x1
  projection). conv1 and merge_head stay on fvm_conv (LOG 196); with only `fvm_conv` listed, nothing changes.
  No card lists either yet. Enabling: add `fvm_conv` and `cutlass_conv` to the card (cnn_kernels.load also loads
  the igev kernels and cudnn_hacc) and re-record the golden `[validated]` builds; left to the owner.

## Why

`flowseek_clamp/mb3.log`: the act-3 tail beats fvm act 1 + `add_` at batch 1 (64 ch 540x960: 0.68 vs 1.10 ms; 128 ch
270x480: 0.53 vs 0.72) and, run per image, also for fnet's batch of 2.

## A/B whole call (`ab.py`: off = fvm_conv listed (LOG 196 state), on = + cutlass_conv)

Protocol: first call, 3 warm-ups, peak reset, median of 3 x median of 5. Rows in `ab.jsonl`.

| input | off ms | on ms | gain | peak over resident MiB |
|---|---|---|---|---|
| 1080x1920 | 151.284 / 151.855 (on first) | 146.320 / 146.410 (on first) | -3.3 % / -3.6 % | 634.3 both as first model |
| 720x1280 | 76.246 | 74.707 | -2.0 % | 299.5 (first model) |

- Against the card's current path (LOG 196 off: 160.2 / 79.5 ms) both gates give 1080p -8.6 %, 720p -6.0 %.
- Peak is unchanged: the second model in a process shows ~32 MiB less peak and ~224 MiB more resident whichever
  side it is (script artefact, both orders measured).
- Outputs bit-equal to the fvm_conv path on the bench input and 3 random inputs, at 1080p and 720p.

## Exactness

- GPU goldens (`q197.sh` -> `golden.log`), mean / p99 px, bound 0.0077 / 0.041; fvm_conv -> + cutlass_conv:

  | ref | fvm_conv | + cutlass_conv |
  |---|---|---|
  | flowseek-t | 0.0068685 / 0.039302 | 0.0069333 / 0.039851 |
  | flowseek-t-things | 0.0044375 / 0.019511 | 0.0044278 / 0.019629 |
  | flowseek-t-things-notartan | 0.0030665 / 0.013933 | 0.0031123 / 0.013906 |

  Not bit-equal at the golden sizes (the kernels pick other tile orders on small maps), inside the bound.
- Tests (`golden.log`):
  - `test_flow_flowseek::test_fvm_conv_relu_convs_match_cudnn_hacc` parametrized over `fvm_conv` and
    `fvm_conv` + `cutlass_conv` (checks the tails are set), both pass on GPU.
  - New `test_kernel_bounds::test_conv_fused_runs_a_batch_one_launch_per_image` (CPU, stubbed kernel: per-image
    input, output, `res`, `out` / `out2` pointers; batch-size checks) and
    `test_conv_fused_batch_matches_single_images` (GPU, slow: batch == images one at a time, act 1 and act 3, 64 ch
    stride 1 and 128 ch stride 2, vs an fp32 reference).
  - `test_igevpp_kernels::test_kernels_batch_equals_singles` (igev-plusplus, great-igev: the batch-1 callers): pass.
  - CPU light (`cpu_tests.log`: test_kernel_bounds, test_flow_flowseek, test_policy, test_contract, test_docs):
    2914 passed, 72 skipped.
