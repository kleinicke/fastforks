# flowseek-t: fp16 merge-head resize + one-pass residual add/ReLU (O38)

RTX 5060 Ti, 1080x1920, bs 1, median of 30 after 6 warm-up, A B A B in one process (ab.py, q116.sh / q118.sh),
base commit 2dde180cf, 2026-12-05.

What:
- `FlowSeek._full` (`half_resize`, set by Portable on CUDA fp16, so both modes): the DPT feature is resized to the image
  size in fp16 instead of fp32 + autocast's fp16 cast (no 530 MB fp32 1080p map, no cast pass). Not bit-identical: the
  fp16 bilinear kernel differs from fp32-then-cast by <= 1 fp16 ulp (0.00195 on N(0,1) data); flow max diff 0.009 px.
- Kernels mode `_basic_block`: the ResNet BasicBlock's `relu(x + y)` is one in-place `raft_flow.bias_res_relu_` pass
  instead of an add and a ReLU (same fp16 rounding: bit-identical flow).

| mode | change | before ms | after ms | peak over resident MB | flow max diff |
|---|---|---|---|---|---|
| kernels | both | 170.5 | 161.9 | 939 -> 602 | 0.009 px |
| kernels | block epilogue only | 166.2 | 161.9 | 602 -> 602 | 0 |
| kernels | fp16 resize only | 166.1 | 161.9 | 939 -> 601 | 0.009 px |
| portable | fp16 resize | 410.1 | 405.6 | 5803 -> 5803 | 0.007 px |

TRT (gap table): 168 ms; kernels now 161.9 ms.
Goldens: 6 flowseek GPU goldens (3 refs x portable/kernels) pass, recorded with raft_flow@65ccfc926459 (golden.log).
CPU: flowseek/kernel-declaration/policy/contract/docs/testuser/review tests 2973 passed; 3 failures not from this
change (test_contract x2: mlx MissingDependencyError from insid3; test_testuser_fixes_1 test_flipped_sam_box_raises:
promptable_segmentation `_numeric`).
