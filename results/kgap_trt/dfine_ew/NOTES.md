# D-FINE / DEIM / RT-DETRv4 kernels: fewer HGNetv2 launches (O47, 2026-12-05, Opus)

RTX 5060 Ti (sm_120), torch 2.14.1+cu130, kernels mode (CUDA graph), commit f986d611a + worktree (this change).
Published libraries only (`fvm_conv`, `cudnn_hacc`, `detr_ops`): no new binary. The three families share
`detection/models/dfine`.

## Why

Profile (`prof2.py`, `q149.sh`, `prof2.log`; `../detr_f32/q148.sh`, `prof.log`): `DepthwiseConvs` kept every dense
HGNetv2 conv on cuDNN (`dense_fvm = False`: fvm was slower for the conv+ReLU layers). The convs without a ReLU (plain,
SiLU, conv + residual) then ran as an fp16-accumulate conv, a bias add and a SiLU / residual add, three launches each.
The N/S/M variants' learnable affine (`Lab`, `scale * relu(z) + bias` after every HgConv) was one more elementwise
pass per layer, and the stem's stride-1 max pool ran as PyTorch's NCHW pool.

## Change (switches in the code)

- `DepthwiseConvs.dense_fvm_no_relu = True` (`detection/_convs.py`): dense convs without a ReLU go through
  `fvm_conv` with bias, SiLU and residual in the epilogue (one launch). conv+ReLU stays on cuDNN.
- `Kernels.fold_lab = True` (`dfine/model.py`): for `scale > 0`, `Lab.fold` moves the scale into the HgConv weight
  and bias (`s * relu(z) == relu(s * z)`); a scalar in-place add is left (baked into the graph).
- The stem's max pool uses `cv.max_pool` (`fvm_conv`'s NHWC fp16 pool; stride 1, so `ceil_mode` changes nothing).

## Results (`ab.py`, `q150.sh`, `ab.log`; 800 x 1344, wall ms, median of 7 x 100, V0..V3 in one process)

| ref | before (V0) | + fvm no-ReLU (V1) | + fvm max pool (V2) | + Lab fold (V3, shipped) | TRT | peak over resident MiB |
|---|---|---|---|---|---|---|
| dfine-n | 2.073 | 2.085 | 2.017 | 1.954 | 1.081 | ~16 -> ~16 |
| dfine-s | 3.028 | 2.928 | 2.858 | 2.792 | 1.646 | 16.3 -> 16.1 |
| rtdetrv4-s | 3.035 | 2.939 | 2.866 | 2.799 | 2.060 | 16.3 -> 16.1 |
| deim-m | 4.352 | 4.151 | 4.067 | 3.951 | 2.538 | 16.3 -> 16.9 |
| dfine-x | 8.70 | 8.36 | 8.238 | 8.236 | 5.637 | ~16 -> ~16 |

V4 (TF32 head probe) in `ab.log` is broken (~9 ms, not a valid graph run) and discarded. `ab.py`'s `agree` field
compares outputs index by index. DETR query order changes under tiny numeric changes, so that field means nothing.
Use the goldens and mAP below instead.

## Accuracy

- COCO val2017 every 10th image (500), box mAP, kernels tier (`evrun.py`, `q151.sh`, `q154.sh`, `coco.log`; old =
  `DFINE_OLD=1`, i.e. both switches off):

  | ref | old | new |
  |---|---|---|
  | dfine-s | 49.91 | 49.86 |
  | deim-m | 52.43 | 52.43 |
  | rtdetrv4-s | 51.37 | 51.32 |

  The differences are fp16 rounding: the folded weights are rounded once more, and fvm accumulates in a different
  order.
- Goldens (`q152.sh`, `q153.sh`, `golden.log`): 27/28 passed before the re-record. deim-m-coco kernels raised a
  `UserWarning`: `float()` of a `requires_grad` parameter in `Lab.fold`. Fixed with `.detach()`. After the fix, all
  28 pass and the records are re-recorded. The largest record is rtdetrv4-s p99 0.36 -> 0.58 px, against a tolerance
  of 1.0.
- CPU checks (`q152.sh`, `cpu_tests.log`): 5 failures, all pre-existing (test_contract mlx x2,
  `test_kernels_validated` isnet x2 and sam-3d-body-dinov3-h).

## Next (not done)

- fp32 head GEMMs: about 0.5 ms of dfine-s's 2.8 ms (`[300,256]x[256,256]` 22x 0.178 ms, `[8400,256]x[256,256]`
  0.104, `[8400,256]x[256,80]` 0.053). Candidate: an fp16 hi/lo weight split with fp32-out mm.
- 32 cats, 0.173 ms: `fvm_conv` can write into a channel slice (`ldy`), so the HG block outputs could go straight
  into the concat buffer.

# O48: float32 DETR heads as TF32 GEMMs (2026-12-05, Opus)

`_rtdetr_runner.Kernels.tf32_heads = True`: `_eager` runs the forward inside `_core.half.tf32_matmul()`, a
refcounted, lock-guarded scope that sets `torch.backends.cuda.matmul.allow_tf32` only during the forward. A global
`allow_tf32` would make `linux_graph_defaults` refuse CUDA graphs, which need float32 matmul precision "highest";
the scoped flag keeps graphs. It covers the float32 heads (enc_output, enc/dec score and bbox heads, query_pos_head,
pre_bbox_head, lqe) of rtdetrv2 and dfine/deim/rtdetrv4. No new binary.

Speed (`tf32.py`, `q157.sh`, `tf32.log`; 800 x 1344, wall ms, CUDA graph, two processes each):

| ref | off | on (shipped) |
|---|---|---|
| dfine-n | 1.946 | 1.857 |
| dfine-s | 2.793 | 2.544 |
| rtdetrv4-s | 2.801 | 2.550 |
| deim-m | 3.949 | 3.639 |
| dfine-x | 8.237 | 7.850 |
| rtdetrv2-s | 2.830 | 2.620 |
| rtdetrv2-m | 3.534 | 3.289 |
| rtdetrv2-x | 7.212 | 6.902 |

Peak memory is unchanged: the same buffers are used, only the GEMM precision changes.

Accuracy:
- COCO val2017 every 10th image (500 images), box mAP (`evrun.py` with `TF32_HEADS=0/1`, `coco.log`):

  | ref | off | on |
  |---|---|---|
  | dfine-s | 49.86 | 49.87 |
  | deim-m | 52.43 | 52.42 |
  | rtdetrv2-s | 49.29 | 49.30 |

- Goldens (`golden.log`): 38/38 pass without a re-record.
- CPU checks (`cpu_tests_o48.log`): 5 failures, all pre-existing (test_contract mlx x2, `test_kernels_validated`
  isnet x2, sam-3d-body-dinov3-h).
