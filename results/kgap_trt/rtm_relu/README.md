# O26: rt-monster-plusplus kernels, ReLUs in the conv / InstanceNorm epilogues, encoder cats written in place

Base commit e40422890 (+ this change), RTX 5060 Ti (sm_120), torch 2.14.1+cu130, 2026-12-04, unit ff-q83 (q83.sh).

## Change (`kernels/inference.py`, kernels mode only)
- ops.log (q82.sh): 95 standalone relu / relu_ passes per call at 994x1482, 1173 MB moved (profile: 1.37 ms).
- `Sequential(.., conv | InstanceNorm, ReLU)` (stems, feat_transfer, spx_4, mask_feat_*): the ReLU joins the
  conv epilogue (`conv_ep(act=relu)`, CUTLASS or `affine_act8`) or `cnn_kernels.instance_norm(act=relu)`; its slot
  becomes Identity (21 slots).
- `DispHead`, `BasicMotionEncoder`, `BasicMotionEncoder_mix2`: relu in every conv epilogue; the convs write their
  slices of the cat buffers (`conv_ep_into`), the disparity is copied into its channel after the conv (the padded
  output channel lands there). The lookup + flaw cat is one channels-last fp16 buffer.
- `prepare_part(part, device, fuse_relu=True)` factored out of `prepare_kernels` (`fuse_relu=False`: the old path).
- Exact: ReLU commutes with the fp16 rounding. Shared depth_anything_v2 code untouched (its 5 relus stay).

## A/B (ab.py / ab.log: two models in one process, eager, median of 7 x 5 calls, base / new twice)
| input | base ms | new ms | peak alloc above models | output |
|---|---|---|---|---|
| 994x1482 | 52.58 / 52.77 | **50.27 / 50.33** | 745 -> 745 MB | bit-equal |
| 1080x1920 | 79.41 / 79.35 | **76.03 / 76.03** | 1055 -> 1055 MB | bit-equal |

TRT 994x1482: 44.1 ms.

## Tests
- `tests/test_rt_monster_relu_fusion.py` (new, gpu + slow): disp head, both motion encoders, conv+IN+ReLU, conv+ReLU,
  batch 1 / 2, `torch.equal` vs `fuse_relu=False`: 10 passed; with test_monster_gru_cl / test_stereo_monster_gwc
  16 passed (tests_gpu.log).
- Goldens rt-monster-plusplus-mix-all@1 kernels + portable PASSED (golden.log; Python only, no re-record).
