# metric3d-vit-large kernels: contiguous GRU gate context + cuDNN conv+bias plans (2026-12-04, opus-a3abd159)

RTX 5060 Ti (sm_120), torch 2.14.1+cu130. A/Bs ran in one process, base/new twice, under capped gpulock-low units,
on commit 9d337ab74 plus the working tree (`change.diff`). Times are eager ms, median of 7 x 5 calls.

## 1. Joint gate context (`_gate_context`, `_gru_joint_context`): bit-equal

Upstream splits the zqr context conv into three strided channel slices. Every GRU call then adds
`gates[:, :hc] + cz` and `gates[:, hc:] + cr` with non-vectorized strided kernels: 328 adds, 7.1 ms in
`prof_1204/prof.log`. The context is now made contiguous once, before the loop. The GRU adds it in place
(`add_(czr).sigmoid_()`, `add_(cq).tanh_()`).

`ab.py` / `ab.log`:

| input | base ms | new ms | outputs |
|---|---|---|---|
| 994x1482 | 109.73 / 110.36 | 108.88 / 109.31 | bit-equal |
| 518x770 | 109.69 / 110.03 | 108.89 / 108.96 | bit-equal |

Peak alloc and reserved are within +-30 MB.

## 2. `fuse_bias=True` on the 65 routed decoder convs: not bit-equal, golden passes

`ops_add.log` shows that the separate broadcast `add_(bias)` after each cudnn_hacc conv moves about 1.9 GB per call.

`ab_bias.py` / `ab_bias.log`, with change 1 in both variants:

| input | base ms | new ms |
|---|---|---|
| 994x1482 | 108.68 / 109.29 | 107.33 / 107.51 |
| 518x770 | 108.69 / 109.09 | 107.28 / 107.46 |

The outputs differ by fp16 rounding.

## Tests

`tests.log` and `tests_bias.log` both pass:
- `tests/test_depth_models.py::test_metric3d_joint_gate_context_matches_convgru[joint|fallback]`, which is new;
- `test_metric3d_merged_gate_convs_share_weights`;
- `test_golden.py::test_gpu[metric3d-vit-large@1-kernels]`.

`tests.log` also passes the `@1-portable` golden.

## 3. `_iteration`: one decoder step without the update block's re-pools (not bit-equal, golden passes)

On commit 8d2f0654c plus `change_iter.diff`. `_decode` calls `BasicMultiUpdateBlock` three times per step
(iter32 / iter16 / iter08). Each call re-pools and re-interpolates its neighbours, and `interp` round-trips through
float32. `_iteration` runs the same GRU sequence and keeps two things:
- `pool2x(net[1])` is reused for the two leading gru32 calls, since net[1] does not change between them;
- `interp(pool2x(net[0]))` is reused for both gru16 calls, since net[0] does not change between them.

The resample runs in the input dtype (`_resample`). `resample_eq.py` / `resample_eq.log` show it is bit-equal for
NCHW inputs, but the channels-last fp16 kernel differs by 1 fp16 ulp on about 0.01 % of values. The mask head only
runs on the last step, as before.

`ab_iter.py` / `ab_iter.log`, with changes 1 and 2 in both variants:

| input | base ms | new ms | peak alloc / reserved |
|---|---|---|---|
| 994x1482 | 107.0 / 107.5 | 105.36 / 105.73 | within +-30 MB |
| 518x770 | 106.83 / 107.25 | 105.14 / 105.27 | within +-30 MB |

`tests_iter.log` passes:
- the new CPU fp32 bit-exact test against the three update-block calls,
  `test_metric3d_iteration_matches_update_block_calls[False|True]`;
- all other metric3d unit tests;
- `test_golden.py::test_gpu[metric3d-vit-large@1-kernels]`.
