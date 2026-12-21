# flowseek-t Depth Anything V2 ViT-S: SDPA in both modes; FastViT in kernels, gated (LOG 198)

Base df1ecdd98 (code uncommitted at measurement), RTX 5060 Ti, torch 2.14.1+cu130, 2026-12-06.

## Why

The profile `../flowseek_next/prof_1080.log` (1080p kernels, LOG 196 + 197 gates on; 146.6 ms) showed the ViT's
eager attention at about 12 ms: softmax [2, 6, 1370, 1370] 4.35 ms, its fp32 copy 3.87 ms, two bmm 3.7 ms.

## Change

- `Portable` (and through it `Kernels`): `sdpa_attention(net.dav2)`. Every DINOv2 `Attention` runs the fused
  `scaled_dot_product_attention` with upstream's maths, as waft and defom already do. This is plain PyTorch, so it is
  upstream-friendly and needs no card change. The state dict is unchanged.
- `Kernels`, gated: when the card lists `fastbb`, the ViT runs as `use_fast_vit(..., fused=dpt_fused)`. This is the
  fp16 ViT used by monster and bridgedepth: flash attention "hh", fp16-accumulate GEMMs and dpt_fused epilogues. No
  card lists it yet. Enabling it means adding `fastbb` to `[modes.kernels]` and re-recording the golden
  `[validated]` builds; that is left to the owner, as for LOG 196 and 197.
- Rejected: `fold_layer_scale` on top. It gave no gain (SDPA 135.39 -> 135.36 ms; FastViT 133.79 -> 133.95 ms).

## A/B whole call (`ab.py`)

- Protocol: first call, 3 warm-ups, peak reset, median of 3 x median of 5.
- Rows are in `ab.jsonl`; the before/after log is `ab_ba.log`.
- Before is a worktree of df1ecdd98 (`SRC=`). Every kernels row has the LOG 196 + 197 gates on.

| mode, input | before ms | SDPA ms | + fastbb (gated) ms | peak over resident MiB |
|---|---|---|---|---|
| kernels 1080x1920 | 146.368 | 135.611 (-7.3 %) | 133.946 (-8.5 %) | 634.3 / 633.4 / 603.9 |
| kernels 720x1280 | 74.476 | 63.733 (-14.4 %) | 61.876 (-16.9 %) | 299.6 / 300.5 / 269.3 |
| portable fp16 1080x1920 | 405.024 | 393.951 (-2.7 %) | | 5837.4 / 5836.7 |

- **Peak memory:** unchanged by SDPA. The fastbb rows ran as the second model in their process, and the
  second model always shows about 30 MiB less peak (the same script artefact as LOG 196 / 197).
- **Variant scan at 1080p** (one process, gates on; `ab.jsonl`). `fold` = LayerScale folded:

  | variant | ms |
  |---|---|
  | base | 146.18 |
  | sdpa | 135.47 |
  | FastViT hh | 133.95 |
  | FastViT fh | 134.17 |
  | FastViT hh + fused | 133.75 (taken) |
  | FastViT fh + fused | 134.00 |
  | sdpa + fold | 135.36 |
  | FastViT hh + fused + fold | 133.95 |

- **Accuracy:** mean |error| against fp32 portable on the 1080p bench input, in px:

  | path | error |
  |---|---|
  | before | 0.00402 |
  | SDPA | 0.00396 |
  | FastViT | 0.00388 |

## Exactness

- **GPU goldens** (`q198.sh`, `q198b.sh` -> `golden.log`): mean / p99 in px, bound 0.0077 / 0.041. All pass.

  | ref | kernels before, card path (LOG 196 notes) | kernels SDPA | + fastbb | all gates | portable SDPA |
  |---|---|---|---|---|---|
  | flowseek-t | 0.0069142 / 0.040236 | 0.0071346 / 0.040329 | 0.0068438 / 0.038573 | 0.0068084 / 0.037992 | 0.0048715 / 0.026031 |
  | flowseek-t-things | 0.0044016 / 0.019672 | 0.0044701 / 0.020845 | 0.0045731 / 0.020773 | 0.0045729 / 0.020409 | 0.0042078 / 0.016207 |
  | flowseek-t-things-notartan | 0.0030843 / 0.013977 | 0.0029931 / 0.013324 | 0.0029858 / 0.013478 | 0.002982 / 0.01371 | 0.0022 / 0.010282 |

  The card-path p99 of flowseek-t is close to its bound (0.0403 of 0.041); it was 0.0402 before. The fastbb path
  moves it down to 0.0386.
- **CPU fp32 portable golden** (flowseek-t-things-notartan, atol 0.001): pass. The other two refs skip on the CPU.
- **Tests:**
  - New GPU test `test_flow_flowseek::test_fastbb_runs_depth_anything_on_fast_vit` (slow): with the card patched to
    list `fastbb`, the ViT's `get_intermediate_layers` is FastViT's, and the max |diff| is < 1 % of the mean |flow|.
  - test_flow_flowseek with SEGON=fastbb: 7 passed on GPU.
  - CPU light (test_flow_flowseek, policy, contract, docs): 2898 passed, 68 skipped.
