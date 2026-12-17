# ema-vfi kernels gap: profile, copy sources, rejected swap-free attention (2026-12-04, opus-a3abd159)

RTX 5060 Ti, torch 2.14.1+cu130, kernels mode, 1080x1920 bench pair, capped units under gpulock-low.

- `prof.py` / `prof.log` (commit 27a168ef5): kernel time with the CUDA graph off.
  ema-vfi takes 131.45 ms GPU over 484 launches; direct_copy alone is 17.6 ms in 144 calls.
  ema-vfi-small takes 49.17 ms over 332 launches.
  TRT rows are 124.12 / 43.67 ms.
- `copies.py` / `copies.log`: where the copies come from.
  ema-vfi moves 5311 MB in 116 copies; ema-vfi-small moves 2535 MB in 72.
  The largest sources:
  - the decoder `cat((y, skip))`, model.py:285;
  - the `[v, cor]` pack;
  - window_partition / window_reverse;
  - the batch swap `cat((xn[half:], xn[:half]))`;
  - the ema_warp stack pack.
- `ab_swap.py` / `ab_swap.log` (commit e1253b447): `kv` on the unswapped tokens. The swap moves into two
  half-batch `q @ k^T` products and the `[v, cor]` pack. Outputs are bit-equal.
  - ema-vfi: 131.4 / 131.8 -> 131.0 / 131.1 ms eager.
  - ema-vfi-small: 49.24 -> 49.17 ms.
  - Peak reserved rises by 120-140 MB.
  - **Rejected** (the gain is within noise, peak is higher); the code was not committed.
- What remains is the decoder cat and the warp pack. Both need a kernel that writes into a channel slice,
  i.e. a new `sr_ops` / `ema_warp` symbol, which needs a release rebuild. Not done.
- `ab_pack.py` / `ab_pack.log` (q79.sh, commit 42cc0bccf, 2026-12-04; v1 run in `ab_pack_v1.log`): the U-Net
  on packed NHWC buffers. `cudnn_hacc.conv_into` writes into channel slices, and `ema_warp._sample` writes into the
  feature slice. Eager, 1080x1920, two passes each, median ms; outputs bit-equal to base:

  | variant | ema-vfi-small | ema-vfi | peak reserved |
  |---|---|---|---|
  | base | 49.15 / 49.22 | 131.35 / 131.61 | |
  | packed (`[x, s, f]` per scale, down reads `[s, f]`) | 51.38 / 51.42 | 135.54 / 135.66 | +216 / +408 MB |
  | skip-out (conv2 writes the skip into `[x, s]`) | 49.11 / 49.14 | 131.60 / 131.62 | +176 / +48 MB |

  - Packed is slower: cuDNN inserts `nhwcSliceCKernel` copies for strided input slices (3.2 / 6.5 ms).
  - Skip-out is within noise.
  - **Rejected** both; not committed.
- **O25, kept** (`ab_win.py` / `ab_win.log` q80.sh, `bench_graph.py` / `bench_graph.log` q81.sh, base 42cc0bccf,
  2026-12-04): the MotionFormer blocks move tokens into and out of the windows with one `index_select` each
  (`_window_index`: pad + roll + `window_partition`, and `window_reverse` + roll + crop, as gathers over the flat
  pixels; the pad tokens are zeroed with `index_fill_`). That is one copy each way instead of three. Only CUDA
  inference takes this path; tracing, compile and CPU keep the upstream ops. Outputs are bit-equal (max diff 0).
  Default load, 1080x1920, A B A B, median ms:

  | ref | base | gathers | peak alloc / reserved |
  |---|---|---|---|
  | ema-vfi-small | 49.22 / 49.25 | 48.50 / 48.54 | +25 / +24 MB |
  | ema-vfi | 131.45 / 131.57 | 127.92 / 127.92 | +27 / +26 MB |

  - `x[:, idx]` advanced indexing is slower than `index_select`: 129.2 ms.
  - The down blocks writing into the next stack buffer save nothing (131.6 ms), so that was not kept.
  - `tests_gather.log`:
    - the new `test_window_gathers_match_partition` (5 shapes and shifts, CPU) and the ema-vfi tests pass;
    - the ema-vfi GPU tests pass;
    - the 8 goldens (4 refs, kernels and portable) pass without re-recording, since no kernel library changed.
