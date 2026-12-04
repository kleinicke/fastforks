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
