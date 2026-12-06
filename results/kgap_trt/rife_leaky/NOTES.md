# RIFE IFBlock convs on hitnet_conv (LOG 195, gated)

Base be39ee248 (code uncommitted at measurement), RTX 5060 Ti, torch 2.14.1+cu130, 2026-12-06.

## Change

- `Kernels` of rife: when the card lists `hitnet_conv` (none does yet) and the dtype is float16, every 3x3 padding-1
  conv of >= 32 input channels (8 | C, K) that is followed by LeakyReLU 0.2 runs as one launch on the published
  `hitnet_conv`: conv + bias (+ the ResConv residual, beta already folded into the conv) + leaky, fp16 accumulate,
  channels-last. Before: a cudnn_hacc conv (bias fused) plus add + leaky_relu passes.
- Below 32 channels cuDNN stays (per-conv microbench `mb.py` -> `mb.log`, `mb2.log`: 16 channels 2x slower on
  hitnet_conv, 24 channels 1.05x slower). rife-4.25 / 4.26 (c4 32) fuse every ResConv; rife-4.25-lite's last block
  (24 channels) stays on cuDNN.
- No binary change, no new pins.
- Enabling in the card changes the graph `allows` key (`_measured_graphs.py` pins rife-4.25 / 4.26 / lite
  by kernel set), so it needs a graph re-pin and new golden records; left gated for the owner, as aanet (LOG 193).

## A/B whole call (`ab.py`, card patched; protocol: first call, 3 warm-ups, peak reset, median of 3 x median of 5)

| ref | input | off ms | on ms | gain | peak over resident MiB |
|---|---|---|---|---|---|
| rife-4.25 | 1080x1920 | 18.259 / 18.300 / 18.283 (on first) | 17.923 / 17.924 / 17.915 | -2.0 % | 128.6 both |
| rife-4.26 | 1080x1920 | 18.276 | 17.916 | -2.0 % | 128.6 both |
| rife-4.25-lite | 1080x1920 | 14.612 | 14.498 | -0.8 % | 128.6 both |
| rife-4.25 | 720x1280 | 7.603 | 7.414 | -2.5 % | 58.5 both |
| rife-4.26 | 720x1280 | 7.606 | 7.418 | -2.5 % | 58.5 both |
| rife-4.25-lite | 720x1280 | 6.056 | 6.001 | -0.9 % | 58.5 both |

Both run orders measured at 1080p (ONFIRST=1); same result. Rows in `ab.jsonl`. (The resident MiB of the second
model in one process includes the first one's leftovers in both orders: a script artefact, equal for off and on.)

## Exactness (not bit-equal: summation order differs, both fp16 accumulate)

- Bench input, mean |diff| vs fp32 portable: rife-4.25 off 1.44e-4, on 1.42e-4; off vs on 7.6e-5.
- GPU goldens (`q195.sh` -> `golden.log`, mean / p99, bound 0.00024 / 0.0013), kernels off -> on:
  rife-4.25-lite 0.000119 / 0.000638 -> 0.000112 / 0.000527; rife-4.25 0.000116 / 0.000606 -> 0.000111 / 0.000549;
  rife-4.26 0.000123 / 0.000602 -> 0.000114 / 0.000573. Portable unchanged.
- Tests: new GPU `test_interpolation_rife.py::test_hitnet_conv_leaky_convs_match_cudnn` (slow; every ResConv fused,
  output within 1e-3 mean of the cuDNN path); test_interpolation_rife 10 passed on GPU (also gate on, `golden.log`);
  CPU light (`cpu_tests.log`: test_interpolation_rife, test_policy, test_contract, test_docs) 2904 passed.
