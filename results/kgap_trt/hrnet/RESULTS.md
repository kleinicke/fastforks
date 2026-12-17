# hrnet-w32 kernels vs TRT: conv tile sweep at the bench batch (2026-12-05)

- Commit 583b6ec59 (dev/v0.4.1), RTX 5060 Ti 16 GB (36 SMs), torch cu130.
- Bench input 1080x1920: 16 person crops of 256x192 (one graph bucket).
- Profile (`results/kgap_trt/waft/bprof.py hrnet-w32 kernels 1080 1920`):
  - 9.53 ms, first call 0.26 s, peak over resident 81 MiB;
  - kernel sum 8.05 ms over 427 launches;
  - fused_conv 6.05 ms (118x 128x64 tiles 3.43 ms, 122x 64x64 tiles 1.99 ms, 4x 128x128 tiles 0.64 ms);
  - gconv2 0.87 ms; add-of-upsampled-branch 29x 0.37 ms; TRT 5.18 ms (table_h).
- Sweep (`results/kgap_trt/fvm_tiles/sweep.py hrnet-w32 1080 1920`, sweep_1080.log): every unique conv_fused call is
  timed with every tile config.
  - Rule: 6619 us. Per-shape oracle: 6497 us (-1.8 %). All configs are bit-exact.
  - Small-M configs are partly host-bound in the sweep (~18 us floor).

## Finding

- The tile rule is not the gap: even a per-shape oracle saves only 1.8 %. No code changed.
- The gap to TRT is the conv kernel itself:
  - The 32-channel branch's 3x3 residual convs (`[16,32,64,48]`, 32 calls) run at ~43 us each, 21 TFLOP/s, about 2x their memory bound.
  - Every tile config is within 2 % of the others.
  - The branch 3/4 convs (M = 768..3072) fill less than one wave of 64x64 tiles and are latency-bound at ~16-20 us each.
- A faster path would need:
  - a new small-K / small-M conv kernel (a gated binary: owner decision), or
  - split-K (changes the summation order: not bit-exact).
- The 29 broadcast adds (`add_upsampled`, 0.37 ms) plus the ReLU clamps (0.06 ms) could fold into one add+upsample+ReLU
  kernel, at most -0.4 ms (~4 %). This also needs a new kernel. Not done.
