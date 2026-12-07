# retinaface-mobilenet0.25 1080x1920 kernels gap (2026-12-07, analysis, no change)

Command: `results/kgap_trt/rf_gap/q0.sh` (prof.py: wall of the full call / runner / decode / select with and
without the small-shape CUDA graph, then an eager kernel census). Rows: `prof.log`. GPU RTX 5060 Ti.

- Kernels wall 1.90 ms with the graph (TRT row 0.99 ms). Eager GPU time 1.487 ms in 161 launches.
- Census (eager): fvm fused_conv 14x 0.361 ms, stem_c8_k 2x 0.162, dwconv2_k 13x 0.156, leaky_relu 38x 0.143,
  input_nhwc8_k 0.129, fp32 add 4x 0.117 (mostly the input mean add), fused_conv 64x128 8x 0.084, upsample nearest
  0.066, aminmax (API range check, shared by all families) 0.064, gconv2 0.056.
- The largest avoidable part is the 38 separate LeakyReLU(0.1) launches: the fvm conv epilogues implement only slope
  0.01 (`cnn_kernels._LEAKY_SLOPE`), so folding them needs a rebuild of fvm_r3 / fvm_conv (published, off-limits).
- Folding the input mean into the stem conv is not bit-identical (zero border padding sees the shifted input).
Verdict: no change without an owner decision on a published-lib rebuild.
