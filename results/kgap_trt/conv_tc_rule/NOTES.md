# conv_tc routing: 48-channel gconv2 tiles -> CUTLASS conv (O37, opus-a3abd159, 2026-12-04)

Change (shared, all CNN families): `ops.conv_tc` / `conv_tc_into` send a small-C KxK conv to `conv_fused` (CUTLASS)
instead of `gconv2` when K % 32 != 0, K > 16 and output pixels x C >= 2^19 (`ops._tc_narrow`, `TC_NARROW_MAX_WORK`).
Why: gconv2 picks its N tile from K; K = 48/80/... falls to 16-wide tiles, so each CTA column re-reads the A tile
(3x for K = 48). Profile of hrnet-w48 at 1080p (gap_scan2/prof.log): `gconv2<1,2,3>` 42 calls, 3.06 ms of 13.57 ms GPU.

Micro (micro.log, RTX 5060 Ti): 48->48 3x3 540x960: gconv2 1034 us vs CUTLASS 618 us; 32->48 s2: 269 vs 132 us;
tiny shapes (4x64) gconv2 wins (~14 vs 18 us); K = 16/32/64 always gconv2. Max diff ~0.01 (fp16).

End to end (ab.log / q109.sh, kernels mode, bs 1, median of 30, A B A B in one process, commit 283754712+wt):

| ref | input | before ms | after ms | peak MB | rerouted convs |
|---|---|---|---|---|---|
| hrnet-w48 | 1080x1920 | 14.15 / 14.24 | 13.19 / 13.20 | 80 = 80 | 1440 |
| hrnet-w48-384 | 1080x1920 | 30.75 / 30.88 | 28.10 / 28.22 | 180 = 180 | 1440 |
| rtmpose-t | 1080x1920 | 2.85 / 2.84 | 2.85 / 2.83 | 48 = 48 | 36 |
| dwpose-t | 1080x1920 | 2.82 / 2.83 | 2.83 / 2.82 | 48 = 48 | 36 |
| hrnet-w32, yolox-tiny, rtmdet-tiny, rtmo-t, hrnet-w48-fcn | - | unchanged | unchanged | = | 0 |

(rerouted counts include warm-up/graph capture calls.) GPU goldens pass for hrnet-w48*, rtmpose-t*, dwpose-t, rtmo-t in
portable + kernels (golden.log); CPU test_optimize + test_policy pass (cpu_tests.log); unit test
`tests/test_optimize.py::test_conv_tc_routes_narrow_tiles_to_cutlass`. No new binary. TRT not re-measured (unchanged).
