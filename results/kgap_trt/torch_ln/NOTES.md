# fp16 LayerNorm in one read, bit-equal to `F.layer_norm`: `torch_ln` (gated off, 2026-12-06)

RTX 5060 Ti 16 GB, torch 2.14.1+cu130, capped `gpulock-low` units, base HEAD 85b12b4fd. New binary
`torch_ln@14774effda82` (`tools/build_kernels.py torch_ln --cuda-home <pip nvidia/cu13, nvcc 13.0.88>`,
sm_80/86/89/90/100/120 + compute_80, 1 MB a target). Not published: no card lists it (see "General gate" below;
the first version had a `fast.TORCH_LN` flag), so nothing changes until it is uploaded.

What: PyTorch's vectorized fp16 LayerNorm runs one 128-thread block a row, reads the row twice and divides in every
Welford step (IEEE `1/count`: 29 MUFU.RCP + 24 slow-path CALLs in SASS); [5184, 1024] takes 37 us, 3.4x a copy. Here
one warp does a row: lane l plays PyTorch's threads l + 32 j (j < 4) with their Welford states side by side (same fold
order, same shuffle tree, same cross-warp merge, so the same bits), keeps the row in registers (one read) and, for
C % 128 == 0, has every count as a compile-time constant (all divisions fold; 1 RCP left). Other C % 4 == 0 up to 4096
run a variant with run-time counts. `torch_ln.norm` falls back to `F.layer_norm` for anything else (fp32, odd C,
unaligned, no affine).

Kernel alone (`ln_probe.py`, `ln_probe.txt`; CUDA events median of 3 x 200 calls, "graph" = 50 calls in one CUDA graph
= GPU time without the Python launch cost). Bit-equality sweep: C = 4..296 step 4 and 384..4096, 3 magnitudes, eps
1e-5 / 1e-6, 0 mismatches.

| rows x C | torch us | torch_ln us (graph) | copy us (graph) |
|---|---:|---:|---:|
| 5184 x 1024 | 37.7 | 12.1 | 10.9 |
| 5184 x 256 | 21.4 | 4.6 | 3.2 |
| 4096 x 768 | 26.6 | 8.5 | 6.9 |
| 16384 x 384 | 74.5 | 18.0 | 13.4 |
| 1369 x 1024 | 11.1 | 4.9 | 4.7 |
| 4096 x 1280 | 32.4 | 12.5 | 11.1 |
| 2048 x 1536 | 17.8 | 9.2 | 6.9 |
| 65536 x 256 | 292.9 | 173.4 | 173.0 |

sam3 1024 kernels whole call (`../sam3_gemm/ab.py`, rows `../sam3_gemm/ab.jsonl`, tags `ln_*`; first call, 3 warm-ups,
peak over resident, median of 3 rounds x median of 5; gate set by `TORCH_LN=1`): the trunk's 65 LayerNorms plus every
`nn.LayerNorm` of the heads (then `fast.layer_norm_forward`, now `torch_ln.patch`; fp32 and non-contiguous ones fall back).

| gate | ms (runs) | peak over resident MiB | raw 200-query scores / boxes / mask logits vs gate off |
|---|---|---:|---|
| off | 98.01, 98.17, 98.17 | 226.5 | - |
| on, trunk only | 96.75, 96.74 | 226.5 | 0 / 0 / 0 |
| on, trunk + heads | 96.35, 96.46, 96.57 | 226.5 | 0 / 0 / 0 |

-1.6 ms (-1.7 %), outputs bit-identical, so the goldens stay as recorded. First call 0.27 s either way. Tests:
`tests/test_torch_ln.py` (bit-equal at 9 widths incl. run-time-count ones, fallbacks).

## General gate (2026-12-06, LOG 177)

The gate is now the card: a family whose `[modes.kernels] kernels` lists `torch_ln` gets it (no module flag).
`_core.model._build` then runs `torch_ln.patch(runner)`, which overrides every plain last-dim `nn.LayerNorm` reachable
from the runner (modules, dicts, lists, tuples, attributes of fastforks objects; subclasses and already overridden
modules keep theirs) with `torch_ln.norm` (fallback to `F.layer_norm` for fp32 / odd C / no affine, same bits either
way). Runners with their own LayerNorm calls pick `torch_ln.norm` vs `torch_ln.reference` from the same card test:
the sam3 trunk (`FastEncoder(fast_ln=...)`) and the vitmatte backbone (`Kernels.ln`). No card lists it yet.

Where PyTorch's LayerNorm still runs in kernels mode (`lnscan.py`, rows `lnscan.jsonl`, 2 profiled calls, PyTorch LN
GPU ms / whole call GPU ms): vitmatte-b 1080p 1.9 / 83, moge-2-vitl 1.6 / 70, mapanything 7.0 / 339, dinov2-vitg14
1078x1918 11.5 / 713, c-radio-v3-g 7.4 / 502, vggt-1b 9.3 / 416, pi3 13.7 / 510, depth-pro 11.2 / 279,
foundationstereo-vit-s 11.6 / 1104, mm-grounding-dino-large 11.5 / 344. Not covered: sapiens2 (RMS norm), tapnext
(fp32 LN); swinir / hat / dat / swin2sr / drct already use their own norms. `ln_shapes.py` per shape (CUDA graph of
20): C = 1024 rows that do not fit L2 run at copy speed in PyTorch too (depth-pro 20195 x 1024: 216 vs 215 us), so
the gain is in small / medium C (grounding-dino Swin C = 192-768: 10.77 -> 5.88 ms a call, copy 5.68).

Whole call A/B (`family_ab.py`, rows `family_ab.jsonl`: as shipped / `torch_ln.patch(runner)` + the runner's `ln` /
as shipped again, one process, bench input; first call, 3 warm-ups, peak over resident, median of 3 rounds x median
of 5; sam3 via `../sam3_gemm/ab.py TORCH_LN=1`, the card monkeypatched to list `torch_ln`, rows `sam3_ab.jsonl`).
Peak over resident drifts up ~8-30 MiB a phase in both directions of the A/B (before2 > patched), so peak is
unchanged within that drift; the LayerNorm output has the input's size either way.

| ref (input) | LN modules / calls | before ms | torch_ln ms | before2 ms | gain | outputs |
|---|---|---:|---:|---:|---:|---|
| mm-grounding-dino-large (800x1344) | 144 / 124 | 342.72 | 338.17 | 343.46 | -1.4 % | bit-identical |
| pi3 (336x518) | 223 / 151 | 512.27 | 507.67 | 513.60 | -0.9 % | bit-identical |
| vggt-1b (336x518) | 254 / 145 | 416.22 | 412.73 | 417.12 | -0.8 % | bit-identical |
| vitmatte-b (1080x1920) | 24 / 36 (`Kernels.ln`) | 82.82 | 81.94 | 83.00 | -1.1 % | bit-identical |
| vitmatte-s (1080x1920) | 24 / 36 | 50.04 | 49.18 | 50.12 | -1.7 % | bit-identical |
| moge-2-vitl-normal (994x1482) | 49 / 52 | 72.34 | 71.82 | 72.85 | -0.7 % | bit-identical |
| sam3 (1024, separate loads) | trunk + heads | 98.63 | 96.79 | - | -1.9 % | bit-identical (raw 200 queries) |

Earlier `family_probe.py` (process-wide `F.layer_norm` patch, rows `family_probe.jsonl`): mapanything, depth-pro and
dinov2-vitg14 show no whole-call gain beyond noise (their LN rows are large C = 1024 / 1536 tensors).

To enable (with the next kernel upload, user decides): add `torch_ln` to the family card's `[modes.kernels] kernels`
and `torch_ln@<id>:sm_120` to its graph pins (the graph key includes the libraries). Outputs are bit-identical, so the
goldens stay. Candidates by gain: sam3, vitmatte-b/s, mm-grounding-dino(-large), pi3, vggt-1b, moge-2.
