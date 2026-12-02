# MLX fp16 vs MPS: what is still slower (2026-12-01)

Apple default: `mode="auto"` on Apple silicon runs the MLX fp16 port for every model with a validated one
(`_mlx_float16_default` in `_core/model.py`; `FASTFORKS_MLX=0` or an explicit `mode` runs PyTorch MPS). Models whose
measured route already existed keep it.

Best MLX fp16 row against best MPS row of the survey (`docs/data/speed/apple-m1-pro-*.jsonl`), more than 4 % slower:

| model | input | MLX ms | MPS ms | note |
|---|---|---|---|---|
| siglip2-so400m16-512 / -256 | 224 | 64 / 65 | 57 / 59 | GEMM at M=196 (below); same session 2026-12-02 (loaded Mac): median 65-68 vs 62-77, min 63-65 vs 60-62; peak 1102 vs 3917 MB |
| siglip2-g16-384 / -256 | 224 | 157 / 156 | 143 / 148 | same |
| matanyone | 1080x1920 | 3233 | 3091 | same session 2026-12-02: MLX 3451 / 3487 vs MPS 3535 / 3312 ms, noise-level parity |
| totalsegmentator-total-3mm | 200 | 558 | 522 | same session 2026-12-02: MLX 567 / 560 vs MPS 579 / 583 ms, parity (the survey row was noise) |
| moge-3-vitl | 994x1482 | 2543 | 2415 | same-session A/B (2 rounds, portable fp16): MLX 3002 / 3180 vs MPS 3189 / 3273 ms: MLX not slower (the 2415 row is an MPS kernels run) |
| hitnet-eth3d | 994x1482 | 144 | 136 | same-session A/B (2 rounds, fp16): MLX 150.1 / 148.1 vs MPS 147.7 / 147.3 ms: parity |
| anycalib-pinhole | 1080x1920 | 291 | 266 | same-session A/B (loaded Mac): 525 vs 519 ms: parity |
| vitpose-plus-small | 1080x1920 | 85 | 66 | survey row is noisy; same-session A/B 51 vs 53 ms (parity) |
| rtmpose-* , dwpose-* (9 rows) | 1080x1920 | 23-230 | 20-213 | old rows; same-session A/B (rtmpose-t, -t-face6, -m-hand5) is at or below MPS. A survey re-run was noisier than the old rows (Mac shared), so it was discarded |

Fixed this round (same-session): rtmw-x 118 vs 115, psmnet 1889 vs 2022, cas-gwcnet 2611 vs 2731,
c-fast-foundationstereo 2503 vs 2471.

## The torch-dependent items of the earlier exception list

Survey rows, fp16, MLX vs best MPS portable: mvsanywhere 417 vs 1034 ms, mvsplat-re10k 514 vs 1110, vggt-1b 5699 vs
6193, vggt-omega-1b-512 5875 vs 7242, marigold-depth-v1-1 2460 vs 2492, marigold-normals-lcm 1339 vs 1514, the MoGe-2
normal nets 282-1036 vs 303-1176. seedvr2-3b/7b (14.0 s / 32.4 s at 512x512) and marigold-v2-depth have no MPS row
(MPS runs out of memory), so MLX is the only Apple path there. None of these is a gap; what is left of the old
exception list is the table above.

## siglip2: a custom GEMM kernel was tried and dropped

`mx.fast.metal_kernel` with direct-from-device `simdgroup_matrix` loads (4 simdgroups, 64x64 tiles), on the
M=224, K=1152, N=4304 fp16 shape: 23.6 ms against MLX's `x @ w.T` at 0.60 ms (3.7 TFLOPs, near the M1 Pro's
fp16 matmul ceiling), and with half accumulation it was also inaccurate. A kernel that could beat MLX's own GEMM
needs threadgroup staging and double buffering; the headroom is the 10 % between MLX and MPS, so the remaining
siglip2 gap stays documented, not chased.

### siglip2 so400m16: where the 60 ms of the blocks go (2026-12-02, M1 Pro, 196 tokens, float16)

Chain of 27 blocks with random weights, one `mx.eval`: 59.9 ms (stepped), 61.4 (bounded), the real model's compiled
forward 62 (the embedding, pooling and NumPy hand-off are under 1 ms). Without attention 56.0, without the GELU 58.7.

| Idea | Result |
|---|---|
| Per-op share | attention 3.9 ms (0.14 ms a block, launch bound: the FLOPs are trivial), GELU 1.2, rest GEMMs and LayerNorm |
| Fused SDPA with the head padded 72 -> 80 | 60.2 against 59.9: the pad and slice cost what the fused kernel saves |
| Hand-written attention (split, `q @ k`, softmax, `@ v`) | 60.8, slower |
| Stepped compiled block against whole-forward compile | 59.8 against 61.4 for bounded; the model already compiles the whole forward (weights above 512 MB) |
| GEMM row granularity | `addmm` time follows 64-row tiles: M = 192 0.43 ms, M = 196 / 224 / 256 0.57 ms (fc1). Splitting 196 = 192 + 4 costs 0.60 (the 4-row tail rereads the weights, plus the concatenate), so no gain; padding to 224 no gain |
| LayerNorm affine folded into the next GEMM | not tried: the row kernel is already fused, 0.25 ms a block |

What is left is a fused small-N attention kernel (at most ~3 ms of the 5-7 ms gap) and a GELU epilogue inside the GEMM
(~1 ms, needs the custom GEMM that lost to MLX's). Neither closes the gap on its own, so siglip2 stays 10 % behind MPS.

A scalar fused attention kernel (one thread per query row and head, online softmax, q in registers, 196 x 72 x 16)
is exact (max error 2.4e-4) but 1.5 ms a call against MLX's 0.15 ms: only a `simdgroup_matrix` kernel could compete,
and the earlier GEMM attempt shows what that costs for under 3 ms. Not pursued.

### siglip2 so400m16: second round (2026-12-02, same-session alternating MLX / MPS, Mac load 12-119)

Survey peak memory (fp16): MLX 1102 MB, MPS 3917 MB (MLX fp32 1956 MB, 76.0 ms).

| Idea | Result |
|---|---|
| Independent GEMMs (every block shape, NN / NT layouts) | MLX equal or faster than MPS; layout does not matter |
| Dependent chain of 27 blocks, min ms MLX / MPS | full 63.8 / 54.6, no attention 59.0 / 52.4, GEMMs only 57.3 / 50.7, GEMMs only NT 56.8 / 53.7 |
| Conclusion | in a dependent chain MPS's GEMMs at M=196 are ~12 % faster (MLX's 64-row tiles, M=192 is ~17 % cheaper); attention adds ~2.5 ms over MPS |
| fc2 / all weights transposed (NT) | equal |
| Fused SDPA via weights padded to head 80 | 69.9 vs 67.6, slower; outputs bit-exact, so head 72 already takes the fused path |
| Bounded `async_eval` blocks instead of whole compile | 78.9, slower |
| Split token stream 192 + 4 (and 128 + 68) | 69.2 vs 63.4, slower |
| `metal_kernel` tanh-GELU (`mlx_vit.gelu_tanh`) | 0.05 ms vs 0.14 compiled precise GELU (MPS 0.03); no full-model gain (the whole-forward compile already fuses it), ~2.8 ms saved uncompiled. Landed as the shared kernel: the image_text copy was unclamped and gave NaN for x >= 11 (`fast::tanh` overflow), now clamped to +-10 (within 5e-7) |
| Steel-based custom GEMM with 32-row tiles | not tried: the earlier hand GEMM lost 40x, and the reachable gain is the ~12 % GEMM share |

Left: MLX GEMM tile selection at small M (upstream MLX), a simdgroup fused attention (~2.5 ms). MLX stays ~5-10 %
behind MPS on time with 3.6x less memory.
