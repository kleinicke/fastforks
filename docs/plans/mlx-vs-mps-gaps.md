# MLX fp16 vs MPS: what is still slower (2026-12-01)

Apple default: `mode="auto"` on Apple silicon runs the MLX fp16 port for every model with a validated one
(`_mlx_float16_default` in `_core/model.py`; `FASTFORKS_MLX=0` or an explicit `mode` runs PyTorch MPS). Models whose
measured route already existed keep it.

Best MLX fp16 row against best MPS row of the survey (`docs/data/speed/apple-m1-pro-*.jsonl`), more than 4 % slower:

| model | input | MLX ms | MPS ms | note |
|---|---|---|---|---|
| siglip2-so400m16-512 / -256 | 224 | 64 / 65 | 57 / 59 | GEMM at M=196; padding, transposed layouts did not help |
| siglip2-g16-384 / -256 | 224 | 157 / 156 | 143 / 148 | same |
| matanyone | 1080x1920 | 3233 | 3091 | |
| totalsegmentator-total-3mm | 200 | 558 | 522 | |
| moge-3-vitl | 994x1482 | 2543 | 2415 | |
| hitnet-eth3d | 994x1482 | 144 | 136 | needs a quiet-Mac re-survey |
| anycalib-pinhole | 1080x1920 | 291 | 266 | |
| vitpose-plus-small | 1080x1920 | 85 | 66 | survey row is noisy; same-session A/B 51 vs 53 ms (parity) |
| rtmpose-* , dwpose-* (9 rows) | 1080x1920 | 23-230 | 20-213 | old rows; same-session A/B (rtmpose-t, -t-face6, -m-hand5) is at or below MPS. A survey re-run was noisier than the old rows (Mac shared), so it was discarded |

Fixed this round (same-session): rtmw-x 118 vs 115, psmnet 1889 vs 2022, cas-gwcnet 2611 vs 2731,
c-fast-foundationstereo 2503 vs 2471.
