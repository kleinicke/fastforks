# Official floor rows with the floor's own inputs (2026-12-07)

Code: 067d34acd + `tools/speed_check.py` change (this commit); RTX 5060 Ti 16 GB, torch 2.14.1+cu130, 2026-12-07.
Command: `OUT=results/kgap_trt/official/t1a.jsonl results/kgap_trt/official/run_t1.sh sam-3d-body-dinov3-h edgetam monster-plusplus-mix-all rt-monster-plusplus-mix-all` (`tools/speed_check.py run --sides lib --force --modes kernels`, one gpulock-low per ref, cpuslot --gpu unit). Raw rows `official/t1a.jsonl`, exported rows `official/t1_floor_in.jsonl`, appended to docs/data/speed.jsonl.

Cause of the earlier gaps: `jobs()` took the scene of the oldest real-scene floor row, not of the latest floor row, and had no loader for file inputs. Now `jobs()` uses the latest row's scene; `FILES` loads camera.png (+ golden box) and truck.jpg (uint8, 1200x1800) exactly as `results/sam3d/bench.py` / the old edgetam row.

| ref | input | old floor ms / MB | new ms / MB | noise |
|---|---|---|---|---|
| sam-3d-body-dinov3-h | camera.png 512x512 + golden box | 162.83 / 2836 | 163.09 / 2194 | 0.2 % |
| edgetam | truck.jpg 1200x1800 | 7.01 / 142 | 6.815 / 191 | 0.18 % |
| monster-plusplus-mix-all | synthetic 375x1242 | 187.74 / 1331 | 181.96 / 1121 | 0.51 % |
| rt-monster-plusplus-mix-all | synthetic 375x1242 | 25.286 / 341 | 25.427 / 341 | 0.25 % |

The 390.8 ms "floor" for sam-3d-body was the earlier tool run on synthetic input; the real floor row (camera.png) is 162.83 ms and is reproduced (163.09). rt-monster noise is 0.25 % at the first repeat (was 2.7 %), no repeat needed. edgetam peak memory is 191 vs 142 MB: the old row's memory protocol is not recorded; speed matches within 3 %.
