# vjepa2 ViT-g kernels vs portable, 2026-12-02

RTX 5060 Ti, torch 2.14.1+cu130, fix commit ee3e815e9 (before: 8f22f9cd0). Input 224x224 (2 frames, 196 tokens), median of 3 rounds x 5 calls.
Command: `python tools/speed_check.py run --only <ref> --modes portable kernels --out results/2026-12-02_speed_vjepa2_fix.jsonl --prefix "gpulock-low timeout 900"` (floor file temporarily pointed to a copy with a vitg kernels row, since docs/data/speed.jsonl has none yet). GEMM sweep: scratchpad scripts, values below.

Cause: the profile of vitg kernels is 94 % dpt_fused GEMM (portable: 83 % cuBLAS). In acc32 mode (all four ViT GEMMs) dpt_fused used the 128x64 fp32 tile when >= 36 tiles; at 196 tokens ViT-g proj / fc2 have only 44 tiles, so the SMs were badly used: fc2 150 us vs cuBLAS 101 us. The 64x64 fp32 tile (existing cfg 6) is equal or faster in every ViT-B/L/g shape swept (196-3136 tokens) except ViT-B qkv at 196 tokens (+3.7 us). Fix (python only, no binary change): acc32 GEMMs always use cfg 6. fc2 ViT-g 196 tokens: 150 -> 113 us.

| ref | portable ms | kernels ms before | kernels ms after | MB (reserved) |
|---|---|---|---|---|
| vjepa2-vitg-fpc64-256 | 15.20 (15.58 re-run) | 16.44 | 14.20 | 1988 -> 1988 |
| vjepa2-vitl-fpc64-256 | 8.19 (8.25) | 5.13 | 5.28 | 626 -> 626 |

vitg kernels/portable: 1.10x (same-session: 15.58 / 14.20). vitl stays 1.56x (+3 % vs the earlier row, within run-to-run spread). Kernel symbols unchanged, so no golden record needed (GoldenS npz not available locally; vjepa2 gpu tests pass). Rows: results/2026-12-02_speed_vjepa2_fix.jsonl (64x256x256 inputs error in the harness: "too many values to unpack", pre-existing).
