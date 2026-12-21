# dev/v0.4.2: what is shipped

State of the `dev/v0.4.2` branch on 2026-12-09, measured on an RTX 5060 Ti 16 GB with torch 2.14.1+cu130 and fp16. Each item has its own entry in [dev_log.md](dev_log.md), and its rows are in `docs/data/speed.jsonl`. Speed is the median of 3 rounds x 5 calls after warm-up. Memory is peak reserved unless it says alloc.

## Kernels

| Change | Result |
|---|---|
| Fused Swin MLP kernel (LayerNorm, fc1, GELU, fc2, residual in one kernel) | SwinIR / Swin2SR -16..-19 %, HAT -9..-11 %, DRCT -5 %, reserved up to -34 % |
| One cuDNN fp16-accumulate conv override (25 files) | Behaviour unchanged |
| Bias fused into route_convs | GeoCalib 30.6 -> 29.0 ms |
| ViT classifiers use cuBLAS token GEMMs in CUDA graph replays | deit / vit_base 1.72 -> 1.47 ms, swin_base -6 % |
| Grounding DINO bi-attention as two SDPA calls (4 families) | -8..-10 %, alloc -100..-490 MB, llmdet-large 343 -> 308 ms |
| MoGe / LingBot uv tables built per call | Peak 710 -> 495 MiB |
| Metric3D decode drops dead intermediates | -140 MiB |
| OCR pinned device-to-host reads | 0.2-1.9 % |

## Auto mode, loads, first call

| Change | Result |
|---|---|
| `mode="auto"` fixed-size cells re-measured | 17 models leave the portable list. dfine/deim/rtdetrv4 kernels are 1.28-1.41x faster, segformer-b0 1.13-7.4x. |
| CUDA context created next to the torch import | Cold loads 0.12-0.21 s shorter |
| YOLOX / RTMDet load without the fp32 network copy | Reserved -12..-106 MB (yolox-m 228 -> 176), load up to -0.76 s |
| RTMPose / RTMW / DWPose / RTMO, same fix | Reserved up to -78 MB (rtmw-x-384 614 -> 536), load up to -0.57 s |
| Profile flag for unadmitted graph pins | speed_check marks rows measured off the pins' host runtime |
| speed_check skips video `FxHxW` rows | V-JEPA 2 64-frame rows were being timed as one image |

## Memory, dedup, fold

- **Memory outliers re-measured.** Marigold V2 kernels equal portable (792 MB). clipseg and mobile-sam carry their admitted graph pools.
- **Stale floor rows.** 40 rows were redone in this pass and the VDA clip rows replaced; lvface kernels are 2.5-4.8x faster than their old rows. The memory increases are documented: most come from the old rows' harness, mlsd +16 MB is the allocator layout since 0.4.0.
- **`FASTFORKS_ARENA=1`.** Its lower reserved memory comes from running without the graph pins, and that is also why it is 1.13-2x slower. It stays off and experimental.
- **Code dedup.** IGEV kernels blocks (~1160 lines), SAM prompt nets (~620 lines), stereo tail and RAFT ops, cross-family near-duplicates, per-family copies (-330 lines). The bits are identical, the goldens pass, and speed is unchanged.
- **Lint.** Zero ruff errors outside the BN-fold files.
- **Pre-folded fp16 weight files (BN folded into the stored conv).** Tensors are bit-identical to the unfolded file in both modes. hgnetv2 -50 %, dfine -27..-42 %, efficientvit_b2 -50 %, efficientformer -27..-32 %. The 9 hosted copies go from 845 to 695 MB, and repvit / shvit add 13 new files.

## Open user decisions

1. **Graph defaults.** Admit the CUDA graph pins on default host settings. OMP and the thread count do not change the speed-up or the bits; only the allocator matters, for memory. The proposal, with its diff, numbers and risks, is on branch `dev/v0.4.2-graph-defaults` (`graphhost/proposal.txt`).
2. **HF upload of 30 fp16 files** (17 refolded + 13 repvit / shvit, 2.2 GB). They are staged on the HDD with licence notes; the card wiring is on `dev/v0.4.2-fold-upload`. Nothing is uploaded.
3. **vitmatte-s autocast copy.** It stores fp16 conv / linear weights and matches outputs exactly on the golden input in both modes (103 -> 52 MB), but the tensors the runner holds are not bit-identical. Should such copies be served as `fp16`?
4. **91 ruff errors on dev/v0.4.1** (`results/kopt_2026-12-09/lint/v041_ruff.txt`): fix them there or leave them to the next squash.

The new kernel binaries are local only: `swin_mlp` and the wider Swin MLP widths. They need an upload at release.
