# SAM 3.1 on the sam3 path: plan

2026-12-10. This is an investigation only; no code changed. Results are in `results/kopt_2026-12-10/sam31/`: `keys.txt` (the checkpoint diff) and `keymap.txt` (the key map test).

## Facts

- **Weights are local.** `data/gated_models/sam3.1/sam3.1_multiplex.pt` (3.5 GB) is the HF revision `daa6319` from 2026-10-10, with config, tokenizer and LICENSE. facebook/sam3.1 ships only this native checkpoint, with no transformers model file. Our sam3 family loads the transformers `model.safetensors` of facebook/sam3.
- **Upstream code.** Our pinned commit `0570b3a` already contains the SAM 3.1 release (#503, 2026-03-27): `build_sam3_multiplex_video_model` and `video_tracking_multiplex.py`. `origin/main` is 6 commits ahead, all type-check and cleanup commits.
- **Image detector (1156 native keys).** The architecture is the same as SAM 3, but almost every tensor was retrained: 1130 keys are shared and none changes shape, yet only 37 are bit-identical. The neck drops the 0.5x level `convs.3`, which our 3-level image neck does not use anyway. Its `sam2_convs` become `interactive_convs` plus `propagation_convs`, which belong to the tracker neck.
- **Key map.** Matching SAM 3's native `sam3.pt` against its `model.safetensors` by tensor value maps 1466 of the 1468 detector keys:
  - 908 keys map directly.
  - 558 come from splitting the fused `in_proj` / `qkv` tensors into thirds.
  - The 2 left over are `pos_embed` (cls token) and `text_projection` (layout), both trivial.
  - All mapped native keys exist in SAM 3.1 with equal shapes. A load-time converter from the native file into our detector therefore works without new modules.
- **Video tracker.** It is a new architecture: 457 `tracker.model.*` keys, against SAM 3's 309 `tracker.*` keys, with nothing in common.
  - It has separate interactive and propagation mask decoders, a multiplex memory encoder (16 objects per bucket) and output valid / invalid embeddings.
  - It runs in a dynamic multiplex controller: `video_tracking_multiplex.py` is 3761 lines, `multiplex_mask_decoder.py` 474 and `multiplex_utils.py` 557.
  - It is not a weight swap for our `video` (the transformers `Sam3TrackerVideoModel` port).

## Options

| Step | Work | Effort | Risk |
|---|---|---|---|
| A. `sam3.1` image variant | Native-to-ours converter (key map above), variant + card + golden from upstream `build_sam3_image_model(checkpoint=sam3.1)`, speed rows | ~1 day | Small, since the net code is unchanged. Meta claims gains for tracking / VOS, so image quality vs SAM 3 is unknown (SA-Co eval needed). `video` must refuse this variant until C exists. |
| B. Text-prompted video (detector + tracker) | Our family has no detector-driven video yet; SAM 3 has the same gap | part of C | |
| C. Multiplex tracker port | Port `VideoTrackingDynamicMultiplex` (inference only), multiplex mask decoder, tri-neck; parity vs upstream on a clip; then kernels (bucketed batch of 16 objects fits our graph buckets) | 1-2 weeks | Large. The upstream code mixes demo / training paths. Upstream parity needs the full `sam3` package env (exp 007 has one). The claimed ~7x speed-up is at 128 objects on H100 and matters little for 1-5 objects. |

## Recommendation

1. Do A only if an image eval shows SAM 3.1 beats SAM 3 on images. Otherwise it adds a 3.5 GB variant with no user benefit.
2. C is the real SAM 3.1 feature and belongs in its own release block. It is not small, so it is not implemented now.
3. The weights are gated (SAM License): no mirror. Users point `FASTFORKS_WEIGHTS_PATH` at their copy, as for SAM 3.
