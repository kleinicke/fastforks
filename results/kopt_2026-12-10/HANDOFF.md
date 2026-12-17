# SAM 3.1 hand-off (2026-12-10, wt-v042k, dev/v0.4.2)

## Done and verified (stage 1: image variant, commit ce80ac3c1, on origin/dev/v0.4.2 after fold 29a344bd4)
- `sam3.1` variant on the sam3 path. The native checkpoint is read by `src/fastforks/promptable_segmentation/models/sam3/native.py` (`detector_state`, `hf_name`, `is_native`). Weights come from `data/gated_models/sam3.1`, which is local and gated; there is no HF upload and no new kernel binary.
- The card carries the licence and gated note. Goldens, `tests/test_sam3_native.py` and `tools/golden/sam3.py` are included. The tests were green at commit time.
- Parity against upstream (symmetric IoU, text / box):

  | Version | Text | Box |
  |---|---|---|
  | kernels | 0.992 | 0.997 |
  | portable | 0.992 | 0.993 |

- Speed and peak memory:

  | Version | Speed | Peak memory |
  |---|---|---|
  | kernels | 98.8 ms | 1868 MiB |
  | portable | 168.2 ms | 1822 MiB |

  Rows: `sam31/speed_rows.jsonl`.
- COCO image eval, box / mask mAP:

  | Model | Box mAP | Mask mAP |
  |---|---|---|
  | sam3.1 | 52.39 | 45.05 |
  | sam3 | 52.83 | 45.14 |

  Results: `sam31/coco_eval.json`.

## Video tracker (stage 2): analysed, no code written
- The video path for sam3.1 still raises `OptionsError` in `model.load_tracker`, as intended until the port lands.
- **Reference tracker outputs** (upstream @0570b3a, exp 007 venv):
  - `sam31/raw/ref31_fp32.npz` and `ref31_bf16.npz`;
  - cases: `video_`, `video_box_`, `video_mask_`, `multi3pt` and `multi20` (synthetic clips);
  - runner: `sam31/video_ref/ref31.py` plus `mclip.py`;
  - log: `sam31/video_ref/v042k-ref31.log`.
  - The runner also has a speed mode at 1/16/128 objects, 16×480×640. No reference speed has been run yet.
- **Native tracker keys and shapes**: `sam31/video_ref/tracker_keys.txt`.
- **Planned key map**:
  - Necks: `detector.backbone.vision_backbone.{interactive,propagation}_convs.N` map onto `Neck(1024, 256)`:

    | Native | Ours |
    |---|---|
    | `conv_1x1` | `proj1` |
    | `conv_3x3` | `proj2` |
    | `dconv_2x2` / `dconv_2x2_0` | `scale_layers.0` |
    | `dconv_2x2_1` | `scale_layers.2` |

  - The interactive prompt encoder and decoder map onto `net/tracker.py` `PromptEncoder` / `MaskDecoder`, with the interactive iou sigmoid off (`iou_prediction_use_sigmoid=False`). Renames:
    - `mlp.lin1/2` → `proj_in/out`
    - `out_proj` → `o_proj`
    - `norm1-4` → `layer_norm1-4`
    - `output_upscaling.0/1/3` → `upscale_conv1` / `upscale_layer_norm` / `upscale_conv2`
    - `point_embeddings.i` stacked into `point_embed`
    - `mask_downscaling.0/1/3/4/6` → `mask_embed.*`
  - The memory encoder's downsampler is new: 32 input channels (16 masks followed by 16 conditions), widths 16/64/256/1024 then 1×1 to 256. Its fuser blocks map onto `CXBlock`.
- **Semantics confirmed against the upstream source**. Line numbers are in `video_tracking_multiplex.py` / `_demo.py` unless noted.

  | Function | Line |
  |---|---|
  | `_forward_sam_heads` | 656 |
  | `_use_mask_as_output` | 935 |
  | `_encode_new_memory` | 1649 |
  | `_track_step_aux` | 1950 |
  | `add_new_points` | demo 1249 |
  | `add_new_masks` | demo 1664 |
  | consolidate | demo 1932 |
  | `multiplex_mask_decoder.predict_masks` | 247 |

  - **Points.** The interactive head runs per object on interactive level72 + `interactivity_no_mem_embed`. It is multimask when there is ≤ 1 point, and the pointer comes from `interactive_obj_ptr_proj`.
  - **Later objects** go through `_use_mask_as_output`.
  - **Masks** go through `_use_mask_as_output` on the float mask:
    - `high = m*20 - 10`, `obj = ±10`;
    - the pointer mix is applied twice;
    - the video-resolution result is non-overlapped.
  - **Propagation** uses the multiplex decoder per bucket of 16:
    - tokens: obj(16), iou(16), mask(48) + valid/invalid embeds;
    - always multimask, best = argmax iou;
    - low is set to -1024 where obj ≤ 0;
    - the pointer goes through `obj_ptr_proj` and is mixed with `no_obj_ptr_linear`.
  - **Memory**:
    - input: `sigmoid(high)*2 - 1` muxed with the conditioning channels, antialiased to 1152;
    - then downsampler + `pix_feat_proj(prop level72)` → fuser → `+ no_obj_embed_spatial`;
    - stored as bf16;
    - frame 0 is the conditioning frame with tpos index 6; previous frames use `6 - t`.
  - **Pointers**: up to 16, with `pos = obj_ptr_tpos_proj(sine(pos/15))` repeated per slot.
  - **Encoder**: 4 decoupled layers with image cross-attention q/k projections and 8-head RoPE, as transformers' 2D axial RoPE per 32-dim head.

## Left (next agent)
1. `net/multiplex.py`: multiplex decoder, decoupled encoder, mask-memory backbone, `MultiplexTracker`.
2. `native.tracker_state` (tracker + 2 necks), plus key-map tests in `tests/test_sam3_native.py`.
3. `video_multiplex.py`: bucket mux/demux, the point/box/mask flows, consolidation, propagation.
4. Wire `model.py` `load_tracker` / `_tracker` / `track` for sam3.1:
   - raw video-size float masks, not 1008 masks thresholded at 0.5;
   - kernels backend: `sam3_tracker.rotate_` with the per-head table tiled to 256.
5. Parity against `ref31_*.npz`.
6. Speed and memory at 1/16/128 objects for ref, portable and kernels.
7. Goldens, card video row, dev_log, push.

## Open items
- dev/v0.4.2 and develop still need main (v0.4.1, 6ba6b8e54) merged in. This agent did not do it.
- Disk: `/` has 16 GB free.
- The raw `ref31_*.npz` files (50 MB each) are local only and gitignored.
