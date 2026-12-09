# 3D body ports: GEM-X, NLF

Chosen 2026-12-02, in this order. Licence texts were read the same day. This is a reading of the texts, not legal advice.

| Model | Code | Weights | Distribution |
|---|---|---|---|
| GEM-X (`NVlabs/GEM-X`) | Apache-2.0; per-file exceptions in `ATTRIBUTIONS.md` (see below) | NVIDIA Open Model License per the model card (see below) | `fastforks-core` |
| NLF (`isarandi/nlf`) | MIT | "noncommercial research use only" (release notes), no other terms stated; do not mirror | `fastforks-core`, weights behind `FASTFORKS_NONCOMMERCIAL=1` |

## GEM-X

Read from `NVlabs/GEM-X` at `4aef1452e5df171deff4f293c08e643eb450981e` and the `nvidia/GEM-X` file list at
`b111f2dc`. Weights on the Mac under `/Volumes/Daten/ff-gemx/weights` (downloaded 2026-12-02, checksums verified).

Three models:

- Body Pose (per person crop, 256x256): DINOv3 ViT-H+ and a six-layer decoder giving SOMA parameters (77 joint
  rotations, 128 identity coefficients, 57 scales) and a crop camera.
- Hand Pose (hand crops), with `nvidia/EgoHand-v1` for hand boxes.
- Body Motion (video): YOLOX-X HumanArt (ONNX), ByteTrack, a DINOv3 77-keypoint detector (`vitpose.pth`), camera
  rotation, one Body Pose token per frame, a 12-layer motion transformer, a world rollout.

Stages:

- A `gem-x-body`: body pose per crop. Ported in PyTorch (`pose/models/gemx/model.py`) and MLX (`mlx.py`),
  registered with B's mesh and joints as `gem-x-body@1`, golden: the port's own CPU float32 output (parity with NVIDIA's code measured separately) (parity in
  [ports-status.md](ports-status.md)); on CUDA a `kernels` mode (DINOv3's kernels for the backbone) and the crop and
  the SOMA identity fit on the GPU (`cuda.py`, equal to the NumPy path within 2e-6 m). The checkpoint loads with the restricted
  loader (no unsafe globals), so nothing is converted; its backbone is in Meta's DINOv3 layout like SAM 3D Body's
  (`features.models.dinov3.native`), and the mapping equals upstream's tensor for tensor. Against upstream on the
  real weights (two crops of one frame, MPS, upstream float32): ours float32 on MPS and MLX within 2e-5 in the
  backbone features / token and 2e-6 in every head output; float16 within 6e-4 in rotations, 6e-4 in the camera,
  1.5e-3 in the identity coefficients. Upstream's `convert_pose_state_dict` needs `layer.` renamed to `model.layer.`
  under transformers 5.19. The host code (`host.py`, no torch) reproduces upstream's square boxes, camera decode and
  OpenCV 4.10 crops (1500 random squares equal; the row coordinate is rounded once, the column's offset and step
  separately). Mac survey rows: 2026-12-02 ([ports-status.md](ports-status.md)). Open: CUDA.
- B the SOMA body model (77 joints, 18056-vertex mesh): our own, in `pose/models/gemx` (`soma_rig`, `soma_fit`,
  `soma_pose` in NumPy; `mlx_soma` for the pose correctives and skinning), without `py-soma-x`, `warp-lang`,
  `usd-core` or `scipy`; only converting `correctives_model.pt` needs torch. Done on MLX and PyTorch with Body Pose's
  `legacy_pose021` twist reference. Against `py-soma-x==0.3.3` (CPU) on the real assets, fed with the Stage A
  parameters (two people): bind skeleton, rest shape, joints and vertices within 3.6e-6 m. Open: the CUDA golden, the `runtime` twist reference for Motion, timing on an idle Mac (preparing a rig takes about 4 s
  once, mostly the joint regressors).
- C Body Motion.
- Deferred: hands, ViPE (CUDA only), contact, rendering, calibrated cameras, smoothing (`gem/pose/smoothing.py`,
  `common/detectors/hand_boxes.py`, `camera_models.py`, `undistortion.py` and `restore_source_camera_predictions`
  are OpenMDW-1.1, not Apache-2.0).

Downloads for A and B:

| File | Source | Bytes |
|---|---|---|
| `body_s240000.ckpt` (sha256 `e244d27f2834eb6382c5f6b9cbf2a38681b685514a1b2e86f8f3d2592d614959`) | `nvidia/GEM-X` | 3,538,753,341 |
| `SOMA_neutral.npz`, `SOMA_template_rig.usda`, `SOMA_procedural_transforms.json`, `correctives_model.pt` | `nvidia/SOMA-X` (`v0.3.3`) | 118 million together |

C adds `vitpose.pth` (3,388,483,384), `motion_native77_e774_s292175.ckpt` (187,134,331), `motion_stats_raw.npz`
(21,320) and YOLOX-X HumanArt from `download.openmmlab.com` (368,200,375).

Licence points to settle before a release:

- The `nvidia/GEM-X` model card names the NVIDIA Open Model License, but the repository's `LICENSE` file has the same
  git object id as SOMA-X's Apache-2.0 `LICENSE`.
- `ATTRIBUTIONS.md` lists `gem/diffusion_utils/*` (MIT) and `gem/utils/rotation_conversions.py` (BSD-3-Clause),
  which the tree does not contain; it reproduces the SAM License without naming files, and does not mention the
  DINOv3 License although the backbone is DINOv3.
- No licence is stated for the YOLOX HumanArt weights; `bytetrack.py` has an Apache-2.0 SPDX line and a docstring
  saying MIT.

## NLF

Read from `isarandi/nlf` at `29046738a8101c15dc366ab45945b45e40debf17` and its release list on 2026-12-02. The crop
model and the data files were downloaded the same day (kept on the Mac under `/Volumes/Daten/ff-nlf`).

| Release file (`v0.3.2`) | Bytes | sha256 |
|---|---|---|
| `nlf_l_crop_0.3.2.patch4.pt` (crop model: EfficientNetV2-L, localizer head, field MLP) | 496,279,052 | `4c0bc375a2de901ef7cf10f07afcb89cfeda7c9f6567a15f5784be4d63cc7424` |
| `nlf_l_multi_0.3.2.patch6.torchscript` (detector, crop model, SMPL fitting) | 549,527,206 | `2f9e377817acdd47e35224aeb70299b3f53ab574e0829372a094920515352a65` |

- Port the crop model. The multi-person TorchScript is built with a `yolov8x.torchscript` detector (Ultralytics
  YOLOv8, AGPL-3.0) and with SMPL and SMPL-X body models from `smplfitter` (their own registration licence); it is not
  a source to convert from or to mirror.
- The network localizes any canonical 3D point, so joints need no body model; SMPL vertices would need canonical
  vertex files that follow SMPL's topology and the user's own SMPL files.
- The crop checkpoint lacks the canonical body constants (non-persistent buffers). `nlf_data_files.zip` (`v0.2.0`,
  939,515,409 bytes) holds them; fastforks reads three `.npy` members (nodes, Laplacian eigenvalues, SMPL joints) and
  never loads its pickle.
- The weights' only stated terms are the `v0.1.0` note "noncommercial research use only".
- Done 2026-12-02: `nlf-l@1` in PyTorch and MLX (parity in [ports-status.md](ports-status.md)). Mac speed rows recorded.
- Done 2026-12-03: CUDA golden-level check, speed rows (portable, compile, TensorRT, author's code) in `docs/data`; kernels open ([ports-status.md](ports-status.md)).
  Open: CUDA, kernels.

## Dropped: Multi-HMR 2

`naver/multi-hmr2` (NAVER Non-Commercial License) expressly grants only a "license to use"; nothing clearly allows
distributing a modified version. Decided 2026-12-02: not ported, and NAVER is not asked.

## Pi3 header (fixed 2026-12-02)

`multiview/models/pi3/net/layers/pos_embed.py` carried Naver's CC BY-NC-SA 4.0 header inside a BSD-3-Clause family of
the core wheel. The file is removed: the 2-D RoPE and patch positions are now Meta's Apache-2.0 `layers/rope.py` (the
file Depth Anything 3 ships) with the shared `rope_forward`, and the linear patch head (docstring "Linear head for
dust3r" upstream) is rewritten as `PatchHead`. Against the removed classes on random inputs (CPU): positions, float32
and float16 RoPE and the head are bit-equal; the shared fused `rope_forward` differs by at most 0.004 in float16 and
not at all in float32. All 1210 checkpoint names still map. The `pi3@1` golden passes on the real weights (Mac, MPS and
MLX). Releases 0.2.0 to 0.4.0 contain the old file.
