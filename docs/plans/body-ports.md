# 3D body ports: GEM-X, NLF, Multi-HMR 2

Chosen 2026-12-02, in this order. Licence texts were read the same day. This is a reading of the texts, not legal advice.

| Model | Code | Weights | Distribution |
|---|---|---|---|
| GEM-X (`NVlabs/GEM-X`) | Apache-2.0; per-file exceptions in `ATTRIBUTIONS.md` (see below) | NVIDIA Open Model License per the model card (see below) | `fastforks-core` |
| NLF (`isarandi/nlf`) | MIT | "noncommercial research use only" (release notes), no other terms stated; do not mirror | `fastforks-core`, weights behind `FASTFORKS_NONCOMMERCIAL=1` |
| Multi-HMR 2 (`naver/multi-hmr2`) | NAVER Non-Commercial License | the same licence, plus the training datasets' terms (`NOTICE.txt`) | `fastforks-nc` |

## GEM-X

Read from `NVlabs/GEM-X` at `4aef1452e5df171deff4f293c08e643eb450981e` and the `nvidia/GEM-X` file list at
`b111f2dc`; no weights downloaded yet.

Three models:

- Body Pose (per person crop, 256x256): DINOv3 ViT-H+ and a six-layer decoder giving SOMA parameters (77 joint
  rotations, 128 identity coefficients, 57 scales) and a crop camera.
- Hand Pose (hand crops), with `nvidia/EgoHand-v1` for hand boxes.
- Body Motion (video): YOLOX-X HumanArt (ONNX), ByteTrack, a DINOv3 77-keypoint detector (`vitpose.pth`), camera
  rotation, one Body Pose token per frame, a 12-layer motion transformer, a world rollout.

Stages:

- A `gem-x`: body pose per crop (PyTorch and MLX). The checkpoint is converted to safetensors (upstream loads it with
  `weights_only=False`). The head (`pose/models/gemx/net.py`) matches upstream's `SOMABodyHeadV2` on random weights
  (rotations within 2e-7, all other outputs equal, CPU float32).
- B the SOMA body model (mesh and joints): `py-soma-x==0.3.3` (Apache-2.0; `warp-lang`, `usd-core`, `cholespy`,
  `rtree`) as the reference for an in-library version; goldens from the CUDA box. Body Pose uses its
  `legacy_pose021` twist profile, Motion `runtime`.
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

## NAVER licence

Rules for the port:

- Every derived file (PyTorch changes, MLX port, kernels) stays in the family directory under NAVER's licence, with
  the copyright notice, the licence, the disclaimer and `NOTICE.txt`. Nothing is relabelled.
- Nothing derived from it moves into `shared/`, the core package or a kernel library of another family.
- The restriction is on the "Materials or derivatives thereof"; the text does not address a larger work that includes
  them.

Open: the only express grant is a "license to use". Clause 1 forbids distributing derivatives "under different terms",
and clause 2 keeps the notices "in all copies and derivatives", but no sentence grants modification or redistribution,
and clause 5 excludes implied licences. Port locally; do not release before NAVER confirms in writing.

Draft question for `naver/multi-hmr2` (the user sends it, if they want to):

> We maintain an open-source inference library and would like to include an adapted version of the Multi-HMR 2
> inference code (PyTorch changes and a port to Apple MLX) in a separate non-commercial package. It would keep your
> licence, copyright notice, disclaimer and NOTICE.txt on all those files, and the weights would be downloaded from your
> hosts, not redistributed. The licence forbids distributing derivatives under different terms but expressly grants
> only use. Does it permit this modification and redistribution under the same licence?

## Pi3 header (found while checking, not changed)

`multiview/models/pi3/net/layers/pos_embed.py` carries "Copyright (C) 2022-present Naver Corporation ... CC BY-NC-SA
4.0" and `RoPE2D` / `PositionGetter` from it are used, while the Pi3 card says BSD-3-Clause (core wheel). Options:
replace the two classes with a permissively licensed implementation and drop the file, or class the family's code as
non-commercial. A scan of the other permissive families' file headers found no second case.
