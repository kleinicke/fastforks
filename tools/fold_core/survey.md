# BatchNorm-fold survey (fastforks, branch dev/v0.4.1-foldcore)

Core: `src/fastforks/shared/bn_fold.py` (`bn_scale_shift`, `fold_conv_bn`). Reference spec is in its docstring.
Parameters: `dtype` (intermediate), `div` (g/sqrt vs g*rsqrt), `order` (shift | centered | torch), `dtype_out`.
Measured diffs of every variant against the core: `measure.py` -> `measure.txt` (CPU, random tensors, fp32 and fp16 casts).
Tests: `tests/test_bn_fold_core.py` (one bit-identity test per variant x conv kind: conv, no-bias, depthwise/grouped, ConvTranspose).

Eval BN: s = gamma / sqrt(var + eps); t = beta - mean * s; w' = w * s[out channel]; b' = cb * s + t.

## A. Torch folds that use the core now (old vs new outputs hashed identical)

| family / site | folds | dtype | s | bias order | core call |
|---|---|---|---|---|---|
| `_optimize/blocks.py` `_fold64` | conv+BN | f64 | g/sqrt | shift | dtype=f64, div=True |
| `_optimize/fold.py` | conv+BN (generic) | f32 | g/sqrt | shift | dtype=f32, div=True, dtype_out=weight dtype |
| `_optimize/cnn.py` `_bn_affine` | BN as scale/shift | f32 | g/sqrt | n/a | bn_scale_shift(div=True) |
| `shared/cnn_kernels` `bn_affine`/`fold_bn` | BN scale/shift | f32 | g*rsqrt | shift | dtype=f32 |
| `detection/_fold.py` (rtmdet, rtdetrv2, yolox ...) | conv+BN | f64 | g*rsqrt | shift | dtype=f64 |
| foundationstereo net + kernels `_fold` | conv+BN | f32 | g*rsqrt | shift | f32 |
| flow/recover `_fold` | conv+BN | f32 | g/sqrt | centered | div=True, order=centered |
| raft_stereo `net/raft_stereo.py` | conv+BN | f32 | g*rsqrt | centered | order=centered |
| segmentation/bisenet | conv+BN | f32 | g*rsqrt | shift | f32 |
| psmnet, cas_gwcnet, las2, lwdetr, nlf (torch) | conv+BN | f32 | g*rsqrt | torch | `fuse_conv_bn` (module helper = `fuse_conv_bn_eval`) |
| defom_stereo kernels `_fold` | conv+BN | f32 | g/sqrt | shift | div=True, dtype_out=conv dtype |
| c_foundationstereo kernels `ffs._bn` | BN scale/shift | f32 | g/sqrt | shift | bn_scale_shift(div=True) |
| shared/cspnext `fold_bn` | conv+BN | f64 | g/sqrt | shift | dtype=f64, div=True, dtype_out=f32 |

## B. Matching torch folds not yet switched (same arithmetic as the core, would need card `uses` edits)

| site | dtype | s | note |
|---|---|---|---|
| igev_stereo, great_igev, igev_plusplus, selective_igev, mocha_stereo, monster, monster_plusplus `_bn_affine` | f32 | g*rsqrt | identical to bn_scale_shift(f32); 7 copies |
| ocr/ppocrv5 `model.py` (3 sites) | f32 | g*rsqrt | same |
| ocr/ppocrv6 `net.py:817` | f32 | g*rsqrt | gamma given, eps from attrs |
| segnext `_bn_affine` | f64 | g/sqrt | = dtype=f64, div=True |
| pose rtmo / vitpose / hrnet | f64 | g/sqrt | = dtype=f64, div=True (hrnet: dtype of sd) |
| detection/rcnn | f64 | g*rsqrt | frozen-BN eps |
| multiview/patchmatchnet | native (f32) | g/sqrt | = f32, div=True |

## B2. Remaining sites read 2026-12-08 (all 13 "not read yet" + numpy/MLX)

dtype / div / order / out = intermediate dtype, `g/sqrt` (div) or `g*rsqrt`, bias order (shift = `cb*s+t`, centered = `(cb-m)*s+beta`,
torch = `(cb-m)*rsqrt*g+beta`), storage dtype. Kernels = does the kernels mode fold into the weights (yes) or apply BN as separate scale/shift (no).

| family | site | dtype / div / order / out | kind | status | kernels folds? |
|---|---|---|---|---|---|
| psmnet | `model.py _fold_batchnorms` | torch `fuse_conv_bn_eval`: f32 rsqrt, torch order | Conv2d/3d + ConvTranspose3d, BN after conv in Sequential | switched: `fuse_conv_bn` | no (`cnn_kernels.prepare_generic`: epilogue s/t, f32 rsqrt shift) |
| cas_gwcnet | `model.py fold_batchnorms` | same (torch) | same; first 3-D BN eps/mean/var rescaled by VOL_SCALE before the fold | switched | no kernels mode |
| las2 | `model.py fold_batchnorms` | same (torch) | Sequential conv+BN and `BasicConv` (any `_ConvNd`, incl. transposed) | switched | no (`kernels.py`: `FusedConvBN`, s/t from `bn_affine`) |
| lwdetr | `model.py fold_batch_norms` | same (torch, after `.float()`) | `LwDetrConvNormLayer` | switched | n/a (portable only) |
| nlf (torch) | `model.py fold_batch_norms` | same (torch) | Sequential(conv, BN) | switched | n/a; nlf `mlx.py` is numpy f32 `g/sqrt`, shift: differs from torch (known) |
| defom_stereo | `kernels/encoder.py _fold` | f32, `g/sqrt`, shift, out = conv dtype | Conv2d (+bias) + BN2d, affine or not | switched: `fold_conv_bn(div=True, dtype_out)` | yes (folded in place, `fold_bn`) |
| c_foundationstereo | `kernels/ffs.py _bn` | f32, `g/sqrt`, `t = beta-mean*s` | 3-D conv / ConvTranspose3d, scale into the weights, `b*s+t` | switched: `bn_scale_shift(div=True)` | yes (3-D convs folded); 2-D path `kernels/inference.py` uses `cnn_kernels.bn_affine` (f32 rsqrt, epilogue s/t: no) |
| rt_monster_plusplus | kernels `inference.py` | via `cnn_kernels.bn_affine` (f32 rsqrt shift) | conv -> BN -> act as epilogue | already core (through cnn_kernels) | no (separate s/t in the epilogue) |
| dfine, detr | `net.py` -> `detection/_fold.fold_bn_into` | f64 rsqrt, shift, out = weight dtype | conv (no bias) + BN into a bias | already core (via detection/_fold) | n/a / dfine kernels fold only the `lab` affine, not BN |
| depthsplat | none | no BatchNorm fold (GroupNorm UNet, LayerScale) | - | n/a | n/a |
| gemx, sam3dbody | none | `_folded` / `_FastBackbone` fold LayerScale and attention, no BatchNorm | - | n/a | n/a |
| cspnext (torch) | `shared/cspnext/_torch.py fold_bn` | f64 `g/sqrt`, shift, no conv bias, out f32 | ConvModule conv + BN | switched: `fold_conv_bn(f64, div, dtype_out=f32)` | n/a |

numpy / MLX folds (read only, not changed):

| site | dtype / div / order / out | = core? |
|---|---|---|
| dlnr `mlx_net.py _folded` | f64 `g/sqrt`, bias `beta - mean*scale` (beta, mean f32 times f64 scale -> f64), out f32; also transposed conv | = dtype f64, div, shift (no conv bias) |
| aanet `mlx_net.py _folded` | f64 scale `g/sqrt`; bias `beta + (b - mean)*scale` with `b - mean` in **f32** (both f32 numpy), out f32 | f64 div centered, but the `(b-mean)` subtraction is f32: differs when the conv has a bias |
| loftr `mlx_net.py _folded` | f64 `g/sqrt`, shift, no conv bias, out f32 | = f64, div, shift |
| cspnext `mlx_net.py folded` | f64 `g/sqrt`, `beta + (b0-mean)*s` all f64, out f32 | = f64, div, centered (add commutes) |
| xfeat `mlx_net.py` | f64 `1/np.sqrt(var+eps)`, no affine, `(b - mean)*scale` with `b - mean` in f32, out f32 | rsqrt(f64) centered; f32 subtraction differs from the core when the conv has a bias; torch xfeat applies `invstd = (var+eps).sqrt().reciprocal()` (f32, no fold) |
| nlf `mlx.py _folded` | f32 numpy, `g / np.sqrt(var + f32 eps)`, shift `beta - mean*scale` | = f32, div, shift; torch nlf is f32 rsqrt torch order (family mismatch, as listed) |

Sites that do NOT match a core variant bit for bit: none of the torch ones; the three numpy bias subtractions in f32 above (aanet,
xfeat) are the only deviations, and MLX code was not changed.

## C. Differences between variants (fp32 weights, random tensors, measure.txt)

| variant vs core (f32 rsqrt, shift) | weights differing | max ulp (w / b) | fp16 weights differing | mean err vs f64 truth (ulp) |
|---|---|---|---|---|
| f32 g/sqrt | 18-31 % | 4 / 60 | 0-3 of 73728 | 0.41-0.47 (core 0.49) |
| f64 (any div) | 40 % | 3 / 33-93 | 2-6 of 73728 | 0.000 (rounded once) |
| centered bias vs shift | weights 0 % | b: 0-19 ulp, 117 of 256 | 0 | same |
| torch `fuse_conv_bn_eval` | 0 % | b: 22-128 ulp | 0 | same as f32 rsqrt |

Explanation: weight differences come only from `g*rsqrt(v)` vs `g/sqrt(v)` (two roundings vs one division; torch CPU rsqrt equals
numpy `1/sqrt`, but torch `1/torch.sqrt` differs in ~14 % of f32 values) and from f32 vs f64 intermediates. The bias differs
additionally by order: `cb*s+t` vs `(cb-m)*s+beta` cancel differently. Accuracy ranking: f64 > f32 g/sqrt (one rounding fewer) > f32 g*rsqrt.
After fp16 casts the weight differences are almost gone (<= 6 of 73728, 1 ulp); the fp16 shipped weights stay unchanged.
Cross-family differences measured on the Mac side (rtmpose/mmseg f64 vs raft f32: 589 / 3397 differing fp16 weights) are this effect.

Caveat: `mobile_sam` row (g/(v+eps)**0.5) with a conv bias is a measure artifact; read the `conv_nobias` row.

## D. MLX / numpy folds (not touched; need the core spec to match)

dlnr, aanet, loftr, sea_raft, nlf, romav1, lvface, cspnext, xfeat, patchmatchnet, vggt* and others fold in numpy or MLX.
Within-family torch vs numpy mismatches known: nlf, romav1. dlnr/aanet/loftr/cspnext dtype: to be read off per file when
the Mac agent switches them (numpy f64 `g/np.sqrt(v+eps)` equals core dtype=f64, div=True; numpy f32 `1/np.sqrt` equals
torch f32 rsqrt, bit identical per the rsqrt test).

## E. Kernels modes that do NOT fold (separate scale/shift) - a pre-folded file would break them

- mmseg-derived kernels and raft kernels (per Mac-agent finding): BN applied as separate scale/shift
  (`_bn_forward`: `x.mul_(s).add_(t)` in igev_stereo, great_igev, igev_plusplus, selective_igev, mocha_stereo, monster, monster_plusplus
  inference.py; their `_bn_affine` is f32 g*rsqrt).
- Their scale/shift is computed on the device where it runs. CUDA `rsqrtf` is approximate: x86/CUDA and raft-portable-on-CUDA results
  were NOT verified here (CPU only). Fold on the CPU, or use div=True, for any file meant to be shared.

## F. Rule for shared pre-folded files

One file per intermediate-dtype family; fold on CPU; record `dtype/div/order` in the file metadata so MLX/numpy reproduces it.

## E. Final status (2026-12-08)

Switched to the core (bit-identical old vs new, tests in tests/test_bn_fold_core.py):
psmnet, cas_gwcnet, las2 (2 sites), lwdetr, nlf (`fuse_conv_bn`, f32 rsqrt, order torch); defom_stereo encoder (f32 div, shift order);
c_foundationstereo ffs `_bn` (f32 div); cspnext `fold_bn` (f64 div, one f32 cast); igev-family x7 `_bn_affine` (f32 rsqrt);
segnext (f64 div), zipdepth (f32 div), ppocrv5 x3 (f32 rsqrt), ppocrv6 net (centered, f32 rsqrt), rtmo (f64 div, own bias),
vitpose (f64 div, convT, f32 out), hrnet (f64 div, f32 out), rcnn (f64 rsqrt, out in weight dtype), patchmatchnet (div, native dtype).
Not switched: numpy/MLX folds (read only), dfine, detr, gemx, sam3dbody, depthsplat, rt_monster_plusplus (see B2: different arithmetic or not a conv+BN fold).
Tests of hrnet / ppocrv5 (2 of 3 sites) / ppocrv6 use the core variant tests; the other sites compare the real function to the verbatim old code.

## G. Migrations 2026-12-09 (dev/v0.4.2-fold)

Switched to the core, bit-identical (tests/test_bn_fold_core.py `test_fuse_conv_bn_is_torch_fuse_conv_bn_eval`,
`test_litemla_fold_is_old_code`):
- `fuse_conv_bn_eval` -> `bn_fold.fuse_conv_bn` (f32 rsqrt, order torch): cfnet, dat, dedode, loma, romav1, romav2, omni_dc
  (transposed convs now detected for every ConvTranspose, not only 2-D).
- `fuse_conv_bn_weights` -> `fuse_conv_bn`: mmseg `fold_batchnorms` (in place), zipdepth (`_fuse_pair` removed; the fused
  module is a copy of the conv instead of a new `nn.Conv2d`: all its convs are plain zero-padded Conv2d).
- `_optimize/blocks.py FastLiteMLA` proj fold (timm EfficientViT-MIT b/l kernels path): `fold_conv_bn(div=True,
  order="centered", dtype_out=fp16)`. Before, a pre-folded file's stand-in BN was scaled by `1/sqrt(1 + eps)` there;
  through the core it is a no-op, and the fold is recorded for `fp16_autokeep --fold`.
- No torch `fuse_conv_bn_eval` / `fuse_conv_bn_weights` call is left (`mlx_skeleton` uses it on shapes only).

Left as they are (reason):
- dfine, detr: already the core through `detection/_fold`; rt_monster_plusplus: through `cnn_kernels.bn_affine`.
- gemx, sam3dbody, depthsplat: no BatchNorm fold (LayerScale / attention folds).
- numpy / MLX folds: read only here (no MLX on this machine to test; the Mac port owns them).
- Epilogue scale/shift engines (raft_stereo / sea_raft kernels, `shared/raft_engine`, dinov2_linear and segformer f64 head
  folds): centered `g / sqrt` s/t, no core variant; they ignore stand-ins, so `fp16_autokeep --fold` never pre-folds
  their BatchNorms (its per-mode digest check drops them).
- coatnet: kernels-only fold of a pre-activation BN (BN before the conv: input side); portable runs the BN. A
  pre-folded file needs an input-side core variant and `match_folds` support for it.

Both modes fold through the core (second block, 2026-12-09; goldens pass in both modes, small fp32 / fp16 rounding
changes within the golden tolerances):
- memfof: `_fold_batchnorms` (core `fold_bn`) moved from Kernels into Portable.
- sea-raft: Portable folds the encoder BatchNorms (`fold_bn`, f64 `g / sqrt`, centered = the engine's old arithmetic);
  the kernels engine folds through `fold_conv_bn` with the same `FOLD` (w' rounded f64 -> f32 -> f16, was f64 -> f16)
  and applies `conv + t` (no `s` in the epilogue).
- las2: kernels folds the BatchNorms in place first (`fold_batchnorms(keep_bn=True)`, the portable arithmetic), so
  `FusedConvBN` sees identity BNs.
- timm `ConvNorm`-style `Sequential(conv, BatchNorm)` with `fuse()` (repvit, shvit, tinyvit): `_optimize.fold.reparam`
  points `fuse` at `bn_fold.fuse_conv_bn` (also used by RepVggDw / SHViT Residual fuse).
- `bn_fold.fold_bn` (moved from cnn_kernels) is the in-place fold; a stand-in BN's beta is copied (it was returned
  as the same tensor, which the identity reset then zeroed: a pre-folded bias-less conv lost its shift; no prepared file goes through `fold_bn`).
memfof and sea-raft still get no float16 copy: their portable mode runs fp32 weights under autocast, so a float16 file
cannot serve identical tensors (sea-raft-m: 0.2 % saving with every conv kept).
- lvface (Linear-BN-Linear-BN head into one Linear, input side) and lama `_fold` (one BN over a sum of convs): not a
  single conv+BN output fold; same arithmetic as `bn_scale_shift(div=True)`, no file-size gain.
