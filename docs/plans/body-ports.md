# 3D body ports: GEM-X, NLF, Multi-HMR 2

Chosen 2026-12-02, in this order. Licence texts were read the same day. This is a reading of the texts, not legal advice.

| Model | Code | Weights | Distribution |
|---|---|---|---|
| GEM-X (`NVlabs/GEM-X`) | Apache-2.0; per-file exceptions in `ATTRIBUTIONS.md` (OpenMDW-1.1, MIT, BSD-3-Clause), SAM License reproduced there | NVIDIA Open Model License (`nvidia/GEM-X`); hand weights `nvidia/EgoHand-v1` are access-managed | `fastforks-core` |
| NLF (`isarandi/nlf`) | MIT | "noncommercial research use only" (release notes), no other terms stated; do not mirror | `fastforks-core`, weights behind `FASTFORKS_NONCOMMERCIAL=1` |
| Multi-HMR 2 (`naver/multi-hmr2`) | NAVER Non-Commercial License | the same licence, plus the training datasets' terms (`NOTICE.txt`) | `fastforks-nc` |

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
