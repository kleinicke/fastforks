# Hugging Face publish 2026-12-07: unpublished kernel libraries + download counter

Owner-authorised (2026-12-07) uploads to the `fastforks` org. Machine: RTX 5060 Ti (sm_120), torch 2.14.1+cu130.
Code base: dev/v0.4.1 at f01f1d447 (worktree wt-hf-upload). Token from ~/.config/fastforks/hf.env via
`systemd-run -p EnvironmentFile=...` (never printed or committed).

## (A) Kernel libraries

- Inventory: `list_repos.py` -> `repos_before.jsonl` (232 repos). `audit_kernels.py` -> `audit_before.json`. Every
  manifest file (945) was checked against the HF kernels repo (844 present) and searched for a local file with the
  manifest's sha256 in all `*/build` dirs and the caches.
- Upload: `publish_kernels.py` -> `receipt_kernels.json`. One commit to `fastforks/kernels-renamed` (the old URL
  `fastforks/kernels` redirects; the manifests use it). Commit **0348f2120e3265f83e566101fda2a3a92d8e9941** (parent
  f0eda406...): 42 libraries, 294 files, 132.9 MB. All are existing local builds whose sha256 matches the pinned
  manifest. Nothing was rebuilt or re-pinned. Read-back: all 294 downloaded again and hash-checked, 0 bad.
- Libraries: attn128 cascade_volume cotracker_window dat_interaction detr_ops dw_conv flash32 flash80 flash_hacc
  frame_attn gmflow_match group_silu halo_conv igev keypoint_nms locotrack_sample mask_up mhr_rig monster_gwc
  mvsplat_corr norm_act ocr_levels pad_conv pose_heatmap qk_cosine raft_flow recover_motion resize_cat_px rope_affine
  sam_ops smish soma_fit sparse_conv sr_conv sr_ops stereo_regress swin_attn torch_ln torch_resize vit_gemm vol_norm
  window_norm. The build id, toolkit and size of each are in `receipt_kernels.json`.
- Load check: `load_check.py` -> `load_check.json`. All 42 libraries were loaded through the normal path
  (`fastforks.kernels.<lib>.load`), with an empty FASTFORKS_CACHE, no token and no local kernel path. 42/42 OK.
- The kernels README table was not touched. It still lists the 0.1.0 state; past publishes also only added files.

### Gates enabled after the publish

GPU goldens were re-recorded with `--record` (`gates_gpu.log`, script `gates_gpu.sh`; each step under
`gpulock-low` in a 10 GB unit, kernels downloaded from HF into empty caches). Results: 20/20 kernels-mode goldens
pass (stereo 5, moge 4, gmflow 9, cotracker 2). The library tests (gmflow_match, pad_conv, cascade_volume,
cotracker_window, stereo_regress) pass 69/69 on the GPU. The new records list the enabled builds, e.g.
`stereo_regress@bbb6c0b528b5` and `cotracker_window@19c4673f25d4`.

| flag / card | families | evidence |
|---|---|---|
| `FUSED_TAIL` + card `stereo_regress` | psmnet, gwcnet, cas_gwcnet | LOG 155 |
| `FAST_VOLUME` + card `cascade_volume` | cas_gwcnet | LOG 157, bit-equal |
| `FAST_WINDOW` + card `cotracker_window` | cotracker | LOG 158, bit-equal |
| `PAD_EPILOGUE` (card had pad_conv) | moge | moge_padconv, bit-equal |
| `FUSED_MATCH` (card had gmflow_match) | gmflow | gmflow_match (O40) |

Still off, for the owner or kernel worker to decide (each needs its own A/B or bounds check):
- not bit-equal: `cotracker FUSED_CORRELATION`;
- needs a keypoint-bounds check: `rtmo NECK_KERNELS` / `HEAD_KERNELS`;
- gemx has no card repo: `gemx FAST_FIT` (soma_fit);
- libraries gated by card listing, which no card lists yet: torch_ln (LOG 177, 7 families), flash32 (sam3, LOG 178),
  swin_attn, attn128, frame_attn, mask_up, dw_conv, torch_resize, halo_conv, norm_act, resize_cat_px; memfof pad_conv
  (CLAIMS); vitpose flash_hacc and cudnn_hacc (vitpose_hacc/NOTES.md).

## (B) Download counter (config.json)

How Hugging Face counts downloads (docs/hub/models-download-stats and huggingface.js `model-libraries.ts`, 2026-12):
- One download = one GET **or HEAD** of a "query file". Both methods count. Every request counts, there is no
  per-client deduplication.
- Default query files: `config.json`, `config.yaml`, `hyperparams.yaml`, `params.json`, `meta.yaml`. These apply
  unless the repo's library (`library_name`, or a known library tag) defines `countDownloads` in model-libraries.ts.
  GGUF files always count.
- `fastforks` is not a known library, so the default (config.json) applies to our card and weights repos.
- The kernels repo has the `kernels` tag, which HF maps to the `kernels` library. That library counts only `*_ops.py`
  files, so config.json requests there are **not counted** unless the kernels README sets `library_name: fastforks`
  (owner decision, not changed).

Library side (`src/fastforks/_core/files.py` `count_download`): after a real download (cache miss) from a `fastforks/`
model repo, the loader sends one HEAD for `.../resolve/<rev>/config.json`. The model card repo is
`registry.card_repo(family)`. Rules:
- once per repo per process;
- in a daemon thread, 10 s timeout, every error ignored;
- never for third-party URLs or datasets, never offline (FASTFORKS_OFFLINE / HF_HUB_OFFLINE), never through a mirror
  endpoint (FASTFORKS_HF_ENDPOINT);
- never when the file was cached.

Test: `tests/test_files.py::test_download_count_once_per_repo_only_on_real_downloads`.

Upload: `upload_configs.py` -> `configs_log.jsonl`. One `create_commit` per repo, config.json only, parent = the
listed head. The script is resumable, backs off on errors and refetches the head on a 412. Content:
`{"library_name": "fastforks", "model_type": <family | weights repo | "kernels">, "note": ...}`. Skipped: datasets
(reference-outputs), private repos (mirrors, aliked-n16, dinov2-vit{s,b,l}14-pretrain) and `coex` (a family no
longer in the registry, so unsure).
Result: 225/225 added in 225 commits (220 card repos, 4 weights repos, the kernels repo, whose head is now
a4104eb3072f...). 0 failures; one 412 on the kernels repo was retried after the (A) commit moved its head. A HEAD of
`fastforks/midas/resolve/main/config.json` returns 200. Families without a card repo (their pings 404 silently): gemx, nlf, sam3dbody.
