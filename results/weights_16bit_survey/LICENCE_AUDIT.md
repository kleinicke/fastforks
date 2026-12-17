# Licence audit for re-hosting 16-bit weights (second pass)

Date: 2026-12-07. Base commit: dev/v0.4.1 at 361c27240. Input: `weights.tsv` (Sonnet survey) joined with every `card.toml`.
Scope: the 482 weight files the survey marks as worth converting (benefit `high`/`ok`): 362 GB of originals, about 186 GB after conversion.
Per-group table: `licence_audit.tsv`. It has 278 rows, one per model × source × licence, with the quote, evidence URL/local file, obligations and the Sonnet verdict.

This is an engineering reading of the licence texts, not legal advice. The items marked **lawyer/owner** below need a human decision.

## Rules applied

- **excluded-gated**: login, access request or agreement required (HF `gated`), or the model ships or fine-tunes such weights. Listed once and not judged further.
- **ok**: the weights themselves carry a licence that allows redistribution of modified copies. Each row quotes the sentence and gives a URL or local file.
  - The publisher's own HF `license:` metadata on the weights repo counts.
  - timm re-hosts count too, because timm states a licence per checkpoint. They are marked "redistributor-declared".
- **ok-labelled-{nc,sa,openrail,custom}**: redistribution is allowed with conditions that must travel with the copy.
- **owner decision (assumed)**: no licence statement for the weights at all. The card's "assumed from code" is not proof.
- **owner decision (project-level)**: there is only a repo/project licence ("This project is released under ...") that does not name the weights. Release assets on GitHub or Google Drive mostly fall here.
  - This is the bulk group that the owner can accept or reject in one decision.
- **no**: the licence forbids redistribution.
- **Conflicts**: where an HF tag is permissive but the README or the parent weights are NC, the stricter reading wins (`ok-labelled-nc`). NC redistribution is allowed under either reading.

## Counts (convertible files only)

| verdict | models | files | GB original → 16-bit |
|---|---|---|---|
| ok | 76 | 226 | 177.1 → 89.7 |
| ok-labelled-nc | 15 | 30 | 45.1 → 23.5 |
| ok-labelled-custom (NVIDIA OML/OMA, Sapiens2, Apple AMLR) | 6 | 17 | 43.4 → 21.8 |
| ok-labelled-openrail | 2 | 4 | 5.5 → 2.9 |
| ok-labelled-sa | 1 | 1 | 2.7 → 1.4 |
| owner decision (project-level) | 40 | 104 | 34.7 → 17.9 |
| owner decision (assumed) | 28 | 72 | 20.0 → 11.3 |
| no | 4 | 5 | 7.3 → 2.8 |
| excluded-gated | 11 | 23 | 26.3 → 13.6 |

A model can appear under two verdicts, for example `depth_anything_v2` S (ok) and B/L (nc).

## Changes versus the Sonnet survey

- **YES → owner decision (assumed)**: no weights statement anywhere.
  - torchvision `alexnet efficientnet efficientnetv2 inception_v3 regnet resnet vgg`. The torchvision docs say the models "may have their own licenses or terms and conditions derived from the dataset used for training".
  - `dfine` (Google Drive DEIM / RT-DETRv4 files only; the HF D-FINE files stay ok), `rtdetrv2 flowseek waft loma parseq`.
  - Stereo: `cas_gwcnet cfnet dlnr great_igev gwcnet igev_plusplus igev_stereo mocha_stereo raft_stereo selective_igev`.
- **YES → owner decision (project-level)**: the repo licence does not name the weights.
  - OpenMMLab `rtmdet rtmo rtmpose hrnet mmseg segnext`.
  - `yolox recover inspyrenet gfpgan realesrgan restormer swin2sr swinir boq isnet u2net dat drct hat nafnet mvsplat mobile_sam lama midas zoedepth romav1 retinaface bisenet`.
  - OpenAI CLIP (`clip` *.openai, `image_text` openai): the original HF repos have no licence, and the model card says deployed use, "commercial or not", is "out of scope".
- **YES-nc → owner decision**:
  - S-Lab NC licence at project level: `codeformer matanyone gimm_vfi`.
  - No licence for the weights: `unidepth_v2 unik3d defom_stereo`, `foundationstereo` and the Fast-FoundationStereo research checkpoints on Google Drive.
- **YES-openrail → owner decision**: the `depthfm` UNet. Its authors state no weights licence; OpenRAIL++-M applies only by derivation from SD 2.1. The SD 1.5 VAE stays ok-labelled-openrail.
- **YES-nc → excluded-gated**: `birefnet` RMBG-2.0 (HF gated=auto).
- **YES-nc → ok-labelled-custom**: the DFN CLIP models (`clip` dfn2b/dfn5b). The licence is Apple AMLR, research purposes only, stricter than CC-NC. The timm tag `apple-sample-code-license` mislabels it.
- **UNCLEAR → ok-labelled-custom**: `c_foundationstereo` c-fast (NVIDIA Open Model Agreement, commercial use allowed).
- **UNCLEAR → no**: `mvsanywhere`. The Niantic licence allows distribution "in source format only and only to this same GitHub repository".
- **UNCLEAR/NO → excluded-gated**: `dinov3 dinov3_convnext sam3 vggt_omega`, plus the DINOv3-based `pointdit insid3 flexglue romav2 track_on`, and `eomt` (only the dinov3 variant).
- **Unchanged UNCLEAR, now named owner decision**: `fastvit metric3d lineart_anime lvface`, segformer `jonathandinu/face-parsing`.

## Excluded (gated), listed once

- SAM 3 (`sam3`) and SAM 3D Body (no convertible rows, gated).
- DINOv3 ViT and ConvNeXt (`dinov3`, `dinov3_convnext`).
- Everything built on DINOv3: `pointdit`, `insid3`, `track_on`, `flexglue`, `romav2`, `eomt` dinov3 variant.
- `vggt_omega` (FAIR NC research licence, gated=manual).
- RMBG-2.0.
- Everything under `data/gated_models`.

## No

- `monster`, `monster_plusplus`, `rt_monster_plusplus`. The MonSter Model License v1.0 says "Any commercial use, redistribution, or offering of services based on the MonSter Materials or derivatives thereof is prohibited unless expressly authorized in writing". Local file `src/fastforks/stereo/models/monster/LICENSE`.
- `mvsanywhere`: Niantic licence §3.1 (above). Local file `src/fastforks/mvs/models/mvsanywhere/LICENSE`.

## Owner decisions, grouped for bulk answers

1. **Project-level permissive licence, weights shipped by the same authors** (40 models, 34.7 GB).
   - Practice on HF is to treat these as covered: Meta's own HF copies of DETR carry `apache-2.0` with the same README sentence.
   - Recommendation: accept, but ship the repo LICENSE and say "licence of the source repository; the weights are not separately licensed".
   - Exceptions to keep out or label:
     - `retinaface`/`bisenet`: facexlib says "refer to their original LICENCEs". bisenet is trained on CelebAMask-HQ (NC dataset).
     - `lama`, `mobile_sam`: the HF tag comes from a third-party mirror only.
     - S-Lab NC `codeformer`/`matanyone`/`gimm_vfi`: if accepted, use the nc label.
     - `lvface`: the README says the models are "for non-commercial research purposes only", but the HF tag says mit. If accepted, use the nc label.
     - `segformer` face-parsing: "non-commercial research" without any licence text.
     - OpenAI CLIP: out-of-scope wording, no licence. Recommendation: do not host.
     - `foundationstereo` / Fast-FS research checkpoints (NVIDIA SCL-NC repo, research only). If accepted, use the nc label with the NVIDIA licence copy.
2. **Assumed** (28 models, 20.0 GB): nothing is stated.
   - Recommendation: do not host. Link the originals, or ask the authors.
   - torchvision is the big one (7 models). PyTorch explicitly disclaims a weights licence.
   - `unidepth_v2`/`unik3d`: LICENSE says "This software is released under CC BY-NC(-SA) 4.0". If accepted, label nc / nc-sa.

## Flags found during the audit

- `src/fastforks/depth/models/depthfm/LICENSE-MODEL` is broken: 15 bytes, `Entry not found`, an HF 404 body saved as the licence. The card ships it. Fix it before any release of depthfm (owner of the card).
- TripoSR: the API says gated=False now, but the card still has `extra_gated_fields`. Re-check right before upload.
- DA3-LARGE-1.1: the HF card says Apache 2.0, but the GitHub model table says CC BY-NC 4.0. Treated as nc.
- Tag/parent conflicts, all treated as nc:
  - Depth-Anything-V2 metric B/L and Distill-Any-Depth B/L (HF apache/mit, fine-tuned from CC-BY-NC B/L).
  - `prompt_depth_anything` L, `bridgedepth`, `omni_dc`, `resplat` base, `waft_stereo` NC variant.
  - `anysplat` (HF says MIT, but it is fine-tuned from VGGT-1B CC-BY-NC).
  - `pi3` (HF bsd-2-clause, but README: "Redistribution of the weights must maintain this restriction", CC BY-NC).
- NVIDIA Open Model License version drift: the C-RADIO cards link the June-2024 PDF, while the current web page is the Oct-2025 version. Ship the version the card links and keep its URL.
- Sapiens2 Agreement: "By clicking "I Accept"... or by using or distributing" means distributing is acceptance. Meta may terminate on breach and has an audit clause. Hosting binds the org to Meta's terms: **lawyer/owner**.
- The `clip` card claims MIT for the timm openai/laion weights. timm tags them apache-2.0 (LAION OpenCLIP = MIT upstream). Harmless, but the card and the repo should state one licence.

## What ships with each copy (per class)

All classes share this. The repo name follows `tools/weights_repos.toml`: `fastforks/<upstream-stem>-<dtype>`, plus a licence suffix for the labelled classes (below).

- `README.md` front matter:
  - `license:` (an HF id, or `other` + `license_name` + `license_link: LICENSE`).
  - `base_model: <upstream repo>` and `base_model_relation: quantized`. A dtype cast is treated as "quantized" on HF, which links the copy to the original in the model tree.
  - `tags: [fastforks, fp16|bf16, <licence class>]`.
- The README body:
  - "Converted from `<original URL>` (sha256 `<x>`) to `<dtype>` safetensors on `<date>` with `<conversion script>` (fastforks `<commit>`). Only the dtype/container changed; no retraining."
  - Then the original authors, the citation and the original licence statement, quoted with its link.
- `LICENSE` holds the original licence text, verbatim. Add `NOTICE` where the class requires one.
- Keep the conversion script in the repo, as the existing seedvr2 repos do.

| class | `license:` front matter | extra files | README must say | repo suffix | banner |
|---|---|---|---|---|---|
| Apache-2.0 | `apache-2.0` | LICENSE, the upstream NOTICE verbatim if one exists, plus our NOTICE line "Modified (dtype conversion) by fastforks, <date>" | changes made (Apache §4b) | none | none |
| MIT / BSD | `mit` / `bsd-3-clause` / `bsd-2-clause` | LICENSE with the original copyright line | copyright holder | none | none |
| CC-BY-NC-4.0 | `cc-by-nc-4.0` | LICENSE (the legal-code link is enough under CC; include the text anyway) | TASL attribution (title, author, source, licence) + "changes: dtype conversion" | `-nc` | "Non-commercial use only (CC BY-NC 4.0). Not for commercial products." |
| CC-BY-SA-4.0 | `cc-by-sa-4.0` | LICENSE | TASL + changes; "this converted file is licensed under CC BY-SA 4.0" | `-sa` | "Share-alike: copies and adaptations of these weights must stay CC BY-SA 4.0." |
| OpenRAIL(++)-M | `openrail++` / `creativeml-openrail-m` | LICENSE with Attachment A | "Use is subject to the use-based restrictions in paragraph 5 / Attachment A" | `-openrail` | "Use restrictions apply (Attachment A)." |
| NVIDIA OML / OMA | `other`, `license_name: nvidia-open-model-license` / `nvidia-open-model-agreement`, `license_link: LICENSE` | LICENSE (the version the upstream card links) + NOTICE "Licensed by NVIDIA Corporation under the NVIDIA Open Model License" / "... Agreement." | the NOTICE line; commercial use allowed; guardrail terms | `-nvidia` | "NVIDIA Open Model License: read before use." |
| Sapiens2 (Meta) | `other`, `license_name: sapiens2-license`, `license_link: LICENSE` | LICENSE (the full Agreement) | "Distributed under the Sapiens2 License; the use restrictions in it apply to you" | `-meta` | "Custom Meta licence with use restrictions." |
| Apple AMLR | `apple-amlr` (an existing HF id) | LICENSE | "<Model> is licensed under the Apple Machine Learning Research Model License Agreement."; "Model Derivative: fp16 conversion of <x>" | `-research` | "Research use only." |
| NVIDIA SCL-NC (SegFormer) | `other`, `license_name: nvidia-source-code-license-nc` | LICENSE (complete copy, §3.1) | research / non-commercial only | `-nc` | the same as NC |

## Hosting NC / SA / custom copies in a commercial-friendly org

- **The risk.** A user who filters `fastforks/*` as "permissive" can pull an NC file into a product. Also, the fastforks loader resolves URLs silently, so users never see the README.
- **Mitigations**:
  - a licence suffix in the repo name (`-nc`, `-sa`, `-openrail`, `-nvidia`, `-meta`, `-research`);
  - the exact `license:` id, so HF filters work;
  - a one-line banner at the top of the README;
  - separate HF collections ("permissive" vs "restricted");
  - in the loader, a printed/logged licence line on first download of a non-permissive file, plus a `fastforks` API field per variant (the card already has `[licence]`).
- **SA**: only the converted file inherits BY-SA. The fastforks code that loads it does not, because it is not an Adaptation of the weights. A user's fine-tune of it would be. No gate or "accept terms" is allowed on a BY-SA repo (no additional restrictions).
- **NC**: the copy itself stays NC. Hosting NC files for free does not breach NC. Selling access, or bundling them in a paid product, would.
- **Custom (NVIDIA/Meta)**:
  - Redistributing makes the org a licensee: there is acceptance by distribution, termination on breach or litigation, and an audit clause (Meta).
  - These terms bind the org that hosts the files: **lawyer/owner**.
  - Also for **lawyer/owner**: whether the fastforks org should host these at all, or link the originals (they are already ungated on HF and only gain fp16 size).
- **HF ToS**:
  - The uploader warrants "ownership, control, and responsibility for the Content you post". Content "is intended to remain under the terms of such license".
  - HF "may remove your Content at any time, at our sole discretion".
  - The content policy lists "Content that infringes the intellectual property rights of a third party" and "Hosting excessive or irrelevant data in repositories".
  - So a takedown hits single repos. An unclear-licence repo is a risk for the org's standing, not only for that repo.

## Hugging Face: limits

Sources: hub docs storage-limits, rate-limits, download-analytics, billing, pricing, the ToS and the content policy (fetched 2026-12-07).

- **Storage**:
  - Free user or org: public storage is "Best-effort". The docs say: "Beyond the first few gigabytes, please use this resource responsibly by uploading content that offers genuine value to other users. If you need substantial storage space, you will need to upgrade".
  - PRO: up to 10 TB public. Team: 12 TB base + 1 TB/seat. Enterprise: 200 TB base.
  - Add-on: $12/TB/month, paid plans only.
  - Private storage: 100 GB free.
  - Old versions referenced by history count; deleted files only free space after a super-squash (≤ 36 h to show).
- **Files**:
  - Hard limit 500 GB per file; recommended < 200 GB ("huge files are not cached by [CloudFront]").
  - < 100k files per repo, < 10k entries per folder, about 50-100 files per commit.
  - No per-repo size limit, and no hard limit on commits ("degrade after a few thousand").
- **Rate limits**, per 5-minute window:
  - Resolvers (`/resolve/`): 3,000 anonymous per IP, 5,000 free user, 12,000 PRO, 20,000 Team.
  - API: 500 / 1,000 / 2,500 / 3,000.
  - A 429 comes with a `RateLimit` header (`huggingface_hub` ≥ 1.2 waits automatically).
  - For orgs, the limits apply per member, so the downloader's plan counts, not ours.
  - Repo creation and commit rate limits exist but are undocumented.
- **Bandwidth**:
  - "Egress and CDN included at no extra cost". An egress allowance exists per plan for the downloading account (Download Analytics shows it "per member"), but no number is published.
  - There is no publisher-side bandwidth cap or fee in the docs.

## Hugging Face: download statistics

- **Counting**: the Hub counts server-side. "Every HTTP request to these files, including `GET` and `HEAD`, will be counted as a download."
  - Only query files are counted: by default `config.json`, `config.yaml`, `hyperparams.yaml`, `params.json`, `meta.yaml`, or the library's `countDownloads` filter (diffusers: top-level `*.safetensors`; GGUF: every file).
  - There is no dedup and no anonymous/authenticated split in the public count.
  - A `.huggingface.yaml` `download_counts` setting is not in the current docs.
- **A safetensors-only repo with no `config.json` counts nothing.** Our existing `fastforks/seedvr2-3b-bf16` shows `downloads: 0, downloadsAllTime: 0` via the API.
  - The fastforks loader GETs `/resolve/main/<name>.safetensors`, which is not a query file, so it is not counted.
  - It caches the file, so even a counted file would measure first installs, not runs.
- **Fix, one of**:
  - (a) Add a small `config.json` (source URL, sha256, dtype, fastforks version) to every repo, and have the loader resolve it (GET or HEAD) once per first download.
  - (b) Register a `fastforks` library in huggingface.js `model-libraries.ts` with `countDownloads: path_extension:"safetensors"`, and set `library_name: fastforks` in the front matter. This needs an upstream PR.
  - Option (a) works today; (b) is cleaner.
- **Who sees what**:
  - The public sees "Downloads last month" on each repo page. The API gives `downloads` (30 days) and `downloadsAllTime`.
  - Per-repo daily history (CSV / API) needs Publisher Analytics, Team or Enterprise only.
  - Request-level logs with path, hashed user/IP, country and user-agent are an Enterprise Plus add-on.
  - Free orgs get no per-file or per-day breakdown.

## Google Drive vs Hugging Face download speed (measured)

Setup: 2026-12-07 00:10 CET, this machine (wired `enp7s0`), `curl -sSL --max-time 90 --max-filesize 400000000`, anonymous. Two runs each, files deleted after each run.

Command: `curl -sSL --max-time 90 --max-filesize 400000000 -A licence-audit -o F -w '%{http_code} %{time_starttransfer} %{time_total} %{size_download} %{speed_download}' URL`

| host | file | size MB | TTFB s (run 1 / 2) | MB/s (run 1 / 2) |
|---|---|---|---|---|
| Google Drive (`drive.usercontent…&confirm=t`) | CREStereo ETH3D | 21.7 | 1.96 / 2.01 | 7.6 / 7.3 |
| Google Drive | RT-DETRv4-M | 317.9 | 1.11 / 1.07 | 26.1 / 28.1 |
| Google Drive | NAFNet GoPro | 271.8 | 0.96 / 0.85 | 28.2 / 31.0 |
| HF (timm, xet/CDN) | convnext_base | 354.4 | 0.57 / 0.20 | 33.4 / 34.6 |
| HF | hgnetv2_b6 | 301.8 | 0.60 / 0.18 | 32.8 / 34.4 |
| HF | hgnetv2_b0 | 24.1 | 0.19 / 0.18 | 26.0 / 26.3 |

- **Reliability**: 12/12 runs gave HTTP 200 with the right size.
- **Large files**: HF is about 15-25 % faster than Google Drive (about 34 vs 28 MB/s). Both are probably near this line's limit.
- **Small files**: HF is about 3.5× faster. Google Drive's 1-2 s time to first byte dominates.
- **Interstitials**: with the `drive.usercontent.google.com/download?...&confirm=t` URL form (the one the cards use), there was none.
  - The old `drive.google.com/uc?export=download&id=` form returns a 2.4 KB HTML page: "Virus scan warning ... too large for Google to scan for viruses".
  - No quota error was seen in these 6 Google Drive runs. Google Drive's per-file "too many users have viewed or downloaded this file" quota is an undocumented 24 h limit and could not be provoked here.

Google-Drive-hosted convertible weights:

| models | verdicts |
|---|---|
| crestereo (not convertible), `dfine` (DEIM / RT-DETRv4), `flowseek`, `waft`, `cfnet`, `defom_stereo`, `great_igev`, `gwcnet`, `igev_plusplus`, `igev_stereo`, `selective_igev` | assumed |
| `isnet`, `u2net`, `mvsplat`, `dat`, `drct`, `hat`, `nafnet`, `foundationstereo`, `c_foundationstereo` research | project-level |

Others on Google Drive that are not in the convertible set: `ema_vfi`, `rife`, `span`, `fast_acvnet`, `nmrf`, `psmnet`, `aanet`, `flowformer`.

## What could bite at 150-300 GB across 45+ repos, and the rollout order

- **Storage**: about 150-190 GB is far past "the first few gigabytes" of best-effort free public storage. A free org can be asked to upgrade, or be throttled or unranked under "Hosting excessive or irrelevant data".
  - Mitigations: PRO on the owning account, or Team (12 TB); show real use (download counts, see above) early; avoid duplicate dtypes (only fp16 or bf16 per model, not both); never re-upload changed files without a squash.
- **Commit/repo-creation rate limits** (undocumented): create repos in batches of about 10, one commit per repo (README + LICENSE + NOTICE + config.json + weights in a single `upload_folder`).
- **Downloaders**: anonymous users get 3,000 resolves per 5 minutes per IP. That is fine for fastforks: about 1-3 resolves per model.
- **Licence/ToS**: one bad repo (an unclear licence, or a gated parent copied) invites a takedown or a complaint against the whole org. Hence no assumed-licence repos, and labelled suffixes for the rest.
- **Rollout order**:
  1. Explicit Apache/MIT/BSD weights from the authors (anycalib, DINOv2, SAM/SAM 2/EdgeTAM, TAPIR/TAPNext, TotalSegmentator, RF-DETR, DETR, HF-tagged author repos). Add `config.json` counting from the first repo.
  2. timm redistributor-declared permissive ones.
  3. CC-BY-NC (`-nc`) and the CC-BY-SA nnFoundation (`-sa`).
  4. OpenRAIL (`-openrail`) after the depthfm LICENSE-MODEL fix.
  5. NVIDIA/Meta custom, after the **lawyer/owner** call.
  6. Project-level groups, only after the owner's bulk decision.
  7. Never: assumed, no, gated.
