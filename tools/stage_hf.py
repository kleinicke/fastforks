"""Stage our Hugging Face repos (kernel binaries, golden outputs, converted weights) in a local directory (no upload).

    uv run python tools/stage_hf.py kernels OUT [--from build/kernels --from DIR2 ...] [--only-hip] [--standin]
    uv run python tools/stage_hf.py goldens OUT --from $FASTFORKS_GOLDEN_PATH [--from DIR2 ...] [--skip-missing]
        [--standin]
    FASTFORKS_WEIGHTS_PATH=... uv run python tools/stage_hf.py mirrors OUT [--standin]
    FASTFORKS_WEIGHTS_PATH=... uv run python tools/stage_hf.py weights OUT [--standin]
    uv run python tools/stage_hf.py cards OUT
    uv run python tools/stage_hf.py cards --check-live
    uv run python tools/stage_hf.py create CARDS_DIR [--dry-run] [--batch 20] [--pause 60]

`kernels` copies the files the committed `manifest.toml`s list (hash- and size-checked) to `OUT/<lib>/<file>`, the
layout of the manifests' `url`, and writes the repo card. With `--only-hip` it copies the builds for AMD GPUs
only; the card still lists every build. `goldens` copies each hash-checked local `<ref>.npz` to
`OUT`, using the reference's `file` entry if present, with a card listing the model each output comes from.
`mirrors` copies the weights whose card entry has `mirror = true` from the local weight
store (hash-checked) to `OUT/<family>/<file>`, with a card naming each file's licence and original URL (the first
mirrors, `mirror = true`; no card uses it since 2026-11-15, the repo is private). `weights` stages one repo per
distinct weight file, named after the weights
(`tools/weights_repos.toml`, only weights we changed; cards point at it by `url`), as `OUT/<repo>/` with symlinks to
the hash-checked local files, the upstream licence files and a README naming source, licence, SHA-256 and the cards
that use it. The tool prints the upload command; it never uploads.

`cards` writes one model card (README.md only, no weights) per model family to `OUT/<repo name>/README.md`, the
repos `fastforks/<family>`, from the model cards, the golden tolerances, `docs/benchmarks.md` and `docs/data/`, and
prints the repo ids. Each card ends with a comment naming the fastforks commit and date it was staged from.
`cards --check-live` downloads the published card of every repo (anonymously, read-only), prints the repos whose
card differs from the freshly staged one (the commit comment is ignored) and exits 1 if there are any.

`create` makes the (empty) model repos `fastforks/<dir>` for the sub-directories of a staged directory (e.g. of
`cards`), in batches of `--batch` (default 20) with `--pause` seconds between batches and exponential backoff on
HTTP 429. It is resumable: repos that already exist are skipped, so after an interruption run the same command
again. `--dry-run` only prints what it would create (no token needed). Creating needs `HF_TOKEN` and the
maintainers' OK; it never uploads files.

With `--standin`, OUT is the root of a local stand-in for huggingface.co and the repo is staged at
`OUT/<repo>/resolve/main/` (datasets under `OUT/datasets/`); `FASTFORKS_HF_ENDPOINT=file://OUT` then makes fastforks
download from it exactly as it will from the published repos.
"""

# ruff: noqa: ISC004, SLF001, D205, C901, PLR0913  # f-string lists; private gen_docs renderers; wrapped docstring summaries; `main` dispatches subcommands
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.request
from http import HTTPStatus
from pathlib import Path
from typing import TYPE_CHECKING

if sys.version_info >= (3, 11):
    import tomllib
else:  # Python 3.10: fastforks-core depends on tomli there
    import tomli as tomllib

import gen_docs
import goldens as store
from build_kernels import check_glibc, check_no_home_path
from fastforks._core import licences, registry
from fastforks._core.errors import WeightsError
from fastforks._core.files import MIRROR_URL, WEIGHTS_REPO_URL, FileSpec, locate, sha256_of
from fastforks._core.registry import WEIGHTS_PATH_ENV
from fastforks._core.sizes import card_size_lines

if TYPE_CHECKING:
    from collections.abc import Callable

    from fastforks._core.cards import ModelCard, Variant

ROOT = Path(__file__).resolve().parents[1]
KERNELS = ROOT / "src" / "fastforks" / "kernels"
WEIGHTS_REPOS = Path(__file__).with_name("weights_repos.toml")
GITHUB = "https://github.com/kleinicke/fastforks"
KERNELS_REPO = "https://huggingface.co/fastforks/kernel-libs"
HF_URL = r"https://huggingface\.co/([^/]+/[^/]+)/resolve/"
RESERVED_REPOS = frozenset({"kernels", "goldens", "reference-outputs", "mirrors", "fastforks"})
REPOS = {
    "kernels": ("fastforks/kernel-libs", "model"),
    "goldens": ("fastforks/reference-outputs", "dataset"),
    "mirrors": ("fastforks/mirrors", "model"),
    "weights": ("fastforks/<weights>", "model"),
    "cards": ("fastforks/<family>", "model"),
}


def _check(src: Path, sha256: str, size: int | None = None) -> None:
    if not src.is_file():
        sys.exit(f"missing: {src}")
    if size is not None and src.stat().st_size != size:
        sys.exit(f"{src}: size {src.stat().st_size}, manifest says {size}")
    if sha256_of(src) != sha256:
        sys.exit(f"{src}: SHA-256 differs from the recorded one")


def stage_kernels(srcs: list[Path], out: Path, *, only_hip: bool = False) -> list[str]:
    """Verify all platform builds (or those for AMD GPUs) before creating the staging directory."""
    copies: list[tuple[Path, Path]] = []
    missing = []
    rows = []
    for manifest in sorted(KERNELS.glob("*/manifest*.toml")):  # + manifest.compat.toml (older-driver builds)
        m = tomllib.loads(manifest.read_text(encoding="utf-8"))
        lib = m["name"]
        amd = m.get("os", "").startswith("hip")  # Linux or Windows
        for f in m["files"].values() if amd or not only_hip else ():
            name = Path(lib) / f["name"]
            src = _find_pinned(srcs, name, f["sha256"], f["size"])
            if src is None:
                missing.append(str(name))
            else:
                check_no_home_path(src)
                if name.suffix == ".so" and manifest.stem in {"manifest", "manifest.compat", "manifest.hip"}:
                    check_glibc(src)
                copies.append((src, out / name))
        targets, toolkit = ", ".join(m["files"]), m["toolkit"]
        if amd:
            toolkit = f"HIP {toolkit}" + (", Windows" if m["os"] == "hip-windows" else "")
        rows.append(f"| `{lib}` | {m['build_id']} | {toolkit} | {targets} | {m['licence']} | {m['derived_from']} |")
    if missing:
        sys.exit("Missing kernel binaries or incorrect size or SHA-256:\n" + "\n".join(missing))
    for src, dest in copies:
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, dest)
    for name in ("LICENSE", "THIRD_PARTY_NOTICES.md"):
        shutil.copyfile(ROOT / name, out / name)
    return rows


def _find_pinned(srcs: list[Path], name: str | Path, sha256: str, size: int | None = None) -> Path | None:
    """Find the first matching build or reference across local source directories."""
    for root in srcs:
        path = root / name
        if path.is_file() and (size is None or path.stat().st_size == size) and sha256_of(path) == sha256:
            return path
    return None


def stage_goldens(srcs: list[Path], out: Path, *, skip_missing: bool = False) -> list[str]:
    """Copy the golden outputs (hash-checked, first matching source directory); return the card's table rows.

    With `skip_missing`, refs with no matching local file are reported on stderr and left out (partial staging).
    """
    cards = {v.ref: (card, v) for t in registry.TASKS for card, v in registry.cards(t).values()}
    rows = []
    out.mkdir(parents=True, exist_ok=True)
    for refs in (fam["refs"] for fam in store.load_all(registry.TASKS).values()):
        for ref, entry in sorted(refs.items()):
            if ref not in cards:
                sys.exit(f"{ref}: no card variant (a stale golden ref?)")
            # its own file, then any per-OS golden (`<ref>.windows.npz`)
            files = [(name, sha) for _, name, sha in store.golden_files(ref, entry)]
            found = [(src, name) for name, sha in files if (src := _find_pinned(srcs, name, sha))]
            if len(found) < len(files):
                missing = ", ".join(name for name, sha in files if _find_pinned(srcs, name, sha) is None)
                if skip_missing:
                    print(f"skipped (no local file with the recorded SHA-256): {missing}", file=sys.stderr)
                    continue
                sys.exit(f"{missing}: no file with the recorded SHA-256 in {', '.join(map(str, srcs))}")
            for src, name in found:
                shutil.copyfile(src, out / name)
            card, v = cards[ref]
            st = card.status(v)
            rows.append(f"| `{ref}` | {card.family} | {card.licence.code} | {st.weights} | {entry['upstream']} |")
    shutil.copyfile(ROOT / "LICENSE", out / "LICENSE")
    return rows


def mirrored() -> dict[str, list[tuple[ModelCard, Variant, FileSpec]]]:
    """`<family>/<file>` -> [(card, variant, spec)] of every weight file mirrored in `fastforks/mirrors`."""
    out: dict[str, list[tuple[ModelCard, Variant, FileSpec]]] = {}
    for t in registry.TASKS:
        for card, v in registry.cards(t).values():
            for spec in v.weights:
                if spec.mirror is not None and spec.mirror.startswith(prefix := MIRROR_URL.partition("{group}")[0]):
                    path = spec.mirror.removeprefix(prefix)
                    out.setdefault(path, []).append((card, v, spec))
    return out


def stage_mirrors(out: Path) -> list[str]:
    """Copy the mirrored weights from the local weight store; return the card's table rows."""
    rows = []
    for path, uses in sorted(mirrored().items()):
        card, _, spec = uses[0]
        try:
            src = locate(spec, group=card.family, env_var=WEIGHTS_PATH_ENV, allow_download=False)
        except WeightsError as e:
            sys.exit(f"{path}: {e}")
        (out / path).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, out / path)
        lic = {licences.weights_licence(lic.weights, lic.code) for lic in (c.variant_licence(v) for c, v, _ in uses)}
        refs = ", ".join(f"`{v.ref}`" for _, v, _ in uses)
        rows.append(f"| `{path}` | {refs} | {' / '.join(sorted(lic))} | {spec.url} |")
    shutil.copyfile(ROOT / "LICENSE", out / "LICENSE")
    return rows


def weights_repos() -> dict[str, dict]:
    """`tools/weights_repos.toml`: repo name -> its table (title, licence, files name -> sha256, ...)."""
    return {k: v for k, v in tomllib.loads(WEIGHTS_REPOS.read_text(encoding="utf-8")).items() if k != "discuss_later"}


def weight_users() -> dict[str, list[tuple[ModelCard, Variant, FileSpec]]]:
    """SHA-256 -> [(card, variant, spec)] of every weight file of every card."""
    out: dict[str, list[tuple[ModelCard, Variant, FileSpec]]] = {}
    for t in registry.TASKS:
        for card, v in registry.cards(t).values():
            for spec in v.weights:
                out.setdefault(spec.sha256, []).append((card, v, spec))
    return out


def weights_repo_of(spec: FileSpec) -> tuple[str, str] | None:
    """(repo, file) of the weights repo `spec` points at by its `url` or its `mirror`, `None` for none."""
    pattern = re.escape(WEIGHTS_REPO_URL).replace(r"\{repo\}", "([a-z0-9-]+)").replace(r"\{name\}", "([^/]+)")
    for url in (spec.url, spec.mirror):
        if url and (m := re.fullmatch(pattern, url)) and m[1] not in RESERVED_REPOS:
            return m[1], m[2]
    return None


def _mib(size: int) -> str:
    return f"{size / 2**20:,.1f} MiB" if size < 2**30 else f"{size / 2**30:,.2f} GiB"


def render_weights_card(repo: str, meta: dict, users: dict[str, list[tuple[ModelCard, Variant, FileSpec]]]) -> str:
    """README.md of the weights repo `fastforks/<repo>`."""
    files = [(name, sha, users[sha]) for name, sha in meta["files"].items()]
    lic = meta["licence"]
    converted = meta.get("converted")
    refs = sorted({(card.family, v.ref) for _, _, uses in files for card, v, _ in uses})
    front = {"license": _HF_LICENCES[lic], "tags": f"[fastforks, weights, {KIND_TAGS['weights']}]"}
    lines = ["---", *(f"{k}: {v}" for k, v in front.items()), "---", f"# {meta['title']}", ""]
    what = "converted to safetensors (see Source)" if converted else "an unchanged, byte-identical copy"
    lines += [
        f"Weights by {meta['by']}, {what}, hosted for [fastforks]({GITHUB}). This repo is named after the weights,",
        "not after a model: every fastforks model that uses these exact bytes (same SHA-256) points here.",
        "",
        "## Files",
        "",
        "| file | size | SHA-256 |",
        "|---|---|---|",
        *(f"| `{n}` | {_mib(uses[0][2].size or 0)} ({uses[0][2].size} bytes) | `{sha}` |" for n, sha, uses in files),
        "",
        "## Source",
        "",
        f"- Upstream: {meta['upstream']}",
        f"- Original file: {meta['source']}",
        f"- {converted}"
        if converted
        else "- Byte-identical copy of the original file: nothing was retrained, converted or changed.",
        *([f"- Precision: {meta['precision']}."] if "precision" in meta else []),
        *(
            [f"- Conversion script: `{Path(meta['script']).name}` in this repo (also `{meta['script']}` in fastforks)."]
            if "script" in meta
            else []
        ),
        "",
        "## Licence",
        "",
        f"{lic}, the authors' licence: {meta['licence_url']}",
        "",
        f"Evidence that it covers the weights: {meta['licence_evidence']}",
        "",
        f"`{'`, `'.join(meta['licence_files'])}` in this repo: the upstream licence text, kept as the licence requires"
        + ("; `NOTICE`: what we changed." if "notice" in meta else "."),
        f"Copyright stays with the authors. {'Converted' if converted else 'Mirrored'} by the fastforks maintainers;"
        " fastforks is not affiliated with the authors.",
        "",
        "## Used by",
        "",
        "| fastforks model | family |",
        "|---|---|",
        *(f"| `{ref}` | {fam} |" for fam, ref in refs),
        "",
        "## How fastforks downloads it",
        "",
        "fastforks downloads the file on first use and checks it against the SHA-256 above (nothing unverified is",
        "loaded); `fastforks download MODEL` fetches it ahead of time.",
    ]
    if converted:
        lines.append("These converted files exist only here, so this repo is the download URL in the model cards.")
    else:
        lines.append("The authors' URL comes first; this repo is the fallback when that URL fails.")
    lines += [
        "Without fastforks: `hf download fastforks/" + repo + " " + files[0][0] + "`.",
        "",
        source_line(),
    ]
    return "\n".join(lines) + "\n"


def stage_weights(out: Path, *, standin: bool = False) -> list[str]:
    """Stage every weights repo; returns the repo ids.

    `OUT/<repo>/` (stand-in: `OUT/fastforks/<repo>/resolve/main/`) gets symlinks to the hash-checked local weights,
    the licence files and a README.
    """
    users, src_root = weight_users(), ROOT / "src" / "fastforks"
    ids = []
    for repo, meta in sorted(weights_repos().items()):
        if repo in RESERVED_REPOS or repo in {repo_name(f) for f in _families()}:
            sys.exit(f"{repo}: reserved or a family's card repo")
        d = out / "fastforks" / repo / "resolve" / "main" if standin else out / repo
        d.mkdir(parents=True)
        for name, sha in meta["files"].items():
            if sha not in users:
                sys.exit(f"{repo}/{name}: no card pins {sha}")
            card, _, spec = users[sha][0]
            try:
                src = locate(spec, group=card.family, env_var=WEIGHTS_PATH_ENV, allow_download=False)
            except WeightsError as e:
                sys.exit(f"{repo}/{name}: {e}")
            _check(src, sha, spec.size)
            (d / name).symlink_to(src.resolve())
        for published, path in meta["licence_files"].items():
            shutil.copyfile(src_root / path, d / published)
        if "script" in meta:
            shutil.copyfile(ROOT / meta["script"], d / Path(meta["script"]).name)
        if "notice" in meta:
            (d / "NOTICE").write_text(meta["notice"], encoding="utf-8")
        (d / "README.md").write_text(render_weights_card(repo, meta, users), encoding="utf-8")
        ids.append(f"fastforks/{repo}")
    return ids


# `library_name: fastforks`: without it the hub takes the `kernels` tag for the huggingface/kernels library, whose
# download counter only counts `_ops.py` requests, so the config.json HEAD of `files.count_download` never counted.
KERNELS_CARD = """\
---
license: other
license_name: per-library
library_name: fastforks
tags: [cuda, rocm, kernels, fastforks, fastforks-kernels]
---
# fastforks kernels

Prebuilt kernels of the [fastforks](https://github.com/kleinicke/fastforks) `mode="kernels"` backends for
NVIDIA (CUDA) and AMD (ROCm / HIP) GPUs, one file per library, build and GPU architecture. fastforks
downloads them on demand and checks each against the SHA-256 in the library's manifest; nothing here is loaded without
that check.

The builds marked "HIP ..., Windows" are tested on RDNA 3 and, until somebody has run them there, off by default on RDNA 4
([how to help](https://github.com/kleinicke/fastforks/blob/dev/v0.5.2/docs/OTHER_GPUS.md#help-test-amd-kernels-on-windows)).

Our kernel code is Apache-2.0 (`LICENSE`). Libraries built against CUTLASS headers (until v0.5.1) also contain CUTLASS
code (BSD-3-Clause, see `THIRD_PARTY_NOTICES.md`). The toolkit and host compiler of every build are in its manifest.

| library | build | CUDA or HIP | targets | licence | derived from |
|---|---|---|---|---|---|
"""

GOLDENS_CARD = """\
---
license: other
license_name: per-model
tags: [stereo, test-data, fastforks]
---
# fastforks reference outputs

Reference outputs for the [fastforks](https://github.com/kleinicke/fastforks) parity tests: the disparity of each
model variant's original implementation (pinned commit, CPU float32) on the synthetic stereo pair of `tests/synth.py`.
The input pair and the files' layout are ours (Apache-2.0, `LICENSE`); each output is produced by the model and weights
named below, under their licences.

| file | family | code licence | weights | original |
|---|---|---|---|---|
"""


MIRRORS_CARD = """\
---
license: other
license_name: per-file
tags: [stereo, weights, fastforks, fastforks-weights]
---
# fastforks weight mirrors

Byte-identical copies of model weights for [fastforks](https://github.com/kleinicke/fastforks), used only when the
original URL below fails; fastforks checks each file against the SHA-256 in the model's card. We mirror only weights
whose licence allows redistribution; each file stays under its own licence (below, from the model card). We did not
train or change any of them.

| file | variants | weights licence | original URL |
|---|---|---|---|
"""


# ---- model cards (one HF model repo per family) ----

_HF_LICENCES = {
    "MIT": "mit",
    "Apache-2.0": "apache-2.0",
    "BSD-2-Clause": "bsd-2-clause",
    "BSD-3-Clause": "bsd-3-clause",
    "GPL-3.0-only": "gpl-3.0",
    "CC-BY-4.0": "cc-by-4.0",
    "CC-BY-NC-4.0": "cc-by-nc-4.0",
    "CC-BY-NC-SA-4.0": "cc-by-nc-sa-4.0",
    "CC-BY-NC-ND-4.0": "cc-by-nc-nd-4.0",
    "CC-BY-SA-4.0": "cc-by-sa-4.0",
    "CC-BY-SA-3.0": "cc-by-sa-3.0",
    "CC-BY-NC-SA-3.0": "cc-by-nc-sa-3.0",
    "CC0-1.0": "cc0-1.0",
    "ISC": "isc",
    "Zlib": "zlib",
    "Unlicense": "unlicense",
    "WTFPL": "wtfpl",
    "LicenseRef-CreativeML-OpenRAIL-PlusPlus-M": "openrail++",
    "LicenseRef-CreativeML-OpenRAIL-M": "creativeml-openrail-m",
}
SEE_CARD = "see-model-card"  # `license_name` when the terms are a combination: they are spelled out in the card body
# Fine-tuned from Stable Diffusion 2: its CreativeML OpenRAIL++-M use restrictions pass down to the weights.
SD2_DERIVED = frozenset({"lotus", "stablenormal", "marigold_normals"})
# `base_model:` front matter only where the weights file is fetched from the original authors' own HF repo (not a
# timm / community re-upload, not a backbone): family -> owners of the author repos. Extend only when certain.
AUTHOR_HF = {
    **dict.fromkeys(
        ("dinov3", "dinov3_convnext", "sam3", "vggt", "vggt_omega", "mapanything", "cotracker"), "facebook"
    ),
    **dict.fromkeys(("sapiens", "sapiens2", "sapiens2_normal", "sapiens2_pose", "mask2former"), "facebook"),
    **dict.fromkeys(
        ("depth_anything_v2", "depth_anything_3", "prompt_depth_anything", "video_depth_anything"), "depth-anything"
    ),
    "oneformer": "shi-labs", "clipseg": "CIDAS", "owlv2": "google", "tipsv2": "google", "moge": "Ruicheng",
    "marigold": "prs-eth", "marigold_normals": "prs-eth", "nnfoundation": "MIC-DKFZ", "nninteractive": "MIC-DKFZ",
    "nsfw_vit": "Falconsai", "document_figure": "docling-project", "ben2": "PramaLLC", "birefnet": "ZhengPeng7", "c_radio": "nvidia",  # noqa: E501
    "c_foundationstereo": "nvidia", "grounding_dino": "IDEA-Research", "lingbot_depth": "robbyant",
    "cellpose_sam": "mouseland",
    "triposr": "stabilityai",
    "lingbot_map": "robbyant", "alltracker": "aharley", "stablenormal": "Stable-X", "lotus": "jingheya",
    "efficientvit_sam": "mit-han-lab", "metric3d": "JUGGHM", "unidepth_v2": "lpiccinelli", "unik3d": "lpiccinelli",
    "vitmatte": "hustvl", "ppocrv5": "PaddlePaddle",
}  # fmt: skip
KIND_TAGS = {"cards": "fastforks-card", "weights": "fastforks-weights", "kernels": "fastforks-kernels"}
_PIPELINE = {
    "stereo": "depth-estimation",
    "flow": "image-to-image",
    "depth": "depth-estimation",
    "features": "image-feature-extraction",
    "classification": "image-classification",
    "segmentation": "image-segmentation",
    "promptable_segmentation": "mask-generation",
    "detection": "object-detection",
    "multiview": "image-to-3d",
    "pose": "keypoint-detection",
    "matching": "image-to-image",
    "matting": "image-segmentation",
    "retrieval": "image-feature-extraction",
    "calibration": "image-feature-extraction",  # no camera-calibration pipeline on the Hub
    "tracking": "keypoint-detection",  # no point-tracking pipeline on the Hub: query points tracked over time
    "interpolation": "image-to-image",  # no frame-interpolation pipeline on the Hub: two frames -> the middle one
    "restoration": "image-to-image",
    "edges": "image-to-image",  # no line-detection pipeline on the Hub
    "volume": "image-segmentation",
    "ocr": "image-to-text",
    "vision_language": "image-text-to-text",
}
_TASK_TAGS = {
    "stereo": ["stereo", "stereo-matching", "disparity"],
    "flow": ["optical-flow", "motion-estimation"],
    "depth": ["mono-depth", "monocular-depth"],
    "features": ["backbone", "feature-extraction"],
    "classification": ["image-classification"],
    "segmentation": ["semantic-segmentation"],
    "promptable_segmentation": ["segment-anything", "promptable-segmentation"],
    "detection": ["object-detection", "instance-segmentation"],
    "multiview": ["multi-view-stereo", "3d-reconstruction", "camera-pose-estimation"],
    "pose": ["pose-estimation", "human-pose-estimation", "keypoint-detection"],
    "matching": ["dense-matching", "image-matching", "feature-matching"],
    "matting": ["background-removal", "dichotomous-image-segmentation", "matting"],
    "tracking": ["point-tracking", "tracking-any-point", "video"],
    "interpolation": ["frame-interpolation", "video-frame-interpolation", "video"],
    "retrieval": ["image-retrieval", "visual-place-recognition", "global-descriptor"],
    "calibration": ["camera-calibration", "single-image-calibration", "gravity-estimation"],
    "restoration": ["super-resolution", "image-upscaling", "image-restoration"],
    "edges": ["edge-detection", "line-art", "controlnet-preprocessor"],
    "volume": ["medical-imaging", "3d-segmentation", "ct-segmentation"],
    "vision_language": ["image-captioning", "ocr", "object-detection", "phrase-grounding"],
    "ocr": ["ocr", "text-recognition", "text-detection"],
}
_SNIPPET = {
    "stereo": 'result = model("left.png", "right.png")\nresult.{out}  # [H, W] float32 tensor, input resolution',
    "flow": (
        'result = model("frame1.png", "frame2.png")\nresult.{out}  # [2, H, W] float32 tensor: dx, dy in input pixels'
    ),
    "depth": (
        'result = model("room.jpg")\nresult.{out}  # [H, W] float32 tensor; result.kind says what the maps mean\n'
        '# models that take a camera: model("room.jpg", intrinsics=K), K [3, 3] in pixels'
    ),
    "features": 'result = model("photo.jpg", size=518)\nresult.{out}  # tokens [N, C], as Hugging Face\'s output',
    "classification": 'result = model("photo.jpg")\nresult.top(5)  # top-5 classes',
    "segmentation": 'result = model("photo.jpg")\nresult.labels  # [H, W] per-pixel class index',
    "promptable_segmentation": (
        'result = model("photo.jpg", input_points=[[x, y]], input_labels=[1])\nresult.masks  # [M, H, W] bool\n'
        '# SAM 3 (text prompts): model("photo.jpg", text="coin") -> boxes, scores, masks'
    ),
    "detection": 'result = model("photo.jpg")\nresult.boxes, result.scores, result.labels  # [N, 4], [N], [N]',
    "multiview": (
        'result = model(["view0.jpg", "view1.jpg", "view2.jpg"])  # the views of one scene, no cameras needed\n'
        "result.{out}  # [V, H, W] float32 tensor; result.kind says what the maps mean"
    ),
    "matching": ('result = model("view1.jpg", "view2.jpg")\nresult.{out}  # [2, H1, W1] float32: x, y in view2 pixels'),
    "edges": 'result = model("photo.jpg")\nresult.{out}  # [H, W] float32 in [0, 1], 1 = line, input resolution',
    "volume": (
        "result = model(ct, spacing=spacing)  # ct: [D, H, W] float32 HU volume; spacing: (z, y, x) in mm\n"
        "result.{out}  # [D, H, W] uint8 label per voxel; result.class_names[k] names label k"
    ),
    "vision_language": 'result = model("photo.jpg", prompt="<CAPTION>")\nprint(result.parsed["<CAPTION>"])',
    "ocr": (
        'result = model("receipt.jpg")\nresult.texts  # the text lines in reading order\n'
        "result.boxes, result.scores  # [N, 4, 2] quads in input pixels, [N] confidences"
    ),
    "matting": 'result = model("photo.jpg")\nresult.{out}  # [H, W] float32 in [0, 1], input resolution',
    "retrieval": (
        'result = model("photo.jpg")\nresult.{out}  # [D] float32, unit norm\n'
        "# fastforks.retrieval.top_k(queries, database, k=5): the nearest database images"
    ),
    "calibration": (
        'result = model("photo.jpg")\nresult.{out}  # [3, 3] float32 K in input pixels\n'
        "# result.roll, result.pitch, result.vfov (radians), result.gravity [3]: where the model estimates them"
    ),
    "tracking": (
        "result = model(frames, [[0, x, y]])  # frames: the video's images in order; queries (t, x, y)\n"
        "result.{out}  # [T, Q, 2] float32: x, y in input pixels; result.visible [T, Q] bool"
    ),
    "interpolation": (
        'result = model("frame1.png", "frame2.png")  # timestep=0.5: the middle frame\n'
        "result.{out}  # [3, H, W] float32 RGB in [0, 1], input resolution"
    ),
    "restoration": (
        'result = model("photo.png")  # tile=512 for large images\n'
        "result.{out}  # [3, sH, sW] float32 RGB in [0, 1], s = model.scale"
    ),
    "pose": (
        'result = model("photo.jpg", boxes=[[x0, y0, x1, y1]])  # one box per person, or a fastforks.detection result\n'
        "result.{out}, result.keypoint_scores  # [P, K, 2] input pixels, [P, K]"
    ),
}
# Families whose call differs from their task's snippet (the family's runner decides, see tests/test_hf_cards.py).
_SNIPPET_FAMILY = {
    "nnfoundation": (
        "result = model(volume)  # volume: [D, H, W] float32 (CT or MRI, no resampling; z-scored inside)\n"
        "result.features  # tuple of [C_i, D/s_i, H/s_i, W/s_i] float32 maps at the strides model.strides"
    ),
    "nninteractive": (
        "result = model(volume, point=(z, y, x))  # volume: [D, H, W] float32 CT/MRI/PET; or box= / scribble=\n"
        "result.mask  # [D, H, W] bool; model.session(volume).add_point(...) refines one object step by step"
    ),
    "insid3": (
        'result = model("photo.jpg", reference_images="ref.jpg", reference_masks=ref_mask)  # ref_mask [H, W] bool\n'
        "result.masks  # [M, H, W] bool: the referenced concept in photo.jpg"
    ),
    "sam3": (
        'result = model("photo.jpg", text="coin")  # a concept: every instance of it; or input_boxes= exemplar boxes\n'
        "result.boxes, result.scores, result.masks  # [N, 4], [N], [N, H, W] bool"
    ),
    "xfeat": (
        'result = model("view1.jpg", "view2.jpg")\n'
        "result.keypoints1, result.keypoints2, result.pairs  # [N, 2], [M, 2] pixels; [K, 2] int64 index pairs"
    ),
    "lightglue": (
        'result = model("view1.jpg", "view2.jpg")\n'
        "result.keypoints1, result.keypoints2, result.pairs  # [N, 2], [M, 2] pixels; [K, 2] int64 index pairs"
    ),
    "mvsanywhere": (
        'result = model(["ref.jpg", "src1.jpg", "src2.jpg"], intrinsics=K, cam_to_world=c2w)  # views[0] = reference\n'
        "result.{out}  # [1, H, W] float32 tensor; K [N, 3, 3] pixels, c2w [N, 4, 4] OpenCV camera-to-world"
    ),
    "patchmatchnet": (
        'result = model(["ref.jpg", "src1.jpg", "src2.jpg"], intrinsics=K, cam_to_world=c2w, depth_range=(0.5, 5.0))\n'
        "result.{out}  # [1, H, W] float32 tensor; views[0] = reference, K [N, 3, 3] pixels, c2w [N, 4, 4] OpenCV"
    ),
}
_TABLE_ROW = re.compile(r"^\|(.+)\|\s*$")


def repo_name(family: str) -> str:
    """HF repo name of a family: lowercase, `[a-z0-9-]` only (`_` becomes `-`)."""
    name = registry.card_repo(family).removeprefix("fastforks/")
    if not name or name in RESERVED_REPOS:
        sys.exit(f"family {family!r}: repo name {name!r} is empty or reserved ({sorted(RESERVED_REPOS)})")
    return name


def _families() -> dict[str, tuple[ModelCard, list[Variant]]]:
    fams: dict[str, tuple[ModelCard, list[Variant]]] = {}
    for task in registry.TASKS:
        for card, v in registry.cards(task).values():
            fams.setdefault(card.family, (card, []))[1].append(v)
    return fams


def _benchmark_tables() -> list[tuple[str, list[str], dict[str, list[list[str]]]]]:
    """(heading, header cells, {model id: [row cells]}) of every `model` table of docs/benchmarks.md."""
    lines = (ROOT / "docs" / "benchmarks.md").read_text(encoding="utf-8").splitlines()
    out, heading, i = [], "", 0
    while i < len(lines):
        if lines[i].startswith("#"):
            heading = lines[i].lstrip("#").strip()
        elif lines[i].startswith("| model |"):
            cells = lambda ln: [c.strip() for c in _TABLE_ROW.match(ln).group(1).split("|")]  # noqa: E731
            head, rows = cells(lines[i]), {}
            i += 2
            while i < len(lines) and lines[i].startswith("|"):
                row = cells(lines[i])
                rows.setdefault(row[0].strip("`"), []).append(row[1:])
                i += 1
            out.append((heading, head, rows))
            continue
        i += 1
    return out


def _licence_front(card: ModelCard, variants: list[Variant]) -> dict[str, str]:
    """HF licence keys. Header rule: the WEIGHTS licence, never the code licence. A single weights licence HF knows
    is its id; otherwise `other` + a plain `license_name` (one custom licence: its name; several, or only
    `assumed from code`: `see-model-card`, `mixed-see-variant-table` for variants that differ) + a link. The
    details (code licence, evidence, assumptions) are in the card body.
    """
    found = {card.variant_licence(v).weights_licence for v in variants}
    link = next((card.variant_licence(v).evidence for v in variants if card.variant_licence(v).evidence), None)
    link = link.split()[0].rstrip(";,.") if link and link.startswith("http") else card.upstream
    slug = lambda t: re.sub(r"[^a-z0-9.]+", "-", t.lower()).removeprefix("licenseref-").strip("-")  # noqa: E731
    if card.family in SD2_DERIVED:  # the Stable Diffusion 2 licence (OpenRAIL++) binds the derived weights
        return {"license": "openrail++"}
    if assumed_weights(card, variants):  # the authors state no weights licence: no firm id
        return {
            "license": "other",
            "license_name": "no-licence-stated" if slug(card.licence.code) == "none" else SEE_CARD,
            "license_link": link,
        }
    if len(found) == 1 and (only := next(iter(found))) in _HF_LICENCES:
        return {"license": _HF_LICENCES[only]}
    if len(found) > 1:
        name = "mixed-see-variant-table"
    elif re.search(r"\s(AND|OR)\s", only := next(iter(found))):
        name = SEE_CARD
    else:
        name = "no-licence-stated" if (name := slug(only)) == "none" else name
    return {"license": "other", "license_name": name, "license_link": link}


def assumed_weights(card: ModelCard, variants: list[Variant]) -> bool:
    """True if every variant's weights licence is only `assumed from code`."""
    return all(card.variant_licence(v).weights == licences.ASSUMED for v in variants)


def _yaml(front: dict[str, str | list[str]]) -> str:
    def q(s: str) -> str:
        return json.dumps(s)

    lines = ["---"]
    for k, val in front.items():
        if isinstance(val, list):
            lines += [f"{k}:", *(f"- {q(x)}" for x in val)] if val else []
        else:
            lines.append(f"{k}: {q(val)}")
    return "\n".join([*lines, "---"])


def _bar(cells: list[str]) -> str:
    return "| " + " | ".join(cells) + " |"


def usage_example(card: ModelCard, first: Variant) -> list[str]:
    """The `load` and call lines of the card's quickstart: the family's real call contract, plus the opt-in note."""
    task = card.task
    nc = licences.weights_commercial(card.variant_licence(first).weights_licence) == "no"
    return [
        *([f"# non-commercial weights: run with {registry.NONCOMMERCIAL_ENV}=1 in the environment"] if nc else []),
        f'model = {task}.load("{first.id}")  # mode="auto": the preferred backend from recorded measurements',
        _SNIPPET_FAMILY.get(card.family, _SNIPPET[task]).format(out=card.outputs[0]),
    ]


def render_card(card: ModelCard, variants: list[Variant]) -> str:
    """The README.md (HF model card) of one family."""
    task, lic = card.task, card.licence
    base = sorted({m.group(1) for v in variants for w in v.weights if w.url and (m := re.match(HF_URL, w.url))})
    front = {
        "library_name": "fastforks",
        "pipeline_tag": _PIPELINE[task],
        **_licence_front(card, variants),
        "tags": list(dict.fromkeys([task, *_TASK_TAGS[task], "cuda", "pytorch", "fastforks", KIND_TAGS["cards"]])),
    }
    if authors := [r for r in base if r.split("/")[0] == AUTHOR_HF.get(card.family)]:
        front["base_model"] = authors
    first = variants[0]
    author_repos = ", ".join(f"<https://huggingface.co/{r}>" for r in base)
    lines = [
        _yaml(front),
        f"# {card.name} (fastforks)",
        "",
        card.summary,
        "",
        f"This repo is the model card only: it holds no weights. fastforks downloads the authors' weights from the "
        f"links below and checks them against the SHA-256 in the model card. Code: <{GITHUB}>. Kernels for the "
        f"`kernels` backend: <{KERNELS_REPO}>. Original code: <{card.upstream}> at "
        f"`{card.upstream_commit[:12]}`.",
        "",
        *([f"Author weight repos: {author_repos}.", ""] if base else []),
        f"Task: {task}. Tier: {card.tier}. Outputs: {', '.join(f'`{o}`' for o in card.outputs)}. Backends: "
        f"{', '.join(f'`{m}`' for m in card.modes)}.",
        "",
        gen_docs.TASK_IO[task],
        "",
        "## Variants",
        "",
        "Weights are the authors' files (not hosted here). SHA-256 shortened to 12 hex digits; the full hashes are in "
        f"[`card.toml`]({GITHUB}/blob/main/src/fastforks/{task}/models/{card.family}/card.toml).",
        "",
        "| variant | weights (author link) | SHA-256 | weights licence | commercial use |",
        "|---|---|---|---|---|",
    ]
    for v in variants:
        st = card.status(v)
        files = [f"[{w.name}]({w.url})" if w.url else f"{w.name} (not published)" for w in v.weights]
        sums = [f"`{w.sha256[:12]}`" for w in v.weights]
        lines.append(
            _bar([f"`{v.ref}`", "<br>".join(files), "<br>".join(sums), st.weights, gen_docs._COMMERCIAL[st.commercial]])
        )
    lines += [
        "",
        "## Licence",
        "",
        f"Original-code strings, recorded as they are (research-use package; check them before any other use). Code: "
        f"{lic.code}." + (f" Licence files: {', '.join(f'`{f}`' for f in lic.files)}." if lic.files else ""),
        "",
        *(
            [f"Code licence: {lic.code}; the authors do not state a separate weights licence.", ""]
            if assumed_weights(card, variants)
            else []
        ),
        *(
            [
                "Derived from Stable Diffusion 2: the CreativeML OpenRAIL++-M use restrictions (Attachment A, "
                "<https://huggingface.co/stabilityai/stable-diffusion-2/blob/main/LICENSE-MODEL>) apply to these "
                "weights and to their redistribution, in addition to the terms above.",
                "",
            ]
            if card.family in SD2_DERIVED
            else []
        ),
        f"Training data: {gen_docs.data_text(lic.training_data, lic.training_note)}.",
        *(["", *(f"- Licence note: {n}" for n in card.licence_notes)] if card.licence_notes else []),
    ]
    if lic.evidence:
        lines += ["", f"Licence evidence: {lic.evidence if ' ' in lic.evidence else f'<{lic.evidence}>'}"]
    lines += ["", "## Input size", "", *card_size_lines(card, variants, heading=False)]
    lines += ["", "## Speed and memory", ""]
    lines += _speed_section(card.task, variants)
    lines += ["", "## Accuracy", ""]
    lines += _accuracy_section(card)
    if card.limitations:
        lines += ["", "## Limitations", "", *(f"- {x}" for x in card.limitations)]
    lines += [
        "",
        "## Usage",
        "",
        "```python",
        f"from fastforks import {task}",
        "",
        *usage_example(card, first),
        "result.backend  # what ran, e.g. Backend(mode='portable', device='cuda:0', dtype='float16')",
        "```",
        "",
        f"Install with `pip install fastforks` (see <{GITHUB}>). Other variants: "
        + ", ".join(f"`{v.id}`" for v in variants)
        + ".",
        "",
        "## Kernels backend",
        "",
    ]
    if card.kernel_libs:
        kernels = ", ".join(f"`{k}`" for k in card.kernel_libs)
        lines += [
            f'`{task}.load("{first.id}", mode="kernels")` runs our CUDA kernels ({kernels}). '
            "It needs a prebuilt kernel for your GPU architecture (downloaded from "
            f"<{KERNELS_REPO}> on first use) and a recent NVIDIA driver; if there is none it raises "
            '`BackendUnavailableError` with the reason and never falls back silently. `mode="auto"` picks `kernels` '
            "when it can run and logs the choice."
        ]
    else:
        lines += ["No kernels backend" + (f": {card.no_kernels_reason}." if card.no_kernels_reason else ".")]
    return "\n".join(lines) + "\n"


def _ms(cell: str) -> float:
    """Milliseconds of a fixed-size cell (`113.0 ms / 1 / 2`), 0 if not a time."""
    m = re.match(r"([\d.]+) ms", cell)
    return float(m[1]) if m else 0.0


def _speed_section(task: str, variants: list[Variant]) -> list[str]:
    ids = {v.id for v in variants}
    lines: list[str] = []
    std = gen_docs._std_input(task, {})
    tables = _benchmark_tables()
    prefix = task.replace("_", " ")

    def sized(heading: str) -> str:
        m = re.search(r", (\d+x\d+)$", heading)
        return m[1] if m and heading.lower().startswith(prefix + ",") else ""

    by_id = {v.id: v for v in variants}
    shared: dict[str, str] = {}
    at_std = {i for h, _, rows in tables if sized(h) == std for i in rows}
    for heading, head, rows in tables:
        size = sized(heading)
        # one standard size per task; a model without a row there keeps its other tables (the size is in the heading)
        hit = [i for i in rows if i in ids and (not size or std == size or i not in at_std)]
        dups = gen_docs.same_as(hit, {i: rows[i] for i in hit})
        shared |= dups
        hit = [i for i in hit if i not in dups]
        if hit:
            lines += ["", f"### {heading}", "", _bar(head), _bar(["---"] * len(head))]
            lines += [_bar([gen_docs.labelled(variants, by_id[i]), *r]) for i in hit for r in rows[i]]
    if lines:
        lines = [*lines[1:], "", "Fixed-size cells: time (ms) / peak allocated / peak reserved memory (MiB)."]
        ratio = [
            i
            for _, head, rows in tables
            if head[-1].startswith("12 MP")
            for i in rows
            if i in ids and any(_ms(r[-1]) < 0.9 * _ms(r[-2]) for r in rows[i] if _ms(r[-1]) and _ms(r[-2]))
        ]
        lines += ["", *gen_docs._same_note(shared)] if shared else []
        if ratio:
            lines += ["", "Resizes to its working resolution: time depends on the aspect ratio, not the input pixels."]
        lines += [
            "",
            "Hardware, protocol and caveats: "
            f"[benchmarks]({GITHUB}/blob/main/docs/benchmarks.md) (RTX 5060 Ti 16 GB, sm_120). "
            "Original = the original code named above at the precision of portable (fp16, or `(fp32)` where fp16 is "
            "unsupported or not finite); original fp32 = its default fp32 run. Peak memory is the torch allocator's.",
        ]
        return lines
    return ["Not measured yet."]


def _accuracy_section(card: ModelCard) -> list[str]:
    """Accuracy on public datasets (original code, portable, kernels) and the golden-output parity check."""
    measured = gen_docs._measured(card.task, card, gen_docs._eval_rows(card.task))
    lines = [ln.replace("### Measured", "### On public datasets") for ln in measured[1:]]
    return [*lines, *([""] if lines else []), "### Parity with the original code", "", *_parity_section(card)]


def _parity_section(card: ModelCard) -> list[str]:
    path = ROOT / "src" / "fastforks" / card.task / "models" / card.family / "golden.toml"
    tol = tomllib.loads(path.read_text(encoding="utf-8")).get("tolerance") if path.is_file() else None
    if not tol:
        return ["No golden tolerance recorded."]
    return [
        "Every variant is checked against reference outputs of the original code at its pinned commit. "
        + gen_docs.parity_text(card, tol)
    ]


SOURCE_RE = re.compile(r"\n*<!-- staged from fastforks [^>]*-->\s*$")


def source_line() -> str:
    """`<!-- staged from fastforks <short hash> (<commit date>) -->` of the current checkout (`unknown` outside git)."""
    try:
        h, d = subprocess.run(
            ["git", "-C", str(ROOT), "log", "-1", "--format=%h %cs"], capture_output=True, text=True, check=True
        ).stdout.split()
    except (OSError, subprocess.CalledProcessError, ValueError):
        h, d = "unknown", "unknown"
    return f"<!-- staged from fastforks {h} ({d}) -->"


def strip_source(card: str) -> str:
    """The card without its source-commit comment and trailing whitespace (what `--check-live` compares)."""
    return SOURCE_RE.sub("", card.replace("\r\n", "\n")).rstrip()


def staged_cards() -> dict[str, str]:
    """`repo id -> card text` of every family (source-commit comment included)."""
    names: dict[str, str] = {}
    fams = _families()
    for family in fams:
        name = repo_name(family)
        if name in names:
            sys.exit(f"repo name {name!r} is used by families {names[name]!r} and {family!r}")
        names[name] = family
    src = source_line()
    return {
        f"fastforks/{n}": render_card(*fams[family]).rstrip() + f"\n\n{src}\n" for n, family in sorted(names.items())
    }


def fetch_live(repo_id: str) -> str | None:
    """The published README.md of a public repo (anonymous GET); None if the repo or the file does not exist yet
    (HF answers 404, or 401 for a repo that does not exist / is private, to anonymous requests).
    """
    try:
        with urllib.request.urlopen(f"https://huggingface.co/{repo_id}/raw/main/README.md", timeout=30) as r:
            return r.read().decode()
    except urllib.error.HTTPError as e:
        if e.code in (HTTPStatus.NOT_FOUND, HTTPStatus.UNAUTHORIZED):
            e.close()  # python 3.14 warns about the response body's temp file otherwise
            return None
        raise


def differing(cards: dict[str, str], fetch: Callable[[str], str | None] = fetch_live) -> list[str]:
    """Repo ids whose live card differs from the staged one (ignoring the source-commit comment) or is missing."""
    return [r for r, text in cards.items() if (live := fetch(r)) is None or strip_source(live) != strip_source(text)]


def stage_cards(out: Path) -> list[str]:
    """Write `OUT/<repo name>/README.md` per family; return the repo ids."""
    cards = staged_cards()
    for repo_id, text in cards.items():
        (out / repo_id.split("/", 1)[1]).mkdir(parents=True)
        (out / repo_id.split("/", 1)[1] / "README.md").write_text(text, encoding="utf-8")
    return list(cards)


def check_live() -> None:
    """Print the repos whose published card differs from the staged one; exit 1 if any (read-only)."""
    cards = staged_cards()
    lives = {r: fetch_live(r) for r in cards}
    diff = differing(cards, lives.get)
    for repo_id in diff:
        print(f"{'missing' if lives[repo_id] is None else 'differs'}: {repo_id}")
    print(f"{len(diff)} of {len(cards)} live cards differ from the staged ones")
    sys.exit(1 if diff else 0)


def hf_repo_exists(repo_id: str) -> bool:
    """True if the public model repo exists (anonymous API GET; 401/404 = not there or private)."""
    try:
        with urllib.request.urlopen(f"https://huggingface.co/api/models/{repo_id}", timeout=30):
            return True
    except urllib.error.HTTPError as e:
        if e.code in (HTTPStatus.NOT_FOUND, HTTPStatus.UNAUTHORIZED):
            return False
        raise


def hf_create_repo(repo_id: str) -> None:
    """Create a public, empty model repo (needs `HF_TOKEN`; `huggingface_hub` is imported only here)."""
    from huggingface_hub import HfApi  # noqa: PLC0415

    HfApi(token=os.environ["HF_TOKEN"]).create_repo(repo_id, repo_type="model", private=False, exist_ok=True)


def create_repos(
    ids: list[str],
    *,
    exists: Callable[[str], bool] = hf_repo_exists,
    create: Callable[[str], None] = hf_create_repo,
    batch: int = 20,
    pause: float = 60,
    retries: int = 6,
    sleep: Callable[[float], None] = time.sleep,
    dry_run: bool = False,
) -> list[str]:
    """Create the repos that do not exist yet, `batch` per round with `pause` s between rounds; a 429 (or any
    HTTP error with that status) is retried with a doubling wait (`pause`, 2 `pause`, ...) up to `retries` times.
    Returns the repo ids created (dry run: that would be created). Safe to re-run after an interruption.
    """
    todo = [r for r in ids if not exists(r)]
    print(f"{len(ids) - len(todo)} of {len(ids)} repos exist; {len(todo)} to create", file=sys.stderr)
    done: list[str] = []
    for i in range(0, len(todo), batch):
        if i:
            sleep(pause)
        for repo_id in todo[i : i + batch]:
            if dry_run:
                print(f"would create {repo_id}")
                done.append(repo_id)
                continue
            for attempt in range(retries + 1):
                try:
                    create(repo_id)
                    break
                except Exception as e:  # huggingface_hub's HfHubHTTPError carries `.response`
                    status = getattr(getattr(e, "response", None), "status_code", getattr(e, "code", None))
                    if status != HTTPStatus.TOO_MANY_REQUESTS or attempt == retries:
                        raise
                    wait = pause * 2**attempt
                    print(f"429 on {repo_id}: waiting {wait:.0f} s", file=sys.stderr)
                    sleep(wait)
            print(f"created {repo_id}", flush=True)
            done.append(repo_id)
    return done


def _create_main(a: argparse.Namespace) -> None:
    if not a.out.is_dir():
        sys.exit(f"{a.out} is not a staged directory")
    if not a.dry_run and "HF_TOKEN" not in os.environ:
        sys.exit("HF_TOKEN is not set (use --dry-run to list what would be created)")
    ids = [f"fastforks/{d.name}" for d in sorted(a.out.iterdir()) if d.is_dir()]
    done = create_repos(ids, batch=a.batch, pause=a.pause, dry_run=a.dry_run)
    print(f"{'would create' if a.dry_run else 'created'} {len(done)} repos")


def _args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=[*sorted(REPOS), "create"])
    ap.add_argument(
        "out", type=Path, nargs="?", help="staging directory (must not exist; with --standin: the stand-in root)"
    )
    ap.add_argument(
        "--from",
        dest="src",
        type=Path,
        action="append",
        help="source directory (kernels default: build/kernels). Repeat for kernels or goldens. First hash match wins.",
    )
    ap.add_argument("--skip-missing", action="store_true", help="goldens: leave out refs with no local file")
    ap.add_argument("--check-live", action="store_true", help="cards: compare with the published cards, upload nothing")
    ap.add_argument("--only-hip", action="store_true", help="kernels: copy the builds for AMD GPUs only")
    ap.add_argument("--standin", action="store_true", help="stage into a huggingface.co stand-in rooted at OUT")
    ap.add_argument("--dry-run", action="store_true", help="create: print the repos that would be created")
    ap.add_argument("--batch", type=int, default=20, help="create: repos per round")
    ap.add_argument("--pause", type=float, default=60, help="create: seconds between rounds (doubles on HTTP 429)")
    a = ap.parse_args()
    if a.check_live and a.what != "cards":
        ap.error("--check-live is for cards")
    if a.out is None and not a.check_live:
        ap.error("OUT is required")
    if a.only_hip and a.what != "kernels":
        ap.error("--only-hip is for kernels")
    if a.standin and a.what == "cards":
        ap.error("cards has no --standin")
    return a


def _main_weights(out: Path, *, standin: bool) -> None:
    if out.exists():
        sys.exit(f"{out} exists; pick a new directory")
    print("\n".join(ids := stage_weights(out, standin=standin)))
    print(f"use it: FASTFORKS_HF_ENDPOINT=file://{out.resolve()}" if standin else f"staged {len(ids)} repos in {out}")


def main() -> None:
    a = _args()
    if a.what == "create":
        _create_main(a)
        return
    if a.check_live:
        check_live()
    if a.what == "weights":
        _main_weights(a.out, standin=a.standin)
        return
    repo, kind = REPOS[a.what]
    out = a.out / ("datasets/" if kind == "dataset" else "") / repo / "resolve" / "main" if a.standin else a.out
    if out.exists():
        sys.exit(f"{out} exists; pick a new directory")
    if a.what == "cards":
        out.mkdir(parents=True)
        for repo_id in (ids := stage_cards(out)):
            print(repo_id)
        print(f"staged {len(ids)} model cards in {out}")
        return
    if a.what == "kernels":
        rows, card = stage_kernels(a.src or [ROOT / "build" / "kernels"], out, only_hip=a.only_hip), KERNELS_CARD
    elif a.what == "mirrors":
        rows, card = stage_mirrors(out), MIRRORS_CARD
    elif a.src is None:
        sys.exit("goldens need --from DIR")
    else:
        rows, card = stage_goldens(a.src, out, skip_missing=a.skip_missing), GOLDENS_CARD
    (out / "README.md").write_text(card + "\n".join(rows) + "\n", encoding="utf-8")
    print(f"staged {len(rows)} entries in {out}")
    if a.standin:
        print(f"use it: FASTFORKS_HF_ENDPOINT=file://{a.out.resolve()}")
    else:
        print(f"upload (needs the maintainers' OK): hf upload --repo-type {kind} {repo} {out} .")


if __name__ == "__main__":
    main()
