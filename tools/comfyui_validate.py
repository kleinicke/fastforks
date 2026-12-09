"""Validate the ComfyUI pack's nodes on real models: each node's `execute` on a small real input, via the pack's `load`.

The pack is imported as ComfyUI would (its `__init__.py`), with stub `comfy` / `folder_paths` modules that behave
like ComfyUI's on one CUDA GPU. Per case (node, model) it records: success or the error, the pack's load time on the
first run (cold process cache) and on reloads, `fastforks.load` with the same arguments (the library), first-call and
warm-call times, peak GPU memory (allocated / reserved) and output sanity (shape, finite, not constant).

    plan              enumerate the cases into <work>/cases.json (every model of the new nodes, one per family of
                      the older nodes); light, no weights loaded
    plan --models TSV one case per (node, model) for the models of an audit TSV (columns model, task, nodes; e.g. the
                      never-run list): every listed single-model node; a several-dropdown video node only for a model
                      listed in at most two nodes (its dropdown set to the model, the others at their defaults); a
                      retrieval model of Localize / SfM: one Localize case with aliked-lightglue
    run --budget S    run pending cases until S seconds have passed (resume-safe: finished or crashed cases are
                      skipped); exit code 3 when nothing is left
    report            results/comfyui-validation-<date>.md from the jsonl

Runs offline (`FASTFORKS_OFFLINE=1`): a model whose weights are not on this machine is reported as "not cached".
Every `run` must go through the GPU lock and a capped unit (AGENTS.md), e.g. 017's review/comfyui_sweep.sh.
`COMFYVAL_RESULTS` sets the jsonl path (the report: the same path with .md).
"""

from __future__ import annotations

import argparse
import contextlib
import gc
import importlib.util
import json
import os
import re
import shutil
import statistics
import subprocess
import sys
import time
import traceback
import types
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
PACK = ROOT / "integrations" / "comfyui"
DATA = Path(os.environ.get("COMFYVAL_DATA", str(Path.home() / "projects/data")))
WORK = Path(os.environ.get("COMFYVAL_WORK", str(Path.home() / ".cache/ff_r5_tmp/comfyval")))
DATE = os.environ.get("COMFYVAL_DATE", "2026-11-27")
RESULTS = Path(os.environ.get("COMFYVAL_RESULTS", ROOT / "results" / f"comfyui-validation-{DATE}.jsonl"))
REPORT = RESULTS.with_suffix(".md")
NEW = ("Calibrate", "OCR", "Features", "VideoFeatures", "Match", "Multiview", "DepthCompletion", "SfM")
NEW += ("VolumeSegment", "VolumeFeatures")
NEW += (
    "TextQuery",
    "VerifyFaces",
    "Stitch",
    "Stabilize",
    "Measure",
    "TwoPhotoDepth",
    "ImageTo3D",
)  # the pipeline nodes
# Localize / Change detection: (matcher, retrieval or align); Curate: its default only (one embedding per image)
LOCALIZE = (("aliked-lightglue", "megaloc"), ("loma-b", "megaloc"))
CHANGES = (("aliked-lightglue", "homography"), ("romav1", "warp"))
VIDEO = ("TrackSegment", "TrackPoses", "Anonymize", "RemoveObjects")  # several model dropdowns: one default case
MAX_WEIGHTS = 8e9  # bytes: larger models are skipped (the 14 GB host cap of the unit, weights staged on the host)
HEAVY_WEIGHTS = 2e9  # bytes: a case that may take long starts only as the first case of a process
HEAVY_NODES = ("SfM", "VolumeSegment", "VolumeFeatures", "Multiview", "MultiviewMesh", "VideoScene", "VolumePost")
SFM = (("loma-b", "megaloc"), ("aliked-lightglue", "boq-dinov2"))
GARDEN = DATA / "mipnerf360" / "garden" / "images_8"
CT = DATA / "totalsegmentator_subset" / "s0013" / "ct.nii.gz"
ELECTRO = DATA / "multiview" / "eth3d_hr" / "electro" / "images" / "dslr_images"
HIKE = DATA / "davis2017" / "DAVIS" / "JPEGImages" / "480p" / "hike"
CUP = (220, 150, 380, 310)  # box of the coffee cup
ORGANS = ("liver", "spleen", "kidney_left", "kidney_right")  # ground-truth masks of s0013, merged into one file
TUM = DATA / "multiview" / "tum_independent" / "rgbd_dataset_freiburg1_room" / "rgb"
TUM_FRAMES = 120  # the first 4 s of the clip (640x480)
# Middlebury 2014 motorcycle at 1/4 size (scikit-image's stereo_motorcycle): focal, principal point, offset, baseline
FOCAL, CX, CY, DOFFS, BASELINE_MM = 994.978, 311.193, 254.877, 31.086, 193.001
POINT = "290,235"  # the coffee cup
ASTRONAUT_POINT = "200,250"
OPEN_VOCAB = "person, flag, helmet"


# --- the pack under ComfyUI stubs ----------------------------------------------------------------------------------


def import_pack() -> types.ModuleType:
    """The pack imported through its `__init__.py`, with `comfy` / `folder_paths` stubs like ComfyUI's on CUDA."""
    import torch  # noqa: PLC0415

    mm = types.ModuleType("comfy.model_management")
    mm.get_torch_device = lambda: torch.device("cuda", 0)
    mm.intermediate_device = lambda: torch.device("cpu")

    def get_free_memory(dev: Any = None, torch_free_too: bool = False) -> int:  # noqa: ANN401, ARG001, FBT001, FBT002
        free = torch.cuda.mem_get_info()[0]  # ComfyUI: device free + PyTorch's cached blocks
        return free + torch.cuda.memory_reserved() - torch.cuda.memory_allocated()

    mm.get_free_memory = get_free_memory
    mm.free_memory = lambda *a, **k: []  # noqa: ARG005 - ComfyUI holds no models here
    mm.soft_empty_cache = lambda *a, **k: torch.cuda.empty_cache()  # noqa: ARG005
    mm.unload_all_models = lambda: None
    mm.throw_exception_if_processing_interrupted = lambda: None

    class InterruptProcessingException(Exception):  # noqa: N818 - ComfyUI's name
        pass

    mm.InterruptProcessingException = InterruptProcessingException
    utils = types.ModuleType("comfy.utils")

    class ProgressBar:
        def __init__(self, total: int) -> None:
            self.total, self.current = total, 0

        def update(self, n: int) -> None:
            self.current += n

        def update_absolute(self, n: int, total: int | None = None, preview: Any = None) -> None:  # noqa: ANN401, ARG002
            self.current = n

    utils.ProgressBar = ProgressBar
    comfy = types.ModuleType("comfy")
    comfy.model_management, comfy.utils = mm, utils
    fp = types.ModuleType("folder_paths")
    base = WORK / "comfy"
    fp.models_dir = str(base / "models")
    fp.paths = {}
    for kind in ("input", "output", "temp"):
        (base / kind).mkdir(parents=True, exist_ok=True)
    fp.get_input_directory = lambda: str(base / "input")
    fp.get_output_directory = lambda: str(base / "output")
    fp.get_temp_directory = lambda: str(base / "temp")
    fp.add_model_folder_path = lambda n, p, is_default=False: fp.paths.setdefault(n, []).append(p)  # noqa: ARG005

    def get_folder_paths(name: str) -> list[str]:
        if name not in fp.paths:
            raise KeyError(name)
        return fp.paths[name]

    fp.get_folder_paths = get_folder_paths
    fp.get_filename_list = lambda name: []  # noqa: ARG005
    fp.get_full_path = lambda name, f: None  # noqa: ARG005
    fp.get_full_path_or_raise = lambda name, f: (_ for _ in ()).throw(FileNotFoundError(f))  # noqa: ARG005
    sys.modules.update({"comfy": comfy, "comfy.model_management": mm, "comfy.utils": utils, "folder_paths": fp})
    spec = importlib.util.spec_from_file_location(
        "comfyui_fastforks", PACK / "__init__.py", submodule_search_locations=[str(PACK)]
    )
    pack = importlib.util.module_from_spec(spec)
    sys.modules["comfyui_fastforks"] = pack
    spec.loader.exec_module(pack)
    return pack


def impl() -> dict[str, types.ModuleType]:
    """The pack's implementation modules (`fastforks_comfyui.*`) that call `load`."""
    return {n: m for n, m in sys.modules.items() if n.startswith("fastforks_comfyui") and hasattr(m, "load")}


# --- cases ---------------------------------------------------------------------------------------------------------


def plan() -> list[dict[str, Any]]:  # noqa: C901
    """Every model of the new nodes, one per (node, family) of the older nodes, the extra Stereo / SfM cases."""
    pack = import_pack()
    import fastforks  # noqa: PLC0415

    nodes = sys.modules["fastforks_comfyui.nodes"]
    cases = []
    for key, cls in pack.NODE_CLASS_MAPPINGS.items():
        name = key.removeprefix("Fastforks")
        spec = cls.INPUT_TYPES()["required"].get("model")
        if spec is None or name in {"SfM", "Curate"} or name in VIDEO:
            continue
        listed = {nodes.model_id(e): e for e in spec[0]}
        picks = list(listed)
        if name not in NEW:
            by_family: dict[str, list[str]] = {}
            for mid in listed:
                by_family.setdefault(fastforks.model_card(mid).family, []).append(mid)
            picks = [
                cls.DEFAULT if cls.DEFAULT in ids else min(ids, key=lambda m: (_size(nodes, m), m))
                for ids in by_family.values()
            ]
        for mid in sorted(picks):
            cases.append(_case(nodes, name, mid, listed[mid]))  # noqa: PERF401
        if name == "Stereo":
            cases.append(_case(nodes, name, cls.DEFAULT, listed[cls.DEFAULT], variant="calibration"))
    for matcher, retrieval in SFM:
        c = _case(nodes, "SfM", matcher, nodes.labels([matcher])[0])
        c |= {"id": f"SfM:{matcher}+{retrieval}", "retrieval": nodes.labels([retrieval])[0]}
        c["weights"] += _size(nodes, retrieval)
        cases.append(c)
    cases.append(_case(nodes, "VolumePost", "", "") | {"id": "VolumePost", "weights": 0, "heavy": True})
    for name in VIDEO:
        cls = pack.NODE_CLASS_MAPPINGS["Fastforks" + name]
        spec = cls.INPUT_TYPES()["required"]
        defaults = [spec[k][1]["default"] for k in cls.dropdowns()]
        mids = [nodes.model_id(d) for d in defaults if d != "none"]  # Anonymize's people: off by default
        c = _case(nodes, name, mids[0], nodes.labels([mids[0]])[0]) | {"id": f"{name}:{'+'.join(mids)}"}
        c["weights"] = sum(_size(nodes, m) for m in mids)
        cases.append(c)
    for matcher, retrieval in LOCALIZE:
        c = _case(nodes, "Localize", matcher, nodes.labels([matcher])[0])
        c |= {"id": f"Localize:{matcher}+{retrieval}", "retrieval": nodes.labels([retrieval])[0]}
        c["weights"] += _size(nodes, retrieval)
        cases.append(c)
    for matcher, align in CHANGES:
        c = _case(nodes, "ChangeDetection", matcher, nodes.labels([matcher])[0], variant=align)
        c["weights"] += _size(nodes, "dinov2-vits14")
        cases.append(c)
    curate = pack.NODE_CLASS_MAPPINGS["FastforksCurate"]
    cases.append(_case(nodes, "Curate", curate.DEFAULT, nodes.labels([curate.DEFAULT])[0]))
    return cases


def plan_models(tsv: Path) -> list[dict[str, Any]]:
    """One case per (node, model) of the models in an audit TSV (see the module docstring for which nodes)."""
    pack = import_pack()
    nodes = sys.modules["fastforks_comfyui.nodes"]
    rows = [r.split("\t") for r in tsv.read_text().splitlines() if r.strip() and not r.startswith("#")]
    head = rows[0]
    cases = []
    for r in rows[1:]:
        mid, listed = r[head.index("model")], r[head.index("nodes")].split(",")
        label = nodes.labels([mid])[0]
        if {"Localize", "SfM"} & set(listed):  # a retrieval model
            c = _case(nodes, "Localize", "aliked-lightglue", nodes.labels(["aliked-lightglue"])[0])
            c |= {"id": f"Localize:aliked-lightglue+{mid}", "retrieval": label}
            c["weights"] += _size(nodes, mid)
            cases.append(c)
            listed = [n for n in listed if n not in {"Localize", "SfM"}]
        for name in listed:
            if name not in VIDEO:
                cases.append(_case(nodes, name, mid, label))
                continue
            if len(listed) > 2:  # noqa: PLR2004 - e.g. a detector: its video nodes run with the defaults elsewhere
                continue
            cls = pack.NODE_CLASS_MAPPINGS["Fastforks" + name]
            spec = cls.INPUT_TYPES()["required"]
            picks = {k: spec[k][1]["default"] for k in cls.dropdowns()}
            key = next(k for k in picks if any(nodes.model_id(e) == mid for e in spec[k][0]))
            picks[key] = next(e for e in spec[key][0] if nodes.model_id(e) == mid)
            mids = [nodes.model_id(v) for v in picks.values() if v != "none"]
            c = _case(nodes, name, mid, label) | {"id": f"{name}:{mid}", "dropdowns": picks}
            c["weights"] = sum(_size(nodes, m) for m in mids)
            c["heavy"] = c["weights"] > HEAVY_WEIGHTS
            cases.append(c)
    return cases


def _size(nodes: Any, mid: str) -> int:  # noqa: ANN401
    try:
        return nodes._weights_bytes(mid)  # noqa: SLF001
    except Exception:  # noqa: BLE001 - not installed / unknown: sorted last
        return 1 << 62


def _case(nodes: Any, node: str, mid: str, label: str, variant: str = "") -> dict[str, Any]:  # noqa: ANN401
    inputs = {}
    with contextlib.suppress(Exception):
        inputs = nodes._inputs.of(mid)  # noqa: SLF001
    size = _size(nodes, mid)
    return {
        "id": f"{node}:{mid}" + (f":{variant}" if variant else ""),
        "node": node,
        "model": mid,
        "label": label,
        "variant": variant,
        "weights": size,
        "inputs": inputs,
        "heavy": node in HEAVY_NODES or size > HEAVY_WEIGHTS,
    }


# --- inputs --------------------------------------------------------------------------------------------------------


def _sk(name: str) -> np.ndarray:
    from skimage import data  # noqa: PLC0415  # ty: ignore[unresolved-import]

    a = getattr(data, name)()
    if isinstance(a, tuple):
        a = a[0]
    a = a if a.dtype == np.uint8 else (np.clip(a, 0, 1) * 255).astype(np.uint8)
    return np.ascontiguousarray(np.repeat(a[..., None], 3, -1) if a.ndim == 2 else a[..., :3])  # noqa: PLR2004


def _image(*arrays: np.ndarray) -> Any:  # noqa: ANN401 - a ComfyUI IMAGE [B, H, W, 3] float in [0, 1]
    import torch  # noqa: PLC0415

    return torch.from_numpy(np.stack(arrays).astype(np.float32) / 255.0)


def _pan(img: np.ndarray, n: int, dx: int, dy: int, size: tuple[int, int]) -> list[np.ndarray]:
    h, w = size
    return [np.ascontiguousarray(img[i * dy : i * dy + h, i * dx : i * dx + w]) for i in range(n)]


def _mask(h: int, w: int, box: tuple[int, int, int, int], n: int = 1, band: int = 0) -> Any:  # noqa: ANN401
    import torch  # noqa: PLC0415

    m = torch.zeros(n, h, w)
    x0, y0, x1, y1 = box
    if band:
        m[:, max(0, y0 - band) : y1 + band, max(0, x0 - band) : x1 + band] = 0.5
        y0, x0, y1, x1 = y0 + band, x0 + band, y1 - band, x1 - band
    m[:, y0:y1, x0:x1] = 1.0
    return m


def _garden(n: int, step: int = 1) -> list[np.ndarray]:
    from PIL import Image  # noqa: PLC0415

    files = sorted(GARDEN.glob("*.JPG"))[: n * step : step]
    return [np.asarray(Image.open(f).convert("RGB")) for f in files]


def _sfm_folder() -> Path:
    folder = WORK / "comfy" / "input" / "garden10"
    if not folder.is_dir():
        folder.mkdir(parents=True)
        for f in sorted(GARDEN.glob("*.JPG"))[:10]:
            shutil.copy2(f, folder / f.name)
    return folder


def _tum_folder() -> str:
    folder = WORK / "comfy" / "input" / "tum_room"
    if not folder.is_dir():
        folder.mkdir(parents=True)
        for f in sorted(TUM.glob("*.png"))[:TUM_FRAMES]:
            shutil.copy2(f, folder / f.name)
    return folder.name


def _tum_depth_folder(n: int) -> str:
    """The first `n` depth maps of the TUM clip (16-bit png, 5000 per metre) in the input folder."""
    folder = WORK / "comfy" / "input" / f"tum_depth{n}"
    if not folder.is_dir():
        folder.mkdir(parents=True)
        for f in sorted(TUM.parent.joinpath("depth").glob("*.png"))[:n]:
            shutil.copy2(f, folder / f.name)
    return folder.name


def _organ_labels() -> tuple[str, str]:
    """A label file of s0013's liver, spleen and kidneys (ground truth) in the input folder, and its label names."""
    import nibabel as nib  # noqa: PLC0415

    path = WORK / "comfy" / "input" / "s0013_organs.nii.gz"
    if not path.exists():
        seg = CT.parent / "segmentations"
        ref = nib.load(seg / f"{ORGANS[0]}.nii.gz")
        lab = np.zeros(ref.shape, np.uint8)
        for i, name in enumerate(ORGANS, 1):
            lab[np.asarray(nib.load(seg / f"{name}.nii.gz").dataobj) > 0] = i
        nib.save(nib.Nifti1Image(lab, ref.affine), path)
    return path.name, json.dumps({str(i): n for i, n in enumerate(ORGANS, 1)})


def _linked(path: Path, name: str) -> str:
    """`path` as a link in ComfyUI's input folder, named as the node's input (inputs stay inside that folder)."""
    link = WORK / "comfy" / "input" / name
    if not link.is_symlink() and not link.exists():
        link.parent.mkdir(parents=True, exist_ok=True)
        try:
            link.symlink_to(path)
        except OSError:  # Windows without Developer Mode (no symlink right) or a UNC source: a copy does the same
            if path.is_dir():
                shutil.copytree(path, link)
            else:
                shutil.copy2(path, link)
    return name


def _stereo_files() -> tuple[Path, Path]:
    """A Middlebury calib.txt of the motorcycle pair and a sparse metric depth map (.npy) of its left view."""
    from skimage import data  # noqa: PLC0415  # ty: ignore[unresolved-import]

    base = WORK / "comfy" / "input"
    calib, sparse = base / "motorcycle_calib.txt", base / "motorcycle_sparse_depth.npy"
    if not calib.exists():
        left, _, disp = data.stereo_motorcycle()
        h, w = left.shape[:2]
        calib.write_text(
            f"cam0=[{FOCAL} 0 {CX}; 0 {FOCAL} {CY}; 0 0 1]\ncam1=[{FOCAL} 0 {CX + DOFFS}; 0 {FOCAL} {CY}; 0 0 1]\n"
            f"doffs={DOFFS}\nbaseline={BASELINE_MM}\nwidth={w}\nheight={h}\nndisp=270\n"
        )
        depth = BASELINE_MM / 1000 * FOCAL / (disp.astype(np.float64) + DOFFS)
        keep = np.isfinite(depth) & (np.random.default_rng(0).random(depth.shape) < 0.01)  # noqa: PLR2004
        np.save(sparse, np.where(keep, depth, 0).astype(np.float32))
    return calib, sparse


def _dense_lowres_depth() -> str:
    """A hole-free 1/8-resolution metric depth map (LiDAR-like) of the motorcycle's left view, for dense-prompt models."""  # noqa: E501
    path = _stereo_files()[1].with_name("motorcycle_lowres_depth.npy")
    if not path.exists():
        from skimage import data  # noqa: PLC0415  # ty: ignore[unresolved-import]

        disp = data.stereo_motorcycle()[2].astype(np.float64)
        depth = BASELINE_MM / 1000 * FOCAL / (disp + DOFFS)
        depth[~np.isfinite(depth) | (depth <= 0)] = np.nan
        h, w = depth.shape
        low = np.nanmedian(depth[: h // 8 * 8, : w // 8 * 8].reshape(h // 8, 8, w // 8, 8), axis=(1, 3))
        np.save(path, np.where(np.isfinite(low), low, np.nanmedian(low)).astype(np.float32))
    return path.name


def inputs(case: dict[str, Any]) -> dict[str, Any]:  # noqa: C901, PLR0911, PLR0912, PLR0915
    """The node's inputs: widget defaults, a small real image / clip / file for the rest."""
    pack = sys.modules["comfyui_fastforks"]
    cls = pack.NODE_CLASS_MAPPINGS["Fastforks" + case["node"]]
    spec = cls.INPUT_TYPES()
    kw: dict[str, Any] = {}
    for sec in ("required", "optional"):
        for k, t in (spec.get(sec) or {}).items():
            if len(t) > 1 and isinstance(t[1], dict) and "default" in t[1]:
                kw[k] = t[1]["default"]
            elif isinstance(t[0], list) and t[0]:
                kw[k] = t[0][0]
    node, need = case["node"], case["inputs"]
    if node == "VolumePost":
        labels, names = _organ_labels()
        return kw | {
            "labels_path": labels,
            "label_names": names,
            "volume_path": _linked(CT, "ct_s0013.nii.gz"),
            "min_ml": 1.0,
            "largest": True,
            "fill_holes": True,
            "meshes": "stl",
            "filename_prefix": "fastforks/organs",
        }
    if node in VIDEO:  # the dropdown defaults; DAVIS hike: one walking person
        from PIL import Image  # noqa: PLC0415

        clip = _image(*(np.asarray(Image.open(f).convert("RGB")) for f in sorted(HIKE.glob("*.jpg"))[:12]))
        kw |= case.get("dropdowns", {})
        if node == "RemoveObjects":
            return kw | {"frames": clip, "text": "person, backpack"}
        return kw | ({"images": clip, "video": True} if node == "Anonymize" else {"frames": clip})
    kw |= {"model": case["label"], "backend": "auto", "dtype": "auto"}
    coffee, astro = _sk("coffee"), _sk("astronaut")
    if node == "SfM":
        kw |= {"images_folder": _sfm_folder().name, "matcher": case["label"], "retrieval": case["retrieval"]}
        kw |= {"filename_prefix": f"fastforks/sfm_{case['model']}"}
        kw.pop("model")
        return kw
    if node == "Localize":  # garden's dataset model; the queries took part in its triangulation (a smoke test)
        kw |= {"model_path": _linked(GARDEN.parent / "sparse" / "0", "garden_sparse0")}
        kw |= {"images_folder": _linked(GARDEN, "garden_images8"), "images": _image(*_garden(2, step=40))}
        kw |= {"matcher": case["label"], "retrieval": case["retrieval"]}
        kw.pop("model")
        return kw
    if node == "ChangeDetection":  # a pasted patch of `coffee` in a garden photo; warp: the next orbit photo
        a, b = _garden(2)
        before = a.copy()
        before[200:320, 300:460] = _sk("coffee")[150:270, 220:380]
        kw |= {"before": _image(before), "after": _image(a if case["variant"] == "homography" else b)}
        kw |= {"align": case["variant"], "matcher": case["label"]}
        kw.pop("model")
        return kw
    if node == "VolumeSegment":
        return kw | {
            "volume_path": _linked(CT, "ct_s0013.nii.gz"),
            "filename_prefix": f"fastforks/labels_{case['model']}",
        }
    if node == "VolumeFeatures":  # a centre cube: the encoders' memory grows with the volume
        return kw | {
            "volume_path": _linked(CT, "ct_s0013.nii.gz"),
            "crop_size": 96,
            "filename_prefix": f"fastforks/features_{case['model']}",
        }
    if node in {"Depth", "Normals", "Edges", "Features", "Calibrate"}:
        kw["image"] = _image(_garden(1)[0] if node == "Calibrate" else coffee)
    elif node in {"Classify", "NsfwCheck"}:
        kw["image"] = _image(_sk("chelsea"))
    elif node in {"Detect", "Pose", "Tag", "Parse", "SemanticSegment", "FaceRestore"}:
        kw["image"] = _image(astro)
        if node == "Detect" and "text" in need:
            kw["classes"] = OPEN_VOCAB
    elif node == "Upscale":
        kw["image"] = _image(np.ascontiguousarray(astro[100:228, 150:278]))
    elif node in {"Refocus", "Relight", "Parallax"}:
        kw["image"] = _image(coffee)
        if node == "Parallax":
            kw["frames"] = 12
    elif node == "Inpaint":
        kw |= {"image": _image(astro), "mask": _mask(512, 512, (300, 300, 380, 380))}
    elif node in {"OCR", "ScanDocument"}:
        from PIL import Image  # noqa: PLC0415

        page = Image.fromarray(_sk("page"))
        kw["image"] = _image(np.asarray(page.resize((page.width * 3, page.height * 3), Image.Resampling.BICUBIC)))
    elif node == "RemoveBackground":
        kw["image"] = _image(astro)
        if need.get("trimap") == "required":
            kw["trimap"] = _mask(512, 512, (40, 40, 360, 512), band=24)
    elif node == "Segment":
        kw["image"] = _image(coffee)
        prompts = set(need.get("prompts") or ())
        if "points" in prompts:
            kw["positive_points"] = POINT
        elif "text" in prompts:
            kw["text"] = "cup"
        else:
            kw["box"] = "220,150,380,310"
    elif node == "SegmentLike":
        f = _pan(coffee, 2, 24, 0, (400, 576))
        kw |= {
            "image": _image(f[1]),
            "reference_image": _image(f[0]),
            "reference_mask": _mask(400, 576, (220, 150, 380, 310)),
        }
    elif node in {"VideoDepth", "Flow", "PointTrack", "VideoSegment", "VideoMatte", "Interpolate"}:
        n = {"Interpolate": 2, "Flow": 4}.get(node, 8)
        kw["frames"] = _image(*_pan(astro, n, 6, 2, (456, 456)))
        if node == "VideoSegment":
            kw["positive_points"] = ASTRONAUT_POINT
        if node == "VideoMatte":
            kw["mask"] = _mask(456, 456, (40, 30, 360, 456))
    elif node == "Stereo":
        from skimage import data  # noqa: PLC0415  # ty: ignore[unresolved-import]

        left, right, _ = data.stereo_motorcycle()
        kw |= {"left": _image(left), "right": _image(right)}
        if case["variant"] == "calibration":
            kw |= {"calibration": _stereo_files()[0].name, "output": "depth"}
    elif node == "Match":
        a, b = _garden(2, step=2)
        kw |= {"image1": _image(a), "image2": _image(b)}
    elif node == "Multiview":
        views = 1 if case["model"] == "triposr" else 4  # triposr takes exactly one view
        kw |= {"images": _image(*_garden(views, step=3)), "filename_prefix": f"fastforks/scene_{case['model']}"}
    elif node == "Gaussians":
        kw |= {"images": _image(*_garden(4, step=3)), "filename_prefix": f"fastforks/splat_{case['model']}"}
    elif node == "MultiviewMesh":
        kw |= {"images": _image(*_garden(4, step=3)), "filename_prefix": f"fastforks/mesh_{case['model']}"}
    elif node == "ImageTo3D":
        kw |= {"image": _image(_sk("coffee")), "size": 500.0, "unit": "mm", "filename_prefix": "fastforks/object"}
    elif node == "VideoScene":
        kw |= {"frames_folder": _tum_folder(), "filename_prefix": f"fastforks/video_{case['model']}"}
    elif node == "DepthCompletion":
        from skimage import data  # noqa: PLC0415  # ty: ignore[unresolved-import]

        dense = case["model"].startswith("prompt-depth-anything")  # needs a hole-free prompt (prompt_sparse=False)
        depth_file = _dense_lowres_depth() if dense else _stereo_files()[1].name
        kw |= {"image": _image(data.stereo_motorcycle()[0]), "depth_file": depth_file}
    elif node == "Stitch":
        from PIL import Image  # noqa: PLC0415

        files = [ELECTRO / f"DSC_{i}.JPG" for i in range(9293, 9296)]
        kw["images"] = _image(*(np.asarray(Image.open(f).convert("RGB").reduce(6)) for f in files))
    elif node in {"Stabilize", "VideoFeatures"}:
        from PIL import Image  # noqa: PLC0415

        kw["frames"] = _image(*(np.asarray(Image.open(f).convert("RGB")) for f in sorted(HIKE.glob("*.jpg"))[:12]))
    elif node == "Measure":
        kw |= {"image": _image(coffee), "mask": _mask(400, 600, CUP)}
        if need.get("intrinsics") in {"required", "optional"}:  # depth-only metric models need the focal length
            kw["focal_px"] = 600.0
    elif node == "RetrieveImages":  # top_k within a batch of 4 garden photos
        kw |= {"image": _image(*_garden(4, step=3)), "mode": "top_k", "k": 2}
    elif node == "AnomalyInspector":  # references = 2 garden photos, inspected = a photo with a pasted patch
        a, b = _garden(2)
        patched = b.copy()
        patched[200:320, 300:460] = _sk("coffee")[150:270, 220:380]
        kw |= {"references": _image(a, b), "images": _image(patched)}
    elif node == "TextQuery":  # 4 garden photos + a coffee cup: which fits "a cup of coffee"
        from PIL import Image  # noqa: PLC0415

        garden = _garden(4, step=3)
        cup = np.asarray(Image.fromarray(_sk("coffee")).resize(garden[0].shape[1::-1]))
        kw |= {"image": _image(*garden, cup), "text": "a cup of coffee\na garden table", "mode": "search", "k": 2}
    elif node == "VerifyFaces":  # the astronaut against her mirrored photo (same person), and against herself
        face = _sk("astronaut")
        kw |= {"image_a": _image(face, face), "image_b": _image(face[:, ::-1].copy(), face), "threshold": 0.35}
    elif node == "Curate":
        kw |= {"images_folder": _sfm_folder().name, "copy_kept": True, "filename_prefix": "fastforks/curation"}
    elif node == "TwoPhotoDepth":
        a, b = _garden(2)  # Mip-NeRF 360 garden images_8: focal 3845 px at 5187 px wide (COLMAP) = 480 px
        kw |= {"first": _image(a), "second": _image(b), "focal_px": 480.0, "save_ply": True}
        kw["filename_prefix"] = f"fastforks/two_photos_{case['model']}"
    elif node in {"MergePhotos", "Mosaic"}:  # overlapping garden photos (a smoke test of the aligner and the merge)
        kw["images"] = _image(*_garden(4))
        kw["max_size"] = 800
    elif (
        node == "TrackCamera"
    ):  # TUM freiburg1_room: 12 frames, its depth maps (5000 per metre read as mm: a smoke test)
        from PIL import Image  # noqa: PLC0415

        frames = [np.asarray(Image.open(f).convert("RGB")) for f in sorted(TUM.glob("*.png"))[:12]]
        kw |= {"images": _image(*frames), "depth_folder": _tum_depth_folder(12), "unit": "mm"}
        kw |= {"fx": 517.3, "fy": 516.5, "cx": 318.6, "cy": 255.3}
    elif node == "VolumeInteractive":
        kw |= {
            "volume_path": _linked(CT, "ct_s0013.nii.gz"),
            "points": "150,87,115",
            "filename_prefix": "fastforks/click",
        }
    else:
        msg = f"no input recipe for node {node}"
        raise ValueError(msg)
    return kw


# --- measurement ---------------------------------------------------------------------------------------------------


def sanity(out: tuple[Any, ...]) -> tuple[list[str], list[str]]:  # noqa: C901
    """Per output a short description, and the problems (non-finite, constant image, empty string, missing file)."""
    import torch  # noqa: PLC0415

    desc, bad = [], []
    for i, o in enumerate(out):
        if isinstance(o, torch.Tensor):
            x = o.detach().float()
            finite = bool(torch.isfinite(x).all())
            std = float(x[torch.isfinite(x)].std()) if x.numel() > 1 and finite else 0.0
            desc.append(f"{tuple(o.shape)} {str(o.dtype).removeprefix('torch.')} std={std:.3g}")
            if not finite:
                bad.append(f"out{i} non-finite")
            elif std == 0:
                bad.append(f"out{i} constant")
        elif isinstance(o, str):
            p = Path(o) if len(o) < 4096 and o and "\n" not in o else None  # noqa: PLR2004
            if p is not None and p.is_absolute() and p.exists():
                size = sum(f.stat().st_size for f in p.rglob("*")) if p.is_dir() else p.stat().st_size
                desc.append(f"path {p.name} {size / 1e6:.2f} MB")
                if size == 0:
                    bad.append(f"out{i} empty file")
            else:
                desc.append(f"str[{len(o)}] {o[:80]!r}")
                if not o.strip() or o.strip() in {"[]", "[[]]", "{}"}:
                    bad.append(f"out{i} empty string")
        elif isinstance(o, float | int):
            desc.append(f"{o!r}")
            if not np.isfinite(o):
                bad.append(f"out{i} non-finite")
        else:
            desc.append(type(o).__name__)
    return desc, bad


class Timer:
    """Wall time of the pack's `load` and of `fastforks.load` while a node runs (each call, in order)."""

    def __init__(self) -> None:  # noqa: D107
        import fastforks  # noqa: PLC0415

        self.pack_calls: list[tuple[tuple[Any, ...], float]] = []
        self.lib_calls: list[tuple[str, dict[str, Any], float]] = []
        self.lib = fastforks.load
        self.modules = impl()
        self.inside = False  # library loads count only inside a pack load (not ones the library makes itself)
        timer = self

        def lib_load(mid: str, **kw: Any) -> Any:  # noqa: ANN401
            t = time.perf_counter()
            m = timer.lib(mid, **kw)
            _sync()
            if timer.inside:
                timer.lib_calls.append((mid, kw, time.perf_counter() - t))
            return m

        pack_load = self.modules["fastforks_comfyui.nodes"].load

        def load(label: str, backend: str, dtype: str, options: dict[str, Any] | None = None) -> Any:  # noqa: ANN401
            t = time.perf_counter()
            timer.inside = True
            try:
                m = pack_load(label, backend, dtype, options)
            finally:
                timer.inside = False
            _sync()
            timer.pack_calls.append(((label, backend, dtype, options), time.perf_counter() - t))
            return m

        self.pack_load = pack_load
        fastforks.load = lib_load
        for mod in self.modules.values():
            mod.load = load

    def clear(self) -> None:  # noqa: D102
        self.pack_calls.clear()
        self.lib_calls.clear()


def _sync() -> None:
    import torch  # noqa: PLC0415

    if torch.cuda.is_available():
        torch.cuda.synchronize()


def measure(case: dict[str, Any], timer: Timer) -> dict[str, Any]:  # noqa: PLR0915 - one measurement
    """Run one case: first call (pack load inside), warm calls, then pack reload vs library load."""
    import torch  # noqa: PLC0415

    import fastforks  # noqa: PLC0415
    from fastforks import registry  # noqa: PLC0415

    nodes = sys.modules["fastforks_comfyui.nodes"]
    pack = sys.modules["comfyui_fastforks"]
    row: dict[str, Any] = {k: case[k] for k in ("id", "node", "model", "variant", "weights")}
    if case["weights"] > MAX_WEIGHTS:
        return row | {
            "status": "skipped",
            "error": f"weights {case['weights'] / 1e9:.1f} GB > {MAX_WEIGHTS / 1e9:.0f} GB",
        }
    node = pack.NODE_CLASS_MAPPINGS["Fastforks" + case["node"]]()
    kw = inputs(case)
    nodes.unload_all()
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    timer.clear()
    t = time.perf_counter()
    try:
        out = node.execute(**kw)
        _sync()
    except Exception as e:  # noqa: BLE001 - recorded
        text = f"{type(e).__name__}: {e}"
        offline = "offline mode" in text or "FASTFORKS_OFFLINE" in text
        nodes.unload_all()
        return row | {
            "status": "not cached" if offline else "fail",
            "error": text[:2000],
            "trace": "" if offline else traceback.format_exc()[-3000:],
        }
    first = time.perf_counter() - t
    pack_cold = sum(s for _, s in timer.pack_calls)
    lib_inner = sum(s for *_, s in timer.lib_calls)
    loads = [args for args, _ in timer.pack_calls]
    lib_args = [(mid, kw2) for mid, kw2, _ in timer.lib_calls]
    n_warm = 1 if case["node"] in HEAVY_NODES else 3
    if case["node"] in {"SemanticSegment", "Parse"} and not kw["classes"]:  # empty: an empty mask, by design
        found = [c.strip() for c in out[2].split(",") if c.strip() and c.strip() != "background"]
        kw["classes"] = "person" if "person" in found else found[0]  # the warm calls check the class masks
    warm = []
    for _ in range(n_warm):
        timer.clear()
        t = time.perf_counter()
        out = node.execute(**kw)
        _sync()
        warm.append(time.perf_counter() - t)
    hit = sum(s for _, s in timer.pack_calls)
    peak_alloc, peak_res = torch.cuda.max_memory_allocated(), torch.cuda.max_memory_reserved()
    desc, bad = sanity(out)
    extra = {}
    if case["variant"] == "calibration":
        extra = _metric_depth(kw)
        if not 1.5 < extra.get("median_depth_m", 0) < 8.0:  # noqa: PLR2004 - the scene is 2-5 m away
            bad.append(f"median depth {extra.get('median_depth_m')} m outside 1.5-8 m")
    backends = [nodes.describe_backend(m.backend) for m in nodes._cache.values()]  # noqa: SLF001
    # pack reload (cached weights, imports done) vs fastforks.load with the arguments the pack passed, alternating
    pack_t, lib_t = [], []
    for _ in range(2):
        nodes.unload_all()
        t = time.perf_counter()
        with registry.allow_noncommercial():
            for args in loads:
                timer.pack_load(*args)
        _sync()
        pack_t.append(time.perf_counter() - t)
        nodes.unload_all()
        t = time.perf_counter()
        with registry.allow_noncommercial():
            held = [timer.lib(mid, **kw2) for mid, kw2 in lib_args]
        _sync()
        lib_t.append(time.perf_counter() - t)
        del held
        gc.collect()
        torch.cuda.empty_cache()
    nodes.unload_all()
    del fastforks
    pack_s, lib_s = statistics.median(pack_t), statistics.median(lib_t)
    return (
        row
        | {
            "status": "warn" if bad else "ok",
            "problems": bad,
            "outputs": desc,
            "backend": backends,
            "pack_load_cold_s": round(pack_cold, 3),
            "lib_inside_cold_s": round(lib_inner, 3),
            "pack_load_s": round(pack_s, 3),
            "lib_load_s": round(lib_s, 3),
            "load_ratio": round(pack_s / lib_s, 3) if lib_s > 0 else None,
            "cache_hit_s": round(hit, 4),
            "first_call_s": round(first - pack_cold, 3),
            "warm_call_s": round(statistics.median(warm), 3),
            "peak_alloc_mb": round(peak_alloc / 2**20),
            "peak_reserved_mb": round(peak_res / 2**20),
        }
        | extra
    )


def _metric_depth(kw: dict[str, Any]) -> dict[str, Any]:
    """The library's metric depth of the calibrated pair (the node only shows it as an image)."""
    import torch  # noqa: PLC0415

    nodes = sys.modules["fastforks_comfyui.nodes"]
    m = next(iter(nodes._cache.values()))  # noqa: SLF001
    convert = sys.modules["fastforks_comfyui.convert"]
    rig = str(WORK / "comfy" / "input" / kw["calibration"])
    r = m(convert.frame(kw["left"], 0, m.device), convert.frame(kw["right"], 0, m.device), rig=rig)
    z = torch.as_tensor(r.depth()).float()
    z = z[torch.isfinite(z) & (z > 0)]
    return {"median_depth_m": round(float(z.median()), 3) if z.numel() else None}


# --- driver --------------------------------------------------------------------------------------------------------


def _match(case_id: str, texts: str | None) -> bool:
    return bool(texts) and any(t in case_id for t in texts.split(","))


def _done(rerun: str | None = None) -> set[str]:
    """Case ids with a result; those matching `rerun` only with a result of the current commit."""
    if not RESULTS.exists():
        return set()
    rows = [json.loads(line) for line in RESULTS.read_text().splitlines() if line.strip()]
    head = _commit()
    return {r["id"] for r in rows if not _match(r["id"], rerun) or r.get("commit") == head}


def _record(row: dict[str, Any]) -> None:
    row |= {"commit": _commit(), "gpu": _gpu(), "date": time.strftime("%Y-%m-%d %H:%M")}
    with RESULTS.open("a") as f:
        f.write(json.dumps(row) + "\n")


def _commit() -> str:
    return subprocess.run(
        ["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"], capture_output=True, text=True, check=False
    ).stdout.strip()


def _gpu() -> str:
    import torch  # noqa: PLC0415

    return torch.cuda.get_device_name() if torch.cuda.is_available() else "cpu"


def run(budget: float, only: str | None, rerun: str | None) -> int:
    """Pending cases until `budget` seconds; a case that started twice without a result is recorded as crashed."""
    start = time.perf_counter()
    cases = json.loads((WORK / "cases.json").read_text())
    if only:
        cases = [c for c in cases if _match(c["id"], only)]
    marks = WORK / "started"
    marks.mkdir(exist_ok=True)
    done = _done(rerun)
    pending = [c for c in cases if c["id"] not in done]
    for c in pending:
        mark = marks / (re.sub(r'[\/:*?"<>|]', "_", c["id"]) + "@" + _commit())
        if mark.exists() and int(mark.read_text() or 0) >= 2:  # noqa: PLR2004 - killed twice: give up
            _record(
                {k: c[k] for k in ("id", "node", "model", "variant", "weights")}
                | {"status": "crashed", "error": "the process died twice in this case (timeout, OOM kill or crash)"}
            )
            done.add(c["id"])
    pending = [c for c in pending if c["id"] not in done]
    if not pending:
        return 3
    import_pack()
    timer = Timer()
    ran = 0
    for c in sorted(pending, key=lambda c: not c["heavy"]):  # heavy ones first in a fresh process
        elapsed = time.perf_counter() - start
        if elapsed > budget or (ran and c["heavy"] and elapsed > 20):  # noqa: PLR2004
            continue
        mark = marks / (re.sub(r'[\/:*?"<>|]', "_", c["id"]) + "@" + _commit())
        tries = int(mark.read_text() or 0) if mark.exists() else 0
        if tries and ran:  # a retry runs only as the first case of a process
            continue
        mark.write_text(str(tries + 1))
        print(f"[{elapsed:6.1f}s] {c['id']}", flush=True)
        try:
            row = measure(c, timer)
        except Exception as e:  # noqa: BLE001 - a harness error is recorded, not fatal
            row = {k: c[k] for k in ("id", "node", "model", "variant", "weights")}
            row |= {
                "status": "fail",
                "error": f"harness: {type(e).__name__}: {e}"[:2000],
                "trace": traceback.format_exc()[-3000:],
            }
        _record(row)
        ran += 1
        print(f"    -> {row['status']} {row.get('error', '')[:200]}", flush=True)
        if "CUDA error" in row.get("error", ""):  # a poisoned context: the next process starts clean
            break
    return 0


def report() -> None:
    rows = {}
    for line in RESULTS.read_text().splitlines():
        if line.strip():
            r = json.loads(line)
            rows[r["id"]] = r  # the latest row of a case (reruns after a fix)
    cases = json.loads((WORK / "cases.json").read_text())
    order = {c["id"]: i for i, c in enumerate(cases)}
    rows = dict(sorted(rows.items(), key=lambda kv: order.get(kv[0], 1 << 30)))
    by: dict[str, int] = {}
    for r in rows.values():
        by[r["status"]] = by.get(r["status"], 0) + 1
    ratios = sorted((r["load_ratio"], r["id"]) for r in rows.values() if r.get("load_ratio"))
    lines = [
        f"# ComfyUI pack validation, {DATE}",
        "",
        f"GPU {next((r['gpu'] for r in rows.values()), '?')}; commits "  # noqa: ISC004
        f"{', '.join(sorted({r['commit'] for r in rows.values()}))}; harness `tools/comfyui_validate.py` "
        f"(run via `{os.environ.get('COMFYVAL_RUNNER', 'review/comfyui_validate.sh')}`: a RAM-capped slot, "
        "a GPU-lock tier,"
        " a systemd unit with MemoryMax=14G, time-limited chunks).",
        "",
        f"Cases {len(rows)} of {len(cases)} planned: " + ", ".join(f"{k} {v}" for k, v in sorted(by.items())) + ".",
    ]
    if ratios:
        vals = [v for v, _ in ratios]
        lines += [
            "",
            f"Pack / library load time (warm reload, median of 2 each): median {statistics.median(vals):.2f}, "  # noqa: ISC004
            f"worst {', '.join(f'{i} {v:.2f}' for v, i in ratios[-5:][::-1])}.",
        ]
    lines += [
        "",
        "Times in s; cold = the pack's first load in the process (inside the first run); pack / lib = warm reloads; "  # noqa: ISC004
        "first / warm = call time without the load; peak = GPU MB allocated / reserved.",
        "",
        "| case | status | backend | cold | pack | lib | ratio | first | warm | peak | outputs / error |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in rows.values():
        if r["status"] in {"ok", "warn"}:
            note = "; ".join(r.get("problems", []) + r.get("outputs", []))
            if "median_depth_m" in r:
                note = f"median depth {r['median_depth_m']} m; " + note
            lines.append(
                f"| {r['id']} | {r['status']} | {', '.join(r['backend'])} | {r['pack_load_cold_s']} | {r['pack_load_s']}"  # noqa: E501
                f" | {r['lib_load_s']} | {r['load_ratio']} | {r['first_call_s']} | {r['warm_call_s']} | "
                f"{r['peak_alloc_mb']}/{r['peak_reserved_mb']} | {note.replace('|', '/')[:300]} |"
            )
        else:
            err = r.get("error", "").replace("|", "/").replace("\n", " ")[:300]
            lines.append(f"| {r['id']} | {r['status']} | | | | | | | | | {err} |")
    REPORT.write_text("\n".join(lines) + "\n")
    print(REPORT)


def main() -> None:
    global MAX_WEIGHTS  # noqa: PLW0603
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["plan", "run", "report"])
    ap.add_argument("--budget", type=float, default=150.0)
    ap.add_argument("--rerun", help="also run these (comma-separated texts) again if their result is of another commit")
    ap.add_argument("--only", help="run only the case ids containing one of these comma-separated texts")
    ap.add_argument("--models", type=Path, help="plan: one case per (node, model) of this audit TSV's models")
    ap.add_argument("--max-weights", type=float, default=MAX_WEIGHTS / 1e9, help="run: skip models above this many GB")
    a = ap.parse_args()
    MAX_WEIGHTS = a.max_weights * 1e9
    WORK.mkdir(parents=True, exist_ok=True)
    if a.cmd == "plan":
        cases = plan_models(a.models) if a.models else plan()
        (WORK / "cases.json").write_text(json.dumps(cases, indent=1))
        heavy = sum(c["heavy"] for c in cases)
        print(f"{len(cases)} cases ({heavy} heavy) -> {WORK / 'cases.json'}")
    elif a.cmd == "run":
        sys.exit(run(a.budget, a.only, a.rerun))
    else:
        report()


if __name__ == "__main__":
    with contextlib.suppress(KeyboardInterrupt):
        main()
