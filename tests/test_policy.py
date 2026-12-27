"""Repository rules that keep ~hundreds of models maintainable (see AGENTS.md)."""

from __future__ import annotations

import ast
import dataclasses
import functools
import re
import sys
import tomllib
from pathlib import Path
from typing import get_args

import pytest

import build_dists
import fp16_candidates
from fastforks._core import licences, registry
from fastforks._core.licences import CodeClass, licence_class

ROOT = Path(__file__).resolve().parents[1]

SRC = Path(__file__).parents[1] / "src" / "fastforks"
# Runtime dependency allowlist (pyproject `dependencies`); optional extras in one module each.
ALLOWED = {"torch", "numpy", "PIL", "platformdirs", "safetensors", "isal", "fastforks"}
OPTIONAL = {
    "sam_3d_body": {"sam3d.py"},  # explicitly loaded in Meta's upstream Body environment
    "huggingface_hub": {"_core/files.py"},  # gated weights download through it when installed
    "tensorrt": {"_core/export.py"},
    "onnx_ir": {"_core/export.py"},  # comes with onnxscript (the onnx extra)
    "onnx": {"_core/export.py"},  # the dynamic-export check reads the written file
    "onnxruntime": {"_core/export.py"},  # ... and runs it in range, when installed
    "timm": {"shared/libnet/_torch.py"},  # the timm / torchvision extras: families built by those libraries
    "torchvision": {  # R-CNN ops and lazily constructed optional library networks
        "detection/_ops.py",
        "shared/libnet/_torch.py",
    },
    "transformers": {  # optional libraries imported only when constructing their networks
        "vision_language/models/florence2/model.py",
        "vision_language/models/florence2/cache.py",
        "shared/seginfer/__init__.py",
    },
    # a dependency of transformers: the SigLIP 2 tokenizer.json
    "tokenizers": {"retrieval/models/image_text/common.py"},
    # TOML before / after Python 3.11, and a type-only import (3.11's `Self`)
    "tomllib": {"_core/compat.py"},
    "tomli": {"_core/compat.py"},
    "typing_extensions": {"_core/compat.py"},
    "laspy": {"stereo/geometry/ply.py"},  # .las / .laz point clouds (dependencies, imported in this module only)
    "lazrs": {"stereo/geometry/ply.py"},
    "pycolmap": {"matching/sfm.py"},  # `sfm.reconstruct` (the `sfm` extra)
    "tapirscan": {"ocr/_scan.py"},  # `ocr.scan_codes` (the `codes` extra)
    "nibabel": {"volume/_nifti.py"},  # `read_nifti` / `write_nifti` (the `nifti` extra)
    "pydicom": {"volume/_nifti.py"},  # `read_dicom` (the `dicom` extra)
    "mlx": {
        "_core/mlx.py",
        "_core/mlx_cache.py",
    },  # the mlx extra (device="mlx"): family and kernel code takes `mx` from this module
}
# Files allowed to import computed module names: the registry imports `fastforks.<task>.models.<family>.model`, the
# task package its own `<task>` spec modules, the top level the module of each lazily re-exported name, `lazy` the
# module of a stand-in (torch) at its first use.
DYNAMIC = {
    "__init__.py",
    "shared/libnet/__init__.py",
    "shared/lightglue/__init__.py",
    "_core/lazy.py",
    "_core/registry.py",
    "_core/tasks/__init__.py",
}
# Known violations of three rules on main, open in the depth / features workstreams. Exempt per file (and per name),
# so the rules stay active for every other file of these tasks; remove an entry when its file is fixed.
# LingBot-Depth reuses MoGe's neck / heads and its kernels-mode helpers (upstream builds on MoGe's modules):
CROSS_FAMILY_IMPORTS: dict[str, str | tuple[str, ...]] = {
    f"depth/models/lingbot_depth/{file}.py": "fastforks.depth.models.moge" for file in ("model", "net")
}
# LingBot-Map is VGGT's code with a streaming aggregator: it reuses VGGT's modules and fast path.
CROSS_FAMILY_IMPORTS |= {
    f"multiview/models/lingbot_map/{file}.py": "fastforks.multiview.models.vggt" for file in ("mlx", "model", "net")
}
# ReSplat builds on DepthSplat's code (same authors): it reuses its depth network modules and kernels-mode helpers.
CROSS_FAMILY_IMPORTS |= {
    f"multiview/models/resplat/{file}.py": "fastforks.multiview.models.depthsplat"
    for file in ("model", "net/mv_unimatch")
}
# Marigold normals v1-1 runs Marigold depth's DDIM schedule.
CROSS_FAMILY_IMPORTS["depth/models/marigold_normals/model.py"] = "fastforks.depth.models.marigold"
# TIPSv2's image encoder is the DINOv2 ViT: it reuses DINOv2's runners with its own checkpoint / position interpolation.
CROSS_FAMILY_IMPORTS["features/models/tipsv2/model.py"] = "fastforks.features.models.dinov2"
# YuNet reuses RetinaFace's greedy NMS (same face-detection decode).
CROSS_FAMILY_IMPORTS["pose/models/yunet/model.py"] = "fastforks.pose.models.retinaface.model"
# EdgeTAM is SAM2 with a RepViT trunk and a smaller video memory: it reuses the SAM2 prompt side, neck, decoder, video
# tracker and their MLX port.
CROSS_FAMILY_IMPORTS |= {
    f"promptable_segmentation/models/edgetam/{file}.py": "fastforks.promptable_segmentation.models.sam2"
    for file in ("model", "video", "mlx", "mlx_net")
}
# PP-OCRv6 is PP-OCRv5's pipeline with a new recogniser; MediaPipe Hand runs the face family's BlazeBlock landmarker.
CROSS_FAMILY_IMPORTS["ocr/models/ppocrv6/model.py"] = "fastforks.ocr.models.ppocrv5"
CROSS_FAMILY_IMPORTS |= {
    f"pose/models/mediapipe_hand/{file}.py": "fastforks.pose.models.mediapipe_face" for file in ("model", "mlx")
}
# GNM Head is the landmark networks' encoder, decoder layers and crop with another head (same upstream repo).
CROSS_FAMILY_IMPORTS |= {
    f"pose/models/gnm_head/{file}.py": "fastforks.pose.models.gnm_landmarks"
    for file in ("head", "host", "mlx", "model")
}
# Sapiens2 pose is the segmentation family's Sapiens2 ViT and decoder layers with a heatmap head (same upstream repo).
CROSS_FAMILY_IMPORTS |= {
    f"pose/models/sapiens2_pose/{file}.py": "fastforks.segmentation.models.sapiens2" for file in ("model", "net")
}
# MonSter++ is MonSter's code (same authors; our forks share the kernels code): it runs MonSter's kernels forward.
CROSS_FAMILY_IMPORTS["stereo/models/monster_plusplus/kernels/inference.py"] = "fastforks.stereo.models.monster.kernels"
# BridgeDepth's network contains NMRF (upstream copied it): its kernels runner runs NMRF's fused blocks.
CROSS_FAMILY_IMPORTS["stereo/models/bridgedepth/kernels/inference.py"] = "fastforks.stereo.models.nmrf.kernels"
# HQ-SAM is SAM's ViT-B/L/H with an HQ mask decoder (its encoder returns one more feature): it runs SAM's encoders.
CROSS_FAMILY_IMPORTS["promptable_segmentation/models/sam_hq/model.py"] = "fastforks.promptable_segmentation.models.sam"
# Table Transformer is DETR with a ResNet-18 and pre-norm layers: its MLX network reuses DETR's MLX attention and stem.
CROSS_FAMILY_IMPORTS["detection/models/table_transformer/mlx_net.py"] = "fastforks.detection.models.detr"
# Pi3X is Pi3 with conv heads and a metric decoder: its MLX network extends Pi3's (trunk, decoders, camera head).
CROSS_FAMILY_IMPORTS |= {
    f"multiview/models/pi3x/{file}.py": "fastforks.multiview.models.pi3" for file in ("mlx", "mlx_net")
}
# Depth Anything 3 on several views is the depth family's network with attention over all views.
CROSS_FAMILY_IMPORTS |= {
    f"multiview/models/depth_anything_3_multiview/{file}.py": "fastforks.depth.models.depth_anything_3"
    for file in ("model", "params", "mlx", "mlx_net")
}
# LoopMap is VGGT-Omega's trunk, aggregator and heads around a loop: its kernels runner runs VGGT-Omega's blocks and its
# MLX network reuses the pieces.
CROSS_FAMILY_IMPORTS |= {
    f"multiview/models/loopmap/{file}.py": "fastforks.multiview.models.vggt_omega" for file in ("model", "mlx_net")
}
TORCH_LOAD = {"depth/models/midas/model.py", "depth/models/zoedepth/model.py"}  # per-family checkpoint loaders
UNDOCUMENTED_CONSTANTS = {
    ("depth/models/depth_anything_3/model.py", "PATCH"),
    ("depth/models/depth_anything_3/model.py", "HEAD_DIM"),
    ("depth/models/depth_anything_3/model.py", "_FEATURES"),
    ("depth/models/depth_anything_v2/model.py", "PATCH"),
    ("depth/models/midas/model.py", "MULTIPLE"),
    ("depth/models/moge/model.py", "_REFINE_STEPS"),
    ("depth/models/moge/model.py", "_DEPTH_RES"),
    ("depth/models/unik3d/model.py", "LEVELS"),
    ("depth/models/unik3d/model.py", "SLOPE"),
    ("features/models/dinov3_convnext/model.py", "EPS"),
    ("features/models/dinov3/model.py", "_WIDE"),
}


def imported_roots(path: Path) -> set[str]:
    roots = set()
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"), str(path))):
        if isinstance(node, ast.Import):
            roots |= {a.name.split(".")[0] for a in node.names}
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            roots.add(node.module.split(".")[0])
        elif isinstance(node, ast.Call) and _dynamic_import(node) and node.args:
            name = _literal_prefix(node.args[0])
            if name is None:
                roots.add(f"<non-literal import at line {node.lineno}>")
            elif not name.startswith("."):
                roots.add(name.split(".")[0])
    return roots


def _dynamic_import(call: ast.Call) -> bool:
    """`importlib.import_module(...)`, `import_module(...)` or `__import__(...)`."""
    f = call.func
    name = f.attr if isinstance(f, ast.Attribute) else f.id if isinstance(f, ast.Name) else ""
    return name in {"import_module", "__import__"}


def _literal_prefix(arg: ast.expr) -> str | None:
    """The literal module name, or the literal start of an f-string (`f"fastforks.kernels.{n}"`), else `None`."""
    if isinstance(arg, ast.Constant) and isinstance(arg.value, str):
        return arg.value
    if isinstance(arg, ast.JoinedStr) and arg.values and isinstance(arg.values[0], ast.Constant):
        return str(arg.values[0].value)
    return None


@pytest.mark.parametrize("path", sorted(SRC.rglob("*.py")), ids=lambda p: p.relative_to(SRC).as_posix())
def test_import_allowlist(path):
    rel = path.relative_to(SRC).as_posix()
    bad = {
        r
        for r in imported_roots(path) - ALLOWED - set(sys.stdlib_module_names)
        if rel not in OPTIONAL.get(r, set()) and not (r.startswith("<non-literal") and rel in DYNAMIC)
    }
    assert not bad, f"{rel} imports {bad}; only {sorted(ALLOWED)} (+ stdlib) are allowed"


@pytest.mark.parametrize("task", registry.TASKS)
def test_model_directories(task):
    families = {card.family: card for card, _ in registry.cards(task).values()}
    root = SRC / task / "models"
    assert set(families) == {p.parent.name for p in root.glob("*/card.toml")}
    for fam, card in families.items():
        d = root / fam
        for f in card.licence.files:
            assert (d / f).is_file(), f"{fam}: licence file {f} missing"
        assert (d / "__init__.py").is_file()
        assert "RUNNERS = " in (d / "model.py").read_text(encoding="utf-8")
        for lib in card.kernel_libs + card.mps_kernel_libs + card.mlx_kernel_libs:
            assert (SRC / "kernels" / lib / "__init__.py").is_file(), f"{fam}: unknown kernel library {lib}"


def test_every_model_is_in_exactly_one_wheel():
    dists = tomllib.loads((ROOT / "dists.toml").read_text(encoding="utf-8"))
    specs = [{"code_classes": build_dists.CORE_CLASSES}, *dists.values()]
    shipped = [d.relative_to(SRC).as_posix() for spec in specs for d in build_dists.select(spec)]
    every = {f"{c.task}/models/{c.family}" for t in registry.TASKS for c, _ in registry.cards(t).values()}
    assert sorted(shipped) == sorted(every)


def test_distributions_are_licence_classes():
    dists = tomllib.loads((ROOT / "dists.toml").read_text(encoding="utf-8"))
    for name, spec in dists.items():
        assert set(spec) <= {"summary", "code_classes", "tasks"}, name
        assert set(spec["code_classes"]) <= set(get_args(CodeClass)) - set(build_dists.CORE_CLASSES), name
        assert set(spec.get("tasks", ())) <= set(registry.TASKS), name


def test_core_wheel_licence_covers_its_model_families():
    """The generated core pyproject adds the code licences and licence files of the permissive families."""
    text = build_dists.core_pyproject((ROOT / "pyproject.toml").read_text(encoding="utf-8"), {}, "1.2.3")
    project = tomllib.loads(text)["project"]
    core = [c for t in registry.TASKS for c, _ in registry.cards(t).values() if c.licence.code_class == "permissive"]
    wanted = _terms(tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]["license"])
    for card in core:
        wanted |= _terms(card.licence.code)
    assert _terms(project["license"]) == wanted
    for card in core:
        for f in card.licence.files:
            assert f"src/fastforks/{card.task}/models/{card.family}/{f}" in project["license-files"]


@functools.cache
def imported_modules(path: Path, *, top_only: bool = False) -> frozenset[str]:
    """Absolute names of the `fastforks` modules `path` imports (relative resolved; `from m import x` adds m, m.x).

    `top_only`: only the module-level import statements (what importing the module runs).
    """
    package = ["fastforks", *path.relative_to(SRC).parent.parts]
    package.append("")  # level 1 resolves against the containing package, for modules and `__init__.py` alike
    out = set()
    tree = ast.parse(path.read_text(encoding="utf-8"), str(path))
    for node in tree.body if top_only else ast.walk(tree):
        if isinstance(node, ast.Import):
            out |= {a.name for a in node.names}
        elif isinstance(node, ast.ImportFrom):
            base = package[: len(package) - node.level] if node.level else []
            mod = ".".join([*[b for b in base if b], *([node.module] if node.module else [])])
            out |= {mod, *(f"{mod}.{a.name}" for a in node.names)}  # `from pkg import mod` imports pkg.mod
    return frozenset(m for m in out if m.split(".")[0] == "fastforks")


SHARED = sorted(p.parent.name for p in (SRC / "shared").glob("*/meta.toml"))


def _family_files(task: str, family: str) -> list[Path]:
    return sorted((SRC / task / "models" / family).rglob("*.py"))


@pytest.mark.parametrize("task", registry.TASKS)
def test_families_do_not_import_each_other(task):
    models = f"fastforks.{task}.models."
    for card, _ in registry.cards(task).values():
        own = models + card.family
        for path in _family_files(task, card.family):
            allowed = CROSS_FAMILY_IMPORTS.get(path.relative_to(SRC).as_posix(), own)
            prefixes = tuple(p + "." for p in ((allowed,) if isinstance(allowed, str) else allowed))
            bad = {
                m
                for m in imported_modules(path)
                if m.startswith(models) and not (m + ".").startswith((own + ".", *prefixes))
            }
            assert not bad, f"{path.relative_to(SRC)} imports another family: {bad} (move shared code to shared/)"


def _task_model_imports(modules: set[str] | frozenset[str]) -> set[str]:
    """Separate forbidden task-family dependencies from upstream shared net/models packages."""
    return {
        m
        for m in modules
        if any(m == f"fastforks.{t}.models" or m.startswith(f"fastforks.{t}.models.") for t in registry.TASKS)
    }


def test_task_model_boundary_includes_all_tasks_but_not_shared_vendor_models():
    forbidden = {f"fastforks.{task}.models.family.model" for task in registry.TASKS}
    forbidden |= {"fastforks.pose.models"}
    allowed = {"fastforks.shared.vendor.net.models.network", "fastforks.pose.models_extra", "torchvision.models"}
    assert _task_model_imports(forbidden | allowed) == forbidden


@pytest.mark.parametrize("area", ["_core", "kernels", "shared"])
def test_core_does_not_import_models(area):
    for path in sorted((SRC / area).rglob("*.py")):
        # Vendored shared architectures may retain an upstream package named "models".
        # The boundary forbids dependencies on task-specific model families.
        bad = _task_model_imports(imported_modules(path))
        assert not bad, f"{path.relative_to(SRC)} imports model code {bad}"


@pytest.mark.parametrize("module", SHARED)
def test_shared_modules_are_permissive(module):
    d = SRC / "shared" / module
    meta = tomllib.loads((d / "meta.toml").read_text(encoding="utf-8"))
    assert set(meta) <= {"summary", "licence", "files", "derived_from"}, f"{module}: unknown meta.toml keys"
    assert licence_class(meta["licence"], f"shared/{module}") == "permissive", "shared code ships in the core wheel"
    for f in meta["files"]:
        assert (d / f).is_file(), f"shared/{module}: licence file {f} missing"
    shared = {
        m.split(".")[2] for p in d.rglob("*.py") for m in imported_modules(p) if m.startswith("fastforks.shared.")
    }
    shared &= set(SHARED)  # single-file helpers (`shared/cuda_graphs.py`: no meta, no third-party code) are core code
    assert shared <= {module}, f"shared/{module} imports other shared modules {shared - {module}}: list them in meta"


def test_shared_directories_have_meta():
    dirs = {p.name for p in (SRC / "shared").iterdir() if p.is_dir() and p.name != "__pycache__"}
    assert dirs == set(SHARED), f"shared/ directories without meta.toml: {dirs - set(SHARED)}"


@pytest.mark.parametrize("task", registry.TASKS)
def test_card_uses_matches_imports(task):
    cards = {card.family: card for card, _ in registry.cards(task).values()}
    for card in cards.values():
        used = {
            m.split(".")[2]
            for p in _family_files(task, card.family)
            for m in imported_modules(p)
            if m.startswith("fastforks.shared.")
        }
        assert set(card.uses) == used, f"{card.family}: card uses {sorted(card.uses)}, code imports {sorted(used)}"


@pytest.mark.parametrize("task", registry.TASKS)
def test_weight_names_are_unique_per_family(task):
    """A local weights folder holds `<family>/<name>`: two different files of one family need two names
    (e.g. `DA3MONO-LARGE/model.safetensors`, not `model.safetensors` for every variant)."""
    for card, _ in registry.cards(task).values():
        files: dict[str, set[str]] = {}
        for v in card.variants:
            for w in v.weights:
                files.setdefault(w.name, set()).add(w.sha256)
        clash = sorted(name for name, shas in files.items() if len(shas) > 1)
        assert not clash, f"{card.family}: one name for different files: {clash}"


@pytest.mark.parametrize("task", registry.TASKS)
def test_every_family_has_max_or_says_why_not(task):
    """Portable + kernels per family; one without kernels states why (`[modes.kernels] status = "none"`)."""
    for card, _ in registry.cards(task).values():
        assert ("kernels" in card.modes) != bool(card.no_kernels_reason), (
            f"{task}/{card.family}: no kernels and no reason"
        )


def test_kernels_on_a_portable_only_family_raises_with_the_reason(monkeypatch):
    """`load(mode="kernels")` on a family with `[modes.kernels] status = "none"` raises the card's reason (a test card:
    every family has a kernels backend at the moment)."""
    from fastforks import BackendUnavailableError, stereo  # noqa: PLC0415

    card, variant = next(iter(registry.cards("stereo").values()))
    reason = "our fork's only kernel gains < 2 % (test card)"
    fake = dataclasses.replace(card, modes=tuple(m for m in card.modes if m != "kernels"), no_kernels_reason=reason)
    monkeypatch.setattr(registry, "resolve", lambda _task, _model: (fake, variant))
    with pytest.raises(BackendUnavailableError, match=re.escape(reason)):
        stereo.load(variant.id, mode="kernels", device="cpu")


def _module_file(name: str) -> Path | None:
    p = SRC.joinpath(*name.split(".")[1:])
    return next((f for f in (p.with_suffix(".py"), p / "__init__.py") if f.is_file()), None)


def _task_helpers(task: str, files: list[Path]) -> list[Path]:
    """The task's own helper modules (`fastforks.<task>._*`) and the other families' modules it may import
    (`CROSS_FAMILY_IMPORTS`: MonSter++ runs MonSter's kernels forward) that `files` import, transitively."""
    found: list[Path] = []
    queue = list(files)
    while queue:
        for m in imported_modules(queue.pop()):
            f = _module_file(m) if m.startswith((f"fastforks.{task}._", f"fastforks.{task}.models.")) else None
            if f is not None and f not in found and f not in files:
                found.append(f)
                queue.append(f)
    return found


def _optimize_imports(files: list[Path]) -> set[str]:
    """Modules imported, transitively, through the `fastforks._optimize` modules that `files` import.

    A module counts with all its imports (also those inside functions: `optimize(mode="kernels")` loads its kernel
    libraries lazily); a package that is only imported because one of its submodules is (`from
    fastforks._optimize import conv_ops`) counts with its module-level imports only, which is what Python runs.
    """
    opt = SRC / "_optimize"
    full: set[Path] = set()
    top: set[Path] = set()
    queue = [(p, True) for p in files]
    while queue:
        path, whole = queue.pop()
        tree = ast.parse(path.read_text(encoding="utf-8"), str(path))
        package = ["fastforks", *path.relative_to(SRC).parent.parts, ""]
        for node in ast.walk(tree) if whole else tree.body:
            if isinstance(node, ast.Import):
                targets = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom):
                base = package[: len(package) - node.level] if node.level else []
                mod = ".".join([*[b for b in base if b], *([node.module] if node.module else [])])
                subs = [f"{mod}.{a.name}" for a in node.names if _module_file(f"{mod}.{a.name}")]
                targets = subs if len(subs) == len(node.names) else [mod, *subs]  # names from `mod` itself: all of it
            else:
                continue
            for t in targets:
                parts = t.split(".")
                for i in range(2, len(parts) + 1):  # importing a.b.c runs a.b's module level, then a.b.c
                    name, whole_t = ".".join(parts[:i]), i == len(parts)
                    f = _module_file(name)
                    if f is None or opt not in (f.parent, *f.parents) or f in full or (not whole_t and f in top):
                        continue
                    (full if whole_t else top).add(f)
                    queue.append((f, whole_t))
    out = {m for f in full for m in imported_modules(f)}
    return out | {m for f in top - full for m in imported_modules(f, top_only=True)}


@pytest.mark.slow
@pytest.mark.parametrize("task", registry.TASKS)
def test_card_kernels_match_imports(task):
    """Declare direct dependencies; shared modules may contain alternative backends.

    Static imports give bounds, not the exact executed set: for example libnet also defines a Perception Encoder
    Metal runner that AlexNet never calls. GPU parity tests separately check the libraries actually launched for
    each exercised input, including CUDA graph capture and cuDNN half-accumulate calls.
    """
    # A `kernels` call swaps PyTorch's functions for those of the card's libraries that have some (`TORCH_OPS`).
    patches = {
        p.parent.name for p in (SRC / "kernels").glob("*/__init__.py") if "\nTORCH_OPS = " in p.read_text("utf-8")
    }
    # A task can also dispatch its input conversion before the family runner is called.
    # Require both a card check and a real import in that task's API.
    api = SRC / task / "_api.py"
    modules = imported_modules(api)
    patches |= {
        name for name in _GATED.findall(api.read_text(encoding="utf-8")) if f"fastforks.kernels.{name}" in modules
    }
    libs = {p.name for p in (SRC / "kernels").iterdir() if (p / "__init__.py").is_file()}
    cards = {card.family: card for card, _ in registry.cards(task).values()}
    for card in cards.values():
        # Shared modules count for families with a kernels backend (a portable-only family's `uses` is checked against
        # its imports in test_card_uses_matches_imports).
        family = _family_files(task, card.family)
        helpers = _task_helpers(task, family)  # D-FINE: `detection._convs.DepthwiseConvs` loads fvm_conv
        shared = [*card.uses, *(m.split(".")[2] for p in helpers for m in imported_modules(p) if m.startswith(_SHARED))]
        files = family + helpers + (_shared_closure(shared) if "kernels" in card.modes else [])
        files += [p for p in _task_helpers(task, files) if p not in files]
        mods = {m for p in files for m in imported_modules(p)} | _optimize_imports(files)
        used = {m.split(".")[2] for m in mods if m.startswith("fastforks.kernels.") and m.split(".")[2] in libs}
        todo = sorted(used)
        while todo:  # a kernel library built on another (`sapiens2_ops` calls `swiglu`)
            lib = todo.pop()
            new = {
                m.split(".")[2]
                for p in (SRC / "kernels" / lib).rglob("*.py")
                for m in imported_modules(p)
                if m.startswith("fastforks.kernels.") and m.split(".")[2] in libs
            } - used
            used |= new
            todo += new
        direct = {
            m.split(".")[2]
            for p in family
            for m in imported_modules(p)
            if m.startswith("fastforks.kernels.") and m.split(".")[2] in libs
        }
        # A family that loads another task's models through its public API (INSID3: `fastforks.features` DINOv3)
        # runs that task's kernels, which no static import shows: they bound what it may declare.
        other = {m.split(".")[1] for m in mods if m.split(".")[:1] == ["fastforks"] and m.count(".") >= 1} - {task}
        via = {
            lib
            for t in sorted(other & set(registry.TASKS))
            for c, _ in registry.cards(t).values()
            for lib in c.kernel_libs
        }
        # The Metal libraries (`*_metal`) are the MPS runner's, the MLX ones (`*_mlx`) the MLX runner's, the others
        # the CUDA one's: check each list on its own.
        metal, mlx = {u for u in used if u.endswith("_metal")}, {u for u in used if u.endswith("_mlx")}
        cuda = used - metal - mlx
        # A library the family runs only behind a card check (`"dw_conv" in ctx.card.kernel_libs_on(device)`) is opt-in:
        # a card enables it by listing it, so an unlisted one is not a missing declaration. So is one whose every call
        # sits behind an off switch (`FAST_WINDOW = False`: an unpublished binary).
        gated = {m for p in family for m in _GATED.findall(p.read_text(encoding="utf-8"))} | _switched_off(family)
        _kernel_import_bounds(
            card.family, set(card.kernel_libs), (direct & cuda) - gated, cuda | via | (patches & libs)
        )
        _kernel_import_bounds(card.family, set(card.mps_kernel_libs), direct & metal, metal)
        # A hand-written MLX network (AANet, DLNR, HITNet) calls the `graph_mlx` ops from its portable runner
        # too: without an MLX kernels mode there is no kernels list for them to go in.
        _kernel_import_bounds(
            card.family, set(card.mlx_kernel_libs), direct & mlx if card.kernels_mlx_dtypes else set(), mlx
        )


_SHARED = "fastforks.shared."
_GATED = re.compile(r'"(\w+)" in (?:libs|[\w.]*kernel_libs_on\()')


def _switched_off(files: list[Path]) -> set[str]:
    """The kernel libraries every use of which in `files` is guarded by an off switch: a module-level `NAME = False`, or
    an attribute set from one (`fit.fast = cuda.FAST_FIT`), in an `if` / `x if s else y` / `s and x` condition."""
    trees = [ast.parse(p.read_text(encoding="utf-8"), str(p)) for p in files]
    off = {
        t.id
        for tree in trees
        for n in tree.body
        if isinstance(n, ast.Assign) and isinstance(n.value, ast.Constant) and n.value.value is False
        for t in n.targets
        if isinstance(t, ast.Name)
    }
    off |= {
        t.attr
        for tree in trees
        for n in ast.walk(tree)
        if isinstance(n, ast.Assign) and _ids(n.value) & off
        for t in n.targets
        if isinstance(t, ast.Attribute)
    }
    guarded, free = set(), set()
    for tree in trees:
        libs = {
            a.asname or a.name
            for n in ast.walk(tree)
            if isinstance(n, ast.ImportFrom) and n.module == "fastforks.kernels"
            for a in n.names
        }
        todo = [(tree, False)]
        while todo:
            node, safe = todo.pop()
            if isinstance(node, ast.Name) and node.id in libs:
                (guarded if safe else free).add(node.id)
            todo += _guarded_children(node, safe, off)
    return guarded - free


def _ids(node: ast.AST) -> set[str]:
    return {
        n.id if isinstance(n, ast.Name) else n.attr for n in ast.walk(node) if isinstance(n, ast.Name | ast.Attribute)
    }


def _guarded_children(node: ast.AST, safe: bool, off: set[str]) -> list[tuple[ast.AST, bool]]:  # noqa: FBT001
    """`node`'s children, each with whether an off switch guards it (the body of `if s`, what follows `s and`)."""
    if isinstance(node, ast.If | ast.IfExp):
        body = node.body if isinstance(node.body, list) else [node.body]
        orelse = node.orelse if isinstance(node.orelse, list) else [node.orelse]
        inner = safe or bool(_ids(node.test) & off)
        return [(node.test, safe), *((c, inner) for c in body), *((c, safe) for c in orelse)]
    if isinstance(node, ast.BoolOp) and isinstance(node.op, ast.And):
        out, inner = [], safe
        for value in node.values:
            out.append((value, inner))
            inner = inner or bool(_ids(value) & off)
        return out
    return [(c, safe) for c in ast.iter_child_nodes(node)]


def _shared_closure(uses: list[str]) -> list[Path]:
    """The files of the shared modules `uses` names (packages and single-file modules) and the shared modules they
    import in turn (`mlx_wrap` -> `mlx_graph` -> `kernels.conv_mlx`)."""
    todo, seen, files = list(uses), set(), []
    while todo:
        u = todo.pop()
        if u in seen:
            continue
        seen.add(u)
        new = sorted((SRC / "shared" / u).rglob("*.py")) + [p for p in [SRC / "shared" / f"{u}.py"] if p.is_file()]
        files += new
        todo += [m.split(".")[2] for p in new for m in imported_modules(p) if m.startswith("fastforks.shared.")]
    return files


def _kernel_import_bounds(family: str, declared: set[str], direct: set[str], possible: set[str]) -> None:
    assert direct <= declared, f"{family}: direct kernel imports missing from card: {sorted(direct - declared)}"
    assert declared <= possible, f"{family}: declared kernels absent from import closure: {sorted(declared - possible)}"


def _calls(path: Path):
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"), str(path))):
        if isinstance(node, ast.Call):
            yield node


@pytest.mark.slow
def test_unsafe_unpickling_only_in_core_checkpoint():
    """`weights_only=False` and `pickle.Unpickler` exist in `_core/checkpoint.py` (the strict unpickler) and in its
    torch-free twin `_core/np_checkpoint.py` (same allow-list rule, no torch import) only."""
    for path in sorted(SRC.rglob("*.py")):
        if path in {SRC / "_core" / "checkpoint.py", SRC / "_core" / "np_checkpoint.py"}:
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"), str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.keyword) and node.arg == "weights_only":
                assert not (isinstance(node.value, ast.Constant) and node.value.value is False), (
                    f"{path.relative_to(SRC)}:{node.value.lineno}: weights_only=False outside _core/checkpoint.py"
                )
            if isinstance(node, ast.Attribute) and node.attr == "Unpickler":
                msg = f"{path.relative_to(SRC)}:{node.lineno}: Unpickler outside _core/checkpoint.py"
                raise AssertionError(msg)
            if isinstance(node, ast.ImportFrom) and node.module == "pickle":
                assert not any(a.name in {"Unpickler", "load", "loads"} for a in node.names), path


@pytest.mark.parametrize("task", registry.TASKS)
def test_model_code_reads_weights_through_the_context(task):
    """`model.py` does not call `torch.load`; weights come from `ctx.state_dict` (no per-family loaders)."""
    for card, _ in registry.cards(task).values():
        path = SRC / task / "models" / card.family / "model.py"
        if path.relative_to(SRC).as_posix() in TORCH_LOAD:
            continue
        for call in _calls(path):
            f = call.func
            name = ast.unparse(f)
            assert name not in {"torch.load", "load"}, f"{path.relative_to(SRC)}:{call.lineno}: use ctx.state_dict()"


def _terms(expression: str) -> set[str]:
    return {t for t in re.split(r"\s+(?:AND|OR)\s+", expression.strip()) if t}


def _meta_licences(area: str) -> dict[str, str]:
    return {
        p.parent.name: tomllib.loads(p.read_text(encoding="utf-8"))["licence"]
        for p in sorted((SRC / area).glob("*/meta.toml"))
    }


@pytest.mark.parametrize("task", registry.TASKS)
def test_every_licence_file_of_a_family_is_listed_in_its_card(task):
    """The distribution metadata is built from `licence.files`: an unlisted LICENSE / NOTICE is not shipped."""
    for card, _ in registry.cards(task).values():
        d = SRC / task / "models" / card.family
        on_disk = {p.relative_to(d).as_posix() for g in ("LICENSE*", "NOTICE*") for p in d.rglob(g)}
        assert on_disk == set(card.licence.files), (
            f"{card.family}: LICENSE files {on_disk} vs card {card.licence.files}"
        )


@pytest.mark.parametrize("kernel", sorted(_meta_licences("kernels")))
def test_kernel_licences_are_permissive(kernel):
    """Kernels ship in the core wheel, so they must be permissive."""
    assert licence_class(_meta_licences("kernels")[kernel], f"kernels/{kernel}") == "permissive"


def test_core_licence_covers_core_shared_and_kernels():
    """The core wheel's `license` is Apache-2.0 AND every licence of the shared modules and kernels it ships."""
    declared = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]["license"]
    wanted = {"Apache-2.0"}
    for area in ("shared", "kernels"):
        for expression in _meta_licences(area).values():
            wanted |= _terms(expression)
    assert _terms(declared) == wanted
    assert " OR " not in declared


def test_cutlass_kernels_are_in_the_third_party_notices():
    notices = (ROOT / "THIRD_PARTY_NOTICES.md").read_text(encoding="utf-8")
    for path in (SRC / "kernels").glob("*/manifest*.toml"):
        if "BSD-3-Clause" in _terms(tomllib.loads(path.read_text(encoding="utf-8"))["licence"]):
            assert f"`{path.parent.name}`" in notices, f"{path} (BSD-3-Clause) is missing in THIRD_PARTY_NOTICES.md"


def _model_constants(path: Path):
    """Module-level `NAME = <number>` assignments of a `model.py` (line, name)."""
    src = path.read_text(encoding="utf-8").splitlines()
    for node in ast.parse(path.read_text(encoding="utf-8"), str(path)).body:
        if isinstance(node, ast.Assign | ast.AnnAssign):
            value = node.value
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            number = isinstance(value, ast.Constant) and isinstance(value.value, int | float)
            if number and all(isinstance(t, ast.Name) and t.id.lstrip("_").isupper() for t in targets):
                yield node.lineno, ast.unparse(targets[0]), "# fixed:" in src[node.lineno - 1]


@pytest.mark.parametrize("task", registry.TASKS)
def test_no_architecture_constants_in_model_code(task):
    """Architecture numbers (max_disp, iteration counts, pad multiples) are card `[params]` / `[io]`, not code.

    A module-level number in `model.py` needs a `# fixed: <reason>` comment (a value upstream hard-codes).
    """
    for card, _ in registry.cards(task).values():
        path = SRC / task / "models" / card.family / "model.py"
        for line, name, documented in _model_constants(path):
            assert documented or (path.relative_to(SRC).as_posix(), name) in UNDOCUMENTED_CONSTANTS, (
                f"{path.relative_to(SRC)}:{line}: {name} belongs in card.toml [params] (or add '# fixed: <reason>')"
            )


@pytest.mark.parametrize("task", registry.TASKS)
def test_kernels_runners_do_not_declare_dtypes(task):
    """The max compute dtype is the card's `[modes.kernels] dtype`; `Runner.dtypes` is for portable CUDA code only."""
    for card, _ in registry.cards(task).values():
        if "kernels" not in card.modes:
            continue
        tree = ast.parse((SRC / task / "models" / card.family / "model.py").read_text(encoding="utf-8"))
        for cls in (n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "Kernels"):
            names = {t.id for n in cls.body if isinstance(n, ast.Assign) for t in n.targets if isinstance(t, ast.Name)}
            assert "dtypes" not in names, f"{card.family}: Kernels.dtypes is never read; remove it"


@pytest.mark.parametrize("task", registry.TASKS)
def test_only_redistributable_weights_are_mirrored(task):
    """Re-host weights only under a permissive licence; never NVIDIA's (their terms restrict hosting) or gated ones."""
    for card, v in registry.cards(task).values():
        lic = card.variant_licence(v)
        if any(w.mirror for w in v.weights):
            assert licence_class(lic.weights_licence) == "permissive", v.ref
            assert "NVIDIA" not in lic.weights_licence, v.ref
            assert lic.weights_licence != "LicenseRef-SAM-License", f"{v.ref}: gated SAM License weights"


def test_mirror_paths_are_family_and_file():
    """A mirror holds `<family>/<file>`, one file per path (stage_hf copies them there)."""
    import stage_hf  # noqa: PLC0415 - tool module, imported only here

    for path, uses in stage_hf.mirrored().items():
        assert {f"{card.family}/{spec.name}" for card, _, spec in uses} == {path}
        assert len({spec.sha256 for _, _, spec in uses}) == 1, path


def test_card_mirror_names_a_weights_repo():
    """`mirror = "<repo>"` is `fastforks/<repo>`, named after the weights; reserved repo names are refused."""
    from fastforks._core import cards  # noqa: PLC0415
    from fastforks._core.errors import CardError  # noqa: PLC0415
    from fastforks._core.files import MIRROR_URL, WEIGHTS_REPO_URL  # noqa: PLC0415

    t = {"name": "w.pth", "sha256": "0" * 64, "size": 1, "url": "https://example.org/v1/orig.pth"}
    assert cards._file_spec({**t, "mirror": "w-n16"}, "x", "fam").mirror == WEIGHTS_REPO_URL.format(
        repo="w-n16", name="orig.pth"
    )  # the repo keeps the original file name
    assert cards._file_spec({**t, "mirror": True}, "x", "fam").mirror == MIRROR_URL.format(group="fam", name="w.pth")
    assert cards._file_spec(t, "x", "fam").mirror is None
    for bad in ("mirrors", "kernels", "Bad_Name", "a/b", 1):
        with pytest.raises(CardError):
            cards._file_spec({**t, "mirror": bad}, "x", "fam")


def test_weights_repos_are_named_after_the_weights_and_used_by_every_card_with_that_sha():
    """User 2026-11-15: a repo only per changed (converted) weight file; every card pinning its SHA-256 points at it."""
    import stage_hf  # noqa: PLC0415 - tool module, imported only here

    repos, users = stage_hf.weights_repos(), stage_hf.weight_users()
    families = {stage_hf.repo_name(f) for f in stage_hf._families()}
    for repo, meta in repos.items():
        assert re.fullmatch(r"[a-z0-9]+(-[a-z0-9]+)*", repo), repo
        assert repo not in stage_hf.RESERVED_REPOS, repo
        assert repo not in families, f"{repo}: a family card repo"
        assert "converted" in meta, f"{repo}: weights repos only for weights we changed (user, 2026-11-15)"
        assert meta.get("precision"), f"{repo}: README states precision"
        assert meta.get("script"), f"{repo}: README states script"
        assert stage_hf._HF_LICENCES.get(meta["licence"]), f"{repo}: no hub licence id"
        assert licence_class(meta["licence"]) == "permissive", repo
        for published in meta["licence_files"].values():
            assert (Path(stage_hf.ROOT) / "src" / "fastforks" / published).is_file(), f"{repo}: {published}"
        for name, sha in meta["files"].items():
            assert sha in users, f"{repo}/{name}: no card pins it"
            for _, v, spec in users[sha]:
                assert stage_hf.weights_repo_of(spec) == (repo, name), (
                    f"{v.ref}: {spec.name} is not fastforks/{repo}/{name}"
                )


@pytest.mark.parametrize("task", registry.TASKS)
def test_commercial_status_follows_code_and_weights_licence_only(task):
    """User decision 2026-10-31: training data is a note, never a blocker."""
    for card, v in registry.cards(task).values():
        lic = card.variant_licence(v)
        expect = licences.worst(
            licences.code_commercial(lic.code_class), licences.weights_commercial(lic.weights_licence)
        )
        st = card.status(v)
        assert st.commercial == expect, v.ref
        assert not any(r.startswith("data:") for r in st.reasons), v.ref


def test_core_wheel_extras_pin_the_model_distributions():
    dists = tomllib.loads((ROOT / "dists.toml").read_text(encoding="utf-8"))
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    text = build_dists.core_pyproject((ROOT / "pyproject.toml").read_text(encoding="utf-8"), dists, project["version"])
    extras = tomllib.loads(text)["project"]["optional-dependencies"]
    for name in dists:
        assert extras[name.removeprefix("fastforks-")] == [f"{name}=={project['version']}"]
    assert extras["kernels"] == project["optional-dependencies"]["kernels"]


@pytest.mark.parametrize("task", registry.TASKS)
def test_task_load_is_generated_by_task_api(task):
    """Option, dtype, device and mode logic lives in `_core/model.py`; a task's `load` is made by `task_api`."""
    tree = ast.parse((SRC / task / "_api.py").read_text(encoding="utf-8"))
    loads = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "load"]
    if not loads:
        assigns = [n for n in tree.body if isinstance(n, ast.Assign) and isinstance(n.value, ast.Call)]
        assert any(getattr(n.value.func, "id", "") == "task_api" for n in assigns), f"{task}: no task_api"
        return
    body = loads[-1].body  # the implementation (earlier ones are `@overload`s)
    body = body[1:] if isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant) else body
    calls = [n for n in ast.walk(loads[-1]) if isinstance(n, ast.Call)]
    generated = [
        n
        for n in tree.body
        if isinstance(n, ast.Assign)
        and getattr(getattr(n.value, "func", None), "id", "") == "task_api"
        and "_load" in ast.unparse(n.targets[0])
    ]
    if generated:
        # a wrapper of the generated load that adds a task-only argument (classification `labels`): it forwards
        # mode / dtype / device / options / weights to `_load` unchanged
        forwarded = [c for c in calls if getattr(c.func, "id", "") == "_load"]
        assert len(forwarded) == 1, f"{task}: load() must forward to the task_api `_load`"
        kw = {k.arg or "options" for k in forwarded[0].keywords}  # `**options`
        assert kw == {"mode", "device", "dtype", "options", "weights"}, f"{task}: load() forwards {sorted(kw)}"
        return
    assert len(body) == 1, f"{task}: load() does more than forward"
    assert isinstance(body[0], ast.Return)
    assert any(isinstance(c.func, ast.Attribute) and c.func.attr == "load_model" for c in calls)
    assert len(calls) <= 2, f"{task}: load() calls {len(calls)} functions (core.load_model and a model-class lookup)"


def test_fp16_repos_match_the_cards():
    """Every `fp16` copy a card serves is a file of a `tools/fp16_repos.toml` repo, pinned by that commit; and back."""
    repos = tomllib.loads((ROOT / "tools" / "fp16_repos.toml").read_text(encoding="utf-8"))
    used: set[str] = set()
    for task in registry.TASKS:
        for card, v in registry.cards(task).values():
            for spec in v.weights:
                if spec.fp16 is None:
                    continue
                m = re.fullmatch(
                    r"https://huggingface\.co/fastforks/([^/]+-fp16)/resolve/([0-9a-f]{40})/([^/]+)", spec.fp16.url
                )
                assert m, v.ref
                repo, rev, name = m.groups()
                meta = repos[repo]
                used.add(repo)
                assert (rev, name) == (meta["revision"], spec.fp16.name), v.ref
                assert meta["file"] == {name: spec.fp16.sha256}, v.ref
                assert meta["source"] == spec.sha256, f"{v.ref}: the copy is of another file"
                assert spec.fp16.size < spec.size, v.ref
                assert licence_class(card.variant_licence(v).weights_licence) == "permissive", v.ref
                assert meta["licence"] in fp16_candidates.WEIGHT_LICENCES, repo
                # A bundle may include a separately licensed backbone. Single-file pins must agree exactly.
                grants = card.variant_licence(v).weights.split(" AND ")
                assert meta["licence"] in grants, repo
                if len(v.weights) == 1:
                    assert grants == [meta["licence"]], repo
    assert used == set(repos), f"unused repos: {set(repos) - used}"


# Identical kernels blocks still copied between two families, with the reason they stay copies. Remove an entry when
# the copies move to shared code; a new copy fails the test below.
_KERNELS_COPIES = {
    ("_swap", ("bridgedepth", "nmrf")): "a 10-line helper; the families have no shared module",
}


def test_kernels_blocks_are_shared_not_copied():
    """A kernels block copied between families drifts (IGEV's ConvGRU had three variants, MonSter's without the
    general path): top-level functions / classes of 5+ lines identical in two families' `kernels/` code go to shared
    code (the IGEV-derived families' to `shared/cnn_kernels/igev.py`), or into `_KERNELS_COPIES` with the reason."""
    seen: dict[str, list[tuple[str, str]]] = {}
    for path in sorted(SRC.glob("*/models/*/kernels/*.py")):
        family = path.parts[-3]
        for node in ast.parse(path.read_text(encoding="utf-8")).body:
            if isinstance(node, ast.FunctionDef | ast.ClassDef) and node.end_lineno - node.lineno >= 4:
                seen.setdefault(ast.dump(node, annotate_fields=False), []).append((family, node.name))
    copies = {(v[0][1], tuple(sorted({f for f, _ in v}))) for v in seen.values() if len({f for f, _ in v}) > 1}
    assert copies == set(_KERNELS_COPIES), (
        f"new copies (move to shared code): {sorted(copies - set(_KERNELS_COPIES))}; "
        f"gone (drop from _KERNELS_COPIES): {sorted(set(_KERNELS_COPIES) - copies)}"
    )


_SHARED_COPIES = {
    ("flow/models/megaflow/mlx_net.py", "_cubic"): "MLX: binds MegaFlow's own MLX ops; not testable on the Linux CI",
}


def _top_defs(path: Path) -> list[tuple[str, str]]:
    """(AST dump, name) of the top-level functions / classes of 5+ lines in `path`."""
    return [
        (ast.dump(n, annotate_fields=False), n.name)
        for n in ast.parse(path.read_text(encoding="utf-8")).body
        if isinstance(n, ast.FunctionDef | ast.ClassDef) and n.end_lineno - n.lineno >= 4
    ]


def _body(path: Path) -> str:
    """The source without `# fastforks:` header lines (vendored-file provenance)."""
    lines = path.read_text(encoding="utf-8").splitlines()
    return "\n".join(x for x in lines if not x.startswith("# fastforks:")).strip()


def test_family_code_does_not_copy_shared_code():
    """A family copy of shared code drifts (SAM's prompt nets were vendored three times, its input handling and window
    attention twice; SAM 3's CLIP tokenizer, the RAFT schedule table, RTMO's ConvAct once): a family file equal to a
    shared file (ignoring `# fastforks:` header lines), or a top-level function / class of 5+ lines equal to a shared
    one (outside vendored `net/` trees), imports the shared one instead, or goes into `_SHARED_COPIES` with the reason.
    """
    # `shared/`, `_core/` and the task-level modules (`multiview/_runner.py`: the splat families' quaternion helpers)
    shared = sorted([*(SRC / "shared").rglob("*.py"), *SRC.glob("_core/*.py"), *SRC.glob("*/_*.py")])
    # package `__init__`s re-export their own package's modules: equal text, different code
    files = {b: p for p in shared if (b := _body(p)).count("\n") >= 10 and p.name != "__init__.py"}
    defs = {d for p in shared for d, _ in _top_defs(p)}
    copies = set()
    for path in sorted(SRC.glob("*/models/*/**/*.py")):
        rel = path.relative_to(SRC)
        if _body(path) in files:
            copies.add((rel.as_posix(), "<file>"))
        if "net" not in rel.parts[3:-1]:
            copies |= {(rel.as_posix(), n) for d, n in _top_defs(path) if d in defs}
    assert copies == set(_SHARED_COPIES), (
        f"new copies of shared code (import it): {sorted(copies - set(_SHARED_COPIES))}; "
        f"gone (drop from _SHARED_COPIES): {sorted(set(_SHARED_COPIES) - copies)}"
    )


@functools.cache
def _module_names(path: Path) -> set[str] | None:
    """Names bound at module level (in `if` / `try` blocks too) of `path`; None with a star import or `__getattr__`."""
    out: set[str] = set()
    todo = list(ast.parse(path.read_text(encoding="utf-8")).body)
    while todo:
        n = todo.pop()
        if isinstance(n, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef):
            out.add(n.name)
        elif isinstance(n, ast.Import | ast.ImportFrom):
            out |= {a.asname or a.name.split(".")[0] for a in n.names}
        elif isinstance(n, ast.Assign | ast.AnnAssign):
            targets = n.targets if isinstance(n, ast.Assign) else [n.target]
            out |= {x.id for t in targets for x in ast.walk(t) if isinstance(x, ast.Name)}
        elif isinstance(n, ast.If | ast.Try):
            todo += [
                *n.body,
                *n.orelse,
                *getattr(n, "finalbody", []),
                *(s for h in getattr(n, "handlers", []) for s in h.body),
            ]
    return None if "*" in out or "__getattr__" in out else out


_RELATIVE_IMPORT = re.compile(r"^[ \t]*from (\.+)([\w.]*) import (\([^)]*\)|[^\n]*)", re.MULTILINE)


def test_untested_paths_import_existing_names():
    """The Metal / MLX paths do not run on the Linux CI, so a stale import there ships broken (SEA-RAFT's Metal
    forward imported `_upsample` after it moved to `flow._raft`): every relative import in `kernels/` and `mlx*.py`
    code names something its module defines."""
    stale = []
    for path in sorted({*SRC.glob("*/models/*/kernels/*.py"), *SRC.glob("*/models/*/**/mlx*.py")}):
        text = path.read_text(encoding="utf-8")
        for m in _RELATIVE_IMPORT.finditer(text):
            mod = path.parents[len(m[1]) - 1].joinpath(*m[2].split(".") if m[2] else ())
            target = mod / "__init__.py" if mod.is_dir() else mod.with_suffix(".py")
            names = _module_names(target) if target.is_file() else set()
            if names is None:
                continue
            imported = re.sub(r"#[^\n]*|[()]", "", m[3]).split(",")
            stale += [
                f"{path.relative_to(SRC)}:{text.count(chr(10), 0, m.start()) + 1} {name}"
                for name in (x.split(" as ")[0].strip() for x in imported)
                if name and name not in names and not (mod / name).is_dir() and not (mod / f"{name}.py").is_file()
            ]
    assert not stale, stale


def test_override_takes_module_level_functions() -> None:
    """`override` caches a class per function for ever: a closure made at load would keep the weights it holds."""
    bad = []
    for path in sorted(SRC.rglob("*.py")):
        text = path.read_text(encoding="utf-8")
        if "override(" not in text:
            continue
        for outer in ast.walk(ast.parse(text)):
            if not isinstance(outer, ast.FunctionDef):
                continue
            nested = {n.name for n in ast.walk(outer) if isinstance(n, ast.FunctionDef) and n is not outer}
            for call in ast.walk(outer):
                if isinstance(call, ast.Call) and isinstance(call.func, ast.Name) and call.func.id == "override":
                    fn = call.args[1]
                    if isinstance(fn, (ast.Lambda, ast.Call)) or (isinstance(fn, ast.Name) and fn.id in nested):
                        bad.append(f"{path.relative_to(SRC)}:{call.lineno}")
    assert not bad, f"pass a module-level function to override(): {bad}"
