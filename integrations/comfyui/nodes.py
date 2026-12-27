"""ComfyUI nodes over the public fastforks API: `fastforks.load(id)` once, then call the model per image.

Every node takes a model id, a backend (`auto` / `portable` / `kernels` / `mlx`, the same list on every platform) and a
dtype. Loaded models stay cached across runs on ComfyUI's device. When ComfyUI (or a node loading another model)
needs memory, the least recently used ones go first (`make_room`); `_MAX_CACHED` only bounds how many are kept.
ComfyUI's "Unload models" also empties the cache. ComfyUI is imported lazily so the module imports without it (unit
tests).

Two packs share this module (one copy, `fastforks_comfyui.nodes`): the default pack `fastforks` (this folder,
`mappings()`) lists every model, non-commercial ones tagged, and runs its nodes inside `registry.allow_noncommercial()`
(installing it is the opt-in to their weights); `fastforks-commercial` (integrations/comfyui-commercial,
`mappings(commercial_only=True)`) has the same node classes with only the models cleared for commercial use and never
runs another. Same class names: a workflow saved with one pack loads in the other.
"""

from __future__ import annotations

import collections.abc
import contextlib
import contextvars
import difflib
import functools
import gc
import hashlib
import itertools
import json
import logging
import os
import re
import sys
import threading
from collections import OrderedDict
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar, ParamSpec, TypeVar, cast

import torch
import torch.nn.functional as F

import fastforks
from fastforks import restoration
from fastforks._core import files, registry  # the licence gate, download progress, ids (no public API yet)
from fastforks.restoration import faces as faces_in_photo

from . import convert

if TYPE_CHECKING:
    from collections.abc import Callable, Generator, Iterable, Sequence

    from fastforks.detection import DetectionModel
    from fastforks.matting import MattingModel
    from fastforks.pose import PoseModel
    from fastforks.promptable_segmentation import InContextSegmentationModel

    _P = ParamSpec("_P")
    _R = TypeVar("_R")

log = logging.getLogger("fastforks.comfyui")

# The same four entries on every platform, so a saved workflow validates everywhere; `kernels` and `mlx` fail with a
# message where the model or the machine cannot run them. `mlx`: the model's Apple MLX port (`device="mlx"`).
BACKENDS = ["auto", "portable", "kernels", "mlx"]
_OLD_BACKENDS = {"mlx portable": "mlx"}  # entries of earlier versions: workflows saved with them still load
DTYPES = ["auto", "float32", "float16", "bfloat16"]
_TAGS = {"no": " [non-commercial]", "unclear": " [licence unclear]"}
_ACTIVATIONS = 3 * 2**29  # 1.5 GiB: with 1.2 x the weights, enough for 98 % of our measured peaks (882 rows)
_MAX_CACHED = 8  # memory decides first (`make_room`): a workflow cycling a few nodes reloads none
_FILE = "file: "  # dropdown prefix of a checkpoint file of ComfyUI's `models/upscale_models`
_files: dict[str, tuple[float, str | None]] = {}  # path -> (mtime, `restoration._api._checkpoint_family`)
_cache: OrderedDict[tuple[Any, ...], fastforks.Model] = OrderedDict()
_cache_lock = threading.RLock()  # re-entrant: `load` asks ComfyUI for room, which calls back into `make_room`
FULL_PACK = "fastforks"  # registry id of the default pack (integrations/comfyui): every model, nc ones tagged
COMMERCIAL_PACK = "fastforks-commercial"  # registry id of the commercial-only pack (integrations/comfyui-commercial)
ONLY_FULL = (
    f"is only in the {FULL_PACK} pack (it is not cleared for commercial use, so {COMMERCIAL_PACK} does not offer"
    f" it): install {FULL_PACK} with ComfyUI-Manager or `comfy node install {FULL_PACK}` instead"
)
NC_NOTICE = (
    "Models marked [non-commercial] are for non-commercial / research use only (GPL code: its copyleft terms) and"
    " [licence unclear] ones are not cleared for commercial use; using each within its licence is your"
    " responsibility (`fastforks info MODEL`)."
)
_DOWNLOAD_TIP = (
    " The first run downloads the weights (some are large; progress shows in ComfyUI's console). A few models (e.g."
    " SAM 3) are gated on Hugging Face: accept their licence and log in once, the error says how."
)
_LICENCE_TIP = " " + NC_NOTICE
_COMMERCIAL_TIP = (
    " Only models cleared for commercial use (code and weights licence) are listed. `fastforks info MODEL` shows the"
    " licences."
)
_BACKEND_TIP = (
    "auto: what measured fastest on this machine. Our CUDA kernels where they are faster, else portable PyTorch; on"
    " a Mac plain PyTorch MPS, our Metal kernels or the model's MLX port, per model. portable: plain PyTorch (any "
    "device; MPS on a Mac, which starts quickly). kernels: our hand-written kernels only (CUDA on NVIDIA under "
    "Linux or Windows x86-64; Metal on Apple silicon, from the MLX port where there are no PyTorch Metal ones); a "
    "model without them fails with a message. mlx (Apple silicon only): Apple's MLX instead of PyTorch MPS, with "
    "our Metal kernels where the port has them and they are faster. It often needs less memory (try it when MPS "
    "runs out of memory), but each new input size compiles once, so its first call is slow (kept on disk for the "
    "next start). Models without an MLX port, and other machines, fail with a message."
)
_PREVIEW_TIP = "A 0-1 gray preview (near = white), not metric values."
_RAW_TIP = (
    "The model's own values as unclamped 32-bit floats: metres for metric models, else depth or inverse depth without a"
    " fixed scale. Save it with a node that writes EXR; Save Image would clamp it to 0-1."
)
_DTYPE_TIP = (
    "auto: the dtype fastforks picks for the backend. portable: float32. kernels: the kernels' own (often float16)."
    " On a Mac, backend auto and mlx take the fastest validated one measured there, often float16; pick float32"
    " here for full precision."
    " Others are checked against the model card at load."
)


def labels(ids: list[str]) -> list[str]:
    """Dropdown entries: the ids, with a licence tag on those not cleared for commercial use."""
    tagged = {m: tag for status, tag in _TAGS.items() for m in fastforks.list_models(commercial=status)}  # ty: ignore[invalid-argument-type]
    return [m + tagged.get(m, "") for m in ids]


def model_id(label: str) -> str:
    """The model id of a dropdown entry (without its licence tag); file entries unchanged."""
    return label if label.startswith(_FILE) else label.split(" [", 1)[0]


def commercial(mid: str) -> bool:
    """Whether the installed model `mid` is cleared for commercial use (code and weights licence: `yes`)."""
    card, variant = registry.resolve_any(mid)
    return card.status(variant).commercial == "yes"


def model_input(node: type[_Node]) -> tuple[list[str], dict[str, Any]]:
    """The `model` dropdown of a node: the ids its pack runs (`node.ids()`), its default and a licence tooltip.

    Computed once per node class (`_model_input`), copies returned: ComfyUI calls `INPUT_TYPES` several times per node
    and run (validation, input fetch, caching), and listing the models takes ~11 ms (every card's licence status). The
    entries change only with the installed packages, which ComfyUI reads at start.
    """
    entries, opts = _model_input(node)
    return list(entries), dict(opts)


@functools.cache
def _model_input(node: type[_Node]) -> tuple[tuple[str, ...], dict[str, Any]]:
    ids = node.ids()
    entries = labels(ids)
    default = node.COMMERCIAL_DEFAULT if node.COMMERCIAL_ONLY and node.COMMERCIAL_DEFAULT else node.DEFAULT
    pick = next((e for e in entries if model_id(e) == default), entries[0] if entries else "")
    task = node.TASK or ""
    missing = not_installed(task)
    if node.COMMERCIAL_ONLY:
        others = [*(m for m in node.ids(commercial_only=False) if not commercial(m)), *missing]
        tip = _COMMERCIAL_TIP
        if others:
            tip += f" {len(others)} more {task} models (e.g. {', '.join(others[:3])}) are only in the {FULL_PACK} pack."
    else:
        tip = _LICENCE_TIP
        if missing:
            tip += (
                f" Not installed: {len(missing)} more {task} models with non-commercial or GPL code (e.g."
                f" {', '.join(missing[:3])}); they need {NC_EXTRA} in ComfyUI's Python (this pack's requirements.txt)."
            )
    checked: dict[str, str | None] = {}
    own = (m for m in ids if not m.startswith(_FILE))
    if blocked := [m for m in own if registry.problems(registry.resolve_any(m)[0], checked=checked)]:
        tip += f" Not runnable yet: {', '.join(blocked)}. {library_error(blocked[0])}"
    return tuple(entries), {"default": pick, "tooltip": "fastforks model id." + _DOWNLOAD_TIP + tip}


def common(node: type[_Node]) -> dict[str, Any]:
    """The `model`, `backend` and `dtype` inputs every node with a model has."""
    return {
        "model": model_input(node),
        "backend": (BACKENDS, {"default": "auto", "tooltip": _BACKEND_TIP}),
        "dtype": (DTYPES, {"default": "auto", "tooltip": _DTYPE_TIP}),
    }


_MODE_ARG = re.compile(r"\bmode=")


def backend_words(text: str) -> str:
    """A fastforks message in the node's words, naming the node's `backend` input.

    The library's `mode=` argument is that input, and so is its `device='mlx'`: the nodes have no device input.
    """
    return _MODE_ARG.sub("backend=", text).replace("device='mlx'", "backend='mlx'")


NC_ENV = registry.NONCOMMERCIAL_ENV  # the library's own switch for library users; the packs never set it
NC_EXTRA = "fastforks-core[nc]"  # the model families with non-commercial or GPL code (dists.toml `fastforks-nc`)
# an extra in the library's pip hints, of either package. The nodes name fastforks-core's: with an older `fastforks`
# installed, its own extra would put the core back to that version
_SPEC = re.compile(r"\bfastforks(?:-core)?(\[[\w,-]+\])")
# set while a node of the commercial pack runs (`_Node.execute`): `load` refuses other models, errors name the pack
_COMMERCIAL_RUN: contextvars.ContextVar[bool] = contextvars.ContextVar("fastforks_comfyui_commercial", default=False)
_RUNNING: contextvars.ContextVar[type[_Node] | None] = contextvars.ContextVar("fastforks_comfyui_node", default=None)


def pip_words(specs: str, *, upgrade: bool = False) -> str:
    """How to pip-install `specs` into ComfyUI's own Python (portable and venv installs), then restart."""
    u = "-U " if upgrade else ""
    return (
        f"install it into ComfyUI's Python and restart ComfyUI: ComfyUI portable (Windows, in the"
        f" ComfyUI_windows_portable folder): `python_embeded\\python.exe -m pip install {u}{specs}`; a venv or conda"
        f" install: `python -m pip install {u}{specs}` with that environment active"
    )


def comfy_hint(error: fastforks.FastforksError, text: str, *, commercial_only: bool = False) -> str:
    """What to do in ComfyUI about a fastforks error with message `text` ("" if nothing to add).

    A `pip install` of fastforks extras gets the commands for ComfyUI's Python. In the commercial pack a model of
    `fastforks-core[nc]` or with non-commercial weights gets the fastforks pack instead (`ONLY_FULL`).
    """
    specs = [f"fastforks-core{e}" for e in dict.fromkeys(_SPEC.findall(text))] if "pip install" in text else []
    licence = isinstance(error, fastforks.LicenceError) and NC_ENV in text
    if commercial_only and (NC_EXTRA in specs or licence):
        return f"In ComfyUI: this model {ONLY_FULL}."
    if specs:
        quoted = " ".join(f'"{s}"' for s in specs)
        return f"In ComfyUI: {pip_words(quoted, upgrade='pip install -U' in text)}."
    if "gated or private Hugging Face repo" in text:
        return (
            "In ComfyUI: accept the licence on that Hugging Face page, then run `hf auth login` with ComfyUI's Python"
            " environment active (or set HF_TOKEN before starting ComfyUI), restart ComfyUI and run the node again."
        )
    if "offline mode (" in text:
        return (
            "In ComfyUI: put the weights in ComfyUI/models/fastforks (or a `fastforks` folder of"
            " extra_model_paths.yaml), or unset FASTFORKS_OFFLINE / HF_HUB_OFFLINE and restart ComfyUI to let it"
            " download them."
        )
    return ""


def node_words(error: fastforks.FastforksError, text: str, *, commercial_only: bool = False) -> str:
    """A fastforks message in the node's words: `backend=` for `mode=`, then what to do in ComfyUI (if anything)."""
    hint = comfy_hint(error, text, commercial_only=commercial_only)
    words = backend_words(text)
    return f"{words}{'' if words.endswith('.') else '.'} {hint}" if hint else words


@contextlib.contextmanager
def node_errors() -> Generator[None]:
    """Re-raise fastforks errors (same type and traceback), their message in the node's words (`node_words`)."""
    try:
        yield
    except fastforks.FastforksError as e:
        if e.args and isinstance(e.args[0], str):
            e.args = (node_words(e, e.args[0], commercial_only=_COMMERCIAL_RUN.get()), *e.args[1:])
        raise


def not_installed(task: str | None = None) -> list[str]:
    """Published ids (of `task`, or all) whose package is not installed here, e.g. `fastforks-core[nc]` ones."""
    tasks = registry.TASKS if task is None else (task,)
    # the installed cards, not `list_models`: FASTFORKS_COMMERCIAL_ONLY hides installed models from that
    known = {m for t in tasks for m in registry._known_models(t)}  # noqa: SLF001 - no public list of published ids
    return sorted(known - {m for t in tasks for m in registry.cards(t)})


def licence_state(*, commercial_only: bool = False) -> str:
    """One line for the startup log: what the pack lists and downloads, and where the other models are."""
    missing = not_installed()
    if commercial_only:
        others = len([m for m in fastforks.list_models() if not commercial(m)]) + len(missing)
        line = f"fastforks: {COMMERCIAL_PACK} lists only models cleared for commercial use and downloads no"
        line += " non-commercial weights"
        return line + (f"; {others} other models are only in the {FULL_PACK} pack" if others else "")
    nc = len([m for m in fastforks.list_models() if not commercial(m)])
    line = (
        f"fastforks: {FULL_PACK} pack: {nc} of its models are not cleared for commercial use (tagged [non-commercial]"
        " or [licence unclear]); installing this pack is the opt-in to download their weights, for its nodes only"
        f" (not the environment). Using each model within its licence is your responsibility;"
        f" {registry.COMMERCIAL_ONLY_ENV}=1 refuses models not cleared for commercial use"
    )
    if missing:
        spec = f'"{NC_EXTRA}"'
        line += (
            f". {len(missing)} models with non-commercial or GPL code (e.g. {', '.join(missing[:3])}) are not"
            f" installed: to add them, {pip_words(spec)}"
        )
    return line


def _only_full(mid: str) -> bool:
    """Whether `mid` is a model the commercial pack never offers: installed and not cleared, or of the nc package."""
    if registry.task_of(mid) is not None:
        return not commercial(mid)
    return any(registry._known_models(t).get(mid.lower()) == "fastforks-nc" for t in registry.TASKS)  # noqa: SLF001


def library_error(label: str) -> str:
    """Why this Python cannot run a dropdown entry (a library is missing or too old) and the pip command; "": it can."""
    if label.startswith(_FILE):
        return ""
    mid = model_id(label)
    try:
        registry.require(fastforks.model_card(mid), mid)
    except fastforks.FastforksError as e:
        return node_words(e, str(e))
    return ""


def check_model(label: str | None, node: type[_Node], *, used: bool = True) -> bool | str:
    """ComfyUI's check of one model dropdown (`node` lists its ids): `True`, or why the value cannot run.

    Any licence tag passes. `used`: this run loads the model, so the libraries it needs must be there.
    """
    if label is None:  # linked or absent: checked when the node runs
        return True
    if model_id(label) not in {model_id(e) for e in labels(node.ids())}:
        return unlisted(label, node)
    return (used and library_error(label)) or True


def unlisted(label: str, node: type[_Node]) -> str:
    """Why a saved `model` value is not in a node's list (a workflow from another install), in the node's words."""
    mid = model_id(label)
    if mid.startswith(_FILE):
        return f"{mid!r}: not a file of models/upscale_models that fastforks reads (fastforks.restoration.load)"
    if node.COMMERCIAL_ONLY and _only_full(mid):
        return f"{mid!r} {ONLY_FULL}."
    try:
        fastforks.model_card(mid)
    except fastforks.FastforksError as e:  # not installed (names the package), or unknown (with suggestions)
        if isinstance(e, fastforks.ModelNotFoundError) and "no task has it" in str(e):
            own = node.ids()
            close = difflib.get_close_matches(mid.lower(), own, n=3)
            hint = f"; did you mean {', '.join(close)}?" if close else f" (the node lists {len(own)} models)"
            return f"unknown model {mid!r} for {plain_title(node)}{hint}"
        return node_words(e, str(e), commercial_only=node.COMMERCIAL_ONLY)
    elsewhere = [
        plain_title(n)
        for _, n, _ in _NODES
        if n.TASK and not issubclass(node, n) and mid in n.ids(commercial_only=node.COMMERCIAL_ONLY)
    ]
    if elsewhere:
        return f"{mid!r} is not a model of {plain_title(node)}: it is listed by {' and '.join(elsewhere)}"
    return (
        f"{mid!r} is not one of {plain_title(node)}'s models, and no node of this pack runs it (it needs inputs the"
        " nodes do not pass)"
    )


def plain_title(node: type[_Node] | str) -> str:
    """The display name of a node (class, or a `_NODES` title) without its pack: `Segment (SAM)`."""
    if not isinstance(node, str):
        node = next((t for _, n, t in _NODES if issubclass(node, n)), node.__name__)
    return node.replace(", {pack})", ")").replace(" ({pack})", "")


def _mm() -> Any:  # noqa: ANN401 - comfy.model_management (untyped)
    import comfy.model_management as mm  # noqa: PLC0415 - ComfyUI is present only inside ComfyUI

    return mm


def _weights_bytes(mid: str, dtype: str) -> int:
    """Size of the model's weight files: of the float16 copies where they exist and `dtype` is not float32."""
    card = fastforks.model_card(mid)
    variant = next(v for v in card.variants if v.ref == card.variant_ref)
    return sum((f if dtype == "float32" else getattr(f, "fp16", None) or f).size or 0 for f in variant.weights)


def upscale_files() -> list[str]:
    """Entries for the files of `models/upscale_models` that `restoration.load` runs (each checked once)."""
    import folder_paths  # noqa: PLC0415 - ComfyUI only

    entries = []
    for name in folder_paths.get_filename_list("upscale_models"):
        path = folder_paths.get_full_path("upscale_models", name)
        mtime = Path(path).stat().st_mtime
        if _files.get(path, (None,))[0] != mtime:
            _files[path] = (mtime, restoration._api._checkpoint_family(path))  # noqa: SLF001 - no public check yet
        if _files[path][1]:
            entries.append(_FILE + name)
    return entries


def _file(mid: str) -> Path | None:
    """The path of a file entry, or None for a model id."""
    if not mid.startswith(_FILE):
        return None
    import folder_paths  # noqa: PLC0415 - ComfyUI only

    return Path(folder_paths.get_full_path_or_raise("upscale_models", mid.removeprefix(_FILE)))


def describe_backend(b: Any) -> str:  # noqa: ANN401 - fastforks.Backend
    """What ran, in a node's words: e.g. "mlx, float16, kernels dpt_mlx" or "mps, float16, portable"."""
    if not hasattr(b, "kernels"):  # a stand-in model (tests) or an older fastforks
        return str(b)
    names = ", ".join(k.split("@", 1)[0] for k in b.kernels)
    if names:
        return f"{b.device}, {b.dtype}, kernels {names}"
    return f"{b.device}, {b.dtype}, {b.mode}"


def _locked(fn: Callable[_P, _R]) -> Callable[_P, _R]:
    """`fn` holding `_cache_lock`: ComfyUI's API server can unload (`/free`) while the prompt worker loads."""

    @functools.wraps(fn)
    def locked(*args: _P.args, **kwargs: _P.kwargs) -> _R:
        with _cache_lock:
            return fn(*args, **kwargs)

    return locked


def _release_graphs(model: fastforks.Model) -> None:
    try:
        model.release_graphs()
    except RuntimeError as exc:
        log.warning("fastforks: CUDA graph release failed during memory cleanup: %s", exc)


def _offers_mlx() -> bool:
    """Whether the running node can use an MLX model: its `backend` dropdown lists `mlx` (PyTorch pipelines: no)."""
    if (node := _RUNNING.get()) is None:
        return True
    inputs = node.INPUT_TYPES()
    spec = {**inputs.get("required", {}), **inputs.get("optional", {})}.get("backend")
    return spec is None or "mlx" in spec[0]


@_locked
def load(label: str, backend: str, dtype: str, options: dict[str, Any] | None = None) -> fastforks.Model:
    """The cached model, or load it on ComfyUI's device after asking ComfyUI to free room for it."""
    mm = _mm()
    device = mm.get_torch_device()
    backend = _OLD_BACKENDS.get(backend, backend)
    mid = model_id(label)
    file = _file(mid)
    version = file.stat().st_mtime if file else None  # a replaced file loads again
    # a Mac `kernels` request may be answered by the MLX port (below), which only some nodes can use
    crosses = backend == "kernels" and device.type == "mps" and _offers_mlx()
    key = (mid, version, backend, dtype, str(device), tuple(sorted((options or {}).items())), crosses)
    if key in _cache:
        model = _cache.pop(key)  # `make_room` must not drop the model that is about to run
        try:
            mm.free_memory(_ACTIVATIONS, device)  # ComfyUI may have filled the card since the last run
        finally:
            _cache[key] = model
        return model
    while len(_cache) >= _MAX_CACHED:
        _, evicted = _cache.popitem(last=False)
        _release_graphs(evicted)
        del evicted
        gc.collect()
        mm.soft_empty_cache()
        _empty_mlx_cache()
    kw: dict[str, Any] = {"mode": backend, "device": device, "dtype": None if dtype == "auto" else dtype}
    if backend == "mlx":  # the port's fastest measured mode and dtype
        kw.update(mode="auto", device="mlx")
    with node_errors():  # `_weights_bytes` already raises for an id that is not installed
        if not file and _COMMERCIAL_RUN.get() and _only_full(mid):  # e.g. a linked `model` input: not validated
            msg = f"{mid} {ONLY_FULL}."
            raise fastforks.LicenceError(msg)
        # weights + activations: ComfyUI unloads its own models, then `make_room` our least recently used ones, until
        # this much is free (no-op if it already is)
        weights = file.stat().st_size if file else _weights_bytes(mid, dtype)
        mm.free_memory(int(1.2 * weights) + _ACTIVATIONS, device)

        def build() -> fastforks.Model:
            return restoration.load(file, **kw) if file else fastforks.load(mid, **(options or {}), **kw)

        try:
            model = build()
        except fastforks.BackendUnavailableError as e:
            # a Mac model without PyTorch Metal kernels may have them in its MLX port: a `kernels` workflow saved on
            # Linux or Windows then runs here too. Other devices keep the error
            if not crosses:
                raise
            kw["device"] = "mlx"
            try:
                model = build()
            except fastforks.FastforksError:
                raise e from None
            log.info("fastforks: %s has no PyTorch Metal kernels; backend=kernels runs its MLX port's", mid)
    log.info("fastforks: loaded %s (%s)", mid, describe_backend(model.backend))
    _cache[key] = model
    return model


_PLAN_ENV = "FASTFORKS_MLX_PLAN_CACHE"  # the library's on-disk MLX plan cache (fastforks >= 0.3.0; ignored before)


def setup_cache(environ: os._Environ[str] | dict[str, str] = os.environ, platform: str = sys.platform) -> str:
    """Download weights and kernels into ComfyUI's `models/fastforks` (the first `fastforks` model folder).

    Files already in the HF hub or torch hub cache, the normal fastforks cache or other `fastforks` folders of
    `extra_model_paths.yaml` are used in place (`FASTFORKS_READ_CACHES`); only missing files are downloaded. Weights
    put into a `fastforks` folder by hand, as `<file>` or `<family>/<file>`, are found too (`FASTFORKS_WEIGHTS_PATH`,
    after the user's own entries), and so are upstream checkpoints in `upscale_models` / `facerestore_models`
    / `facedetection` (`shared_folders`), all hash-checked. On macOS
    the MLX ports' first-run plans go to `models/fastforks/mlx-plans` unless `FASTFORKS_MLX_PLAN_CACHE` is set.

    Returns:
        The download folder.
    """
    import folder_paths  # noqa: PLC0415 - ComfyUI only

    folder_paths.add_model_folder_path("fastforks", str(Path(folder_paths.models_dir) / "fastforks"))
    dirs = list(folder_paths.get_folder_paths("fastforks"))
    normal = environ.get("FASTFORKS_CACHE") or fastforks_cache_default()
    reads = [*dirs[1:], normal, *environ.get("FASTFORKS_READ_CACHES", "").split(os.pathsep)]
    environ["FASTFORKS_CACHE"] = dirs[0]
    seen, keep = {Path(dirs[0]).resolve()}, []
    for d in filter(None, reads):  # one entry per folder, however it is spelled (separators, `..`, links)
        if (p := Path(d).resolve()) not in seen and p.is_dir():
            seen.add(p)
            keep.append(d)
    environ["FASTFORKS_READ_CACHES"] = os.pathsep.join(keep)
    # weights put there by hand (`<file>` or `<family>/<file>`, hash-checked; a file that does not verify is skipped),
    # then the checkpoints other nodes already downloaded under their upstream names (RealESRGAN_x4plus.pth, ...)
    hand = [*environ.get("FASTFORKS_WEIGHTS_PATH", "").split(os.pathsep), *dirs, *shared_folders(folder_paths)]
    environ["FASTFORKS_WEIGHTS_PATH"] = os.pathsep.join(dict.fromkeys(filter(None, hand)))
    log.info("fastforks: downloads go to %s; also reading %s", dirs[0], keep)
    if platform == "darwin" and _PLAN_ENV not in environ:
        # an MLX port's first run of an image size exports and tunes the network (seconds to minutes); kept on disk,
        # the next ComfyUI start reuses it. Set FASTFORKS_MLX_PLAN_CACHE to "" to turn it off.
        environ[_PLAN_ENV] = str(Path(dirs[0]) / "mlx-plans")
        log.info("fastforks: MLX first-run plans are kept in %s", environ[_PLAN_ENV])
    return dirs[0]


# fixed: ComfyUI folders where other nodes keep upstream checkpoints of our cards
_SHARED = ("upscale_models", "facerestore_models", "facedetection")


def shared_folders(folder_paths: Any) -> list[str]:  # noqa: ANN401 - ComfyUI's folder_paths module
    """ComfyUI's `upscale_models`, `facerestore_models` and `facedetection` folders, read in place.

    Other nodes keep the upstream files of our upscalers, face restorers and RetinaFace there (RealESRGAN_x4plus.pth,
    GFPGANv1.4.pth, codeformer.pth, detection_Resnet50_Final.pth, ...).
    A folder another pack registers later (the face ones) is its default `models/<name>` if that exists.
    """
    out = []
    for name in _SHARED:
        try:
            out += folder_paths.get_folder_paths(name)
        except KeyError:  # not registered (yet): the face-restore packs register theirs on import
            default = Path(folder_paths.models_dir) / name
            out += [str(default)] if default.is_dir() else []
    return out


def fastforks_cache_default() -> str:
    """The fastforks cache when `FASTFORKS_CACHE` is unset (the platform user cache)."""
    import platformdirs  # noqa: PLC0415 - fastforks dependency

    return platformdirs.user_cache_dir("fastforks")


@_locked
def unload_all() -> None:
    """Drop every cached model and return their memory to the device."""
    if _cache:
        log.info("fastforks: unloading %d cached model(s)", len(_cache))
    for key in _cache:
        _release_graphs(_cache[key])
    _cache.clear()
    gc.collect()
    _mm().soft_empty_cache()
    _empty_mlx_cache()


@functools.cache
def start() -> None:
    """Once per process, by whichever pack imports this module first: the unload hook and the cache folders."""
    install_unload_hook()
    _inputs.folder = setup_cache()


def install_unload_hook() -> None:
    """Hook our cache into ComfyUI's memory management. Idempotent.

    `unload_all_models` ("Unload models", `/free`) also drops our cache; `free_memory` (called before ComfyUI loads a
    model) also frees our models' memory when unloading its own left too little (`make_room`).
    """
    mm = _mm()
    original = mm.unload_all_models
    if original.__name__ != "_unload_all_models":  # not wrapped yet

        def _unload_all_models() -> None:
            original()
            unload_all()

        mm.unload_all_models = _unload_all_models
    free = mm.free_memory
    if free.__name__ != "_free_memory":

        def _free_memory(memory_required: float, device: torch.device | None, *args: Any, **kwargs: Any) -> Any:  # noqa: ANN401 - ComfyUI's list of unloaded models
            unloaded = free(memory_required, device, *args, **kwargs)
            make_room(memory_required, device)
            return unloaded

        mm.free_memory = _free_memory


def _device_free(device: torch.device) -> int:
    """Bytes free on the device itself, without PyTorch's cached blocks (ComfyUI's measure elsewhere)."""
    device = torch.device(device)
    return torch.cuda.mem_get_info(device)[0] if device.type == "cuda" else _mm().get_free_memory(device)


def _empty_mlx_cache() -> None:
    """Return the buffers MLX keeps for reuse to the system (MLX and MPS share Apple's unified memory)."""
    mx = sys.modules.get("mlx.core")  # imported by fastforks with the first MLX model; never by the pack
    if mx is not None:
        mx.clear_cache()


def _held_on(m: fastforks.Model, device: torch.device) -> bool:
    """Whether the model's memory is on `device`; an MLX model's (any `device`) is the Apple GPU's, shared with MPS."""
    device = torch.device(device)
    if getattr(getattr(m, "backend", None), "device", None) == "mlx":
        return device.type == "mps"
    return m.device.type == device.type and (m.device.index or 0) == (device.index or 0)  # `cuda` is `cuda:0`


@_locked
def make_room(memory_required: float, device: torch.device | None) -> None:
    """Free our cached models' memory on `device` while there is less than `memory_required` free there.

    First their CUDA graphs (recaptured on later calls), then the models, least recently used first. ComfyUI's
    `get_free_memory` counts PyTorch's cached blocks as free, a graph's pool among them, though only that graph can
    use it: the graphs go whenever the device itself has too little free, measured by `_device_free`.
    """
    mm = _mm()

    def short() -> bool:
        return mm.get_free_memory(device) < memory_required

    if device is None:  # ComfyUI frees every device: nothing to measure
        return
    held = [key for key, m in _cache.items() if _held_on(m, device)]
    if not held or _device_free(device) >= memory_required:
        return
    for key in held:
        _release_graphs(_cache[key])
    gc.collect()
    mm.soft_empty_cache()
    if not short():  # with the graphs gone, PyTorch's cached blocks are free for anyone
        log.info("fastforks: freed the CUDA graphs of %d cached model(s) for ComfyUI", len(held))
        return
    # ComfyUI's "free everything" (`/free`, `unload_all_models`) asks for 1e30 bytes
    need = "all memory" if memory_required >= 2**60 else f"{memory_required / 2**20:.0f} MiB"
    for key in held:
        log.info("fastforks: unloading %s for ComfyUI (%s needed)", key[0], need)
        del _cache[key]
        gc.collect()
        mm.soft_empty_cache()
        _empty_mlx_cache()
        if not short():
            return


_MB = 1 << 20


@contextlib.contextmanager
def download_bars() -> Generator[None]:
    """ComfyUI's progress bar on the node for each weights / kernel file it downloads (MB; a cancel stops the download).

    ComfyUI's progress hook raises when the run was cancelled; the library then stops the fetch and caches nothing.
    """
    bars: dict[str, Any] = {}

    def report(url: str, n: int, total: int | None) -> None:
        _mm().throw_exception_if_processing_interrupted()  # the bar's hook checks too, but only when it sends
        if total:  # every card and manifest records a size
            if url not in bars:
                import comfy.utils  # noqa: PLC0415 - ComfyUI only

                bars[url] = comfy.utils.ProgressBar(max(1, total // _MB))
            bars[url].update_absolute(n // _MB)

    with files.download_progress(report):
        yield


def progress_bar() -> Callable[[int, int], None]:
    """A library `progress(done, total)` callback: ComfyUI's progress bar, and its cancel between the steps."""
    import comfy.utils  # noqa: PLC0415 - ComfyUI only

    bar = comfy.utils.ProgressBar(1)

    def update(done: int, total: int) -> None:
        _mm().throw_exception_if_processing_interrupted()
        bar.update_absolute(done, total)

    return update


def each(n: int, fn: Callable[[int], Any]) -> list[Any]:
    """`fn(i)` for every image of a batch, with ComfyUI's progress bar and interrupt check between images."""
    import comfy.utils  # noqa: PLC0415 - ComfyUI only

    mm = _mm()
    bar = comfy.utils.ProgressBar(n)
    out = []
    try:
        for i in range(n):
            mm.throw_exception_if_processing_interrupted()
            with node_errors():  # a kernel library can also fail at the first call
                out.append(fn(i))
            bar.update(1)
    except mm.InterruptProcessingException:
        out.clear()
        mm.soft_empty_cache()  # the model stays cached; only this run's tensors are freed
        raise
    finally:
        convert.drop_ahead()  # an upload started for an image past the loop's end
    return out


_BATCH_TIP = (
    "Images per model call: larger is faster for small models (several times at 224-512 px) and needs more GPU"
    " memory; 1 runs one image at a time. Models that cannot batch raise an error."
)
BATCH = {"batch_size": ("INT", {"default": 1, "min": 1, "max": 64, "tooltip": _BATCH_TIP})}
_PAIRS_TIP = (
    "Frame pairs per model call: the library still runs a large frame one pair at a time and models that gain nothing"
    " from a batch pair by pair, so this only speeds up small frames (rife-4.26 at 384 x 384: 9.1 -> 1.6 ms per"
    " pair); 1 runs one pair at a time, so a cancel stops after the current pair."
)
PAIR_BATCH = {"batch_size": ("INT", {"default": 8, "min": 1, "max": 64, "tooltip": _PAIRS_TIP})}


def at(t: Any, k: int | None) -> Any:  # noqa: ANN401 - a result field: tensor or None
    """Image `k` of a batched result field (`None`: the field of a one-image result, as it is)."""
    return t if k is None or t is None else t[k]


def each_result(
    image: torch.Tensor,
    m: fastforks.Model,
    batch_size: int,
    fn: Callable[[Any, int | None], Any],
    call: Callable[[torch.Tensor], Any] | None = None,
) -> list[Any]:
    """`fn(result, k)` for every image of a ComfyUI batch, the model called on `batch_size` images at a time.

    With `batch_size` 1 the model takes single images and `k` is None; else `k` is the image's index in the batched
    result (read its fields with `at`). `call` runs the model on the images (default: `m` itself).
    """
    n = image.shape[0]
    call = call or m
    if batch_size <= 1:
        return each(n, lambda i: fn(call(convert.frame(image, i, m.device)), None))
    starts = range(0, n, batch_size)

    def chunk(j: int) -> list[Any]:
        stop = min(n, starts[j] + batch_size)
        r = call(convert.frames(image, starts[j], stop, m.device))
        return [fn(r, k) for k in range(stop - starts[j])]

    return [o for c in each(len(starts), chunk) for o in c]


def each_pairs(
    frames: torch.Tensor, m: fastforks.Model, batch_size: int, fn: Callable[[torch.Tensor, torch.Tensor], list[Any]]
) -> list[Any]:
    """`fn(image1, image2)` on `batch_size` consecutive pairs of a ComfyUI batch at a time: frames `i` and `i + 1`.

    `fn` gets two `[k, 3, H, W]` batches (each frame uploaded once per chunk) and returns one entry per pair.
    """
    starts = range(0, frames.shape[0] - 1, batch_size)

    def chunk(j: int) -> list[Any]:
        stop = min(frames.shape[0] - 1, starts[j] + batch_size)
        x = convert.frames(frames, starts[j], stop + 1, m.device)
        return fn(x[:-1], x[1:])

    return [o for c in each(len(starts), chunk) for o in c]


def _out_device() -> torch.device:
    return _mm().intermediate_device()


_IMAGE = frozenset({"image"})


def takes(mid: str, given: frozenset[str] = _IMAGE, prompts: frozenset[str] = frozenset()) -> bool:
    """Whether a node that passes the inputs `given` (and the prompt kinds `prompts`) can run the model `mid`.

    From the model's contract (card and runner classes, no weights): every input it requires is in `given`, and a
    promptable model takes at least one of `prompts`. E.g. a depth model that needs a depth prompt, a matting model that
    needs a first-frame mask or an inpainting model that needs a mask cannot run in a node without that input.
    """
    inputs = _inputs.of(mid)
    if any(use == "required" and name not in given for name, use in inputs.items() if name != "prompts"):
        return False
    return "prompts" not in inputs or bool(set(inputs["prompts"]) & prompts)


class _Inputs:
    """`contract().inputs` per model id, kept in `<folder>/comfyui-inputs.json` across ComfyUI starts.

    A contract imports the model's code (~8 ms per model, about 0.7 s of the pack's start for every listed model);
    the file is valid while the installed fastforks sources are unchanged (`_source_stamp`). `folder` is the
    download folder (`start`); without one (outside ComfyUI) nothing is kept on disk.
    """

    NAME = "comfyui-inputs.json"

    def __init__(self, folder: str | None = None) -> None:
        self.folder = folder
        self.data: dict[str, dict[str, Any]] | None = None
        self.stamp, self.path, self.new = "", None, False

    def of(self, mid: str) -> dict[str, Any]:
        """The inputs of `mid` (`contract().to_dict()["inputs"]`)."""
        if self.data is None:
            self._read()
        data = cast("dict[str, dict[str, Any]]", self.data)
        if mid not in data:
            data[mid] = fastforks.model_card(mid).contract().to_dict()["inputs"]
            self.new = True
        return data[mid]

    def save(self) -> None:
        """Write the inputs worked out since the file was read (an unwritable folder is logged, not raised)."""
        if not (self.new and self.path):
            return
        tmp = self.path.with_suffix(f".{os.getpid()}.tmp")
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)  # `models/fastforks` appears with the first download
            tmp.write_text(json.dumps({"stamp": self.stamp, "inputs": self.data}), encoding="utf-8")
            tmp.replace(self.path)
            self.new = False
        except OSError as e:
            log.warning("fastforks: could not write %s (%s); the next start works the model inputs out again", tmp, e)

    def _read(self) -> None:
        self.data = {}
        if not self.folder:
            return
        self.path, self.stamp = Path(self.folder) / self.NAME, _source_stamp()
        with contextlib.suppress(OSError, ValueError):  # missing or unreadable: worked out again and rewritten
            kept = json.loads(self.path.read_text(encoding="utf-8"))
            if isinstance(kept, dict) and kept.get("stamp") == self.stamp:
                inputs = kept.get("inputs")
                if isinstance(inputs, dict):
                    self.data = {mid: spec for mid, spec in inputs.items() if isinstance(spec, dict)}


_inputs = _Inputs()


def _source_stamp() -> str:
    """The installed fastforks version and the paths, sizes and times of its `.py` / `.toml` files (~40 ms)."""
    h = hashlib.blake2b(digest_size=16)
    stack = [str(Path(fastforks.__file__).parent)]
    while stack:
        with os.scandir(stack.pop()) as entries:
            for e in entries:
                if e.is_dir(follow_symlinks=False):
                    if e.name != "__pycache__":
                        stack.append(e.path)
                elif e.name.endswith((".py", ".toml")):
                    st = e.stat()
                    h.update(f"{e.path}\0{st.st_size}\0{st.st_mtime_ns}\0".encode())
    return f"{fastforks.__version__}-{h.hexdigest()}"


_OOM_MARKERS = ("invalid buffer size", "metal::malloc", "insufficient memory", "out of memory")


def memory_error(error: RuntimeError, backend: str = "auto") -> torch.OutOfMemoryError | None:
    """An out-of-memory error with what to do, for the allocation failures of MPS / MLX.

    MLX's and older MPS failures are plain `RuntimeError`s; torch's own MPS `torch.OutOfMemoryError` gets the same
    advice. `None` for any other error and for CUDA's `torch.OutOfMemoryError` (it is named already). ComfyUI treats
    `torch.OutOfMemoryError` specially: it unloads its models, so the run can be repeated with less. On MPS the advice
    names backend=mlx, which often needs less memory; on mlx it does not.
    """
    text = str(error)
    if isinstance(error, torch.OutOfMemoryError):
        if "mps" not in text.lower():
            return None
    elif not any(k in text.lower() for k in _OOM_MARKERS):
        return None
    advice = "use smaller images or fewer frames, a smaller batch_size or tile where the node has one"
    if _OLD_BACKENDS.get(backend, backend) != "mlx" and "metal::malloc" not in text:
        advice += ", or try backend=mlx (Apple silicon: it often needs less memory than MPS)"
    return torch.OutOfMemoryError(
        f"out of memory ({text.splitlines()[0][:120]}): {advice}; closing other apps frees memory too"
    )


def check_prompts(m: Any, label: str, *, points: bool, box: bool) -> None:  # noqa: ANN401 - a promptable model
    """Raise a `ValueError` if the prompts given (points, box) are not ones the model takes (CLIPSeg: text only)."""
    taken = set(m.prompts)
    for given, kind, name in ((points, "points", "points"), (box, "boxes", "box")):
        if given and kind not in taken:
            msg = (
                f"{label} does not take {name} prompts (it takes {' / '.join(sorted(taken)) or 'none'}): clear"
                f" {'positive_points and negative_points' if name == 'points' else 'box'}"
            )
            if "text" in taken:
                msg += " and write a text prompt"
            raise ValueError(msg)


class _Node:
    """A node over one task: its pack (`COMMERCIAL_ONLY` or not), the ids it lists and ComfyUI's entry `execute`."""

    CATEGORY = "fastforks"
    FUNCTION = "execute"
    DESCRIPTION = ""
    RETURN_TYPES: ClassVar[tuple[str, ...]] = ()
    TASK: ClassVar[str | None] = None  # the task of the listed models; None: the node takes no model (Warp)
    NO_MODEL: ClassVar[str] = ""  # a node without a model: what it does instead, for the README
    DEFAULT: ClassVar[str] = ""  # the default model id ("" or not listed in the pack: the first listed)
    COMMERCIAL_DEFAULT: ClassVar[str] = ""  # the default in fastforks-commercial when DEFAULT is non-commercial
    COMMERCIAL_ONLY: ClassVar[bool] = False  # a node of fastforks-commercial (`_commercial_class`)
    TAKES: ClassVar[frozenset[str]] = _IMAGE  # the model inputs `run` passes (contract names)
    PROMPTS: ClassVar[frozenset[str]] = frozenset()  # promptable segmentation: the prompt kinds `run` passes
    run: Callable[..., tuple[Any, ...]]  # every node defines its own

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:  # noqa: N802 - ComfyUI's name
        """ComfyUI inputs (every node defines its own)."""
        raise NotImplementedError

    @classmethod
    def runs(cls, mid: str) -> bool:
        """Whether `run` gives the model `mid` every input it requires (`takes`)."""
        return takes(mid, cls.TAKES, cls.PROMPTS)

    @classmethod
    def lists(cls, mid: str) -> bool:  # noqa: ARG003 - overridden by the nodes that keep only some ids of the task
        """Whether the node lists the model `mid` of its task (licence aside)."""
        return True

    @classmethod
    def dropdowns(cls) -> dict[str, type[_Node]]:
        """The node's model dropdowns by input name, each as the node whose ids it lists (the README lists each)."""
        return {"model": cls} if cls.TASK else {}

    @classmethod
    def ids(cls, *, commercial_only: bool | None = None) -> list[str]:
        """The ids the node lists in its pack (`commercial_only`: in that pack instead)."""
        return list(cls._listed(commercial_only=commercial_only))

    @classmethod
    def _listed(cls, *, commercial_only: bool | None = None) -> Generator[str]:
        only = cls.COMMERCIAL_ONLY if commercial_only is None else commercial_only
        ids = fastforks.list_models(task=cls.TASK) if cls.TASK else []
        return (m for m in ids if cls.lists(m) and (not only or commercial(m)))

    @classmethod
    def VALIDATE_INPUTS(cls, model: str | None = None, backend: str | None = None) -> bool | str:  # noqa: N802
        """ComfyUI's check of the `model` and `backend` widgets, in place of its "Value not in list".

        Accepts a listed entry, or the same id with another licence tag (workflows saved before a tag changed). For
        any other value (a workflow from another install) returns why: in fastforks-commercial a model only the
        fastforks pack offers, else an id that is not installed or unknown. A model whose libraries are missing or too
        old returns the pip command (`library_error`). `None`: linked or absent, checked when the node runs (`load`).
        `backend`: a listed entry, or one of an earlier version (`_OLD_BACKENDS`; `load` maps it).
        """
        if backend is not None and backend not in BACKENDS and backend not in _OLD_BACKENDS:
            return f"backend must be one of {', '.join(BACKENDS)}, got {backend!r}"
        spec = cls.INPUT_TYPES()["required"].get("model")
        if model is None or spec is None:
            return True
        entries = spec[0]
        if model in entries or model_id(model) in {model_id(e) for e in entries}:
            return library_error(model) or True
        return unlisted(model, cls)

    def execute(self, **inputs: Any) -> tuple[Any, ...]:  # noqa: ANN401 - ComfyUI's inputs
        """ComfyUI's entry: `run` in its pack's licence scope.

        In the fastforks pack inside `registry.allow_noncommercial()`: this call (no other code, not the environment)
        may download non-commercial weights, as installing the pack asks for. In fastforks-commercial `load` refuses
        any model not cleared for commercial use, and no such weights download.
        """
        token = _COMMERCIAL_RUN.set(self.COMMERCIAL_ONLY)
        running = _RUNNING.set(type(self))
        try:
            with download_bars(), contextlib.nullcontext() if self.COMMERCIAL_ONLY else registry.allow_noncommercial():
                return self.run(**inputs)
        except RuntimeError as e:
            if (oom := memory_error(e, str(inputs.get("backend", "auto")))) is not None:
                raise oom from e
            raise
        finally:
            _RUNNING.reset(running)
            _COMMERCIAL_RUN.reset(token)


_VIDEO_DEPTH = frozenset({"video_depth_anything"})  # depth families that run a whole clip (`model.video`), not frames


def _depth(mid: str, *, video: bool) -> bool:
    """Whether a depth model returns depth / inverse depth and runs as a clip (`video`) or per image."""
    card = fastforks.model_card(mid)
    return (
        bool({"depth", "inverse_depth"} & set(card.outputs))
        and (card.family in _VIDEO_DEPTH) == video
        and takes(mid)  # not the depth-prompted / depth-completion models: the node has no depth prompt input
    )


class Depth(_Node):
    """Relative or metric depth as a gray image (near = white), e.g. for depth ControlNets."""

    DESCRIPTION = "Depth map (inverse depth scaled to 0-1 per image, near = white)."
    RETURN_TYPES = ("IMAGE", "IMAGE")
    RETURN_NAMES = ("depth", "raw")
    OUTPUT_TOOLTIPS = (_PREVIEW_TIP, _RAW_TIP)
    TASK = "depth"
    DEFAULT = "depth-anything-v2-s"

    @classmethod
    def lists(cls, mid: str) -> bool:
        """Image depth models (not the clip ones of Video depth)."""
        return _depth(mid, video=False)

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:  # noqa: N802 - ComfyUI's name
        """ComfyUI inputs."""
        return {"required": {"image": ("IMAGE",), **common(cls)}, "optional": BATCH}

    def run(
        self, *, image: torch.Tensor, model: str, backend: str, dtype: str, batch_size: int = 1
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Run the model on every image."""
        m = load(model, backend, dtype)
        maps = convert.Batch(image.shape[0], _out_device())
        raw = convert.Batch(image.shape[0], _out_device(), clamp=False)

        def add(r: Any, k: int | None) -> None:  # noqa: ANN401 - a depth result
            depth, inverse = at(r.depth, k), at(r.inverse_depth, k)
            maps.add(convert.depth_image(depth, inverse, kind=r.kind))
            raw.add(torch.as_tensor(inverse if depth is None else depth))

        each_result(image, m, batch_size, add)
        return maps.result(), convert.gray_image(raw.result())


class VideoDepth(_Node):
    """Depth of a frame batch as one clip (Video Depth Anything): consistent over time, one scale for the clip."""

    DESCRIPTION = "Depth maps of a frame batch run as one video (near = white; one scale for all frames, no flicker)."
    RETURN_TYPES = ("IMAGE", "IMAGE")
    RETURN_NAMES = ("depth", "raw")
    OUTPUT_TOOLTIPS = (_PREVIEW_TIP, _RAW_TIP)
    TASK = "depth"
    DEFAULT = "video-depth-anything-s"

    @classmethod
    def lists(cls, mid: str) -> bool:
        """The clip models (Video Depth Anything)."""
        return _depth(mid, video=True)

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:  # noqa: N802 - ComfyUI's name
        """ComfyUI inputs."""
        return {"required": {"frames": ("IMAGE",), **common(cls)}}

    def run(self, *, frames: torch.Tensor, model: str, backend: str, dtype: str) -> tuple[torch.Tensor, torch.Tensor]:
        """Run the model on the frames as one video."""
        m = load(model, backend, dtype)
        _mm().throw_exception_if_processing_interrupted()
        video = frames[..., :3].permute(0, 3, 1, 2)  # on the host: the library moves one window at a time
        old = fastforks.set_outputs("numpy")  # results on the host: the GPU keeps one window of a long clip
        try:
            with node_errors():
                r = m.video(video)  # ty: ignore[unresolved-attribute]
        finally:
            fastforks.set_outputs(old)
        raw = torch.as_tensor(r.inverse_depth if r.depth is None else r.depth).float()
        return convert.depth_clip(r.depth, r.inverse_depth, kind=r.kind, device=_out_device()), convert.gray_image(raw)


class Normals(_Node):
    """Surface normals as a normal-map image."""

    DESCRIPTION = "Surface normals as colours (red = right, green = up, blue = towards the camera)."
    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("normals",)
    TASK = "depth"
    DEFAULT = "stablenormal-turbo"

    @classmethod
    def lists(cls, mid: str) -> bool:
        """Depth-task models with a normals output."""
        return "normals" in fastforks.model_card(mid).outputs and cls.runs(mid)

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:  # noqa: N802 - ComfyUI's name
        """ComfyUI inputs."""
        return {"required": {"image": ("IMAGE",), **common(cls)}, "optional": BATCH}

    def run(
        self, *, image: torch.Tensor, model: str, backend: str, dtype: str, batch_size: int = 1
    ) -> tuple[torch.Tensor]:
        """Run the model on every image."""
        # MoGe runs its normal head only when asked (its `normals` option is off by default); the others always have it
        wants = "normals" in fastforks.model_card(model_id(model)).options
        m = load(model, backend, dtype, {"normals": True} if wants else None)
        maps = convert.Batch(image.shape[0], _out_device())
        each_result(image, m, batch_size, lambda r, k: maps.add(convert.normals_image(at(r.normals, k))))
        return (maps.result(),)


class Edges(_Node):
    """Line art, soft edges or line segments as a white-on-black image: the ControlNet line / edge hints."""

    DESCRIPTION = (
        "Line / edge map (white lines on black), e.g. for lineart, soft-edge (HED / PiDiNet) or M-LSD ControlNets."
    )
    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("edges",)
    TASK = "edges"
    DEFAULT = "lineart"
    COMMERCIAL_DEFAULT = "hed"

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:  # noqa: N802 - ComfyUI's name
        """ComfyUI inputs."""
        resolution = (
            "Short side in pixels the image is resized to for the network. 0: the model's own (512, AnyLine 1280). Set "
            "it to the size you generate at (e.g. 1024 for SDXL or Flux) for sharp, thin lines; memory grows with it."
        )
        score = "Only for mlsd: line segments with a lower score are dropped (0: keep all)."
        length = "Only for mlsd: line segments shorter than this (in pixels at half resolution) are dropped."
        return {
            "required": {"image": ("IMAGE",), **common(cls)},
            "optional": {
                **BATCH,
                "resolution": ("INT", {"default": 0, "min": 0, "max": 4096, "step": 64, "tooltip": resolution}),
                "mlsd_score": ("FLOAT", {"default": 0.1, "min": 0.0, "max": 1.0, "step": 0.01, "tooltip": score}),
                "mlsd_length": ("FLOAT", {"default": 0.1, "min": 0.0, "max": 200.0, "step": 0.1, "tooltip": length}),
            },
        }

    def run(  # noqa: PLR0913 - the node's inputs
        self,
        *,
        image: torch.Tensor,
        model: str,
        backend: str,
        dtype: str,
        batch_size: int = 1,
        resolution: int = 0,
        mlsd_score: float = 0.1,
        mlsd_length: float = 0.1,
    ) -> tuple[torch.Tensor]:
        """Run the model on every image."""
        options: dict[str, Any] = {"short_side": max(resolution, 64)} if resolution else {}
        if "thr_v" in fastforks.model_card(model_id(model)).options:
            options |= {"thr_v": mlsd_score, "thr_d": mlsd_length}
        m = load(model, backend, dtype, options)
        maps = convert.Batch(image.shape[0], _out_device())
        each_result(image, m, batch_size, lambda r, k: maps.add(at(r.edges, k).unsqueeze(0).expand(3, -1, -1)))
        return (maps.result(),)


class RemoveBackground(_Node):
    """Foreground alpha (background removal / matting)."""

    DESCRIPTION = "Foreground alpha: the image with alpha (RGBA) and the alpha as a mask (1 = foreground)."
    RETURN_TYPES = ("IMAGE", "MASK")
    RETURN_NAMES = ("rgba", "alpha")
    TAKES = _IMAGE | {"trimap"}
    TASK = "matting"
    DEFAULT = "birefnet-lite"

    @classmethod
    def lists(cls, mid: str) -> bool:
        """Not video matting from a first-frame mask."""
        return cls.runs(mid)

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:  # noqa: N802 - ComfyUI's name
        """ComfyUI inputs."""
        tip = "Only for trimap models (ViTMatte): 0 = background, 1 = foreground, 0.5 = unknown."
        return {
            "required": {"image": ("IMAGE",), **common(cls)},
            "optional": {"trimap": ("MASK", {"tooltip": tip}), **BATCH},
        }

    def run(  # noqa: PLR0913 - the node's inputs
        self,
        *,
        image: torch.Tensor,
        model: str,
        backend: str,
        dtype: str,
        trimap: torch.Tensor | None = None,
        batch_size: int = 1,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Run the model on every image (`batch_size` per model call; with a trimap one at a time)."""
        m = load(model, backend, dtype)
        maps = convert.Batch(image.shape[0], _out_device())

        def one(i: int) -> None:
            tri = None if trimap is None else convert.from_mask(trimap, i, m.device)
            maps.add(m(convert.frame(image, i, m.device), trimap=tri).alpha)

        if trimap is None and batch_size > 1:
            each_result(image, m, batch_size, lambda r, k: maps.add(at(r.alpha, k)))
        else:
            each(image.shape[0], one)
        alpha = maps.result()
        with node_errors():
            return convert.cut_out(image, alpha, torch.device(m.device)), alpha


class Segment(_Node):
    """Promptable segmentation (SAM family): points / box, or text for concept models (SAM 3)."""

    DESCRIPTION = "Mask from point / box prompts (SAM, SAM 2, ...) or a text prompt (SAM 3)."
    RETURN_TYPES = ("MASK",)
    RETURN_NAMES = ("mask",)
    PROMPTS = frozenset({"points", "boxes", "text"})
    TASK = "promptable_segmentation"
    DEFAULT = "sam2.1-hiera-small"

    @classmethod
    def lists(cls, mid: str) -> bool:
        """Not the reference-prompted (in-context) models."""
        return cls.runs(mid)

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:  # noqa: N802 - ComfyUI's name
        """ComfyUI inputs."""
        px = "in pixels of the input image"
        return {
            "required": {
                "image": ("IMAGE",),
                **common(cls),
                "positive_points": ("STRING", {"default": "", "tooltip": f"'x,y; x,y' foreground points {px}"}),
                "negative_points": ("STRING", {"default": "", "tooltip": f"'x,y; x,y' background points {px}"}),
                "box": ("STRING", {"default": "", "tooltip": f"'x0,y0,x1,y1' {px}"}),
                "text": ("STRING", {"default": "", "tooltip": "Text models only (SAM 3, CLIPSeg): what to segment"}),
            }
        }

    def run(  # noqa: PLR0913 - one argument per input
        self,
        *,
        image: torch.Tensor,
        model: str,
        backend: str,
        dtype: str,
        positive_points: str,
        negative_points: str,
        box: str,
        text: str,
    ) -> tuple[torch.Tensor]:
        """Segment every image with the same prompts."""
        m: Any = load(model, backend, dtype)  # a promptable model: its `prompts`
        pos = convert.points(positive_points, "positive_points")
        neg = convert.points(negative_points, "negative_points")
        bx = convert.box(box)
        kwargs: dict[str, Any] = {}
        if text.strip() and "text" not in m.prompts:
            msg = (
                f"{model} takes points / boxes, not text: clear `text` and set positive_points or box, "
                "or pick a text model (sam3, clipseg)"
            )
            raise ValueError(msg)
        check_prompts(m, model, points=bool(pos or neg), box=bx is not None)
        if text.strip():
            kwargs["text"] = text.strip()
        if pos or neg:
            kwargs |= {"input_points": pos + neg, "input_labels": [1] * len(pos) + [0] * len(neg)}
        if bx is not None:
            kwargs["input_boxes"] = bx
        if not kwargs:
            msg = "give positive_points, negative_points, box or (SAM 3) text"
            raise ValueError(msg)
        if "text" not in kwargs:
            kwargs["multimask_output"] = len(pos + neg) == 1 and bx is None  # SAM's advice for one ambiguous point

        maps = convert.Batch(image.shape[0], _out_device())

        def one(i: int) -> None:
            x = convert.frame(image, i, m.device)
            r = m(x, **kwargs)
            if "text" in kwargs or not hasattr(r, "iou_scores"):  # SAM 3 box exemplars: every match, as with text
                maps.add(convert.union_mask(r.masks, r.boxes, (x.shape[-2], x.shape[-1])))
            else:
                maps.add(r.masks.index_select(0, r.iou_scores.argmax().view(1))[0])  # a tensor index would sync

        each(image.shape[0], one)
        return (maps.result(),)


class SegmentLike(_Node):
    """In-context segmentation (INSID3): segment in each image what the reference masks mark in the references."""

    DESCRIPTION = (
        "Mask of what the reference masks mark in the reference images (one or more examples of a concept), found in"
        " each image, no training. Reference mask i belongs to reference image i, at its size; nonzero = the concept."
    )
    RETURN_TYPES = ("MASK",)
    RETURN_NAMES = ("mask",)
    PROMPTS = frozenset({"reference"})
    TASK = "promptable_segmentation"
    DEFAULT = "insid3-vitl16"

    @classmethod
    def lists(cls, mid: str) -> bool:
        """The reference-prompted (in-context) models."""
        return cls.runs(mid)

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:  # noqa: N802 - ComfyUI's name
        """ComfyUI inputs."""
        return {
            "required": {
                "image": ("IMAGE",),
                "reference_image": ("IMAGE", {"tooltip": "One or more examples (a batch of one size)."}),
                "reference_mask": ("MASK", {"tooltip": "One mask per reference image (nonzero = the concept)."}),
                **common(cls),
            }
        }

    def run(  # noqa: PLR0913 - the node's inputs
        self,
        *,
        image: torch.Tensor,
        reference_image: torch.Tensor,
        reference_mask: torch.Tensor,
        model: str,
        backend: str,
        dtype: str,
    ) -> tuple[torch.Tensor]:
        """Embed the references once, then segment every image."""
        m = cast("InContextSegmentationModel", load(model, backend, dtype))
        n = reference_image.shape[0]
        refs = m.get_image_embeddings(reference_image[..., :3].permute(0, 3, 1, 2).to(m.device))
        masks = reference_mask.reshape(-1, *reference_mask.shape[-2:]).to(m.device, torch.float32)
        if masks.shape[0] == 1 and n > 1:
            masks = masks.expand(n, -1, -1)
        maps = convert.Batch(image.shape[0], _out_device())
        each(
            image.shape[0],
            lambda i: maps.add(
                m(convert.frame(image, i, m.device), reference_images=refs, reference_masks=masks).masks
            ),
        )
        return (maps.result(),)


class Detect(_Node):
    """Object detection: a mask of the detections and their boxes as JSON."""

    DESCRIPTION = "Detections as one mask (instance masks or boxes) and as JSON (box, score, class_name per image)."
    RETURN_TYPES = ("MASK", "STRING")
    RETURN_NAMES = ("mask", "detections")
    TASK = "detection"
    DEFAULT = "dfine-l-coco"  # Apache-2.0; needs no transformers, unlike LW-DETR

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:  # noqa: N802 - ComfyUI's name
        """ComfyUI inputs."""
        tip = (
            "Comma-separated class names. Open-vocabulary models (Grounding DINO): what to detect (empty: the card's"
            " label set); others: keep only these classes (empty: all)."
        )
        return {
            "required": {
                "image": ("IMAGE",),
                **common(cls),
                "score_threshold": ("FLOAT", {"default": 0.3, "min": 0.0, "max": 1.0, "step": 0.01}),
                "classes": ("STRING", {"default": "", "tooltip": tip}),
            },
            "optional": BATCH,
        }

    def run(  # noqa: PLR0913 - one argument per input
        self,
        *,
        image: torch.Tensor,
        model: str,
        backend: str,
        dtype: str,
        score_threshold: float,
        classes: str,
        batch_size: int = 1,
    ) -> tuple[torch.Tensor, str]:
        """Detect in every image."""
        m = load(model, backend, dtype)
        names = [c.strip() for c in classes.split(",") if c.strip()]
        open_vocabulary = cast("DetectionModel", m).open_vocabulary
        text = names if open_vocabulary and names else None  # empty: the card's label set
        keep = {n.lower() for n in names} if names and not open_vocabulary else set()
        if keep:
            have = cast("tuple[str, ...]", m.class_names)  # ty: ignore[unresolved-attribute]
            if unknown := [n for n in names if n.lower() not in {c.lower() for c in have}]:
                msg = "classes: " + convert.unknown_classes(unknown, have)
                raise ValueError(msg)
        size = (image.shape[1], image.shape[2])  # BHWC
        maps = convert.Batch(image.shape[0], _out_device())

        def finish(r: Any) -> list[dict[str, Any]]:  # noqa: ANN401 - a detection result
            rows = r.to_list()
            if keep:
                sel = [str(d.get("class_name")).lower() in keep for d in rows]
                r, rows = r[torch.tensor(sel, dtype=torch.bool)], [d for d, s in zip(rows, sel, strict=True) if s]
            maps.add(convert.union_mask(r.masks, r.boxes, size))
            return [{k: v for k, v in d.items() if k != "mask"} for d in rows]

        # a batch: one network call where the family batches (DETR-style detectors), else one image at a time
        detect = functools.partial(m, score_threshold=score_threshold, text=text)
        dets = each_result(image, m, batch_size, lambda r, k: finish(at(r, k)), call=detect)
        return maps.result(), convert.to_json(dets)


POSE_STYLE = {
    "style": (
        ["openpose", "skeleton"],
        {
            "default": "openpose",
            "tooltip": "openpose: the picture a pose ControlNet needs (OpenPose colours and joints; with whole-body"
            " models also hands and face). skeleton: the model's own keypoints and limbs, line_width wide. Models"
            " without the 17 COCO body points (animals, hands or faces only) always draw the skeleton.",
        },
    )
}
_WIDTH_TIP = (
    "Limb width in pixels of the skeleton style (openpose has fixed widths; the lines of face meshes a quarter)."
)
_STYLE = {
    "style": (
        [*POSE_STYLE["style"][0], "overlay"],
        {
            "default": "openpose",
            "tooltip": POSE_STYLE["style"][1]["tooltip"] + " overlay: the skeleton drawn over the image.",
        },
    )
}


def pose_boxes(detections: str, i: int, m: PoseModel, size: tuple[int, int]) -> list[list[float]] | None:
    """The boxes of image `i` for a pose model's call: the detections, else the whole image (`None`: it finds them)."""
    if not m.needs_boxes:
        return None
    found = convert.subject_boxes(detections, i, m.variant.output_info["label_set"])
    if found is None and not getattr(m, "boxes_optional", False):
        return [[0.0, 0.0, float(size[1]), float(size[0])]]
    return found


class Pose(_Node):
    """Human (or animal) keypoints, drawn on black (`style` openpose: the pose ControlNet input) and as JSON."""

    DESCRIPTION = (
        "Keypoints as a pose image (style openpose: the pose ControlNet input) and as JSON. Top-down models use the"
        " boxes of a Detect node (people; animals for AP-10K models)."
    )
    RETURN_TYPES = ("IMAGE", "STRING")
    RETURN_NAMES = ("preview", "keypoints")
    TASK = "pose"
    DEFAULT = "vitpose-plus-small"

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:  # noqa: N802 - ComfyUI's name
        """ComfyUI inputs."""
        tip = (
            "Top-down models: the 'detections' output of a Detect node (person boxes; animal boxes for AP-10K models;"
            " any boxes if none is one). For face points: the 'keypoints' output of a Pose node with a face detector"
            " (yunet, retinaface). Empty: the whole image; the GNM landmark models look for one face themselves."
        )
        return {
            "required": {
                "image": ("IMAGE",),
                **common(cls),
                "keypoint_threshold": ("FLOAT", {"default": 0.3, "min": 0.0, "max": 1.0, "step": 0.01}),
                "line_width": ("INT", {"default": 4, "min": 1, "max": 64, "tooltip": _WIDTH_TIP}),
            },
            "optional": {"detections": ("STRING", {"forceInput": True, "tooltip": tip}), **BATCH, **_STYLE},
        }

    def run(  # noqa: PLR0913 - one argument per input
        self,
        *,
        image: torch.Tensor,
        model: str,
        backend: str,
        dtype: str,
        keypoint_threshold: float,
        line_width: int,
        detections: str = "",
        batch_size: int = 1,
        style: str = "openpose",
    ) -> tuple[torch.Tensor, str]:
        """Estimate the people of every image (`batch_size` images per model call)."""
        m = load(model, backend, dtype)
        n, h, w = image.shape[0], image.shape[1], image.shape[2]
        maps = convert.Batch(n, _out_device())

        def boxes(i: int) -> Any:  # noqa: ANN401 - box rows or None
            return pose_boxes(detections, i, cast("PoseModel", m), (h, w))

        def finish(r: Any, x: torch.Tensor) -> list[dict[str, Any]]:  # noqa: ANN401 - a pose result
            drawn = convert.draw_pose(
                r.keypoints,
                r.keypoint_scores,
                r.skeleton,
                (h, w),
                threshold=keypoint_threshold,
                width=line_width,
                style=style,
                names=r.keypoint_names,
                image=x if style == "overlay" else None,
            )
            maps.add(drawn)
            return r.to_list()

        if batch_size <= 1:

            def one(i: int) -> list[dict[str, Any]]:
                x = convert.frame(image, i, m.device)
                return finish(m(x, boxes=boxes(i)), x)

            people = each(n, one)
        else:
            starts = range(0, n, batch_size)

            def chunk(j: int) -> list[list[dict[str, Any]]]:
                idx = range(starts[j], min(n, starts[j] + batch_size))
                per = [boxes(i) for i in idx]
                x = convert.frames(image, idx.start, idx.stop, m.device)
                rs = m(x, boxes=None if per[0] is None else per)
                return [finish(r, x[k]) for k, r in enumerate(rs)]

            people = [o for c in each(len(starts), chunk) for o in c]
        return maps.result(), convert.to_json(people)


def _scene_cut(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Whether the frames `[..., 3, H, W]` show two scenes (`[..., 1, 1, 1]` bool), judged on 32 x 32 copies.

    Practical-RIFE takes a low SSIM alone, which fast motion has too; here the colours (histograms of 16 levels) must
    differ as well. On DAVIS 2017 (90 clips) that finds 98 % of the cuts between two clips and none within a clip.
    No scalar is read, so the GPU does not wait.
    """
    x, y = (F.adaptive_avg_pool2d(t.reshape(-1, *t.shape[-3:]).float(), 32) for t in (a, b))
    k = torch.exp(-((torch.arange(11, device=x.device) - 5.0) ** 2) / (2 * 1.5**2))
    k = torch.outer(k, k).expand(3, 1, 11, 11) / k.sum() ** 2

    def mean(t: torch.Tensor) -> torch.Tensor:
        return F.conv2d(F.pad(t, (5, 5, 5, 5), mode="replicate"), k, groups=3)

    mx, my = mean(x), mean(y)
    cov, var = mean(x * y) - mx * my, mean(x * x) - mx * mx + mean(y * y) - my * my
    ssim = (2 * mx * my + 0.01**2) * (2 * cov + 0.03**2) / ((mx * mx + my * my + 0.01**2) * (var + 0.03**2))
    levels = (F.one_hot((t.flatten(2) * 16).long().clamp(0, 15), 16).float().mean(2) for t in (x, y))
    shared = torch.minimum(*levels).sum(2).mean(1)
    return ((ssim.mean((1, 2, 3)) < 0.3) & (shared < 0.8)).reshape(*a.shape[:-3], 1, 1, 1)  # noqa: PLR2004


class Interpolate(_Node):
    """Frame interpolation (RIFE): `multiplier - 1` new frames between each pair of input frames."""

    DESCRIPTION = (
        "Frame interpolation: inserts multiplier - 1 frames between consecutive frames of the batch."
        " At a scene cut the last frame before it is repeated."
    )
    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("frames",)
    TAKES = frozenset({"image1", "image2"})
    TASK = "interpolation"
    DEFAULT = "rife-4.26"

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:  # noqa: N802 - ComfyUI's name
        """ComfyUI inputs."""
        return {
            "required": {
                "frames": ("IMAGE",),
                **common(cls),
                "multiplier": ("INT", {"default": 2, "min": 2, "max": 16}),
            },
            "optional": {
                **PAIR_BATCH,
                "reuse_features": (
                    "BOOLEAN",
                    {
                        "default": True,
                        "tooltip": "Share work above 2x. Disable to reduce peak memory.",
                    },
                ),
            },
        }

    def run(  # noqa: PLR0913 - the node's inputs
        self,
        *,
        frames: torch.Tensor,
        model: str,
        backend: str,
        dtype: str,
        multiplier: int,
        batch_size: int = 8,
        reuse_features: bool = True,
    ) -> tuple[torch.Tensor]:
        """Interpolate between every pair of consecutive frames (`batch_size` pairs per model call)."""
        n = frames.shape[0]
        if n < 2:  # noqa: PLR2004 - a pair: nothing to interpolate (and no model to load); RGB as every other path
            rgb = convert.frames(frames, 0, n, torch.device("cpu")).permute(0, 2, 3, 1)
            return (rgb.clamp(0, 1).to(_out_device()).contiguous(),)
        m = load(model, backend, dtype)
        times = tuple(k / multiplier for k in range(1, multiplier))
        many = getattr(m, "interpolate_many", None) if reuse_features and len(times) > 1 else None
        out_device = _out_device()
        out = convert.Batch((n - 1) * multiplier + 1, out_device)
        # the input frames are taken from the input where the output goes, not downloaded back from the model's device
        given = (convert.frame(frames, i, out_device) for i in range(n))

        def add(mids: Iterable[torch.Tensor]) -> None:
            for f in itertools.chain([next(given)], mids):
                out.add(f)

        def intermediate(a: torch.Tensor, b: torch.Tensor) -> Iterable[torch.Tensor]:
            cut = _scene_cut(a, b)
            new = many(a, b, timesteps=times) if many is not None else (m(a, b, timestep=t) for t in times)
            return (torch.where(cut, a, r.frame) for r in new)

        if batch_size > 1:

            def pairs_of(a: torch.Tensor, b: torch.Tensor) -> list[None]:
                mids = list(intermediate(a, b))
                for i in range(len(a)):
                    add(t[i] for t in mids)
                return []

            each_pairs(frames, m, batch_size, pairs_of)
        else:
            last: list[torch.Tensor] = []  # the previous pair's second frame: each frame is uploaded once

            def one(i: int) -> None:
                a = last.pop() if last else convert.frame(frames, i, m.device)
                b = convert.frame(frames, i + 1, m.device)
                last.append(b)
                add(intermediate(a, b))

            each(n - 1, one)
        add([])
        return (out.result(),)


class Classify(_Node):
    """Image classification: the top classes as text."""

    DESCRIPTION = "Top-k classes per image as 'name: probability' lines (images separated by a blank line)."
    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("classes",)
    TASK = "classification"
    DEFAULT = "convnext_tiny.fb_in22k_ft_in1k"

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:  # noqa: N802 - ComfyUI's name
        """ComfyUI inputs."""
        return {
            "required": {
                "image": ("IMAGE",),
                **common(cls),
                "top_k": ("INT", {"default": 5, "min": 1, "max": 100}),
            },
            "optional": BATCH,
        }

    def run(  # noqa: PLR0913 - one argument per input
        self, *, image: torch.Tensor, model: str, backend: str, dtype: str, top_k: int, batch_size: int = 1
    ) -> tuple[str]:
        """Classify every image."""
        m = load(model, backend, dtype)

        def one(r: Any, k: int | None) -> str:  # noqa: ANN401 - a classification result
            return "\n".join(f"{name}: {p:.4f}" for name, p in at(r.top(top_k), k))

        # read on the host after the loop: a read per image would wait for it before the next one is queued
        return ("\n\n".join(one(r, k) for r, k in each_result(image, m, batch_size, lambda r, k: (r, k))),)


_WD_GENERAL, _WD_CHARACTERS = 4, 8110  # WD v3 label set: ratings, then general tags, then characters (card)


def wd_tags(probs: torch.Tensor, names: tuple[str, ...], general: float, character: float) -> str:
    """WD tagger probabilities -> the general and character tags at or above their thresholds, most likely first."""
    thr = torch.full_like(probs, float("inf"))
    thr[_WD_GENERAL:_WD_CHARACTERS], thr[_WD_CHARACTERS:] = general, character
    idx = (probs >= thr).nonzero().flatten()
    return ", ".join(names[j] for j in idx[probs[idx].argsort(descending=True)].tolist())


class Tag(_Node):
    """Danbooru tags of the WD v3 taggers as prompt text."""

    DESCRIPTION = (
        "Danbooru tags (WD v3 taggers): characters and general tags at or above their thresholds, most likely first,"
        " comma-separated (one line per image). Ratings are not included."
    )
    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("tags",)
    TASK = "classification"
    DEFAULT = "wd-eva02-large-tagger-v3"

    @classmethod
    def lists(cls, mid: str) -> bool:
        """Multi-label (sigmoid) taggers."""
        return fastforks.model_card(mid).output_info.get("probs") == "sigmoid"

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:  # noqa: N802 - ComfyUI's name
        """ComfyUI inputs."""
        thr = {"min": 0.0, "max": 1.0, "step": 0.01}
        return {
            "required": {
                "image": ("IMAGE",),
                **common(cls),
                "general_threshold": ("FLOAT", {"default": 0.35, **thr}),
                "character_threshold": ("FLOAT", {"default": 0.75, **thr}),
            },
            "optional": BATCH,
        }

    def run(  # noqa: PLR0913 - one argument per input
        self,
        *,
        image: torch.Tensor,
        model: str,
        backend: str,
        dtype: str,
        general_threshold: float,
        character_threshold: float,
        batch_size: int = 1,
    ) -> tuple[str]:
        """Tag every image."""
        m = load(model, backend, dtype)
        names = cast("tuple[str, ...]", m.class_names)  # ty: ignore[unresolved-attribute]

        probs = torch.stack(each_result(image, m, batch_size, lambda r, k: at(r.probs, k))).float().cpu()  # read once
        return ("\n".join(wd_tags(p, names, general_threshold, character_threshold) for p in probs),)


class NsfwCheck(_Node):
    """Normal / nsfw classification (Falconsai NSFW ViT, Freepik's EVA-02 with four levels)."""

    DESCRIPTION = (
        "The class per image (normal / nsfw, or neutral / low / medium / high; one line each) and the highest nsfw "
        "probability of the batch (medium and high count as nsfw)."
    )
    RETURN_TYPES = ("STRING", "FLOAT")
    RETURN_NAMES = ("label", "nsfw_score")
    TASK = "classification"
    DEFAULT = "falconsai-nsfw-vit"

    @classmethod
    def lists(cls, mid: str) -> bool:
        """Normal / nsfw classifiers."""
        return fastforks.model_card(mid).output_info.get("label_set") in {"nsfw-2", "nsfw-4"}

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:  # noqa: N802 - ComfyUI's name
        """ComfyUI inputs."""
        return {"required": {"image": ("IMAGE",), **common(cls)}, "optional": BATCH}

    def run(
        self, *, image: torch.Tensor, model: str, backend: str, dtype: str, batch_size: int = 1
    ) -> tuple[str, float]:
        """Classify every image."""
        m = load(model, backend, dtype)
        names = cast("tuple[str, ...]", m.class_names)  # ty: ignore[unresolved-attribute]
        probs = torch.stack(each_result(image, m, batch_size, lambda r, k: at(r.probs, k))).float().cpu()  # read once
        labels = "\n".join(names[int(p.argmax())] for p in probs)
        explicit = [i for i, name in enumerate(names) if name in {"nsfw", "medium", "high"}]
        return labels, float(probs[:, explicit].sum(-1).max())


_PX = "in pixels of the first frame"


def _prompt_inputs() -> dict[str, Any]:
    return {
        "positive_points": ("STRING", {"default": "", "tooltip": f"'x,y; x,y' foreground points {_PX}"}),
        "negative_points": ("STRING", {"default": "", "tooltip": f"'x,y; x,y' background points {_PX}"}),
        "box": ("STRING", {"default": "", "tooltip": f"'x0,y0,x1,y1' {_PX}"}),
    }


class SemanticSegment(_Node):
    """Semantic segmentation: a class colour map, a mask of chosen classes and the classes present."""

    DESCRIPTION = (
        "Class per pixel: colour map (one colour per class), mask of the listed classes, classes present, and one mask"
        " per listed class (image-major: image 0's classes, then image 1's)."
    )
    RETURN_TYPES = ("IMAGE", "MASK", "STRING", "MASK")
    RETURN_NAMES = ("colour_map", "mask", "classes_found", "class_masks")
    TASK = "segmentation"
    DEFAULT = "segnext-mscan-t-ade20k"
    LABEL_SETS: ClassVar[frozenset[str]] = frozenset()  # the label sets of the listed models; empty: all

    @classmethod
    def lists(cls, mid: str) -> bool:
        """Whether the node lists this segmentation id."""
        return not cls.LABEL_SETS or fastforks.model_card(mid).output_info.get("label_set") in cls.LABEL_SETS

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:  # noqa: N802 - ComfyUI's name
        """ComfyUI inputs."""
        tip = "Comma-separated class names for the mask (e.g. 'sky, tree'); empty: an empty mask."
        return {
            "required": {
                "image": ("IMAGE",),
                **common(cls),
                "classes": ("STRING", {"default": "", "tooltip": tip}),
            },
            "optional": BATCH,
        }

    def run(  # noqa: PLR0913 - one argument per input
        self, *, image: torch.Tensor, model: str, backend: str, dtype: str, classes: str, batch_size: int = 1
    ) -> tuple[torch.Tensor, torch.Tensor, str, torch.Tensor]:
        """Segment every image."""
        m = load(model, backend, dtype)
        names = cast("tuple[str, ...]", m.class_names)  # ty: ignore[unresolved-attribute]
        ids = convert.class_ids(classes, names)
        wanted = torch.tensor(ids, dtype=torch.long, device=m.device)  # on the device once, not uploaded per image
        colours = convert.palette(len(names)).to(m.device)
        n, device = image.shape[0], _out_device()
        maps, masks, each_class = (convert.Batch(k, device) for k in (n, n, n * max(1, len(ids))))

        def one(r: Any, k: int | None) -> torch.Tensor:  # noqa: ANN401 - a segmentation result
            lab = at(r.labels, k)
            mask = torch.isin(lab, wanted.to(lab.device))
            maps.add(convert.labels_image(lab, colours))
            masks.add(mask)
            for c in [lab == c for c in ids] or [mask]:
                each_class.add(c)
            return convert.class_presence(lab, len(names))  # read once for the batch: no host sync per image

        present = torch.stack(each_result(image, m, batch_size, one)).cpu()
        found = "\n".join(convert.present_names(present, names))
        return maps.result(), masks.result(), found, each_class.result()


class Parse(SemanticSegment):
    """Clothes / face parsing (SegFormer b2 clothes, b5 face parsing): masks per body or face part."""

    DESCRIPTION = "Clothes / face parsing (SegFormer b2 clothes, b5 face parsing). " + SemanticSegment.DESCRIPTION
    DEFAULT = "segformer-b2-clothes"
    LABEL_SETS = frozenset({"atr-18", "celebamask-hq-19"})


_STEREO_CLIP = 0.01  # Stereo output: quantiles 0.01 / 0.99 map to black / white (occlusion borders, mismatches)


class Stereo(_Node):
    """Stereo matching: disparity of the left image from a rectified left / right pair."""

    DESCRIPTION = (
        "Disparity of rectified left / right pairs, scaled to 0-1 per image from its 1st to 99th percentile (near ="
        " white, as Depth; the outer 1 % saturate, so a few outlier pixels do not darken the map)."
    )
    RETURN_TYPES = ("IMAGE", "IMAGE")
    RETURN_NAMES = ("image", "raw")
    OUTPUT_TOOLTIPS = (
        _PREVIEW_TIP,
        _RAW_TIP + " Here the disparity in pixels, or the depth in the calibration's unit (0 = unknown).",
    )
    TAKES = frozenset({"left", "right"})
    TASK = "stereo"
    DEFAULT = "raft-stereo-middlebury"

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:  # noqa: N802 - ComfyUI's name
        """ComfyUI inputs."""
        return {
            "required": {"left": ("IMAGE",), "right": ("IMAGE",), **common(cls)},
            "optional": {
                "batch_size": (
                    BATCH["batch_size"][0],
                    {
                        **BATCH["batch_size"][1],
                        "tooltip": f"{_BATCH_TIP} Ignored with a calibration (one pair a call).",
                    },
                ),
                "calibration": (
                    "STRING",
                    {
                        "default": "",
                        "tooltip": "Calibration file of the rig (YAML / JSON / OpenCV / KITTI / Middlebury): the pair "
                        "may then be unrectified and the output can be metric depth. Empty = rectified pair.",
                    },
                ),
                "output": (
                    ["disparity", "depth"],
                    {
                        "default": "disparity",
                        "tooltip": "depth needs a calibration; both are shown as a 0-1 preview of the inverse depth.",
                    },
                ),
            },
        }

    def run(  # noqa: PLR0913 - the node's inputs
        self,
        *,
        left: torch.Tensor,
        right: torch.Tensor,
        model: str,
        backend: str,
        dtype: str,
        batch_size: int = 1,
        calibration: str = "",
        output: str = "disparity",
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Match every left / right pair, `batch_size` pairs per model call."""
        if left.shape[0] != right.shape[0]:
            msg = f"left has {left.shape[0]} images but right has {right.shape[0]}: a stereo pair needs one of each"
            raise ValueError(msg)
        if left.shape[1:3] != right.shape[1:3]:
            msg = (
                f"left is {left.shape[2]}x{left.shape[1]} but right is {right.shape[2]}x{right.shape[1]} pixels: "
                "a rectified pair has one size (resize or crop one with an Upscale Image / Image Crop node)"
            )
            raise ValueError(msg)
        rig = None
        if calibration.strip():
            rig = str(convert.resolve_path(calibration, "calibration"))
        elif output == "depth":
            msg = "output depth needs a calibration file (the baseline and focal length give the scale)"
            raise ValueError(msg)
        m = load(model, backend, dtype)
        n, step = left.shape[0], 1 if rig else max(1, batch_size)
        starts = range(0, n, step)
        maps, raw = convert.Batch(n, _out_device()), convert.Batch(n, _out_device(), clamp=False)

        def chunk(j: int) -> None:
            a, b = starts[j], min(n, starts[j] + step)
            if step == 1:
                r = m(
                    convert.frame(left, a, m.device), convert.frame(right, a, m.device), **({"rig": rig} if rig else {})
                )
                if output == "depth":  # metric depth, shown as inverse depth (near = white); NaN = unknown = far
                    z = torch.as_tensor(r.depth()).float()
                    inverse = [torch.nan_to_num(1.0 / z, nan=0.0, posinf=0.0)]
                    raw.add(torch.nan_to_num(z, nan=0.0, posinf=0.0))
                else:
                    inverse = [r.disparity]  # disparity is an inverse depth
            else:
                inverse = m(convert.frames(left, a, b, m.device), convert.frames(right, a, b, m.device)).disparity
            for d in inverse:
                maps.add(convert.depth_image(None, d, clip=_STEREO_CLIP))
                if output != "depth":
                    raw.add(torch.as_tensor(d))

        each(len(starts), chunk)
        return maps.result(), convert.gray_image(raw.result())


class Flow(_Node):
    """Optical flow between consecutive frames: colour-wheel images and the raw flow (for Warp)."""

    DESCRIPTION = "Flow from each frame to the next (B - 1 results): colour-wheel image and raw flow in pixels."
    RETURN_TYPES = ("IMAGE", "FASTFORKS_FLOW")
    RETURN_NAMES = ("preview", "flow")
    TAKES = frozenset({"image1", "image2"})
    TASK = "flow"
    DEFAULT = "sea-raft-s"

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:  # noqa: N802 - ComfyUI's name
        """ComfyUI inputs."""
        return {"required": {"frames": ("IMAGE",), **common(cls)}, "optional": PAIR_BATCH}

    def run(
        self, *, frames: torch.Tensor, model: str, backend: str, dtype: str, batch_size: int = 8
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Flow of every pair of consecutive frames (`batch_size` pairs per model call)."""
        if frames.shape[0] < 2:  # noqa: PLR2004 - a pair
            msg = "Flow needs a batch of at least 2 frames"
            raise ValueError(msg)
        m = load(model, backend, dtype)
        n, device = frames.shape[0] - 1, _out_device()
        shown, flows = convert.Batch(n, device), convert.Batch(n, device, clamp=False)

        def add(flow: Iterable[torch.Tensor]) -> list[None]:
            for f in flow:
                shown.add(convert.flow_image(f))
                flows.add(f)
            return []

        if batch_size > 1:
            each_pairs(frames, m, batch_size, lambda a, b: add(m(a, b).flow))
        else:
            last: list[torch.Tensor] = []  # frame i + 1 of the previous pair: each frame is uploaded once

            def pair(i: int) -> None:
                a = last.pop() if last else convert.frame(frames, i, m.device)
                b = convert.frame(frames, i + 1, m.device)
                last.append(b)
                add([m(a, b).flow])

            each(n, pair)
        return shown.result(), flows.result()


class Warp(_Node):
    """Backward warp with a flow: each image sampled where the flow points (frame t + 1 -> frame t)."""

    DESCRIPTION = "Warps image i by flow i: frames[1:] with the Flow output reproduce frames[:-1] (black outside)."
    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("image",)
    NO_MODEL = "it applies a flow field"

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:  # noqa: N802 - ComfyUI's name
        """ComfyUI inputs."""
        return {"required": {"image": ("IMAGE",), "flow": ("FASTFORKS_FLOW",)}}

    def run(self, *, image: torch.Tensor, flow: torch.Tensor) -> tuple[torch.Tensor]:
        """Warp the first len(flow) images."""
        n = flow.shape[0]
        if image.shape[0] < n or image.shape[1:3] != flow.shape[1:3]:
            msg = f"need at least {n} images of the flow size {tuple(flow.shape[1:3])}, got {tuple(image.shape)}"
            raise ValueError(msg)
        return (convert.warp(image[:n], flow).to(_out_device()),)


class _Frames(collections.abc.Sequence[torch.Tensor]):  # a list of frames to the pipelines
    """The frames of an IMAGE batch, each a `[3, H, W]` view when the model asks for it (it moves it to its device).

    `m.video` and the video pipelines read them one at a time: one frame on the GPU instead of the whole clip, and
    ComfyUI's progress bar and cancel between frames.
    """

    def __init__(self, frames: torch.Tensor, passes: int = 1) -> None:
        """`frames` `[T, H, W, C]` (ComfyUI IMAGE); `passes`: how often the pipeline reads each frame (the bar)."""
        import comfy.utils  # noqa: PLC0415 - ComfyUI only

        self.frames = frames
        self.bar = comfy.utils.ProgressBar(frames.shape[0] * passes)

    def __len__(self) -> int:
        """The frame count."""
        return self.frames.shape[0]

    def __getitem__(self, t: int) -> torch.Tensor:  # ty: ignore[invalid-method-override] - frames by index only
        """Frame `t`; raises ComfyUI's interrupt once the user cancels."""
        _mm().throw_exception_if_processing_interrupted()
        x = self.frames[t, ..., :3].permute(2, 0, 1)
        self.bar.update(1)
        return x


class VideoMatte(_Node):
    """Video matting (MatAnyone): the object masked on the first frame, as alpha through the clip."""

    DESCRIPTION = (
        "Alpha of one object over a frame batch, from its mask on the first frame (e.g. from Segment or Remove"
        " background): the frames with alpha (RGBA) and the alpha as a mask batch. Every nonzero mask pixel is the"
        " object; a mask batch uses its first mask."
    )
    RETURN_TYPES = ("IMAGE", "MASK")
    RETURN_NAMES = ("rgba", "alpha")
    TAKES = _IMAGE | {"mask"}
    TASK = "matting"
    DEFAULT = "matanyone"

    @classmethod
    def lists(cls, mid: str) -> bool:
        """The matting models that require a mask (video matting from a first-frame mask)."""
        return _inputs.of(mid).get("mask") == "required" and cls.runs(mid)

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:  # noqa: N802 - ComfyUI's name
        """ComfyUI inputs."""
        tip = "The object on the first frame (nonzero = the object)."
        return {"required": {"frames": ("IMAGE",), "mask": ("MASK", {"tooltip": tip}), **common(cls)}}

    def run(
        self, *, frames: torch.Tensor, mask: torch.Tensor, model: str, backend: str, dtype: str
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Run the model through the frames as one video."""
        m = cast("MattingModel", load(model, backend, dtype))
        alpha = m.video(
            cast("Sequence[torch.Tensor]", _Frames(frames)), mask=convert.from_mask(mask, 0, m.device)
        ).alpha
        alpha = alpha.to(_out_device(), torch.float32).clamp(0, 1)
        with node_errors():
            return convert.cut_out(frames, alpha, torch.device(m.device)), alpha


_VIDEO_SEGMENT = frozenset({"edgetam", "sam2", "sam3"})  # the families whose models have `video`


class VideoSegment(_Node):
    """Video object segmentation (SAM 2, SAM 3, EdgeTAM, SAMURAI): one object prompted on the first frame, tracked."""

    DESCRIPTION = "Mask of one object over a frame batch, prompted by points / box on the first frame."
    RETURN_TYPES = ("MASK",)
    RETURN_NAMES = ("mask",)
    PROMPTS = frozenset({"points", "boxes"})
    TASK = "promptable_segmentation"
    DEFAULT = "sam2.1-hiera-small"

    @classmethod
    def lists(cls, mid: str) -> bool:
        """The models that track through a video."""
        return fastforks.model_card(mid).family in _VIDEO_SEGMENT

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:  # noqa: N802 - ComfyUI's name
        """ComfyUI inputs."""
        tip = "SAMURAI (SAM 2 models): motion-aware memory, steadier on fast motion and occlusions; best with a box."
        return {
            "required": {
                "frames": ("IMAGE",),
                **common(cls),
                **_prompt_inputs(),
                "samurai": ("BOOLEAN", {"default": False, "tooltip": tip}),
            }
        }

    def run(  # noqa: PLR0913 - one argument per input
        self,
        *,
        frames: torch.Tensor,
        model: str,
        backend: str,
        dtype: str,
        positive_points: str,
        negative_points: str,
        box: str,
        samurai: bool,
    ) -> tuple[torch.Tensor]:
        """Track the prompted object through the frames."""
        pos = convert.points(positive_points, "positive_points")
        neg = convert.points(negative_points, "negative_points")
        bx = convert.box(box)
        kwargs: dict[str, Any] = {}
        if pos or neg:
            kwargs |= {"input_points": pos + neg, "input_labels": [1] * len(pos) + [0] * len(neg)}
        if bx is not None:
            kwargs["input_boxes"] = bx
        if not kwargs:
            msg = "give positive_points, negative_points or box (on the first frame)"
            raise ValueError(msg)
        if samurai and "samurai" not in fastforks.model_card(model_id(model)).options:
            msg = f"samurai works with the SAM 2 models, not {model_id(model)}: switch it off"
            raise ValueError(msg)
        m = load(model, backend, dtype, {"samurai": True} if samurai else None)
        with node_errors():
            masks = m.video(_Frames(frames), **kwargs).masks  # ty: ignore[unresolved-attribute]
        return (convert.to_mask(list(masks), _out_device()),)


class PointTrack(_Node):
    """Point tracking: points of the first frame followed through the frames, drawn on them and as JSON."""

    DESCRIPTION = "Tracks of a point grid (or given points) of the first frame, drawn on the frames and as JSON."
    RETURN_TYPES = ("IMAGE", "STRING")
    RETURN_NAMES = ("preview", "tracks")
    TAKES = frozenset({"video", "queries"})
    TASK = "tracking"
    DEFAULT = "tapir"

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:  # noqa: N802 - ComfyUI's name
        """ComfyUI inputs."""
        return {
            "required": {
                "frames": ("IMAGE",),
                **common(cls),
                "grid_size": ("INT", {"default": 10, "min": 1, "max": 64, "tooltip": "n x n points if no points"}),
                "points": ("STRING", {"default": "", "tooltip": f"'x,y; x,y' points to track {_PX}"}),
                "trail": ("INT", {"default": 8, "min": 0, "max": 1000, "tooltip": "frames of track drawn per point"}),
                "line_width": ("INT", {"default": 2, "min": 1, "max": 32}),
            }
        }

    def run(  # noqa: PLR0913 - one argument per input
        self,
        *,
        frames: torch.Tensor,
        model: str,
        backend: str,
        dtype: str,
        grid_size: int,
        points: str,
        trail: int,
        line_width: int,
    ) -> tuple[torch.Tensor, str]:
        """Track the points through the frames."""
        m = load(model, backend, dtype)
        pts = convert.points(points, "points") or convert.grid_points(grid_size, (frames.shape[1], frames.shape[2]))
        queries = torch.tensor([[0.0, x, y] for x, y in pts])
        _mm().throw_exception_if_processing_interrupted()
        video = frames[..., :3].permute(0, 3, 1, 2)  # on the host: the library moves each frame as the model reads it
        with node_errors():
            r = m(video, queries)
        tracks = r.tracks.float().cpu()
        visible = r.visible.cpu() if r.visibility is not None else torch.ones(tracks.shape[:2], dtype=torch.bool)
        drawn = convert.Batch(frames.shape[0], _out_device())
        each(
            frames.shape[0],
            lambda t: drawn.add(
                convert.draw_tracks(
                    convert.frame(frames, t, torch.device("cpu")), tracks, visible, t, trail=trail, width=line_width
                )
            ),
        )
        return drawn.result(), convert.to_json({"tracks": tracks, "visible": visible})


FACE_DETECTOR = "retinaface-resnet50"  # the detector of the GFPGAN / CodeFormer scripts


def _face(mid: str) -> bool:
    return (
        fastforks.model_card(mid).family in faces_in_photo.FAMILIES
    )  # aligned face crops only: the FaceRestore node, not Upscale


class Upscale(_Node):
    """Super-resolution / restoration (Real-ESRGAN, SPAN, SwinIR, HAT, DAT, ...), tiled for large images."""

    DESCRIPTION = (
        "Upscaled / restored image. Models: fastforks ids (Real-ESRGAN, SPAN, SwinIR, HAT, DAT, ...), or files of"
        " models/upscale_models (file: ...) whose architecture fastforks reads (fastforks.restoration.load(path):"
        " ESRGAN / Real-ESRGAN, Compact, SPAN, SwinIR, HAT, DAT, ...); other files are not listed. Keep tiling on for"
        " HAT and DAT: one pass runs out of memory at 2048 x 1024 on 16 GB."
    )
    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("image",)
    TASK = "restoration"
    DEFAULT = "realesrgan-x4plus"

    @classmethod
    def lists(cls, mid: str) -> bool:
        """Not the face models (FaceRestore) nor the inpainting ones (they need a mask)."""
        return not _face(mid) and cls.runs(mid)

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:  # noqa: N802 - ComfyUI's name
        """ComfyUI inputs."""
        inputs = common(cls)
        entries, opts = inputs["model"]  # and your own files of models/upscale_models (both packs)
        inputs["model"] = ([*entries, *upscale_files()], opts)
        tip = "Tile size in input pixels (overlap 32 px, as ComfyUI's upscaler): less memory. 0: one pass."
        return {
            "required": {
                "image": ("IMAGE",),
                **inputs,
                "tile": ("INT", {"default": 512, "min": 0, "max": 8192, "step": 8, "tooltip": tip}),
            }
        }

    def run(self, *, image: torch.Tensor, model: str, backend: str, dtype: str, tile: int) -> tuple[torch.Tensor]:
        """Run the model on every image."""
        m = cast("restoration.RestorationModel", load(model, backend, dtype))
        maps = convert.Batch(image.shape[0], _out_device())
        each(image.shape[0], lambda i: maps.add(m(convert.frame(image, i, m.device), tile=tile or None).image))
        return (maps.result(),)


class Inpaint(_Node):
    """Inpainting (LaMa): the masked region of each image filled from its surroundings."""

    DESCRIPTION = (
        "The image with the masked region filled in (object removal). Every nonzero mask pixel is filled: grow or"
        " threshold a soft mask first. One mask applies to every image, else mask i to image i."
    )
    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("image",)
    TAKES = _IMAGE | {"mask"}
    TASK = "restoration"
    DEFAULT = "big-lama"

    @classmethod
    def lists(cls, mid: str) -> bool:
        """The restoration models that require a mask."""
        return _inputs.of(mid).get("mask") == "required" and cls.runs(mid)

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:  # noqa: N802 - ComfyUI's name
        """ComfyUI inputs."""
        return {"required": {"image": ("IMAGE",), "mask": ("MASK",), **common(cls)}}

    def run(
        self, *, image: torch.Tensor, mask: torch.Tensor, model: str, backend: str, dtype: str
    ) -> tuple[torch.Tensor]:
        """Run the model on every image with its mask."""
        m = cast("restoration.RestorationModel", load(model, backend, dtype))
        maps = convert.Batch(image.shape[0], _out_device())

        def fill(i: int) -> None:
            maps.add(m(convert.frame(image, i, m.device), mask=convert.from_mask(mask, i, m.device)).image)

        each(image.shape[0], fill)
        return (maps.result(),)


_FACES = ["auto", "paste_back", "aligned_crops"]
_OLD_FACES = {"detect and paste back": "paste_back", "aligned crops": "aligned_crops"}  # v0.3.0 entries
_FACES_TIP = (
    "paste_back: find the faces of a whole image (RetinaFace, the detector of the GFPGAN / CodeFormer"
    " scripts), restore each one as an aligned 512 x 512 crop and blend it back into the image."
    " aligned_crops: the image is already one aligned 512 x 512 face crop (FFHQ alignment)."
    " auto: aligned_crops for 512 x 512 images, else paste_back."
)
_FIDELITY_TIP = (
    "CodeFormer only (GFPGAN ignores it): 0 = the cleanest face from CodeFormer's codebook, 1 = closest to the input"
    " face (fewer invented details); 0.5 is CodeFormer's default. Changing it reloads the model."
)


class FaceRestore(_Node):
    """Face restoration (GFPGAN, CodeFormer): the faces of whole images (detected, aligned, pasted back) or crops."""

    DESCRIPTION = (
        "Face restoration: GFPGAN v1.4, or CodeFormer (fidelity 0.5; [non-commercial])."
        " Whole images: each face RetinaFace finds is aligned, restored and blended back."
        " 512 x 512 images are taken as aligned face crops (FFHQ alignment) unless faces says otherwise."
    )
    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("image",)
    TASK = "restoration"
    DEFAULT = "codeformer"
    COMMERCIAL_DEFAULT = "gfpgan-v1.4"

    @classmethod
    def lists(cls, mid: str) -> bool:
        """The aligned-face models."""
        return _face(mid)

    @classmethod
    def VALIDATE_INPUTS(  # noqa: N802 - ComfyUI's name
        cls, model: str | None = None, backend: str | None = None, faces: str | None = None
    ) -> bool | str:
        """`_Node`'s check, and `faces` as listed or as saved by v0.3.0 (`_OLD_FACES`; `run` maps it)."""
        if faces is not None and faces not in _FACES and faces not in _OLD_FACES:
            return f"faces must be one of {', '.join(_FACES)}, got {faces!r}"
        return super().VALIDATE_INPUTS(model, backend)

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:  # noqa: N802 - ComfyUI's name
        """ComfyUI inputs."""
        return {
            "required": {"image": ("IMAGE",), **common(cls)},
            "optional": {
                **BATCH,
                "faces": (_FACES, {"default": "auto", "tooltip": _FACES_TIP}),
                "fidelity": ("FLOAT", {"default": 0.5, "min": 0.0, "max": 1.0, "step": 0.05, "tooltip": _FIDELITY_TIP}),
            },
        }

    def run(  # noqa: PLR0913 - one argument per input
        self,
        *,
        image: torch.Tensor,
        model: str,
        backend: str,
        dtype: str,
        batch_size: int = 1,
        faces: str = "auto",
        fidelity: float = 0.5,
    ) -> tuple[torch.Tensor]:
        """Restore every face crop, or the faces of every image."""
        faces = _OLD_FACES.get(faces, faces)
        takes_fidelity = "fidelity" in fastforks.model_card(model_id(model)).options
        m = load(model, backend, dtype, {"fidelity": float(fidelity)} if takes_fidelity else None)
        maps = convert.Batch(image.shape[0], _out_device())
        if faces == "aligned_crops" or (faces == "auto" and tuple(image.shape[1:3]) == (512, 512)):
            each_result(image, m, batch_size, lambda r, k: maps.add(at(r.image, k)))
            return (maps.result(),)
        detector = load(FACE_DETECTOR, backend, "auto")

        def restore(i: int) -> None:
            maps.add(faces_in_photo.restored(convert.frame(image, i, m.device), m, detector))

        each(image.shape[0], restore)
        return (maps.result(),)


# (key, node, display name): ComfyUI's class name is `Fastforks<key>` in both packs (a workflow loads in either; with
# both installed only the fastforks pack registers them, see integrations/comfyui-commercial); `{pack}` is "fastforks"
# or "fastforks, commercial".
_BASE_NODES: tuple[tuple[str, type[_Node], str], ...] = (
    ("Depth", Depth, "Depth ({pack})"),
    ("VideoDepth", VideoDepth, "Video depth ({pack})"),
    ("Normals", Normals, "Normals ({pack})"),
    ("Edges", Edges, "Line art / edges ({pack})"),
    ("RemoveBackground", RemoveBackground, "Remove background ({pack})"),
    ("Segment", Segment, "Segment (SAM, {pack})"),
    ("SegmentLike", SegmentLike, "Segment like a reference (INSID3, {pack})"),
    ("Detect", Detect, "Detect objects ({pack})"),
    ("Pose", Pose, "Pose ({pack})"),
    ("Interpolate", Interpolate, "Interpolate frames ({pack})"),
    ("Classify", Classify, "Classify ({pack})"),
    ("Tag", Tag, "Tag (WD tagger, {pack})"),
    ("NsfwCheck", NsfwCheck, "NSFW check ({pack})"),
    ("SemanticSegment", SemanticSegment, "Semantic segmentation ({pack})"),
    ("Parse", Parse, "Parse clothes / face ({pack})"),
    ("Stereo", Stereo, "Stereo disparity ({pack})"),
    ("Flow", Flow, "Optical flow ({pack})"),
    ("Warp", Warp, "Warp by flow ({pack})"),
    ("VideoSegment", VideoSegment, "Video segment (SAM 2 / SAM 3 / EdgeTAM, {pack})"),
    ("VideoMatte", VideoMatte, "Video matte (MatAnyone, {pack})"),
    ("PointTrack", PointTrack, "Track points ({pack})"),
    ("Upscale", Upscale, "Upscale / restore ({pack})"),
    ("Inpaint", Inpaint, "Inpaint / remove objects (LaMa, {pack})"),
    ("FaceRestore", FaceRestore, "Restore faces (GFPGAN / CodeFormer, {pack})"),
)

# One module per further task group; each imports what it needs from this module (all defined above) and exports
# `NODES` in the shape of `_BASE_NODES`. Listed here so `_NODES` is complete before `mappings()` runs.
from . import nodes_geometry, nodes_pipelines, nodes_sfm, nodes_vision, nodes_volume  # noqa: E402 - after the names above, which the group modules import

# isort: split
from . import nodes_scene  # noqa: E402 - as above

# isort: split
from . import nodes_video  # noqa: E402 - as above

# isort: split
from . import nodes_effects  # noqa: E402 - as above

# isort: split
from . import nodes_scan  # noqa: E402 - as above

# isort: split
from . import nodes_photo  # noqa: E402 - as above

# isort: split
from . import nodes_gsprep  # noqa: E402 - as above

_NODES: tuple[tuple[str, type[_Node], str], ...] = (
    *_BASE_NODES,
    *nodes_vision.NODES,
    *nodes_geometry.NODES,
    *nodes_sfm.NODES,
    *nodes_volume.NODES,
    *nodes_pipelines.NODES,
    *nodes_scene.NODES,
    *nodes_video.NODES,
    *nodes_effects.NODES,
    *nodes_scan.NODES,
    *nodes_photo.NODES,
    *nodes_gsprep.NODES,
)

from . import nodes_locate  # noqa: E402 - as above (imports nodes_pipelines and nodes_sfm)

_NODES = (*_NODES, *nodes_locate.NODES)


@functools.cache
def _pack_class(node: type[_Node], *, commercial_only: bool) -> type[_Node]:
    """The node as a pack registers it.

    fastforks-commercial's lists only commercial models; the fastforks pack's says in its description that some of its
    models are non-commercial (if it lists one).
    """
    attrs: dict[str, Any] = {"__doc__": node.__doc__, "__module__": __name__}
    if commercial_only:
        attrs["COMMERCIAL_ONLY"] = True
    elif any(not commercial(m) for m in node._listed(commercial_only=False)):  # noqa: SLF001 - own class
        attrs["DESCRIPTION"] = f"{node.DESCRIPTION} {NC_NOTICE}"
    else:
        return node
    return type(node.__name__, (node,), attrs)


@functools.cache
def mappings(*, commercial_only: bool = False) -> tuple[dict[str, type[_Node]], dict[str, str]]:
    """ComfyUI's NODE_CLASS_MAPPINGS and NODE_DISPLAY_NAME_MAPPINGS of a pack (`commercial_only`: fastforks-commercial).

    A pack has the nodes that list at least one model there (and the nodes without a model, Warp, ...): in
    fastforks-commercial not Parse, whose models are all non-commercial. Model files of models/upscale_models are not
    counted (they are listed when ComfyUI asks).
    """
    classes: dict[str, type[_Node]] = {}
    names: dict[str, str] = {}
    for key, node, title in _NODES:
        if node.TASK is not None and next(node._listed(commercial_only=commercial_only), None) is None:  # noqa: SLF001
            continue
        classes[f"Fastforks{key}"] = _pack_class(node, commercial_only=commercial_only)
        names[f"Fastforks{key}"] = title.format(pack="fastforks, commercial" if commercial_only else "fastforks")
    _inputs.save()
    return classes, names


README_START = "<!-- models: generated by tools/gen_comfyui_readme.py from the registry, do not edit -->"
README_END = "<!-- end of models -->"


def readme_models(*, commercial_only: bool = False) -> str:
    """The README's list of a pack's nodes and the models each lists (by family), between `README_START` / `README_END`.

    From the installed cards, as the dropdowns: tools/gen_comfyui_readme.py writes it, tests/test_comfyui.py checks it.
    """
    classes, _ = mappings(commercial_only=commercial_only)
    lines = [README_START, ""]
    for key, node, title in _NODES:
        if f"Fastforks{key}" not in classes:
            continue
        name = plain_title(title)
        drops = classes[f"Fastforks{key}"].dropdowns()
        if not drops:
            lines.append(f"- **{name}**: no model ({node.NO_MODEL})")
            continue
        for input_name, listing in drops.items():
            families: dict[str, list[str]] = {}
            for entry in labels(listing.ids()):
                families.setdefault(registry.resolve_any(model_id(entry))[0].name, []).append(f"`{entry}`")
            own = " (and your own `.pth` / `.safetensors` files in models/upscale_models)" if node is Upscale else ""
            which = f", `{input_name}`" if len(drops) > 1 else ""
            lines.append(f"- **{name}**{which}{own}:")
            lines += [f"  - {family}: {', '.join(entries)}" for family, entries in families.items()]
    return "\n".join([*lines, "", README_END])
