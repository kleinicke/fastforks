"""Measured and inferred defaults for repeated Linux CUDA workloads."""

from __future__ import annotations

import functools
import importlib.metadata
import os
import platform
import sys
from typing import TYPE_CHECKING, NamedTuple

import numpy as np

from fastforks._core._measured_graphs import (
    _DESKTOP_HOSTS,
    _IMAGE_HOSTS,
    _TORCH_211_ORIN,
    _TORCH_214_NATIVE,
    APPROVED,
    BUILDER_VERSIONS,
    PROFILE_BUILDERS,
)
from fastforks._core.image import _is_pil
from fastforks._core.lazy import lazy
from fastforks.shared import sdpa

if TYPE_CHECKING:
    import torch

    from fastforks._core._measured_graphs import MeasuredKey, TensorSignature, _HostRuntime, _Profile
    from fastforks._core.model import Model
else:
    torch = lazy("torch")  # only CUDA admission touches it; a torch-free import must not load it

_HW = 2
_CHW = _HWC = 3
_BCHW = 4
_RGB = 3
_BOX_COORDINATES = 4
_HOST_RGB_TASKS = {"classification", "detection", "features", "vision_language"}
_PAIR_TASKS = {"flow", "interpolation", "matching", "stereo"}
GUIDE_ROUTES = {
    ("matting", "trimap"): "matting-trimap",
    ("matting", "mask"): "matting-mask",
    ("restoration", "mask"): "restoration-mask",
    ("depth", "prompt_depth"): "depth-prompt",
}
# Peak graph allocations stay under 1 GiB in the image sweeps (most under 250 MiB), and a failed capture stays eager.
# Leave room for the rest of the process on 8 GiB cards (7.4-7.9 GiB visible) and for the OS on 4 GiB Jetsons.
_DESKTOP_VRAM_CLASS = 7 << 30
_JETSON_VRAM_CLASS = 3 << 30


class VisionDecode(NamedTuple):
    """Task prompt and search settings, after the image has been encoded."""

    task: str
    beams: int
    limit: int


class CachedMatch(NamedTuple):
    """Fixed number of keypoints on each side of a cached sparse match."""

    keypoints: int
    min_pairs: int  # consecutive cache hits needed to recover graph setup time


class ImagePair(NamedTuple):
    """Original arguments to an ordinary ordered two-image public request."""

    first: object
    second: object


class VideoQueries(NamedTuple):
    """Original arguments to the public tracking request."""

    video: object
    queries: object


class VideoFrames(NamedTuple):
    """Frame size of a frame-by-frame video request (each frame is converted before the captured steps)."""

    size: tuple[int, int]


class PoseBoxes(NamedTuple):
    """Original arguments to a top-down pose request for one image."""

    image: object
    boxes: object


class TiledImage(NamedTuple):
    """The full restoration input and the requested tile side, before padding."""

    image: object
    tile: int


class ImageGuide(NamedTuple):
    """Original image, float guide map and the public keyword that determines its meaning."""

    image: object
    guide: object
    keyword: str


@functools.cache
def _gpu_name(device: torch.device) -> str:
    return torch.cuda.get_device_name(device)


@functools.cache
def _gpu_memory(device: torch.device) -> int:
    return torch.cuda.get_device_properties(device).total_memory


def _image_layout(image: torch.Tensor, *, planar: bool = False) -> str | None:
    """Identify the measured layout of an image before public input conversion."""
    if (
        image.dtype == torch.float32
        and image.ndim == _BCHW
        and image.shape[:2] == (1, _RGB)
        and image.is_contiguous()
        and image.storage_offset() == 0
    ):
        return "f32-bchw-contiguous"
    if image.dtype == torch.uint8 and image.ndim == _CHW and image.shape[0] == _RGB and image.storage_offset() == 0:
        _, height, width = image.shape
        if image.stride() == (1, width * _RGB, _RGB):
            return "u8-chw-rgb-interleaved"
        if planar and image.stride() == (height * width, width, 1):
            return "u8-chw-rgb-planar"
    return None


def _image_tensor(value: object, device: torch.device, *, planar: bool = False) -> TensorSignature | None:
    if not isinstance(value, torch.Tensor) or value.device != device:
        return None
    layout = _image_layout(value, planar=planar)
    return None if layout is None else (layout, tuple(value.shape))


def _adjacent_rgb_pair(call: ImagePair, device: torch.device) -> tuple[TensorSignature, TensorSignature] | None:
    """Adjacent ordered BCHW views of one exactly sized RGB-interleaved frame batch."""
    first, second = call
    if (
        not isinstance(first, torch.Tensor)
        or not isinstance(second, torch.Tensor)
        or first.device != device
        or second.device != device
        or first.layout != torch.strided
        or second.layout != torch.strided
        or first.dtype != torch.float32
        or second.dtype != torch.float32
        or first.ndim != _BCHW
        or first.shape[1] != _RGB
        or second.shape != first.shape
    ):
        return None
    batch, _, height, width = first.shape
    if batch == 0 or height == 0 or width == 0:
        return None
    frame = _RGB * height * width
    stride = (frame, 1, _RGB * width, _RGB)
    if (
        first.stride() != stride
        or second.stride() != stride
        or first.storage_offset() != 0
        or second.storage_offset() != frame
    ):
        return None
    storage = first.untyped_storage()
    if storage.nbytes() != (batch + 1) * frame * first.element_size():
        return None
    if storage.data_ptr() != second.untyped_storage().data_ptr():
        return None
    sig = ("f32-bchw-adjacent-rgb-pair", tuple(first.shape))
    return sig, sig


def _tracking_inputs(call: VideoQueries, device: torch.device) -> tuple[TensorSignature, TensorSignature] | None:
    video, queries = call
    if (
        not isinstance(video, torch.Tensor)
        or video.device != device
        or video.dtype != torch.float32
        or video.ndim != _BCHW
        or video.shape[1] != _RGB
        or not video.is_contiguous()
        or video.storage_offset() != 0
    ):
        return None
    if (
        not isinstance(queries, torch.Tensor)
        or (queries.device.type != "cpu" and queries.device != device)
        or queries.dtype != torch.float32
        or queries.ndim != 2  # noqa: PLR2004 - [Q, (t, x, y)]
        or queries.shape[1] != 3  # noqa: PLR2004 - (t, x, y)
        or not queries.is_contiguous()
        or queries.storage_offset() != 0
    ):
        return None
    return ("f32-tchw-cuda-contiguous", tuple(video.shape)), (
        f"f32-q3-{queries.device.type}-contiguous",
        tuple(queries.shape),
    )


class TextBatch(NamedTuple):
    """Number of texts of one text-tower request (the tokens are produced inside the request)."""

    count: int


class ConceptDecode(NamedTuple):
    """Text-concept decode of one image (the text condition is produced inside the request)."""

    size: tuple[int, int]


class PromptDecode(NamedTuple):
    """Point prompts of a promptable-segmentation decode (device tensors; boxes / masks are not admitted)."""

    points: object
    labels: object


def _prompt_inputs(call: PromptDecode, device: torch.device) -> tuple[TensorSignature, TensorSignature] | None:
    points, labels = call
    if (
        not isinstance(points, torch.Tensor)
        or points.device != device
        or points.dtype != torch.float32
        or points.ndim != _BCHW - 1
        or not points.is_contiguous()
        or points.storage_offset() != 0
    ):
        return None
    if (
        not isinstance(labels, torch.Tensor)
        or labels.device != device
        or labels.ndim != _BCHW - 2
        or labels.shape != points.shape[:2]
        or not labels.is_contiguous()
        or labels.storage_offset() != 0
    ):
        return None
    return ("f32-pn2-cuda-contiguous", tuple(points.shape)), (f"{labels.dtype}-pn-cuda-contiguous", tuple(labels.shape))


def _pose_image(image: object, device: torch.device) -> TensorSignature | None:
    if (
        not isinstance(image, torch.Tensor)
        or image.device != device
        or image.dtype != torch.float32
        or image.ndim != _CHW
        or image.shape[0] != _RGB
        or not image.is_contiguous()
        or image.storage_offset() != 0
    ):
        return None
    return "f32-chw-contiguous", tuple(image.shape)


def _pose_boxes(boxes: object, device: torch.device) -> TensorSignature | None:
    if (
        not isinstance(boxes, torch.Tensor)
        or boxes.device != device
        or boxes.dtype != torch.float32
        or boxes.ndim != 2  # noqa: PLR2004 - one row per person
        or boxes.shape[1] != _BOX_COORDINATES
        or not boxes.is_contiguous()
        or boxes.storage_offset() != 0
    ):
        return None
    return "f32-p4-cuda-contiguous", tuple(boxes.shape)


def _guided_inputs(call: ImageGuide, device: torch.device) -> tuple[TensorSignature, TensorSignature] | None:
    """The image and its guide: a `[1, 1, H, W]` map of the image size or a 2-D map of any size (depth prompt)."""
    image, guide, _ = call
    rgb = _image_tensor(image, device)
    if rgb is None or rgb[0] != "f32-bchw-contiguous" or not isinstance(guide, torch.Tensor):
        return None
    if guide.device != device or guide.dtype != torch.float32 or not guide.is_contiguous() or guide.storage_offset():
        return None
    if guide.shape == (1, 1, *rgb[1][-2:]):
        return rgb, ("f32-b1hw-cuda-contiguous", tuple(guide.shape))
    return (rgb, ("f32-hw-cuda-contiguous", tuple(guide.shape))) if guide.dim() == _HW else None


def _image_key(head: tuple[str, str, str], call: object, device: torch.device, *, task: str = "") -> MeasuredKey | None:
    # The upload precedes capture, but its cost counts towards the public request budget.
    if task in _HOST_RGB_TASKS and _is_pil(call):
        return (*head, "u8-pillow-rgb", (call.height, call.width)) if call.mode == "RGB" else None
    if type(call) is np.ndarray and task in _HOST_RGB_TASKS:  # exact type: not a module
        if call.ndim != _HWC or call.shape[2] != _RGB or call.dtype != np.uint8 or not call.flags.c_contiguous:
            return None
        layout = "u8-hwc-numpy" if call.flags.writeable else "u8-hwc-numpy-readonly"
        return *head, layout, (call.shape[0], call.shape[1])
    if (
        task in {"features", "classification"}
        and isinstance(call, torch.Tensor)
        and call.device == device
        and call.dtype == torch.uint8
        and call.ndim == _BCHW
        and call.shape[:2] == (1, _RGB)
        and call.is_contiguous()
        and call.storage_offset() == 0
    ):
        return *head, "u8-bchw-contiguous", (call.shape[-2], call.shape[-1])
    image = _image_tensor(call, device, planar=task in _HOST_RGB_TASKS)
    if image is None:
        return None
    layout, shape = image
    return *head, layout, (shape[-2], shape[-1])


def _pose_key(head: tuple[str, str, str], call: PoseBoxes | torch.Tensor, device: torch.device) -> MeasuredKey | None:
    """Keep CHW pose profiles separate from ordinary single-image layouts."""
    if isinstance(call, PoseBoxes):
        image = (
            _image_tensor(call.image, device, planar=True)
            if isinstance(call.image, torch.Tensor) and call.image.dtype == torch.uint8
            else _pose_image(call.image, device)
        )
        boxes = _pose_boxes(call.boxes, device)
        return None if image is None or boxes is None else (*head, "pose-boxes", (image, boxes))
    planar = _pose_image(call, device)
    if planar is not None:
        return (*head, "pose-image", (planar,))
    # One-stage models also have measurements for BCHW float and interleaved CHW bytes.
    return _image_key(head, call, device)


def _prompt_key(head: tuple[str, str, str], call: PromptDecode, device: torch.device) -> MeasuredKey | None:
    args = _prompt_inputs(call, device)
    return None if args is None else (*head, "prompt-decode", args)


def _call_key(head: tuple[str, str, str], task: str, call: object, device: torch.device) -> MeasuredKey | None:
    """Workloads described by a task-specific combination of arguments."""
    if isinstance(call, VisionDecode) and task == "vision_language":
        return *head, f"decode-{call.task}", (("beams", (call.beams,)), ("limit", (call.limit,)))
    if isinstance(call, CachedMatch):
        signature = (("keypoints", (call.keypoints,)), ("min-pairs", (call.min_pairs,)))
        return (*head, "cached-match", signature) if task == "matching" else None
    if isinstance(call, TextBatch):
        return (*head, "text-batch", (("text-count", (call.count,)),))
    if isinstance(call, PromptDecode):
        return _prompt_key(head, call, device) if task == "promptable_segmentation" else None
    if isinstance(call, ConceptDecode):
        return (*head, "concept-text", (("image-size", call.size),)) if task == "promptable_segmentation" else None
    return _pose_key(head, call, device)  # ty: ignore[invalid-argument-type]


def _view_batch(call: object, device: torch.device) -> TensorSignature | None:
    """Keep the number of views in the signature, including single-view scenes."""
    if (
        not isinstance(call, torch.Tensor)
        or call.device != device
        or call.ndim != _BCHW
        or call.shape[1] != _RGB
        or call.storage_offset()
        or not call.is_contiguous()
        or call.dtype not in (torch.float32, torch.uint8)
    ):
        return None
    return ("f32" if call.dtype == torch.float32 else "u8", tuple(call.shape))


def _image_request(
    head: tuple[str, str, str], task: str, call: ImageGuide | TiledImage, device: torch.device
) -> MeasuredKey | None:
    if isinstance(call, TiledImage):
        image = _image_tensor(call.image, device)
        if task != "restoration" or image is None or max(image[1][-2:]) <= call.tile:
            return None
        return (*head, "restoration-tiles", (image, ("tile", (call.tile,))))
    route = GUIDE_ROUTES.get((task, call.keyword))
    args = _guided_inputs(call, device) if route is not None else None
    return None if route is None or args is None else (*head, route, args)


def _workload_key(model: Model, call: object, device: torch.device) -> MeasuredKey | None:  # noqa: PLR0911 - per route
    ref, mode, dtype, task = model.variant.ref, model.backend.mode, model.backend.dtype, model.card.task
    if task == "multiview":
        views = _view_batch(call, device)
        return None if views is None else (ref, mode, dtype, "multiview-batch", (views,))
    if isinstance(call, ImagePair) and task in _PAIR_TASKS:
        first, second = (_image_tensor(x, device) for x in call)
        if first is not None and second is not None and first[1][-2:] == second[1][-2:]:
            operands = first, second
        else:
            operands = _adjacent_rgb_pair(call, device) if task == "interpolation" else None
        route = "interpolation-midpoint-pair" if task == "interpolation" else f"{task}-pair"
        return None if operands is None else (ref, mode, dtype, route, operands)
    if isinstance(call, VideoFrames):
        return (ref, mode, dtype, "matting-video", (("frame-size", call.size),)) if task == "matting" else None
    if isinstance(call, VideoQueries) and task == "tracking":
        args = _tracking_inputs(call, device)
        return None if args is None else (ref, mode, dtype, "tracking-video-queries", args)
    if isinstance(call, ImageGuide | TiledImage):
        return _image_request((ref, mode, dtype), task, call, device)
    if isinstance(call, TextBatch | PromptDecode | ConceptDecode | CachedMatch | VisionDecode) or (
        task == "pose" and isinstance(call, PoseBoxes | torch.Tensor)
    ):
        return _call_key((ref, mode, dtype), task, call, device)
    unsupported = task in _PAIR_TASKS or task == "tracking"
    return None if unsupported else _image_key((ref, mode, dtype), call, device, task=task)


def _standard_torch_settings(model: Model) -> bool:
    """Keep the measured CUDA backend and precision settings for capture and replay."""
    cudnn = torch.backends.cudnn
    if (
        torch.are_deterministic_algorithms_enabled()
        or not cudnn.enabled
        or cudnn.benchmark
        or (cudnn.deterministic and not model._runner.deterministic_cudnn)  # noqa: SLF001 - runner policy
    ):
        return False
    cuda = torch.backends.cuda
    if cuda.matmul.allow_fp16_accumulation or not (
        cuda.flash_sdp_enabled()
        and cuda.mem_efficient_sdp_enabled()
        and cuda.math_sdp_enabled()
        and cuda.cudnn_sdp_enabled()
    ):
        return False
    if os.getenv(sdpa.ENV, "auto").strip().lower() not in ("", "auto", "torch"):
        return False
    try:
        return cudnn.allow_tf32 and torch.get_float32_matmul_precision() == "highest"
    except RuntimeError:
        # PyTorch can disable its legacy getters when backend-specific FP32 modes differ.
        return False


@functools.cache
def _installed_version(name: str) -> str | None:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def _builder_matches(ref: str, runtime: tuple[object, ...]) -> bool:
    """Check the loaded model provider without importing it in the hot path."""
    if (builder := PROFILE_BUILDERS.get((ref, runtime)) or BUILDER_VERSIONS.get(ref)) is None:
        return True
    name, version = builder
    if (module := sys.modules.get(name)) is not None:
        # Transformers exposes its loaded version through a lazy module, outside the module dictionary.
        return getattr(module, "__version__", None) == version
    return _installed_version(name) == version  # a cached build need not import the provider


def host_runtime(device: torch.device) -> _HostRuntime:
    """The host part of a profile: torch, GPU, allocator (+ its env settings), Triton fusion, OMP and torch threads.

    Both thread settings must match a measured or locally calibrated profile.
    """
    allocator = torch.cuda.get_allocator_backend()
    settings = (os.getenv("PYTORCH_ALLOC_CONF"), os.getenv("PYTORCH_CUDA_ALLOC_CONF"))
    backend_only = f"backend:{allocator}"
    if all(setting in (None, "", backend_only) for setting in settings):  # "": torch reads it as unset
        settings = (None, None)
    return (
        str(torch.__version__),
        _gpu_name(device),
        allocator,
        *settings,
        os.getenv("TRITON_DEFAULT_FP_FUSION"),
        os.getenv("OMP_NUM_THREADS"),
        torch.get_num_threads(),
    )


def _measured_options(model: Model, call: object) -> bool:
    """A fixed keypoint count is part of the cached pair profile. Other options stay at their defaults."""
    options = model.options
    if model.weights is not None or options.get("cuda_graphs") is False:
        return False
    if isinstance(call, CachedMatch):
        return (
            options.keys() <= {"cuda_graphs", "max_keypoints"}
            and options.get("max_keypoints", call.keypoints) == call.keypoints
        )
    if isinstance(call, VideoFrames):  # extra copies of frame 0 and the mask closing do not change the frame steps
        return options.keys() <= {"cuda_graphs", "warmup", "dilate", "erode"}
    return not options or (len(options) == 1 and "cuda_graphs" in options)


@functools.cache
def _is_jetson(device: torch.device) -> bool:
    """Distinguish integrated Jetson GPUs from discrete GPUs on Arm servers."""
    return (
        platform.machine() == "aarch64"
        and not torch.version.hip
        and getattr(torch.cuda.get_device_properties(device), "is_integrated", False)
    )


@functools.cache
def _desktop_target(device: torch.device) -> str | None:
    """Only native NVIDIA desktop/server builds. Jetson has its own measurements."""
    if platform.machine() != "x86_64" or torch.version.hip:
        return None
    from fastforks._core.kernels import select_target  # noqa: PLC0415 - keep the CPU path lazy

    targets = ("sm_80", "sm_86", "sm_89", "sm_90", "sm_100", "sm_120")
    return select_target(targets, torch.cuda.get_device_capability(device))


@functools.lru_cache(maxsize=2048)
def _inferred_profile(
    profiles: tuple[_Profile, ...],
    runtime: _Profile,
    target: str,
    *,
    jetson: bool,
) -> _Profile | None:
    """Reuse a compatible measurement from the same platform for this workload.

    Match every kernel build, substituting only the native binary target. An unfamiliar CPU thread
    configuration uses the common desktop setting (else any measured one). Never fill in a known miss.
    """
    if runtime[2:6] != ("native", None, None, None) or not runtime[0].startswith("2."):
        return None
    tags = runtime[8]
    if any(":" in tag and not tag.endswith(":" + target) for tag in tags):
        return None
    source = ":sm_87" if jetson else ":sm_120"
    tags = tuple(tag.replace(":" + target, source) for tag in tags)
    if jetson:
        # JetPack devices can have different CPU counts and GPU names.
        return next((p for p in profiles if p[:8] == _TORCH_211_ORIN and p[8:] == (tags, runtime[9])), None)
    matches = {p[6:8]: p for p in profiles if p[:6] == _IMAGE_HOSTS[0][:6] and p[8] == tags and p[9] == runtime[9]}
    settings = runtime[6:8]
    if settings in matches:
        return matches[settings]
    if settings in _DESKTOP_THREADS or not matches:
        return None
    # Replay removes launch overhead on the CPU; the thread count decides little of the GPU-side win.
    return matches.get(_IMAGE_HOSTS[0][6:]) or next(iter(matches.values()))


_DESKTOP_THREADS = {h[6:] for h in (*_DESKTOP_HOSTS, _TORCH_214_NATIVE)}


def _shipped_profile(
    model: Model, key: MeasuredKey, profiles: tuple[_Profile, ...], runtime: _Profile
) -> _Profile | None:
    device = model._device  # noqa: SLF001 - active inference device
    name = runtime[1]
    jetson = name == "Orin" or _is_jetson(device)
    if _gpu_memory(device) < (_JETSON_VRAM_CLASS if jetson else _DESKTOP_VRAM_CLASS):
        return None
    if runtime in profiles:
        return runtime
    if getattr(model, "_rejected_graphs", {}).get(key) == runtime:
        return None
    # The measured GPU itself infers like any other GPU for another Torch build or thread count; a known
    # measured miss still stays eager there.
    target = "sm_{}{}".format(*torch.cuda.get_device_capability(device)) if jetson else _desktop_target(device)
    if target is None and not torch.version.hip and not any(":" in tag for tag in runtime[8]):
        target = "sm_120"  # no native binaries (portable, or no kernel build for this GPU): nothing to substitute
    return _inferred_profile(profiles, runtime, target, jetson=jetson) if target else None


def allows(model: Model, call: object = None) -> bool:
    """Choose an exact local or shipped measurement before inferring a default for a compatible GPU."""
    if sys.platform != "linux":
        return True
    if call is None or not _measured_options(model, call):
        return False
    device = model._device  # noqa: SLF001 - the runner's device
    if device.type != "cuda" or (key := _workload_key(model, call, device)) is None:
        return False
    profiles = APPROVED.get(key)
    local = tuned.get(key) if (tuned := getattr(model, "_tuned_graphs", None)) else None
    if (
        (profiles is None and local is None)
        or hasattr(model._runner, "_ff_eager")  # noqa: SLF001 - the runner's compile bridge
        or os.getenv("FASTFORKS_ARENA") == "1"
    ):
        return False
    runtime = (*host_runtime(device), tuple(sorted(model.backend.kernels)), model.backend.weights)
    if runtime != local:
        if not profiles or (source := _shipped_profile(model, key, profiles, runtime)) is None:
            return False
        # The provider pin belongs to the source measurement, including for a different GPU target.
        runtime = source
    return _builder_matches(model.variant.ref, runtime) and _standard_torch_settings(model)
