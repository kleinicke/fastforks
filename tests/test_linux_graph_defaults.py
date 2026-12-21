"""CPU checks of the input layouts and request boundary for measured Linux CUDA graphs."""

from __future__ import annotations

import contextlib
import threading
from types import ModuleType, SimpleNamespace
from typing import TYPE_CHECKING, cast
from unittest.mock import Mock

import pytest
import torch

from fastforks._core import _graph_tuning as tuning
from fastforks._core import linux_graph_defaults
from fastforks._core import model as model_api
from fastforks.interpolation import _api as interpolation_api
from fastforks.shared import cuda_graphs
from fastforks.shared.cuda_graphs import GraphCache, SmallShapeGraphs, graph_replay_allowed, graph_request
from fastforks.stereo.calibrated import StereoResult, StereoView

if TYPE_CHECKING:
    from fastforks._core.model import Model


def test_public_layouts_distinguish_rgb_views() -> None:
    chw = torch.empty((3, 16, 32), dtype=torch.uint8)
    interleaved = torch.empty((16, 32, 3), dtype=torch.uint8).permute(2, 0, 1)
    offset = torch.empty((17, 32, 3), dtype=torch.uint8)[1:].permute(2, 0, 1)
    planar_offset = torch.empty(3 * 16 * 32 + 1, dtype=torch.uint8)[1:].view_as(chw)
    bchw = torch.empty((1, 3, 16, 32), dtype=torch.float32)
    assert linux_graph_defaults._image_layout(interleaved) == "u8-chw-rgb-interleaved"
    assert linux_graph_defaults._image_layout(bchw) == "f32-bchw-contiguous"
    assert linux_graph_defaults._image_layout(chw) is None
    assert linux_graph_defaults._image_layout(chw, planar=True) == "u8-chw-rgb-planar"
    assert linux_graph_defaults._image_layout(interleaved, planar=True) == "u8-chw-rgb-interleaved"
    assert linux_graph_defaults._image_layout(planar_offset, planar=True) is None
    assert linux_graph_defaults._image_layout(offset) is None
    assert linux_graph_defaults._image_layout(bchw.expand(2, -1, -1, -1)) is None


def test_unmeasured_linux_input_stays_eager_and_windows_keeps_its_policy(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model = cast(
        "Model",
        SimpleNamespace(
            _device=torch.device("cuda:0"),
            backend=SimpleNamespace(mode="kernels", dtype="float16"),
            card=SimpleNamespace(task="pose", family="yunet"),
            variant=SimpleNamespace(ref="yunet-n@1"),
            weights=None,
            options={"cuda_graphs": True},
        ),
    )
    monkeypatch.setattr(linux_graph_defaults.sys, "platform", "linux")
    assert not linux_graph_defaults.allows(model)
    monkeypatch.setattr(linux_graph_defaults.sys, "platform", "win32")
    assert linux_graph_defaults.allows(model)


def test_nested_request_cannot_reenable_denied_graph(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(cuda_graphs.sys, "platform", "linux")
    cache = GraphCache(torch.neg)
    assert not graph_replay_allowed()
    with graph_request():
        assert not graph_replay_allowed()
    with graph_request(allow_replay=False), graph_request(allow_replay=True):
        assert not graph_replay_allowed()
        assert cache.defer_first_request("shape")
        assert cache.run("shape", torch.ones(1)) is None
        assert cache.static_inputs("shape") is None
    assert not graph_replay_allowed()
    assert not cache._seen

    with graph_request(allow_replay=True):
        assert graph_replay_allowed()
        with graph_request():
            assert graph_replay_allowed()
        with graph_request(allow_replay=False):
            assert not graph_replay_allowed()
        assert graph_replay_allowed()
    assert not graph_replay_allowed()


class _CudaInput(torch.Tensor):
    @property
    def device(self) -> torch.device:  # ty: ignore[invalid-property-type-override]
        return torch.device("cuda:0")

    @property
    def is_cuda(self) -> bool:  # ty: ignore[invalid-property-type-override]
        return True


def test_guided_graph_key_requires_both_measured_operands() -> None:
    device = torch.device("cuda:0")
    image = torch.empty((1, 3, 16, 32)).as_subclass(_CudaInput)
    trimap = torch.empty((1, 1, 16, 32)).as_subclass(_CudaInput)
    offset = torch.empty(16 * 32 + 1)[1:].view_as(trimap).as_subclass(_CudaInput)
    model = cast(
        "Model",
        SimpleNamespace(
            variant=SimpleNamespace(ref="vitmatte-s@1"),
            backend=SimpleNamespace(mode="kernels", dtype="float16"),
            card=SimpleNamespace(task="matting"),
        ),
    )
    call = linux_graph_defaults.ImageGuide
    assert linux_graph_defaults._workload_key(model, call(image, trimap, "trimap"), device) == (
        "vitmatte-s@1",
        "kernels",
        "float16",
        "matting-trimap",
        (("f32-bchw-contiguous", (1, 3, 16, 32)), ("f32-b1hw-cuda-contiguous", (1, 1, 16, 32))),
    )
    masked = linux_graph_defaults._workload_key(model, call(image, trimap, "mask"), device)
    assert masked is not None
    assert masked[3] == "matting-mask"
    assert linux_graph_defaults._workload_key(model, call(image, trimap, "prompt_depth"), device) is None
    assert linux_graph_defaults._workload_key(model, call(image, offset, "trimap"), device) is None
    assert linux_graph_defaults._workload_key(model, call(image, trimap[..., :-1], "trimap"), device) is None
    assert linux_graph_defaults._workload_key(model, call(image, torch.empty((1, 1, 16, 32)), "trimap"), device) is None
    prompt = torch.empty((2, 4)).as_subclass(_CudaInput)
    depth = cast("Model", SimpleNamespace(**{**vars(model), "card": SimpleNamespace(task="depth")}))
    assert linux_graph_defaults._workload_key(depth, call(image, prompt, "prompt_depth"), device)[3:] == (
        "depth-prompt",
        (("f32-bchw-contiguous", (1, 3, 16, 32)), ("f32-hw-cuda-contiguous", (2, 4))),
    )
    assert linux_graph_defaults._workload_key(depth, call(image, prompt[None], "prompt_depth"), device) is None
    restoration = cast("Model", SimpleNamespace(**{**vars(model), "card": SimpleNamespace(task="restoration")}))
    assert linux_graph_defaults._workload_key(restoration, call(image, trimap, "mask"), device)[3] == "restoration-mask"
    classify = cast("Model", SimpleNamespace(**{**vars(model), "card": SimpleNamespace(task="classification")}))
    assert linux_graph_defaults._workload_key(classify, call(image, trimap, "trimap"), device) is None


@pytest.mark.parametrize("frame_count", [2, 8])
def test_interpolation_graph_key_requires_adjacent_views_of_one_frame_batch(frame_count: int) -> None:
    device = torch.device("cuda:0")
    pair = linux_graph_defaults.ImagePair
    frames = torch.empty((frame_count, 16, 32, 3)).permute(0, 3, 1, 2).as_subclass(_CudaInput)
    first, second = frames[:-1], frames[1:]
    signature = ("f32-bchw-adjacent-rgb-pair", (frame_count - 1, 3, 16, 32))
    model = cast(
        "Model",
        SimpleNamespace(
            variant=SimpleNamespace(ref="rife-4.26@1"),
            backend=SimpleNamespace(mode="kernels", dtype="float16"),
            card=SimpleNamespace(task="interpolation"),
        ),
    )
    assert linux_graph_defaults._workload_key(model, pair(first, second), device) == (
        "rife-4.26@1",
        "kernels",
        "float16",
        "interpolation-midpoint-pair",
        (signature, signature),
    )
    extra = torch.empty((frame_count + 1, 16, 32, 3)).permute(0, 3, 1, 2).as_subclass(_CudaInput)
    for operands in (pair(second, first), pair(first, frames.clone()[1:]), pair(extra[:-2], extra[1:-1])):
        assert linux_graph_defaults._workload_key(model, operands, device) is None


@pytest.mark.parametrize("task", ["flow", "matching", "stereo"])
def test_pair_graph_key_needs_two_equal_size_device_images(task: str) -> None:
    device = torch.device("cuda:0")
    pair = linux_graph_defaults.ImagePair
    image = torch.empty((1, 3, 16, 32)).as_subclass(_CudaInput)
    model = cast(
        "Model",
        SimpleNamespace(
            variant=SimpleNamespace(ref="xfeat@1"),
            backend=SimpleNamespace(mode="kernels", dtype="float16"),
            card=SimpleNamespace(task=task),
        ),
    )
    signature = ("f32-bchw-contiguous", (1, 3, 16, 32))
    key = ("xfeat@1", "kernels", "float16", f"{task}-pair", (signature, signature))
    assert linux_graph_defaults._workload_key(model, pair(image, image.clone()), device) == key
    narrow = torch.empty((1, 3, 16, 24)).as_subclass(_CudaInput)
    assert linux_graph_defaults._workload_key(model, pair(image, narrow), device) is None
    assert linux_graph_defaults._workload_key(model, image, device) is None  # one image is no pair request
    assert linux_graph_defaults._workload_key(model, pair(image, torch.empty((1, 3, 16, 32))), device) is None
    assert tuning._workload(task, ((image, image), {})) == pair(image, image)  # the tuner calibrates the same key


@pytest.mark.parametrize("task", ["features", "classification"])
def test_byte_keys_are_layout_specific(task: str) -> None:
    device = torch.device("cpu")
    model = SimpleNamespace(
        variant=SimpleNamespace(ref="dinov2-vits14@1"),
        backend=SimpleNamespace(mode="kernels", dtype="float16"),
        card=SimpleNamespace(task=task),
    )

    def key(image: torch.Tensor) -> object:
        return linux_graph_defaults._workload_key(cast("Model", model), image, device)

    head = ("dinov2-vits14@1", "kernels", "float16")
    rgb = torch.empty(224, 224, 3, dtype=torch.uint8).permute(2, 0, 1)
    planar = rgb.contiguous()
    batch = planar[None]
    assert key(rgb) == (*head, "u8-chw-rgb-interleaved", (224, 224))
    assert key(planar) == (*head, "u8-chw-rgb-planar", (224, 224))
    assert key(batch) == (*head, "u8-bchw-contiguous", (224, 224))
    assert key(batch.float()) == (*head, "f32-bchw-contiguous", (224, 224))
    assert key(batch.expand(2, -1, -1, -1)) is None
    assert key(rgb[None]) is None
    assert key(torch.empty(2, 3, 224, 224, dtype=torch.uint8)[1:]) is None
    assert key(batch.half()) is None
    assert key(batch[:, :1]) is None
    assert key(batch.transpose(2, 3)) is None
    assert key(batch[..., :192, :].contiguous()) not in linux_graph_defaults.APPROVED
    model.card.task = "depth"
    assert key(planar) is None
    assert key(batch) is None


def test_host_rgb_profiles_use_only_measured_desktop_runtimes() -> None:
    from fastforks._core import _measured_graphs as measured  # noqa: PLC0415

    layouts = {"u8-hwc-numpy", "u8-hwc-numpy-readonly", "u8-pillow-rgb"}
    covered = set()
    excluded_two = {
        ("rtdetrv2-ms-coco@1", "u8-pillow-rgb", (1080, 1920)),
        ("rtdetrv2-x-coco@1", "u8-hwc-numpy-readonly", (720, 1280)),
        ("rtdetrv2-x-coco@1", "u8-hwc-numpy", (800, 1344)),
        ("rtmdet-nano-person@1", "u8-pillow-rgb", (720, 1280)),
    }
    detectors = measured._DFINE_WEIGHTS.keys() | measured._RTDETRV2_WEIGHTS.keys() | measured._RTMDET_WEIGHTS.keys()
    detectors.add("detr-r50-coco@1")
    classifiers = {ref for ref, _ in measured.PROFILE_BUILDERS} - measured._PORTABLE_FEATURES.keys()
    for (ref, mode, dtype, layout, size), profiles in measured.APPROVED.items():
        if layout not in layouts:
            continue
        hosts = [measured._TORCH_214_NATIVE_OMP_UNSET_THREADS_8]
        if mode == "portable" and ref in measured._PORTABLE_FEATURES:
            _, _, half, single = measured._PORTABLE_FEATURES[ref]
            sides = half if dtype == "float16" else single
            hosts = [h for h, widths in zip(measured._IMAGE_HOSTS, sides, strict=True) if size[0] in widths]
        elif ref in classifiers:
            hosts = [
                h
                for h in measured._IMAGE_HOSTS
                if mode == "portable" or (h, ref, layout, size) not in measured._CLASSIFIER_EXCLUDED
            ]
        elif ref in measured._FEATURE_BYTES or ref in detectors or ref in measured._TATR_MODELS:
            hosts.append(measured._TORCH_214_NATIVE_OMP_UNSET_THREADS_1)
            if (ref, layout, size) not in excluded_two:
                hosts.append(measured._TORCH_214_NATIVE_OMP_2_THREADS_2)
        assert [p[:-2] for p in profiles] == hosts
        interleaved = measured.APPROVED[ref, mode, dtype, "u8-chw-rgb-interleaved", size]
        assert set(profiles) <= set(interleaved)
        covered.add((ref, layout))
    for ref in ("dinov3-vits16", "dfine-s-coco", "tatr-structure", "hgnetv2_b4.ssld_stage2_ft_in1k"):
        for layout in layouts:
            assert (f"{ref}@1", layout) in covered
    # At full HD, these two writable array trials failed to pay for capture reliably.
    for ref in ("fastvit_t8.apple_dist_in1k@1", "squeezenet1_1.tv_in1k@1"):
        assert (ref, "kernels", "float16", "u8-hwc-numpy", (1080, 1920)) not in measured.APPROVED


def _check_portable_classifier(ref: str, profile: tuple[object, ...]) -> None:
    from fastforks._core import _measured_graphs as measured  # noqa: PLC0415

    assert profile[:-2] in measured._IMAGE_HOSTS
    cases = {
        (dtype, size)
        for (name, mode, dtype, _, size), entries in measured.APPROVED.items()
        if name == ref and mode == "portable" and profile in entries
    }
    assert cases
    for dtype, size in cases:
        assert size in measured._CLASSIFIER_SIZES
        for layout in (*measured._CLASSIFIER_LAYOUTS, *measured._HOST_RGB):
            assert profile in measured.APPROVED[ref, "portable", dtype, layout, size]


def test_classification_profiles_check_the_model_provider_and_checkpoint() -> None:
    from fastforks import classification  # noqa: PLC0415
    from fastforks._core import _measured_graphs as measured  # noqa: PLC0415

    assert measured.BUILDER_VERSIONS["resnet152.tv2_in1k@1"] == ("torchvision", "0.29.1+cu130")
    profiles = measured.PROFILE_BUILDERS
    assert any(ref == "efficientvit_b2.r288_in1k@1" for ref, _ in profiles)
    for (ref, profile), (provider, _) in profiles.items():
        if ref in measured._PORTABLE_FEATURES:
            continue
        card = classification.model_card(ref.split("@")[0])
        assert provider == card.params["library"]
        variant = next(v for v in card.variants if v.ref == ref)
        assert profile[-1] == tuple(w.sha256 for w in variant.weights)
        if not profile[-2]:
            _check_portable_classifier(ref, profile)
            continue
        head = (ref, "kernels", "float16")
        sizes = {k[-1] for k, entries in measured.APPROVED.items() if k[:3] == head and profile in entries}
        assert sizes
        assert (224, 225) not in sizes
        if profile[:-2] == measured._TORCH_211_ORIN:
            assert profiles[ref, profile] == ("torchvision", "0.26.0")
            for key, entries in measured.APPROVED.items():
                if key[:3] == head and profile in entries:
                    assert profile in measured._ORIN_NANO[key]
            continue
        assert profile[:-2] in measured._IMAGE_HOSTS
        for layout in ("f32-bchw-contiguous", "u8-bchw-contiguous", "u8-chw-rgb-planar", "u8-chw-rgb-interleaved"):
            for size in sizes:
                allowed = (profile[:-2], ref, layout, size) not in measured._CLASSIFIER_EXCLUDED
                assert (profile in measured.APPROVED[(*head, layout, size)]) == allowed


def test_classifier_capture_cost_is_specific_to_the_host_and_input() -> None:
    from fastforks._core import _measured_graphs as measured  # noqa: PLC0415

    head = ("resnet50.tv2_in1k@1", "kernels", "float16")
    size = (1080, 1920)
    one = measured._TORCH_214_NATIVE_OMP_UNSET_THREADS_1
    assert one not in {p[:-2] for p in measured.APPROVED[(*head, "u8-hwc-numpy", size)]}
    assert one in {p[:-2] for p in measured.APPROVED[(*head, "u8-hwc-numpy-readonly", size)]}
    for ref in ("efficientvit_b2.r288_in1k@1", "hgnetv2_b4.ssld_stage2_ft_in1k@1"):
        profiles = measured.APPROVED[ref, "kernels", "float16", "f32-bchw-contiguous", (224, 224)]
        assert {p[:-2] for p in profiles} >= set(measured._IMAGE_HOSTS)


def test_orin_mobilenet_uses_jetpack_torchvision() -> None:
    from fastforks._core import _measured_graphs as measured  # noqa: PLC0415

    ref = "mobilenet_v2.tv2_in1k@1"
    key = (ref, "kernels", "float16", "f32-bchw-contiguous", (224, 224))
    (orin,) = measured._ORIN_NANO[key]
    assert orin[:-2] == measured._TORCH_211_ORIN
    assert orin in measured.APPROVED[key]
    assert measured.PROFILE_BUILDERS[ref, orin] == ("torchvision", "0.26.0")
    assert measured.BUILDER_VERSIONS[ref] == ("torchvision", "0.29.1+cu130")


def test_builder_version_is_scoped_to_the_measured_runtime(monkeypatch: pytest.MonkeyPatch) -> None:
    model, image = _profile_model(monkeypatch)
    profile = next(iter(linux_graph_defaults.APPROVED.values()))[0]
    key = (model.variant.ref, profile)
    provider = "_fastforks_graph_profile_provider"
    monkeypatch.setitem(linux_graph_defaults.PROFILE_BUILDERS, key, (provider, "1.0"))
    monkeypatch.setattr(linux_graph_defaults, "_installed_version", lambda _name: "2.0")
    assert not linux_graph_defaults.allows(model, image)
    assert linux_graph_defaults._builder_matches(model.variant.ref, (*profile[:1], "Orin", *profile[2:]))
    monkeypatch.setattr(linux_graph_defaults, "_installed_version", lambda _name: "1.0")
    assert linux_graph_defaults.allows(model, image)


def test_feature_byte_profiles_pin_the_checkpoint_and_allocator() -> None:
    from fastforks import features  # noqa: PLC0415
    from fastforks._core import _measured_graphs as measured  # noqa: PLC0415

    assert "dinov2-vits14@1" in measured._FEATURE_BYTES
    for ref, (_, sides) in measured._FEATURE_BYTES.items():
        card = features.model_card(ref.split("@")[0])
        variant = next(v for v in card.variants if v.ref == ref)
        for side in sides:
            for layout in ("u8-bchw-contiguous", "u8-chw-rgb-planar", "u8-chw-rgb-interleaved"):
                key = (ref, "kernels", "float16", layout, (side, side))
                profile, *others = linux_graph_defaults.APPROVED[key]
                assert profile[:-2] == measured._TORCH_214_NATIVE
                assert profile[-1] == tuple(w.sha256 for w in variant.weights)
                hosts = [measured._TORCH_214_NATIVE_OMP_UNSET_THREADS_8]
                if (ref, layout, side) != ("dinov2-vitb14-reg@1", "u8-bchw-contiguous", 224):
                    hosts.append(measured._TORCH_214_NATIVE_OMP_UNSET_THREADS_1)
                hosts.append(measured._TORCH_214_NATIVE_OMP_2_THREADS_2)
                assert others == [(*host, *profile[-2:]) for host in hosts]
                float_key = (ref, "kernels", "float16", "f32-bchw-contiguous", (side, side))
                assert all(p in linux_graph_defaults.APPROVED[float_key] for p in others)


def test_portable_features_pin_layout_precision_provider_and_weights() -> None:
    from fastforks import features  # noqa: PLC0415
    from fastforks._core import _measured_graphs as measured  # noqa: PLC0415

    assert {"dinov3-vits16@1", "siglip2-b16-256@1"} <= measured._PORTABLE_FEATURES.keys()
    for ref, (digest, provider, half, single) in measured._PORTABLE_FEATURES.items():
        card = features.model_card(ref.split("@")[0])
        variant = next(v for v in card.variants if v.ref == ref)
        assert (digest,) == tuple(w.sha256 for w in variant.weights)
        for dtype, sizes in (("float16", half), ("float32", single)):
            for host, sides in zip(measured._IMAGE_HOSTS, sizes, strict=True):
                profile = (*host, (), (digest,))
                for side in sides:
                    if provider is not None:
                        assert measured.PROFILE_BUILDERS[ref, profile] == provider
                    for layout in (*measured._FEATURE_GPU_BYTES, *measured._HOST_RGB, "f32-bchw-contiguous"):
                        key = (ref, "portable", dtype, layout, (side, side))
                        assert profile in measured.APPROVED[key]


def test_one_stage_pose_graph_key_preserves_measured_image_layouts() -> None:
    device = torch.device("cpu")
    model = cast(
        "Model",
        SimpleNamespace(
            variant=SimpleNamespace(ref="yunet-n@1"),
            backend=SimpleNamespace(mode="kernels", dtype="float16"),
            card=SimpleNamespace(task="pose"),
        ),
    )
    key = linux_graph_defaults._workload_key
    head = ("yunet-n@1", "kernels", "float16")
    rgb = torch.empty(480, 640, 3, dtype=torch.uint8).permute(2, 0, 1)
    image = torch.empty(3, 480, 640)
    assert key(model, rgb, device) == (*head, "u8-chw-rgb-interleaved", (480, 640))
    assert key(model, image[None], device) == (*head, "f32-bchw-contiguous", (480, 640))
    assert key(model, image, device) == (*head, "pose-image", (("f32-chw-contiguous", (3, 480, 640)),))
    assert key(model, rgb.contiguous(), device) is None
    assert key(model, image[None].expand(2, -1, -1, -1), device) is None
    assert key(model, image[:, 1:], device) is None


def test_top_down_pose_graph_key_includes_raw_box_count_and_layout() -> None:
    device = torch.device("cuda:0")
    image = torch.empty((3, 16, 32)).as_subclass(_CudaInput)
    boxes = torch.empty((2, 4)).as_subclass(_CudaInput)
    model = cast(
        "Model",
        SimpleNamespace(
            variant=SimpleNamespace(ref="rtmpose-t@1"),
            backend=SimpleNamespace(mode="kernels", dtype="float16"),
            card=SimpleNamespace(task="pose"),
        ),
    )
    pose_boxes = linux_graph_defaults.PoseBoxes
    key = linux_graph_defaults._workload_key(model, pose_boxes(image, boxes), device)
    assert key == (
        "rtmpose-t@1",
        "kernels",
        "float16",
        "pose-boxes",
        (("f32-chw-contiguous", (3, 16, 32)), ("f32-p4-cuda-contiguous", (2, 4))),
    )
    assert linux_graph_defaults._workload_key(model, pose_boxes(image, boxes[:1]), device) != key
    assert linux_graph_defaults._workload_key(model, pose_boxes(image, boxes[1:]), device) is None
    assert linux_graph_defaults._workload_key(model, pose_boxes(image, boxes.half()), device) is None
    assert linux_graph_defaults._workload_key(model, pose_boxes(image.unsqueeze(0), boxes), device) is None
    planar = image.byte()
    interleaved = planar.permute(1, 2, 0).contiguous().permute(2, 0, 1)
    for data, layout in ((planar, "u8-chw-rgb-planar"), (interleaved, "u8-chw-rgb-interleaved")):
        byte_key = linux_graph_defaults._workload_key(model, pose_boxes(data, boxes), device)
        assert byte_key == (*key[:4], ((layout, (3, 16, 32)), ("f32-p4-cuda-contiguous", (2, 4))))
        assert linux_graph_defaults._workload_key(model, pose_boxes(data[:, 1:], boxes), device) is None
        assert linux_graph_defaults._workload_key(model, pose_boxes(data, boxes[1:]), device) is None
        assert linux_graph_defaults._workload_key(model, pose_boxes(data[None], boxes), device) is None


def test_pose_profiles_keep_runtime_and_person_count_together() -> None:
    from fastforks._core import _measured_graphs as measured  # noqa: PLC0415

    image = ("u8-chw-rgb-planar", (3, 720, 1280))
    head = ("rtmpose-t@1", "kernels", "float16", "pose-boxes")
    hosts = (
        measured._TORCH_214_NATIVE_OMP_UNSET_THREADS_8,
        measured._TORCH_214_NATIVE_OMP_UNSET_THREADS_1,
        measured._TORCH_214_NATIVE_OMP_2_THREADS_2,
    )
    for n, expected in ((1, (measured._TORCH_214_NATIVE, *hosts)), (3, hosts), (6, ())):
        boxes = ("f32-p4-cuda-contiguous", (n, 4))
        profiles = measured.APPROVED.get((*head, (image, boxes)), ())
        assert tuple(p[:-2] for p in profiles) == expected
        for profile in profiles:
            assert profile[-2:] == measured._RTMPOSE_T_CROPS


def test_top_down_pose_byte_profiles_require_measured_crops_and_weights() -> None:
    from fastforks import pose  # noqa: PLC0415
    from fastforks._core import _measured_graphs as measured  # noqa: PLC0415

    approved = linux_graph_defaults.APPROVED
    tested = set()
    portable = set()
    for (ref, mode, dtype, route, inputs), profiles in approved.items():
        if route != "pose-boxes" or isinstance(inputs[0], int) or inputs[0][0] != "u8-chw-rgb-planar":
            continue
        model = ref.split("@")[0]
        digest = next(v for v in pose.model_card(model).variants if v.id == model).weights[0].sha256
        if mode == "portable":
            portable.add((model, dtype))
            assert dtype in {"float16", "float32"}
            assert profiles == ((*measured._TORCH_214_NATIVE_OMP_UNSET_THREADS_8, (), (digest,)),)
        else:
            tested.add(model)
            assert (mode, dtype) == ("kernels", "float16")
        for runtime in profiles:
            assert runtime[-1] == (digest,)
            for layout in ("u8-chw-rgb-interleaved", "f32-chw-contiguous"):
                assert runtime in approved[ref, mode, dtype, route, ((layout, inputs[0][1]), inputs[1])]
    assert {"rtmpose-t", "rtmpose-m", "dwpose-m"} <= tested
    assert {("rtmpose-t", "float16"), ("rtmpose-t", "float32"), ("hrnet-w32", "float16")} <= portable
    assert ("vitpose-plus-small", "float32") not in portable


def _profile_model(
    monkeypatch: pytest.MonkeyPatch,
) -> tuple[Model, torch.Tensor]:
    mock = SimpleNamespace(
        _device=torch.device("cuda:0"),
        _runner=SimpleNamespace(deterministic_cudnn=False, sdpa_auto=False, graph_batch=None),
        _rejected_graphs={},
        _lock=threading.RLock(),
        backend=SimpleNamespace(mode="portable", dtype="float16", device="cuda:0", kernels=(), weights=("weight",)),
        card=SimpleNamespace(task="ocr"),
        variant=SimpleNamespace(ref="parseq-test@1"),
        weights=None,
        options={},
    )
    monkeypatch.setattr(cuda_graphs.sys, "platform", "linux")
    monkeypatch.setattr(linux_graph_defaults.os, "getenv", lambda _key, default=None: default)
    monkeypatch.setattr(linux_graph_defaults, "_gpu_name", lambda _dev: "test GPU")
    monkeypatch.setattr(linux_graph_defaults, "_gpu_memory", lambda _dev: 16_616_521_728)
    monkeypatch.setattr(torch.cuda, "get_allocator_backend", lambda: "native")
    monkeypatch.setattr(torch.cuda, "device", lambda _dev: contextlib.nullcontext())
    monkeypatch.setattr(model_api.warmup, "wait", lambda _dev: None)
    monkeypatch.setattr(model_api.sdpa, "policy", lambda *_a: contextlib.nullcontext())
    monkeypatch.setattr(model_api, "begin_call", lambda: None)
    monkeypatch.setattr(
        linux_graph_defaults,
        "APPROVED",
        {
            ("parseq-test@1", "portable", "float16", "f32-bchw-contiguous", (16, 24)): (
                (
                    str(torch.__version__),
                    "test GPU",
                    "native",
                    None,
                    None,
                    None,
                    None,
                    torch.get_num_threads(),
                    (),
                    ("weight",),
                ),
            ),
        },
    )
    return cast("Model", mock), torch.ones((1, 3, 16, 24)).as_subclass(_CudaInput)


def test_cached_match_requires_measured_keypoints_and_default_extraction(monkeypatch: pytest.MonkeyPatch) -> None:
    model, image = _profile_model(monkeypatch)
    monkeypatch.setattr(model.card, "task", "matching")
    profiles = next(iter(linux_graph_defaults.APPROVED.values()))
    key = (model.variant.ref, "portable", "float16", "cached-match", (("keypoints", (1024,)), ("min-pairs", (15,))))
    monkeypatch.setattr(linux_graph_defaults, "APPROVED", {key: profiles})
    call = linux_graph_defaults.CachedMatch(1024, 15)
    assert linux_graph_defaults.allows(model, call)
    assert not linux_graph_defaults.allows(model, image)
    assert not linux_graph_defaults.allows(model, linux_graph_defaults.CachedMatch(2048, 15))
    assert not linux_graph_defaults.allows(model, linux_graph_defaults.CachedMatch(1024, 10))
    monkeypatch.setattr(model, "options", {"max_keypoints": 1024, "cuda_graphs": True})
    assert linux_graph_defaults.allows(model, call)
    for options in ({"max_keypoints": 512}, {"long_side": 512}, {"cuda_graphs": False}):
        monkeypatch.setattr(model, "options", options)
        assert not linux_graph_defaults.allows(model, call)
    monkeypatch.setattr(model, "options", {})
    monkeypatch.setattr(model.card, "task", "features")
    assert not linux_graph_defaults.allows(model, call)


def test_measured_model_session_is_mode_specific_and_sticky(monkeypatch: pytest.MonkeyPatch) -> None:
    model, image = _profile_model(monkeypatch)
    assert not graph_replay_allowed()
    with model_api.Model._session(model, graph_input=image):
        assert graph_replay_allowed()
        with model_api.Model._session(model):
            assert not graph_replay_allowed()
        assert graph_replay_allowed()
    assert not graph_replay_allowed()
    with (
        model_api.Model._without_graph_admission(model),
        model_api.Model._session(model, graph_input=image),
    ):
        assert not graph_replay_allowed()
    with monkeypatch.context() as different:
        different.setattr(model.backend, "mode", "kernels")
        with model_api.Model._session(model, graph_input=image):
            assert not graph_replay_allowed()
    with monkeypatch.context() as compiled:
        compiled.setattr(model._runner, "_ff_eager", object(), raising=False)
        with model_api.Model._session(model, graph_input=image):
            assert not graph_replay_allowed()
    assert linux_graph_defaults.allows(model, image)


def test_options_cannot_force_unmeasured_requests(monkeypatch: pytest.MonkeyPatch) -> None:
    model, image = _profile_model(monkeypatch)
    for options, measured_eligible in [
        ({"cuda_graphs": True}, True),
        ({"cuda_graphs": False}, False),
        ({"cuda_graphs": True, "iters": 2}, False),
        ({"cuda_graphs_encoder": True}, False),
    ]:
        monkeypatch.setattr(model, "options", options)
        assert linux_graph_defaults.allows(model, image) is measured_eligible
        assert not linux_graph_defaults.allows(model, image[..., :16])
        assert not linux_graph_defaults.allows(model, image.clone(memory_format=torch.channels_last))
    monkeypatch.setattr(model, "options", {"cuda_graphs": True})
    monkeypatch.setattr(model, "weights", ("custom",))
    assert not linux_graph_defaults.allows(model, image)


def test_measured_graph_uses_the_standard_cuda_backend_settings(monkeypatch: pytest.MonkeyPatch) -> None:
    model, image = _profile_model(monkeypatch)
    assert linux_graph_defaults.allows(model, image)
    for obj, attr, changed in (
        (torch, "are_deterministic_algorithms_enabled", lambda: True),
        (torch.backends.cudnn, "benchmark", True),
        (torch.backends.cudnn, "deterministic", True),
        (torch.backends.cuda, "flash_sdp_enabled", lambda: False),
        (torch.backends.cuda, "matmul", SimpleNamespace(allow_fp16_accumulation=True)),
        (torch, "get_float32_matmul_precision", lambda: "high"),
    ):
        with monkeypatch.context() as override:
            override.setattr(obj, attr, changed)
            assert not linux_graph_defaults.allows(model, image)
    with monkeypatch.context() as override:
        override.setattr(torch.backends.cudnn, "deterministic", True)
        override.setattr(model._runner, "deterministic_cudnn", True)
        assert linux_graph_defaults.allows(model, image)

    def custom_attention(key: str, default: str | None = None) -> str | None:
        return "math" if key == "FASTFORKS_SDPA" else default

    with monkeypatch.context() as override:
        override.setattr(linux_graph_defaults.os, "getenv", custom_attention)
        assert not linux_graph_defaults.allows(model, image)
    assert linux_graph_defaults.allows(model, image)


def test_desktop_boards_from_eight_gb_replay(monkeypatch: pytest.MonkeyPatch) -> None:
    model, image = _profile_model(monkeypatch)
    assert linux_graph_defaults.allows(model, image)
    monkeypatch.setattr(linux_graph_defaults, "_gpu_memory", lambda _dev: 7_988_666_368)  # 8 GB card, 7.44 GiB visible
    assert linux_graph_defaults.allows(model, image)
    monkeypatch.setattr(linux_graph_defaults, "_gpu_memory", lambda _dev: 6 << 30)
    assert not linux_graph_defaults.allows(model, image)


def test_jetson_allows_four_and_eight_gb_boards(monkeypatch: pytest.MonkeyPatch) -> None:
    model, image = _profile_model(monkeypatch)
    orin = {k: tuple((r[0], "Orin", *r[2:]) for r in v) for k, v in linux_graph_defaults.APPROVED.items()}
    monkeypatch.setattr(linux_graph_defaults, "APPROVED", orin)
    monkeypatch.setattr(linux_graph_defaults, "_gpu_name", lambda _dev: "Orin")
    monkeypatch.setattr(linux_graph_defaults, "_gpu_memory", lambda _dev: 7_988_666_368)  # 7.44 GiB visible
    assert linux_graph_defaults.allows(model, image)
    monkeypatch.setattr(linux_graph_defaults, "_gpu_memory", lambda _dev: 3_900_000_000)  # 4 GB Orin Nano
    assert linux_graph_defaults.allows(model, image)
    monkeypatch.setattr(linux_graph_defaults, "_gpu_memory", lambda _dev: 2 << 30)
    assert not linux_graph_defaults.allows(model, image)


def test_desktop_profiles_pin_the_allocator_and_checkpoint() -> None:
    from fastforks._core import _measured_graphs as measured  # noqa: PLC0415
    from fastforks._core import registry  # noqa: PLC0415

    weights = {
        variant.ref: tuple(w.sha256 for w in variant.weights)
        for task in registry.TASKS
        for _, variant in registry.cards(task).values()
    }
    expanded = measured._TORCH_214_EXPANDABLE_THREADS_8
    assert expanded[3:5] == (None, "expandable_segments:True")
    seen = set()
    for (ref, _mode, _dtype, _layout, _size), profiles in measured.APPROVED.items():
        for p in profiles:
            if p[:-2] == expanded:
                assert p[-1] == weights[ref]
                seen.add(ref)
    assert {"inspyrenet-fast@1", "u2netp@1", "las2-s@1", "zipdepth-base@1"} <= seen
    key = ("inspyrenet-fast@1", "kernels", "float16", "f32-bchw-contiguous")
    assert (*key, (1080, 1921)) not in measured.APPROVED
    assert {p[:-2] for p in measured.APPROVED[(*key, (1080, 1920))]} == set(measured._DESKTOP_HOSTS)


def test_empty_allocator_setting_counts_as_unset(monkeypatch: pytest.MonkeyPatch) -> None:
    model, image = _profile_model(monkeypatch)

    def empty_alloc(key: str, default: str | None = None) -> str | None:
        return "" if key == "PYTORCH_CUDA_ALLOC_CONF" else default

    monkeypatch.setattr(linux_graph_defaults.os, "getenv", empty_alloc)
    assert linux_graph_defaults.allows(model, image)


def test_measured_graph_requires_the_loaded_model_provider(monkeypatch: pytest.MonkeyPatch) -> None:
    model, image = _profile_model(monkeypatch)
    name = "_fastforks_graph_test_provider"
    monkeypatch.setitem(linux_graph_defaults.BUILDER_VERSIONS, model.variant.ref, (name, "1.0"))
    assert not linux_graph_defaults.allows(model, image)
    provider = ModuleType(name)
    monkeypatch.setitem(linux_graph_defaults.sys.modules, name, provider)
    assert not linux_graph_defaults.allows(model, image)
    provider.__dict__["__version__"] = "1.1"
    assert not linux_graph_defaults.allows(model, image)
    provider.__dict__["__version__"] = "1.0"
    assert linux_graph_defaults.allows(model, image)


def test_measured_graph_checks_lazy_provider_version(monkeypatch: pytest.MonkeyPatch) -> None:
    model, image = _profile_model(monkeypatch)
    name = "_fastforks_graph_test_lazy"
    provider = ModuleType(name)
    versions = {"__version__": "1.1"}
    provider.__dict__["__getattr__"] = versions.get
    monkeypatch.setitem(linux_graph_defaults.BUILDER_VERSIONS, model.variant.ref, (name, "1.0"))
    monkeypatch.setitem(linux_graph_defaults.sys.modules, name, provider)
    assert not linux_graph_defaults.allows(model, image)
    versions["__version__"] = "1.0"
    assert linux_graph_defaults.allows(model, image)


def test_measured_graph_uses_installed_provider_version_when_not_imported(monkeypatch: pytest.MonkeyPatch) -> None:
    model, image = _profile_model(monkeypatch)
    name = "_fastforks_graph_test_installed"
    monkeypatch.setitem(linux_graph_defaults.BUILDER_VERSIONS, model.variant.ref, (name, "1.0"))
    versions = {name: "1.1"}
    monkeypatch.setattr(linux_graph_defaults, "_installed_version", versions.get)
    assert not linux_graph_defaults.allows(model, image)
    versions[name] = "1.0"
    assert linux_graph_defaults.allows(model, image)


def test_windows_no_scope_keeps_legacy_and_explicit_deny_is_sticky(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(cuda_graphs.sys, "platform", "win32")
    assert graph_replay_allowed()
    with graph_request(), graph_request(allow_replay=True):
        assert graph_replay_allowed()
        with graph_request(allow_replay=False), graph_request(allow_replay=True):
            assert not graph_replay_allowed()
    assert graph_replay_allowed()


def test_standalone_unmeasured_cache_touches_no_cuda_or_pending_state(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(cuda_graphs.sys, "platform", "linux")
    monkeypatch.setattr(torch.cuda, "current_stream", lambda *_a: pytest.fail("denied cache touched the driver"))
    cache = GraphCache(torch.neg)
    for _ in range(3):
        assert cache.run("shape", torch.ones(1)) is None
    assert cache.defer_first_request("shape")
    assert cache.static_inputs("shape") is None
    assert not cache._seen
    assert not cache.graphs
    assert cache._calls == 0


def test_denied_larger_input_can_reclaim_previous_graph_pool(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(cuda_graphs.sys, "platform", "linux")
    changes: list[tuple[torch.device, bool]] = []
    monkeypatch.setattr(
        cuda_graphs, "empty_graph_cache", lambda device, *, released: changes.append((device, released))
    )
    device = torch.device("cuda:0")
    small = torch.ones((1, 3, 8, 8)).as_subclass(_CudaInput)
    large = torch.ones((1, 3, 24, 24)).as_subclass(_CudaInput)
    graph = cast("torch.cuda.CUDAGraph", object())
    cache = GraphCache(torch.neg)
    cache.graphs["small"] = graph, (small,), small
    cache._pool_device = device
    assert cache.run("small", small) is None
    assert "small" in cache.graphs
    assert cache.static_inputs("small") is None
    assert cache.run("large", large) is None
    assert not cache.graphs
    assert not cache._seen
    assert cache._calls == 0
    assert changes == [(device, True)]

    wrapper = SmallShapeGraphs(torch.neg, pixels=8**2, one_shape=True)
    assert wrapper.cache is not None
    wrapper.cache.graphs["small"] = graph, (small,), small
    wrapper.cache._pool_device = device
    wrapper._last_key = "small"
    torch.testing.assert_close(wrapper(large), -large)
    assert not wrapper.cache.graphs
    assert wrapper._last_key is None
    assert changes == [(device, True), (device, True)]

    wrapper = SmallShapeGraphs(torch.neg, pixels=32**2)
    assert wrapper.cache is not None
    wrapper.cache.graphs["small"] = graph, (small,), small
    wrapper.cache._pool_device = device
    torch.testing.assert_close(wrapper(large), -large)
    assert not wrapper.cache.graphs
    assert changes == [(device, True)] * 3


def test_unmeasured_sam3_concepts_skip_graph_only_inputs(monkeypatch: pytest.MonkeyPatch) -> None:
    from fastforks.promptable_segmentation.models.sam3 import model as sam3  # noqa: PLC0415

    monkeypatch.setattr(cuda_graphs.sys, "platform", "linux")
    runner = sam3.Kernels.__new__(sam3.Kernels)
    device = torch.device("cpu")
    runner.ctx = SimpleNamespace(device=device, params=SimpleNamespace(cuda_graphs=True))  # type: ignore[assignment]
    runner.lock = threading.Lock()
    runner.fp16_accumulate = contextlib.nullcontext  # type: ignore[method-assign]
    # With a cached text embedding, only graph preparation would tokenize the prompt again.
    runner._text = sam3.TextCache(device, 1)
    runner._text.get("coins", lambda _: torch.ones(1))
    runner.tokenizer = Mock(side_effect=AssertionError("unexpected graph tokenization"))
    runner.cache = Mock()
    runner.cache.run.side_effect = AssertionError("unexpected graph lookup")
    levels = {f"fpn{i}": torch.ones(1) for i in range(3)}
    result = {
        "scores": torch.tensor([0.75, 0.25]),
        "boxes": torch.zeros(2, 4),
        "pred_masks": torch.zeros(2, *runner.mask_size),
    }
    detect = Mock(return_value=result)
    monkeypatch.setattr(runner, "detect", detect)
    assert runner.segment_concept(levels, "coins") is result
    assert detect.call_args.kwargs["ex"] is None
    assert detect.call_args.kwargs["skip_masks_below"] is None

    boxes = torch.tensor([[0.1, 0.2, 0.6, 0.7]])
    selected = runner.selected_concepts(levels, "coins", boxes, None, threshold=0.5)
    assert selected["scores"].tolist() == [0.75]
    assert detect.call_args.kwargs["skip_masks_below"] == 0.5
    ex = detect.call_args.kwargs["ex"]
    assert ex.valid is None
    assert ex.boxes.shape == (1, 1, 4)


def test_unmeasured_dinov2_crop_skips_graph_position_state(monkeypatch: pytest.MonkeyPatch) -> None:
    from fastforks.segmentation.models.dinov2_linear import model as dino  # noqa: PLC0415

    monkeypatch.setattr(cuda_graphs.sys, "platform", "linux")
    result = torch.ones(1)
    monkeypatch.setattr(dino._Net, "_patch_logits", lambda *_: result)
    net = dino._SmallGraphNet.__new__(dino._SmallGraphNet)
    torch.nn.Module.__init__(net)
    net._graph_position = None
    image = torch.empty(dino._GRAPH_CROP, dtype=torch.float16).as_subclass(_CudaInput)
    with torch.inference_mode():
        assert net._patch_logits(image) is result
    assert net._graph_position is None


def test_interpolation_midpoint_uses_original_ordered_pair(monkeypatch: pytest.MonkeyPatch) -> None:
    mock, first = _profile_model(monkeypatch)
    model = interpolation_api.InterpolationModel.__new__(interpolation_api.InterpolationModel)
    model.__dict__.update(vars(mock))
    model.device = first.device
    model.card.task = "interpolation"
    model.variant.ref = "rife-test@1"
    monkeypatch.setattr(model._runner, "batch", 1, raising=False)
    monkeypatch.setattr(model._runner, "batch_pixels", None, raising=False)
    monkeypatch.setattr(model, "_check_size", lambda _x: None)
    converted = torch.ones(first.shape)
    monkeypatch.setattr(interpolation_api, "to_rgb_pair", lambda *_: (converted, converted))

    def run(x: torch.Tensor, _y: torch.Tensor, *, timestep: float) -> dict[str, torch.Tensor]:
        seen.append((timestep, graph_replay_allowed()))
        return {"frame": x}

    seen: list[tuple[float, bool]] = []
    monkeypatch.setattr(model, "_run", run)
    _, _, h, w = first.shape
    second = torch.zeros((h, w, 3), dtype=torch.uint8).permute(2, 0, 1).as_subclass(_CudaInput)
    pair = linux_graph_defaults.ImagePair(first, second)
    key = (
        model.variant.ref,
        "portable",
        "float16",
        "interpolation-midpoint-pair",
        (("f32-bchw-contiguous", (1, 3, h, w)), ("u8-chw-rgb-interleaved", (3, h, w))),
    )
    assert linux_graph_defaults._workload_key(model, pair, model.device) == key
    assert linux_graph_defaults._workload_key(model, first, model.device) is None

    model(first, second)
    assert seen.pop() == (0.5, False)
    monkeypatch.setitem(linux_graph_defaults.APPROVED, key, next(iter(linux_graph_defaults.APPROVED.values())))
    model(first, second)
    model(first, second, timestep=0.5)
    model(first, second, timestep=0.25)
    model(second, first)
    model(first, second[:, :, : w - 1])
    model(first, torch.empty((3, h, w), dtype=torch.uint8).as_subclass(_CudaInput))
    model(first.as_subclass(torch.Tensor), second)
    model([first], [second])
    batch = first.expand(2, -1, -1, -1)
    model(batch, batch)
    offset = torch.empty((2, 3, h, w))[1:].as_subclass(_CudaInput)
    model(offset, second)
    assert seen[:3] == [(0.5, True), (0.5, True), (0.25, False)]
    assert seen[3:] == [(0.5, False)] * 7
    with pytest.raises(model_api.InputError, match="timestep"):
        model(first, second, timestep=float("nan"))
    assert not graph_replay_allowed()


def test_windows_interpolation_retains_legacy_graph_scope(monkeypatch: pytest.MonkeyPatch) -> None:
    mock, _ = _profile_model(monkeypatch)
    monkeypatch.setattr(cuda_graphs.sys, "platform", "win32")
    mock.card.task = "interpolation"
    with model_api.Model._session(mock):
        assert graph_replay_allowed()


_DETR_MODELS = [f"{family}-{s}-coco" for family in ("dfine", "deim") for s in "nsmlx"] + [
    f"rtdetrv4-{s}-coco" for s in "smlx"
]
_DETR_MODELS += [f"rtdetrv2-{s}-coco" for s in ("s", "ms", "m", "l", "x")]
_RTMDET_MODELS = ["rtmdet-tiny-coco", "rtmdet-s-coco", "rtmdet-nano-person"]


@pytest.mark.parametrize("ref", _DETR_MODELS + _RTMDET_MODELS)
def test_detector_profiles_pin_the_card_checkpoint(ref: str) -> None:
    """The three layouts use the same measured resource pins for each detector, leaving Orin profiles intact."""
    from fastforks import detection  # noqa: PLC0415

    head = (f"{ref}@1", "kernels", "float16")
    profiles = linux_graph_defaults.APPROVED[(*head, "u8-chw-rgb-planar", (800, 1344))]
    digest = next(v for v in detection.model_card(ref).variants if v.id == ref).weights[0].sha256
    assert all(runtime[-1] == (digest,) for runtime in profiles)
    desktop = [r for r in profiles if r[1] == "NVIDIA GeForce RTX 5060 Ti"]
    runtime, host_default, one, two = desktop
    assert runtime[6:8] == ("4", 1)
    assert host_default == (*runtime[:6], None, 8, *runtime[-2:])
    assert one == (*runtime[:6], None, 1, *runtime[-2:])
    assert two == (*runtime[:6], "2", 2, *runtime[-2:])
    if ref in _RTMDET_MODELS:
        assert runtime[-2] == (
            "cudnn_hacc@cudnn92400",
            "fvm_conv@6d85b96c7969:sm_120",
            "fvm_extra@3208ce525a91:sm_120",
            "fvm_mb@720dd3f29bf7:sm_120",
            "fvm_r3@f54eb890e23c:sm_120",
        )
    else:
        expected = ["cudnn_hacc@cudnn92400", "detr_ops@7cfd6c121e8f:sm_120", "fvm_conv@6d85b96c7969:sm_120"]
        if not ref.startswith("rtdetrv2-"):
            expected.insert(2, "dw_conv@fbaaf88d6894:sm_120")
        assert runtime[-2] == tuple(expected)
    assert runtime[:3] == ("2.14.1+cu130", "NVIDIA GeForce RTX 5060 Ti", "native")
    for layout in ("u8-chw-rgb-planar", "u8-chw-rgb-interleaved", "f32-bchw-contiguous"):
        for size in ((480, 640), (640, 640), (720, 1280), (800, 1344), (1080, 1920)):
            matching = linux_graph_defaults.APPROVED[(*head, layout, size)]
            assert [r for r in matching if r[1] == runtime[1]] == desktop
        assert (*head, layout, (720, 1279)) not in linux_graph_defaults.APPROVED


def test_upscaler_profiles_keep_mode_and_patch_geometry_together() -> None:
    from fastforks._core import _measured_graphs as measured  # noqa: PLC0415
    from fastforks._core import registry  # noqa: PLC0415

    weights = {v.ref: tuple(w.sha256 for w in v.weights) for _, v in registry.cards("restoration").values()}
    host = measured._TORCH_214_NATIVE_OMP_UNSET_THREADS_8
    for (ref, mode), ((kernels, hashes), sizes) in measured._UPSCALER_SIZES.items():
        assert hashes == weights[ref]
        assert bool(kernels) == (mode == "kernels")
        for size in sizes:
            key = (ref, mode, "float16", "f32-bchw-contiguous", size)
            assert (*host, kernels, hashes) in measured.APPROVED[key]

    # On this host the same Real-ESRGAN patch pays off only in portable mode.
    patch = ("float16", "f32-bchw-contiguous", (96, 128))
    assert ("realesrgan-x2plus@1", "portable", *patch) in measured.APPROVED
    other = measured.APPROVED.get(("realesrgan-x2plus@1", "kernels", *patch), ())
    assert all(runtime[:-2] != host for runtime in other)


@pytest.mark.parametrize("ref", ["tatr-detection", "tatr-structure", "tatr-structure-v1.1"])
def test_table_graph_profiles_pin_weights_kernels_and_layout(ref: str) -> None:
    from fastforks import detection  # noqa: PLC0415

    head = (f"{ref}@1", "portable", "float16")
    approved = linux_graph_defaults.APPROVED
    digest = next(v for v in detection.model_card(ref).variants if v.id == ref).weights[0].sha256
    for layout in ("u8-chw-rgb-planar", "u8-chw-rgb-interleaved", "f32-bchw-contiguous"):
        runtime, host_default, one, two = approved[(*head, layout, (720, 1280))]
        libs = ("cudnn_hacc@cudnn92400", "fvm_conv@6d85b96c7969:sm_120", "pil_resample@a432ef0451fe:sm_120")
        khead = (f"{ref}@1", "kernels", "float16", layout)
        assert approved[(*khead, (720, 1280))] == tuple(
            (*r[:-2], libs, (digest,)) for r in (runtime, host_default, one, two)
        )
        assert ((*khead, (2200, 1700)) in approved) == (ref == "tatr-detection" and layout != "f32-bchw-contiguous")
        assert runtime[-2:] == ((), (digest,))
        assert runtime[2] == "native"
        assert runtime[6:8] == ("4", 1)
        assert host_default == (*runtime[:6], None, 8, *runtime[-2:])
        assert one == (*runtime[:6], None, 1, *runtime[-2:])
        assert two == (*runtime[:6], "2", 2, *runtime[-2:])
        assert ((*head, layout, (2200, 1700)) in approved) == (
            ref == "tatr-detection" and layout != "f32-bchw-contiguous"
        )


@pytest.mark.parametrize("ref", ["bioclip-text", "bioclip-2-text"])
def test_bioclip_desktop_image_profiles_preserve_the_text_policy(ref: str) -> None:
    from fastforks import retrieval  # noqa: PLC0415
    from fastforks._core import _measured_graphs as measured  # noqa: PLC0415

    variant = next(v for v in retrieval.model_card(ref).variants if v.id == ref)
    head = (variant.ref, "kernels", "float16")
    weights = tuple(w.sha256 for w in variant.weights)
    desktop = measured._TORCH_214_NATIVE_OMP_UNSET_THREADS_8
    for size in ((224, 224), (480, 640)):
        (interleaved,) = measured.APPROVED[(*head, "u8-chw-rgb-interleaved", size)]
        assert interleaved[:-2] == desktop
        assert interleaved[-1] == weights
        floating = measured.APPROVED[(*head, "f32-bchw-contiguous", size)]
        assert (interleaved in floating) == (ref == "bioclip-text" or size == (224, 224))
        assert (*head, "u8-chw-rgb-planar", size) not in measured.APPROVED
    (text,) = measured.APPROVED[(*head, "text-batch", (("text-count", (1,)),))]
    assert text[:-2] == measured._TORCH_214_NATIVE


def test_concept_decode_key_is_image_size_and_promptable_only() -> None:
    model = SimpleNamespace(
        variant=SimpleNamespace(ref="clipseg@1"),
        backend=SimpleNamespace(mode="kernels", dtype="float16"),
        card=SimpleNamespace(task="promptable_segmentation"),
    )
    device = torch.device("cpu")
    key = linux_graph_defaults._workload_key(cast("Model", model), linux_graph_defaults.ConceptDecode((64, 96)), device)
    assert key == ("clipseg@1", "kernels", "float16", "concept-text", (("image-size", (64, 96)),))
    model.card.task = "detection"
    assert (
        linux_graph_defaults._workload_key(cast("Model", model), linux_graph_defaults.ConceptDecode((64, 96)), device)
        is None
    )


def test_video_frames_key_is_frame_size_and_matting_only() -> None:
    model = SimpleNamespace(
        variant=SimpleNamespace(ref="matanyone@1"),
        backend=SimpleNamespace(mode="kernels", dtype="float16"),
        card=SimpleNamespace(task="matting"),
        weights=None,
        options={"warmup": 1, "dilate": 4, "erode": 4},
    )
    call, device = linux_graph_defaults.VideoFrames((288, 512)), torch.device("cpu")
    key = linux_graph_defaults._workload_key(cast("Model", model), call, device)
    assert key == ("matanyone@1", "kernels", "float16", "matting-video", (("frame-size", (288, 512)),))
    assert key in linux_graph_defaults.APPROVED
    assert linux_graph_defaults._measured_options(cast("Model", model), call)
    model.options = {"warmup": 1, "refine": 2}  # any other option keeps the eager default
    assert not linux_graph_defaults._measured_options(cast("Model", model), call)
    model.card.task = "tracking"
    assert linux_graph_defaults._workload_key(cast("Model", model), call, device) is None


def test_kernels_profiles_pin_the_card_kernel_libraries() -> None:
    """Each measured kernels-mode profile names exactly the card's CUDA kernel libraries, at their shipped build ids.

    A card that gains or drops a library, or a rebuilt library, loads another kernel set, which no longer matches the
    pinned tuple, and the model silently loses its CUDA graphs (igev rebuild 2026-12-04; segformer, parseq, vitmatte,
    inspyrenet-fast, mobile-sam 2026-12-06).
    """
    from pathlib import Path  # noqa: PLC0415

    from fastforks import kernels  # noqa: PLC0415
    from fastforks._core import registry  # noqa: PLC0415
    from fastforks._core.compat import tomllib  # noqa: PLC0415

    def build_id(name: str, target: str) -> str:  # the Jetson builds (sm_87) have their own manifest
        manifest = "manifest.aarch64.toml" if target == "sm_87" else "manifest.toml"
        with (Path(kernels.__file__).parent / name / manifest).open("rb") as f:
            return tomllib.load(f)["build_id"]

    pinned = {t for profiles in linux_graph_defaults.APPROVED.values() for p in profiles for t in p[-2]}
    rebuilt = sorted(
        t
        for t in pinned
        if ":" in t and t.split(":")[0] != f"{t.split('@')[0]}@{build_id(t.split('@')[0], t.split(':')[1])}"
    )
    assert not rebuilt, rebuilt

    # A family can list kernels used only by some variants (e.g. LoMa with a DINO descriptor).
    cards = {
        mid: registry.variant_card(card, variant)
        for task in registry.TASKS
        for mid, (card, variant) in registry.cards(task).items()
    }
    stale = []
    for key, profiles in linux_graph_defaults.APPROVED.items():
        if key[1] != "kernels":
            continue
        card = cards[key[0].split("@")[0]]
        for profile in profiles:
            libs = card.kernel_libs
            if card.kernel_targets:
                # Match the measured GPU, never the CPU test host or a compatible (lower SM) binary.
                cap = {"Orin": (8, 7), "NVIDIA GeForce RTX 5060 Ti": (12, 0)}[profile[1]]
                libs = card.cuda_kernel_libs(cap, platform="linux")
            if diff := {k.split("@")[0] for k in profile[-2]} ^ set(libs):
                stale.append((key[0], key[3:], sorted(diff)))
    assert not stale, stale


def test_every_profile_is_a_host_runtime_plus_resources(monkeypatch: pytest.MonkeyPatch) -> None:
    """`allows` and speed_check's host-mismatch flag both compare `host_runtime` with each profile's head."""
    monkeypatch.setattr(linux_graph_defaults, "_gpu_name", lambda _dev: "test GPU")
    monkeypatch.setattr(torch.cuda, "get_allocator_backend", lambda: "native")
    host = linux_graph_defaults.host_runtime(torch.device("cuda"))
    for key, profiles in linux_graph_defaults.APPROVED.items():
        for profile in profiles:
            assert len(profile) == len(host) + 2, key
            assert all(isinstance(r, tuple) for r in profile[len(host) :]), key


@pytest.mark.parametrize("mode", ["kernels", "portable"])
def test_local_graph_measurement_is_instance_and_runtime_specific(monkeypatch: pytest.MonkeyPatch, mode: str) -> None:
    model, image = _profile_model(monkeypatch)
    other, _ = _profile_model(monkeypatch)
    for instance in (model, other):
        monkeypatch.setattr(instance.backend, "mode", mode)
        monkeypatch.setattr(instance, "_tuned_graphs", {}, raising=False)
    monkeypatch.setattr(model, "release_graphs", lambda: None, raising=False)
    monkeypatch.setattr(model._runner, "release_graphs", lambda: None, raising=False)
    monkeypatch.setattr(tuning, "bench_inputs", lambda *_: ((image,), {}))
    monkeypatch.setattr(tuning, "_compare", lambda *_: True)
    if mode == "portable":
        monkeypatch.setattr(linux_graph_defaults, "APPROVED", {})
        assert not tuning.tune(model, 16, 24)
        monkeypatch.setattr(model._runner, "tune_portable_graphs", True, raising=False)
    shipped = linux_graph_defaults.APPROVED.copy()
    assert not linux_graph_defaults.allows(model, image)
    assert tuning.tune(model, 16, 24)
    assert linux_graph_defaults.allows(model, image)
    assert not linux_graph_defaults.allows(other, image)
    assert not linux_graph_defaults.allows(model, image[..., :16].contiguous())
    assert shipped == linux_graph_defaults.APPROVED
    with monkeypatch.context() as change:
        change.setattr(model.backend, "kernels", ("different@1:sm_120",))
        assert not linux_graph_defaults.allows(model, image)
    with monkeypatch.context() as change:
        change.setattr(torch, "get_num_threads", lambda: 153)
        assert not linux_graph_defaults.allows(model, image)
    with monkeypatch.context() as change:
        change.setattr(torch.backends.cudnn, "benchmark", True)
        assert not linux_graph_defaults.allows(model, image)
    with monkeypatch.context() as change:
        change.setattr(model, "options", {"cuda_graphs": False})
        assert not linux_graph_defaults.allows(model, image)
        assert not tuning.tune(model, 16, 24)


@pytest.mark.parametrize("fails", [True, False])
def test_local_graph_trial_rolls_back(monkeypatch: pytest.MonkeyPatch, *, fails: bool) -> None:
    model, image = _profile_model(monkeypatch)
    monkeypatch.setattr(model.backend, "mode", "kernels")
    monkeypatch.setattr(model, "_tuned_graphs", {}, raising=False)
    released = []
    monkeypatch.setattr(model, "release_graphs", lambda: released.append(True), raising=False)
    monkeypatch.setattr(model._runner, "release_graphs", lambda: None, raising=False)
    monkeypatch.setattr(tuning, "bench_inputs", lambda *_: ((image,), {}))

    def trial(*_: object) -> bool:
        assert linux_graph_defaults.allows(model, image)
        if fails:
            msg = "interrupted"
            raise RuntimeError(msg)
        return False

    monkeypatch.setattr(tuning, "_compare", trial)
    if fails:
        with pytest.raises(RuntimeError, match="interrupted"):
            tuning.tune(model, 16, 24)
    else:
        assert not tuning.tune(model, 16, 24)
    assert not model._tuned_graphs
    assert released == [True]
    assert not linux_graph_defaults.allows(model, image)


@pytest.mark.parametrize("case", ["faster", "cold", "steady", "miss", "changed"])
def test_local_graph_requires_repeatable_gain_replay_and_parity(monkeypatch: pytest.MonkeyPatch, case: str) -> None:
    class Fake:
        _device = torch.device("cpu")
        variant = SimpleNamespace(ref="fake@1")
        calls = 0

        def __call__(self, x: torch.Tensor) -> SimpleNamespace:
            self.calls += 1
            y = x + int(case == "changed" and self.calls > 3)
            return SimpleNamespace(_tensors=lambda: {"embedding": y})

        def release_graphs(self) -> None:
            pass

    # Compare both 15-call totals (including capture) and steady calls.
    times = iter(
        [(60.0, 3.0), (100.0, 6.0), (110.0, 6.5), (102.0 if case == "cold" else 61.0, 7.0 if case == "steady" else 3.1)]
    )
    monkeypatch.setattr(tuning, "_trial", lambda *_: next(times))
    monkeypatch.setattr(tuning, "count_replays", lambda: contextlib.nullcontext([int(case != "miss")]))
    images = torch.arange(24).reshape(1, 3, 2, 4)
    assert tuning._compare(cast("Model", Fake()), ((images,), {})) == (case == "faster")


def test_stereo_graph_comparison_checks_maps_of_each_view() -> None:
    backend = model_api.Backend("portable", "cpu", "float32", ())
    assert not tuning._snapshot(StereoResult("test", backend))
    disparity = torch.ones(8, 8)
    confidence = torch.zeros_like(disparity)
    extra = torch.ones_like(disparity)
    left = StereoView("left", disparity, confidence, {"mask": extra}, None)
    right = StereoView("right", disparity.clone(), None, {}, None)
    result = StereoResult("test", backend, views="both", _by_view={"left": left, "right": right})
    before = tuning._snapshot(result)
    assert len(before) == 4
    assert tuning._matches(before, tuning._snapshot(result))
    right.disparity[0, 0] = 2
    assert not tuning._matches(before, tuning._snapshot(result))
    extra[0, 0] = float("nan")
    assert not tuning._snapshot(result)


def test_guided_profiles_pin_weights_and_both_input_shapes() -> None:
    from fastforks._core import _measured_graphs as measured  # noqa: PLC0415
    from fastforks._core import registry  # noqa: PLC0415

    weights = {
        variant.ref: tuple(w.sha256 for w in variant.weights)
        for task in ("matting", "restoration", "depth")
        for _, variant in registry.cards(task).values()
    }
    host = measured._TORCH_214_NATIVE_OMP_UNSET_THREADS_8
    for (ref, route), ((kernels, hashes), sizes) in measured._GUIDED_SIZES.items():
        assert hashes == weights[ref]
        for h, w in sizes:
            rgb = ("f32-bchw-contiguous", (1, 3, h, w))
            guide = (
                ("f32-hw-cuda-contiguous", (h // 8, w // 8))
                if route == "depth-prompt"
                else ("f32-b1hw-cuda-contiguous", (1, 1, h, w))
            )
            key = (ref, "kernels", "float16", route, (rgb, guide))
            assert (*host, kernels, hashes) in measured.APPROVED[key]

    masked = ("matanyone@1", "kernels", "float16")
    images = (("f32-bchw-contiguous", (1, 3, 288, 512)), ("f32-b1hw-cuda-contiguous", (1, 1, 288, 512)))
    assert (*masked, "matting-mask", images) in measured.APPROVED
    assert (*masked, "matting-trimap", images) not in measured.APPROVED


def test_florence_decode_replay_is_specific_to_task_search_and_weights() -> None:
    from fastforks import vision_language  # noqa: PLC0415
    from fastforks._core import _measured_graphs as measured  # noqa: PLC0415

    variant = vision_language.model_card("florence-2-base").variants[0]
    head = (variant.ref, "kernels", "float16")

    def allowed(task: str, beams: int, limit: int) -> bool:
        call = linux_graph_defaults.VisionDecode(task, beams, limit)
        key = linux_graph_defaults._call_key(head, "vision_language", call, torch.device("cuda"))
        return key is not None and key in measured.APPROVED

    assert allowed("<CAPTION>", 3, 1024)
    assert allowed("<OCR>", 1, 1024)
    assert not allowed("<CAPTION>", 2, 1024)
    assert not allowed("<CAPTION>", 3, 16)
    assert not allowed("<CHAT>", 3, 1024)
    assert measured._FLORENCE_RESOURCES[1] == tuple(w.sha256 for w in variant.weights)
    assert measured.BUILDER_VERSIONS[variant.ref] == ("transformers", "5.19.0")


def test_multiview_replay_keys_include_scene_length_and_pixel_type() -> None:
    device = torch.device("cpu")
    batch = torch.empty(4, 3, 128, 160)
    model = cast(
        "Model",
        SimpleNamespace(
            variant=SimpleNamespace(ref="pi3@1"),
            backend=SimpleNamespace(mode="kernels", dtype="float16"),
            card=SimpleNamespace(task="multiview"),
        ),
    )
    key = linux_graph_defaults._workload_key(model, batch, device)
    assert key == ("pi3@1", "kernels", "float16", "multiview-batch", (("f32", (4, 3, 128, 160)),))
    assert key != linux_graph_defaults._workload_key(model, batch[:1], device)
    assert key != linux_graph_defaults._workload_key(model, batch.byte(), device)
    assert linux_graph_defaults._view_batch(batch[:1].byte(), device) == ("u8", (1, 3, 128, 160))
    for other in (batch[0], batch[1:], batch.transpose(2, 3), batch.half(), batch[:, :1], [batch[0]]):
        assert linux_graph_defaults._view_batch(other, device) is None
    assert linux_graph_defaults._view_batch(batch, torch.device("cuda")) is None


@pytest.mark.parametrize(
    ("task", "ref", "mode", "size"),
    [
        ("restoration", "nafnet-sidd@1", "kernels", (128, 128)),
        ("restoration", "nafnet-gopro@1", "kernels", (128, 128)),
        ("restoration", "restormer-sidd@1", "kernels", (128, 128)),
        ("restoration", "restormer-derain@1", "kernels", (128, 128)),
        ("restoration", "restormer-deblur@1", "kernels", (128, 128)),
        ("restoration", "realplksr-nomoswebphoto-x4@1", "kernels", (96, 96)),
        ("segmentation", "hrnet-w48-fcn-ade20k@1", "kernels", (512, 512)),
        ("matting", "inspyrenet-fast@1", "kernels", (480, 640)),
        ("matting", "inspyrenet-fast@1", "portable", (480, 640)),
        ("detection", "detr-r50-coco@1", "kernels", (480, 640)),
    ],
)
def test_image_replay_uses_only_measured_shapes_and_resources(
    task: str, ref: str, mode: str, size: tuple[int, int]
) -> None:
    from fastforks._core import _measured_graphs as measured  # noqa: PLC0415
    from fastforks._core import registry  # noqa: PLC0415

    card, variant = next((c, v) for c, v in registry.cards(task).values() if v.ref == ref)
    weights = tuple(w.sha256 for w in variant.weights)
    kernels = sorted(card.cuda_kernel_libs((12, 0), platform="linux")) if mode == "kernels" else []
    head = (ref, mode, "float16")
    for layout in ("u8-chw-rgb-interleaved", "f32-bchw-contiguous"):
        profiles = measured.APPROVED[(*head, layout, size)]
        for host in measured._IMAGE_HOSTS:
            (runtime,) = (r for r in profiles if r[:-2] == host)
            assert runtime[-1] == weights
            assert sorted(k.split("@")[0] for k in runtime[-2]) == kernels
        assert (*head, layout, (size[0], size[1] + 1)) not in measured.APPROVED


def test_tiled_restoration_profiles_track_scene_patch_and_resources() -> None:
    from fastforks._core import _measured_graphs as measured  # noqa: PLC0415
    from fastforks._core import registry  # noqa: PLC0415

    cards = {v.ref: (card, v) for card, v in registry.cards("restoration").values()}
    for ref, ((kernels, hashes), _) in measured._TILED_RESTORATION.items():
        card, variant = cards[ref]
        assert hashes == tuple(w.sha256 for w in variant.weights)
        assert sorted(k.split("@")[0] for k in kernels) == sorted(card.cuda_kernel_libs((12, 0), platform="linux"))
        request = (("f32-bchw-contiguous", (1, 3, 720, 1280)), ("tile", (128,)))
        key = (ref, "kernels", "float16", "restoration-tiles", request)
        assert measured.APPROVED[key] == tuple((*host, kernels, hashes) for host in measured._IMAGE_HOSTS)

        head = (ref, "kernels", "float16", "restoration-tiles")
        shape = ("f32-bchw-contiguous", (1, 3, 480, 640))
        assert (*head, (shape, ("tile", (128,)))) in measured.APPROVED
        assert (*head, (shape, ("tile", (129,)))) not in measured.APPROVED
        assert (*head, (("u8-chw-rgb-interleaved", (3, 480, 640)), ("tile", (128,)))) in measured.APPROVED
        assert (*head, (("u8-chw-rgb-planar", (3, 480, 640)), ("tile", (128,)))) not in measured.APPROVED


def _other_desktop(monkeypatch: pytest.MonkeyPatch, mode: str = "kernels") -> tuple[Model, torch.Tensor]:
    from fastforks._core import _measured_graphs as measured  # noqa: PLC0415

    model, image = _profile_model(monkeypatch)
    monkeypatch.setattr(model, "_tuned_graphs", {}, raising=False)
    monkeypatch.setattr(model.backend, "mode", mode)
    tags = ("op@abc:sm_120",) if mode == "kernels" else ()
    monkeypatch.setattr(model.backend, "kernels", ("op@abc:sm_89",) if tags else ())
    key = (model.variant.ref, mode, "float16", "f32-bchw-contiguous", (16, 24))
    profiles = tuple((*host, tags, ("weight",)) for host in measured._IMAGE_HOSTS)
    monkeypatch.setattr(linux_graph_defaults, "APPROVED", {key: profiles})
    monkeypatch.setattr(linux_graph_defaults, "_gpu_name", lambda _dev: "NVIDIA GeForce RTX 4090")
    monkeypatch.setattr(linux_graph_defaults, "_desktop_target", lambda _dev: "sm_89")
    monkeypatch.setattr(linux_graph_defaults, "_is_jetson", lambda _: False)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _: (8, 9))
    monkeypatch.setattr(torch, "get_num_threads", lambda: 12)
    return model, image


@pytest.mark.parametrize("mode", ["portable", "kernels"])
def test_other_desktop_uses_compatible_workload_only(monkeypatch: pytest.MonkeyPatch, mode: str) -> None:
    model, image = _other_desktop(monkeypatch, mode)
    assert linux_graph_defaults.allows(model, image)
    assert not linux_graph_defaults.allows(model, image[..., :16].contiguous())
    for obj, attr, value in (
        (model, "options", {"cuda_graphs": False}),
        (model.backend, "weights", ("other",)),
        (model.backend, "kernels", ("op@changed:sm_89",)),
        (model.backend, "kernels", ("op@abc:sm_120",)),
        (model.backend, "dtype", "float32"),
        (torch.cuda, "get_allocator_backend", lambda: "cudaMallocAsync"),
        (linux_graph_defaults, "_gpu_name", lambda _: "Orin"),
        (linux_graph_defaults, "_gpu_memory", lambda _: 4 << 30),
    ):
        with monkeypatch.context() as change:
            change.setattr(obj, attr, value)
            assert not linux_graph_defaults.allows(model, image), (attr, value)
    with monkeypatch.context() as change:  # no listed target (sm_75, Arm servers): only builds without binaries
        change.setattr(linux_graph_defaults, "_desktop_target", lambda _: None)
        assert linux_graph_defaults.allows(model, image) == (mode == "portable")
        change.setattr(torch.version, "hip", "6.4")  # ROCm: no measurement transfers
        assert not linux_graph_defaults.allows(model, image)
    source = next(iter(linux_graph_defaults.APPROVED.values()))[0]
    monkeypatch.setitem(linux_graph_defaults.PROFILE_BUILDERS, (model.variant.ref, source), ("torch", "0.0"))
    assert not linux_graph_defaults.allows(model, image)


def test_other_desktop_preserves_thread_exceptions(monkeypatch: pytest.MonkeyPatch) -> None:
    from fastforks._core import _measured_graphs as measured  # noqa: PLC0415

    model, image = _other_desktop(monkeypatch)
    key, profiles = next(iter(linux_graph_defaults.APPROVED.items()))
    # An unfamiliar thread count (12) borrows any measured setting, even a single one ...
    monkeypatch.setitem(linux_graph_defaults.APPROVED, key, profiles[-1:])
    assert linux_graph_defaults.allows(model, image)
    # ... but a measured setting without a graph win (OMP unset, 8 threads) stays eager.
    assert profiles[-1][:8] == measured._IMAGE_HOSTS[-1] != measured._IMAGE_HOSTS[0]
    monkeypatch.delenv("OMP_NUM_THREADS", raising=False)
    monkeypatch.setattr(torch, "get_num_threads", lambda: 8)
    assert not linux_graph_defaults.allows(model, image)


@pytest.mark.parametrize(("version", "threads"), [("2.15.0+cu132", 8), ("2.14.1+cu130", 12)])
def test_measured_gpu_infers_for_other_runtime(monkeypatch: pytest.MonkeyPatch, version: str, threads: int) -> None:
    model, image = _other_desktop(monkeypatch)
    monkeypatch.setattr(linux_graph_defaults, "_gpu_name", lambda _: "NVIDIA GeForce RTX 5060 Ti")
    monkeypatch.setattr(linux_graph_defaults, "_desktop_target", lambda _: "sm_120")
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _: (12, 0))
    monkeypatch.setattr(model.backend, "kernels", ("op@abc:sm_120",))
    monkeypatch.setattr(torch, "__version__", version)
    monkeypatch.delenv("OMP_NUM_THREADS", raising=False)
    monkeypatch.setattr(torch, "get_num_threads", lambda: threads)
    assert linux_graph_defaults.allows(model, image)
    # A measured miss (no graph win at OMP unset, 8 threads) stays eager.
    key, profiles = next(iter(linux_graph_defaults.APPROVED.items()))
    monkeypatch.setitem(linux_graph_defaults.APPROVED, key, profiles[1:])
    monkeypatch.setattr(torch, "get_num_threads", lambda: 8)
    assert not linux_graph_defaults.allows(model, image)


def test_local_trial_can_veto_an_inferred_default(monkeypatch: pytest.MonkeyPatch) -> None:
    from fastforks._core import _graph_tuning as tuning  # noqa: PLC0415

    model, image = _other_desktop(monkeypatch)
    monkeypatch.setattr(model, "release_graphs", lambda: None, raising=False)
    monkeypatch.setattr(model._runner, "release_graphs", lambda: None, raising=False)
    monkeypatch.setattr(tuning, "_compare", lambda *_: False)
    assert linux_graph_defaults.allows(model, image)
    assert not tuning.tune_request(model, ((image,), {}))
    assert not linux_graph_defaults.allows(model, image)
    monkeypatch.setattr(tuning, "_compare", lambda *_: True)
    assert tuning.tune_request(model, ((image,), {}))
    assert linux_graph_defaults.allows(model, image)


@pytest.mark.parametrize(("name", "threads"), [("Orin", 4), ("Jetson AGX Orin", 12), ("Jetson Orin NX", 8)])
def test_jetson_inherits_only_orin_workloads(monkeypatch: pytest.MonkeyPatch, name: str, threads: int) -> None:
    from fastforks._core import _measured_graphs as measured  # noqa: PLC0415

    model, image = _other_desktop(monkeypatch)
    monkeypatch.setattr(linux_graph_defaults, "_is_jetson", lambda _: True)
    monkeypatch.setattr(linux_graph_defaults, "_gpu_name", lambda _: name)
    monkeypatch.setattr(linux_graph_defaults, "_gpu_memory", lambda _: 3_900_000_000)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _: (8, 7))
    monkeypatch.setattr(torch, "get_num_threads", lambda: threads)
    assert not linux_graph_defaults.allows(model, image)
    key, profiles = next(iter(linux_graph_defaults.APPROVED.items()))
    tags = ("op@jetpack:sm_87",)
    orin = (*measured._TORCH_211_ORIN, tags, ("weight",))
    monkeypatch.setitem(linux_graph_defaults.APPROVED, key, (*profiles, orin))
    monkeypatch.setattr(model.backend, "kernels", tags)
    assert linux_graph_defaults.allows(model, image)
    monkeypatch.setattr(model.backend, "kernels", ("op@new:sm_87",))
    assert not linux_graph_defaults.allows(model, image)
    monkeypatch.setattr(model.backend, "kernels", tags)
    monkeypatch.setattr(linux_graph_defaults, "_is_jetson", lambda _: False)
    monkeypatch.setattr(linux_graph_defaults, "_gpu_name", lambda _: "NVIDIA A100")
    monkeypatch.setattr(linux_graph_defaults, "_gpu_memory", lambda _: 40 << 30)
    assert not linux_graph_defaults.allows(model, image)


def test_other_gpus_inherit_only_matching_platform_builds() -> None:
    from fastforks._core import _measured_graphs as measured  # noqa: PLC0415

    for key, profiles in measured.APPROVED.items():
        for source in profiles:
            jetson = source[:8] == measured._TORCH_211_ORIN
            if not jetson and source[:8] not in measured._IMAGE_HOSTS:
                continue
            name, threads, target = ("Jetson Orin NX", 8, "sm_87") if jetson else ("NVIDIA A100", source[7], "sm_80")
            tags = tuple(tag.replace(":sm_120", ":" + target) for tag in source[8])
            runtime = (source[0], name, *source[2:7], threads, tags, source[9])
            inferred = linux_graph_defaults._inferred_profile(profiles, runtime, target, jetson=jetson)
            assert inferred == source, key


def test_native_target_for_desktop_and_integrated_arm(monkeypatch: pytest.MonkeyPatch) -> None:
    device = torch.device("cuda:0")
    get_target = linux_graph_defaults._desktop_target.__wrapped__
    is_jetson = linux_graph_defaults._is_jetson.__wrapped__
    monkeypatch.setattr(torch.version, "hip", None)
    monkeypatch.setattr(linux_graph_defaults.platform, "machine", lambda: "x86_64")
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _: (8, 9))
    assert get_target(device) == "sm_89"
    assert not is_jetson(device)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _: (7, 5))
    assert get_target(device) is None
    monkeypatch.setattr(linux_graph_defaults.platform, "machine", lambda: "aarch64")
    assert get_target(device) is None
    props = SimpleNamespace(is_integrated=True)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda _: props)
    assert is_jetson(device)
    props.is_integrated = False
    assert not is_jetson(device)
