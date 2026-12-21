"""Calibration on example calls, including a one-image list of detection results."""

from types import SimpleNamespace
from typing import TYPE_CHECKING, cast

import numpy as np
import pytest
import torch
from PIL import Image

from fastforks._core import _graph_tuning as tuning
from fastforks._core import linux_graph_defaults as defaults

if TYPE_CHECKING:
    from fastforks._core.model import Model


@pytest.mark.parametrize(
    ("task", "keyword"),
    [("matting", "trimap"), ("matting", "mask"), ("depth", "prompt_depth"), ("restoration", "mask")],
)
def test_guided_request_keys_match_public_calls(task: str, keyword: str) -> None:
    image, guide = torch.rand(1, 3, 5, 6), torch.rand(5, 6)
    key = tuning._workload(task, ((image,), {keyword: guide}))
    assert isinstance(key, defaults.ImageGuide)
    assert key.image is image
    assert key.guide is guide
    assert key.keyword == keyword
    assert tuning._workload(task, ((image,), {keyword: guide, "intrinsics": guide})) is None


def test_snapshot_of_one_image_batch_owns_output_values() -> None:
    boxes = torch.rand(3, 4)
    output = SimpleNamespace(_tensors=lambda: {"boxes": boxes})
    before = tuning._snapshot([output])
    assert tuning._matches(before, tuning._snapshot(output))
    boxes.zero_()
    assert not tuning._matches(before, tuning._snapshot([output]))
    assert not tuning._snapshot([output, output])
    assert not tuning._snapshot([])


def test_tuning_requires_a_change_in_predictions(monkeypatch: pytest.MonkeyPatch) -> None:
    class Fake:
        _device = torch.device("cpu")

        def __call__(self, _image: torch.Tensor) -> list[SimpleNamespace]:
            return [SimpleNamespace(_tensors=lambda: {"boxes": torch.empty(0, 4)})]

    monkeypatch.setattr(tuning, "_trial", lambda *_: pytest.fail("no useful prediction to test"))
    assert not tuning._compare(cast("Model", Fake()), ((torch.rand(1, 3, 5, 6),), {}))


def test_example_tuning_uses_tensor_layout_without_benchmark_inputs(monkeypatch: pytest.MonkeyPatch) -> None:
    image = torch.zeros(3, 5, 6, dtype=torch.uint8)
    boxes = torch.rand(2, 4)
    model = cast(
        "Model",
        SimpleNamespace(
            _device=image.device,
            _runner=SimpleNamespace(release_graphs=lambda: None),
            weights=None,
            options={},
            backend=SimpleNamespace(mode="kernels", dtype="float16"),
            card=SimpleNamespace(task="pose"),
            variant=SimpleNamespace(ref="rtmpose-t@1"),
        ),
    )
    monkeypatch.setattr(tuning, "bench_inputs", lambda *_: pytest.fail("unexpected synthetic input"))
    seen = []
    monkeypatch.setattr(tuning, "_measure", lambda _model, key, *_: seen.append(key) is None)
    assert tuning.tune_request(model, ((image,), {"boxes": boxes}))
    assert seen == [defaults._workload_key(model, defaults.PoseBoxes(image, boxes), image.device)]
    assert not tuning.tune_request(model, ((image,), {"boxes": boxes, "intrinsics": boxes}))
    assert not tuning.tune_request(model, ((image,), {"boxes": boxes.tolist()}))
    assert not tuning.tune_request(model, ((image[:, 1:],), {"boxes": boxes}))
    assert len(seen) == 1


@pytest.mark.parametrize("count", [2, 4])
@pytest.mark.parametrize("dim", [-1, -2])
def test_tuning_preserves_adjacent_frames(count: int, dim: int) -> None:
    frames = torch.rand(count, 7, 9, 3).permute(0, 3, 1, 2)
    first, second = frames[:-1], frames[1:]
    (left, right), _ = tuning._flipped(((first, second), {}), dim)
    original = defaults._adjacent_rgb_pair(defaults.ImagePair(first, second), frames.device)
    assert original is not None
    assert defaults._adjacent_rgb_pair(defaults.ImagePair(left, right), frames.device) == original
    assert torch.equal(left, first.flip([dim]))
    assert torch.equal(right, second.flip([dim]))


def test_tuning_flips_guides_and_preserves_box_coordinates() -> None:
    image, guide = torch.rand(1, 3, 8, 9), torch.rand(4, 5)
    boxes = torch.tensor([[2.0, 3.0, 7.0, 6.0], [1.0, 2.0, 3.0, 4.0]])
    _, guided = tuning._flipped(((image,), {"prompt_depth": guide}), -1)
    _, pose = tuning._flipped(((image[0],), {"boxes": boxes}), -1)
    assert torch.equal(guided["prompt_depth"], guide.flip(-1))
    assert torch.equal(pose["boxes"], boxes.flip(0))


def _image_model(task: str) -> "Model":
    return cast(
        "Model",
        SimpleNamespace(
            _device=torch.device("cuda"),
            _runner=SimpleNamespace(release_graphs=lambda: None),
            weights=None,
            options={},
            backend=SimpleNamespace(mode="kernels", dtype="float16"),
            card=SimpleNamespace(task=task),
            variant=SimpleNamespace(ref="model@1"),
        ),
    )


@pytest.mark.parametrize("task", ["features", "classification", "detection"])
@pytest.mark.parametrize("readonly", [True, False])
def test_numpy_calibration(task: str, *, readonly: bool, monkeypatch: pytest.MonkeyPatch) -> None:
    model = _image_model(task)
    image = np.arange(90, dtype=np.uint8).reshape(5, 6, 3)
    image.flags.writeable = not readonly
    seen = []
    monkeypatch.setattr(tuning, "_measure", lambda _model, key, *_: seen.append(key) is None)
    assert tuning.tune_request(model, ((image,), {}))
    layout = "u8-hwc-numpy-readonly" if readonly else "u8-hwc-numpy"
    assert seen == [("model@1", "kernels", "float16", layout, (5, 6))]
    for dim, expected in ((-1, image[:, ::-1]), (-2, image[::-1])):
        (flipped,), kw = tuning._flipped(((image,), {}), dim)
        assert not kw
        assert np.array_equal(flipped, expected)
        assert defaults._workload_key(model, flipped, model._device) == seen[0]
    for other in (image[None], image[:, 1:], image[:, ::-1], image[:, :, 0], image.astype(np.float32)):
        assert not tuning.tune_request(model, ((other,), {}))
    assert not tuning.tune_request(model, ((image,), {"boxes": torch.zeros(2, 4)}))
    assert not tuning.tune_request(model, ((image, image), {}))
    assert defaults._image_key(("model@1", "kernels", "float16"), image, model._device, task="depth") is None
    assert len(seen) == 1


@pytest.mark.parametrize("task", ["features", "classification", "detection"])
def test_pillow_calibration_is_specific_to_rgb_images(task: str, monkeypatch: pytest.MonkeyPatch) -> None:
    model = _image_model(task)
    rgb = np.arange(90, dtype=np.uint8).reshape(5, 6, 3)
    image = Image.fromarray(rgb)
    seen = []
    monkeypatch.setattr(tuning, "_measure", lambda _model, key, *_: seen.append(key) is None)
    assert tuning.tune_request(model, ((image,), {}))
    assert seen == [("model@1", "kernels", "float16", "u8-pillow-rgb", (5, 6))]
    assert defaults._workload_key(model, np.asarray(image), model._device) != seen[0]
    for dim, expected in ((-1, rgb[:, ::-1]), (-2, rgb[::-1])):
        (flipped,), kw = tuning._flipped(((image,), {}), dim)
        assert not kw
        assert np.array_equal(np.asarray(flipped), expected)
        assert defaults._workload_key(model, flipped, model._device) == seen[0]
    for other in (image.convert("L"), image.convert("RGBA"), image.convert("P"), "image.png"):
        assert not tuning.tune_request(model, ((other,), {}))
    assert not tuning.tune_request(model, ((image,), {"boxes": torch.zeros(2, 4)}))
    assert defaults._image_key(("model@1", "kernels", "float16"), image, model._device, task="depth") is None
    assert np.array_equal(np.asarray(image), rgb)
    assert len(seen) == 1


def test_restoration_calibration_pins_full_image_and_tile(monkeypatch: pytest.MonkeyPatch) -> None:
    image = torch.rand(1, 3, 113, 127)
    model = cast(
        "Model",
        SimpleNamespace(
            _device=image.device,
            _runner=SimpleNamespace(release_graphs=lambda: None),
            weights=None,
            options={},
            backend=SimpleNamespace(mode="kernels", dtype="float16"),
            card=SimpleNamespace(task="restoration"),
            variant=SimpleNamespace(ref="nafnet-sidd@1"),
        ),
    )
    seen = []
    monkeypatch.setattr(tuning, "_measure", lambda _model, key, *_: seen.append(key) is None)
    for side in (64, 96):
        inputs = ((image,), {"tile": side})
        assert tuning.tune_request(model, inputs)
        (flipped,), options = tuning._flipped(inputs, -1)
        assert torch.equal(flipped, image.flip(-1))
        assert options == {"tile": side}
    assert seen[0] != seen[1]
    assert seen[0] != defaults._workload_key(model, image, image.device)
    other = defaults.TiledImage(image[:, :, :-1].contiguous(), 64)
    assert seen[0] != defaults._workload_key(model, other, image.device)
    for invalid in ({"tile": True}, {"tile": 128}, {"tile": 64, "mask": image}, {"tile": 64.0}):
        assert not tuning.tune_request(model, ((image,), invalid))
    assert len(seen) == 2
