from __future__ import annotations

import contextlib
import dataclasses
import gc
import hashlib
import logging
import mmap
import os
import re
import sys
import time
import types
import weakref
from pathlib import Path

import numpy as np
import pytest
import torch

from fastforks import (
    Backend,
    BackendUnavailableError,
    CardError,
    InputError,
    KernelUnavailableError,
    OptionsError,
    stereo,
)
from fastforks._core import model as core_model
from fastforks._core import registry, shared_memory
from fastforks.stereo._runner import Runner

pytestmark = pytest.mark.usefixtures("card_min_size")  # tiny images through fake runners


@dataclasses.dataclass(frozen=True)
class Params:
    feature_channels: int
    num_transformer: int
    dim_expansion: int
    use_positivity: bool
    refine_iter: int
    cuda_graphs: bool


class Dummy(Runner):
    """Disparity = 10 x (left - right) on the red channel; returns padded maps like a real runner."""

    Params = Params
    calls: list[str] = []  # noqa: RUF012 - test log

    def __init__(self, ctx):
        super().__init__(ctx)
        Dummy.calls.append(ctx.mode)

    def __call__(self, left, right):
        assert left.dtype == torch.float32
        assert left.shape[-1] % 32 == 0  # the core padded it
        return {
            "disparity": (left - right)[:, 0] / 25.5,
            "confidence": torch.ones_like(left[:, 0]),
            "occlusion": left[:, 1],
        }


class Narrow(Dummy):
    batch = None

    def __call__(self, left, right):  # noqa: ARG002 - test stub
        return {"disparity": left[:, 0, :2]}  # too few rows


@pytest.fixture
def fake_runner(monkeypatch):
    runners = {"portable": Dummy, "kernels": Dummy}
    Dummy.calls = []
    monkeypatch.setattr(registry, "import_model", lambda _card: types.SimpleNamespace(RUNNERS=runners))
    return runners


def test_single_and_batch(fake_runner):
    m = stereo.load("s2m2-s", device="cpu")
    left = np.full((4, 5, 3), 200, np.uint8)
    right = np.full((4, 5, 3), 100, np.uint8)
    r = m(left, right)
    assert r.disparity.shape == (4, 5)
    torch.testing.assert_close(r.disparity, torch.full((4, 5), 1000 / 255))
    assert r.confidence is not None
    assert r.confidence.shape == (4, 5)
    assert set(r.extras) == {"occlusion"}
    assert r.model == "s2m2-s@1"
    assert r.backend == Backend("portable", "cpu", "float32", ())
    assert r.options == {}
    rb = m(np.stack([left, right]), np.stack([right, left]))
    assert rb.disparity.shape == (2, 4, 5)
    torch.testing.assert_close(rb.disparity[1], -r.disparity)


def test_shape_mismatch(fake_runner):
    m = stereo.load("s2m2-s", device="cpu")
    with pytest.raises(InputError, match="differ in shape"):
        m(np.zeros((4, 5, 3), np.uint8), np.zeros((4, 6, 3), np.uint8))


def test_output_shape_is_checked(fake_runner):
    fake_runner["portable"] = Narrow
    m = stereo.load("s2m2-s", device="cpu")
    with pytest.raises(CardError, match="expected"):
        m(np.zeros((4, 5, 3), np.uint8), np.zeros((4, 5, 3), np.uint8))


def test_kernels_fails_fast_on_cpu(fake_runner):
    with pytest.raises(KernelUnavailableError, match=r"needs a CUDA device.*use mode='auto'"):
        stereo.load("s2m2-s", mode="kernels", device="cpu")
    assert Dummy.calls == []  # nothing built, no weights touched


def test_auto_logs_choice(fake_runner, caplog):
    with caplog.at_level(logging.INFO, logger="fastforks.stereo"):
        m = stereo.load("s2m2-s", mode="auto", device="cpu")
    assert m.backend.mode == "portable"
    records = [r for r in caplog.records if "using portable" in r.getMessage()]
    assert [r.levelno for r in records] == [logging.INFO]  # once per load; WARNING only for a kernels failing on CUDA
    assert "kernels need a GPU; using portable" in caplog.text  # the CUDA libraries do not load on the CPU


def test_unknown_mode(fake_runner):
    with pytest.raises(OptionsError, match="mode must be 'portable', 'kernels' or 'auto', got 'turbo'"):
        stereo.load("s2m2-s", mode="turbo", device="cpu")  # runtime check


def test_batch_of_one_keeps_batch_dim(fake_runner):
    m = stereo.load("s2m2-s", device="cpu")
    one = np.full((1, 4, 5, 3), 200, np.uint8)
    assert m(one, one).disparity.shape == (1, 4, 5)
    assert m(one[0], one[0]).disparity.shape == (4, 5)


class SmallGpu(Dummy):
    """A GPU with room for two padded 32 x 32 inputs."""

    batch = None
    steps: list[int] = []  # noqa: RUF012 - test log

    def __call__(self, left, right):
        SmallGpu.steps.append(len(left))
        if left[:, 0].numel() > 2 * 32 * 32:
            msg = "CUDA out of memory. Tried to allocate 2.00 GiB"
            raise torch.OutOfMemoryError(msg)
        return super().__call__(left, right)


def test_a_batch_too_large_for_the_gpu_runs_in_smaller_steps(fake_runner, caplog):
    fake_runner["portable"] = SmallGpu
    SmallGpu.steps = []
    m = stereo.load("s2m2-s", device="cpu")
    left = np.random.default_rng(0).integers(0, 256, (7, 4, 5, 3), np.uint8)
    out = m(left, left[::-1].copy()).disparity
    assert SmallGpu.steps == [7, 3, 1] + [1] * 6
    torch.testing.assert_close(out, torch.stack([m(a, b).disparity for a, b in zip(left, left[::-1], strict=True)]))
    assert [r.getMessage()[-19:] for r in caplog.records] == ["running 3 at a time", "running 1 at a time"]
    SmallGpu.steps = []
    m(left[:2], left[:2])
    assert SmallGpu.steps == [1, 1]  # remembered
    with pytest.raises(torch.OutOfMemoryError) as e:
        m(np.zeros((40, 40, 3), np.uint8), np.zeros((40, 40, 3), np.uint8))
    if sys.version_info >= (3, 11):
        assert "smaller input" in e.value.__notes__[0]


def test_a_jetson_out_of_memory_error_is_recognised(fake_runner, caplog):
    class SmallJetson(SmallGpu):
        def __call__(self, left, right):
            try:
                return super().__call__(left, right)
            except torch.OutOfMemoryError:
                msg = 'NVML_SUCCESS == r INTERNAL ASSERT FAILED at "CUDACachingAllocator.cpp":1165, please report a bug'
                raise RuntimeError(msg) from None

    fake_runner["portable"] = SmallJetson
    SmallGpu.steps = []
    m = stereo.load("s2m2-s", device="cpu")
    left = np.zeros((7, 4, 5, 3), np.uint8)
    assert len(m(left, left).disparity) == 7
    assert SmallGpu.steps == [7, 3, 1] + [1] * 6
    assert len(caplog.records) == 2
    with pytest.raises(torch.OutOfMemoryError, match="smaller input"):
        m(np.zeros((40, 40, 3), np.uint8), np.zeros((40, 40, 3), np.uint8))


def test_a_failed_call_on_a_jetson_holds_no_tensors(fake_runner):
    """The second attempt, or a smaller batch, needs their memory (omni-dc kept 2.3 GB)."""
    held: list[weakref.ref[torch.Tensor]] = []

    class Full(Dummy):
        def __call__(self, left, right):
            x = left + right
            held.append(weakref.ref(x))
            msg = "NVML_SUCCESS == r INTERNAL ASSERT FAILED"
            raise RuntimeError(msg)

    fake_runner["portable"] = Full
    m = stereo.load("s2m2-s", device="cpu")
    image = np.zeros((4, 5, 3), np.uint8)
    gc.disable()
    try:
        with contextlib.suppress(torch.OutOfMemoryError):
            m(image, image)
        assert [r() for r in held] == [None]
    finally:
        gc.enable()


def test_a_jetson_gets_a_second_attempt_once_the_file_cache_is_free(fake_runner, monkeypatch):
    """Calls, batches (before they are split) and loads: `make_room` once, then the same again."""
    room = [1]

    def make_room(_device) -> bool:
        return bool(room) and room.pop() > 0

    monkeypatch.setattr(core_model, "hidden_room", lambda _device: sum(room))
    monkeypatch.setattr(core_model, "make_room", make_room)

    class Crowded(Dummy):
        batch = None
        steps: list[int] = []  # noqa: RUF012 - test log

        def __call__(self, left, right):
            Crowded.steps.append(len(left))
            if room:
                msg = "CUDA out of memory. Tried to allocate 2.00 GiB"
                raise torch.OutOfMemoryError(msg)
            return super().__call__(left, right)

    fake_runner["portable"] = Crowded
    m = stereo.load("s2m2-s", device="cpu")
    left = np.zeros((7, 4, 5, 3), np.uint8)
    assert len(m(left, left).disparity) == 7
    assert Crowded.steps == [7, 7]  # not split
    room.append(1)
    m(left[0], left[0])
    assert Crowded.steps == [7, 7, 1, 1]
    fake_runner["portable"] = SmallGpu  # really too large: the error after the second attempt
    room.append(1)
    SmallGpu.steps = []
    with pytest.raises(torch.OutOfMemoryError):
        stereo.load("s2m2-s", device="cpu")(np.zeros((40, 40, 3), np.uint8), np.zeros((40, 40, 3), np.uint8))
    assert SmallGpu.steps == [1, 1]


@pytest.mark.gpu
@pytest.mark.skipif(sys.platform != "linux", reason="Linux memory statistics")
def test_make_room_frees_the_file_cache(monkeypatch):
    if not torch.cuda.is_available():
        pytest.skip("needs CUDA")
    device = torch.device("cuda")
    if not torch.cuda.get_device_properties(device).is_integrated:
        assert not shared_memory.make_room(device)
        return
    monkeypatch.setattr(shared_memory, "_WORTH", 0)
    size = shared_memory.hidden_room(device)
    if not size:
        pytest.skip("the memory is free or in use")
    assert shared_memory.make_room(device)
    assert shared_memory._meminfo()[0] > 0.9 * size


@pytest.mark.skipif(sys.platform != "linux", reason="Linux memory statistics")
def test_files_make_way_drops_a_mapped_file(tmp_path, monkeypatch):
    path, size = tmp_path / "weights", 64 << 20
    path.write_bytes(os.urandom(size))
    with path.open("rb") as f:
        os.fsync(f.fileno())  # dirty pages stay
        with mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as m:
            digest = hashlib.sha256(m).digest()  # maps every page

            def resident() -> int:
                kb = re.search(
                    rf"{re.escape(str(path))}\n(?:.*\n)*?Rss: +(\d+) kB", Path("/proc/self/smaps").read_text()
                )
                assert kb
                return int(kb[1]) << 10

            assert resident() > 0.9 * size
            monkeypatch.setattr(shared_memory, "_KEEP", 1 << 60)
            with shared_memory.files_make_way([path]):
                time.sleep(0.2)
            assert resident() < 0.1 * size
            assert hashlib.sha256(m).digest() == digest


class PixelBudget(Dummy):
    batch = None
    batch_pixels = 45  # two 4 x 5 inputs per call
    sizes: list[int] = []  # noqa: RUF012 - test log

    def __call__(self, left, right):
        PixelBudget.sizes.append(left.shape[0])
        return super().__call__(left, right)


def test_batch_pixels_chunk_a_batch(fake_runner):
    fake_runner["portable"] = PixelBudget
    PixelBudget.sizes = []
    m = stereo.load("s2m2-s", device="cpu")
    left = np.full((5, 4, 5, 3), 200, np.uint8)
    assert m(left, left // 2).disparity.shape == (5, 4, 5)
    assert PixelBudget.sizes == [2, 2, 1]
    big = np.full((3, 8, 10, 3), 200, np.uint8)  # 80 px: more than the budget, still one per call
    PixelBudget.sizes = []
    m(big, big)
    assert PixelBudget.sizes == [1, 1, 1]


class Mobile(Dummy):
    """A MobileNet-like block (depthwise + pointwise conv, ReLU6) on the left image; records the autocast state."""

    seen: list[bool] = []  # noqa: RUF012 - test log

    def __init__(self, ctx):
        super().__init__(ctx)
        torch.manual_seed(0)
        self.net = torch.nn.Sequential(
            torch.nn.Conv2d(3, 3, 3, padding=1, groups=3),
            torch.nn.Conv2d(3, 8, 1),
            torch.nn.ReLU6(),
            torch.nn.Conv2d(8, 1, 1),
        ).eval()

    def __call__(self, left, right):  # noqa: ARG002 - test stub
        Mobile.seen.append(torch.is_autocast_enabled("cpu"))
        return {"disparity": self.net(left * 0.37)[:, 0]}


def test_inherited_autocast_does_not_change_results(monkeypatch):
    """A caller's CPU bf16 autocast is off inside the call: the float32 result equals the one without it."""
    monkeypatch.setattr(registry, "import_model", lambda _card: types.SimpleNamespace(RUNNERS={"portable": Mobile}))
    m = stereo.load("s2m2-s", device="cpu")
    left = np.random.default_rng(0).integers(0, 256, (32, 48, 3), np.uint8)
    Mobile.seen = []
    plain = m(left, left).disparity
    with torch.autocast("cpu", dtype=torch.bfloat16):
        mixed = m(left, left).disparity
        assert torch.is_autocast_enabled("cpu")  # the caller's state is back after the call
    assert Mobile.seen == [False, False]
    assert mixed.dtype == torch.float32
    torch.testing.assert_close(mixed, plain, rtol=0, atol=0)


def test_options(monkeypatch):
    @dataclasses.dataclass(frozen=True)
    class P:
        iters: int

    class Iters(Runner):
        Params = P

        def __call__(self, left, right):  # noqa: ARG002 - test stub
            return {"disparity": torch.full_like(left[:, 0], float(self.ctx.params.iters))}

    monkeypatch.setattr(registry, "import_model", lambda _card: types.SimpleNamespace(RUNNERS={"portable": Iters}))
    img = np.zeros((4, 5, 3), np.uint8)
    r = stereo.load("raft-stereo-sceneflow", device="cpu")(img, img)
    assert r.options == {}
    assert float(r.disparity[0, 0]) == 32
    r = stereo.load("raft-stereo-sceneflow", device="cpu", iters=7)(img, img)
    assert r.options == {"iters": 7}
    assert float(r.disparity[0, 0]) == 7
    assert stereo.load("raft-stereo-sceneflow", device="cpu", iters=32).options == {}
    with pytest.raises(OptionsError, match="unknown option"):
        stereo.load("raft-stereo-sceneflow", device="cpu", iter=7)
    with pytest.raises(OptionsError) as e:
        stereo.load("raft-stereo-sceneflow", device="cpu", iter=7)
    assert "raft-stereo-sceneflow" in str(e.value)
    assert "did you mean 'iters'" in str(e.value)
    assert "valid options: iters" in str(e.value)
    with pytest.raises(OptionsError, match="must be int"):
        stereo.load("raft-stereo-sceneflow", device="cpu", iters="7")
    with pytest.raises(OptionsError, match="must be >= 1, got -3"):
        stereo.load("raft-stereo-sceneflow", device="cpu", iters=-3)


def test_params_must_match_card(monkeypatch):
    @dataclasses.dataclass(frozen=True)
    class Few:
        feature_channels: int

    class Bad(Dummy):
        Params = Few

    monkeypatch.setattr(registry, "import_model", lambda _card: types.SimpleNamespace(RUNNERS={"portable": Bad}))
    with pytest.raises(CardError, match="do not match"):
        stereo.load("s2m2-s", device="cpu")


@pytest.mark.parametrize("task", ["stereo"])
def test_every_card_builds_its_params(task):
    """Card params and options fit each family's `Params` (imports model code, builds no network)."""
    for card, v in registry.cards(task).values():
        for mode in card.modes:
            cls = core_model.runner_class(card, mode)
            core_model.make_params(cls.Params, card, v, {})


@pytest.mark.parametrize("task", registry.TASKS)
def test_mps_dtypes_are_implemented(task):
    """A card's MPS dtypes are dtypes its portable runner implements."""
    for card, _ in registry.cards(task).values():
        if card.portable_mps_dtypes:
            runner = core_model.runner_class(card, "portable")
            implemented = runner.mps_dtypes if runner.mps_dtypes is not None else runner.dtypes
            assert set(card.portable_mps_dtypes) - {"float32"} <= set(implemented), card.family


def test_pi3x_mps_autocast_does_not_enable_cuda_float16():
    card, _ = registry.resolve("multiview", "pi3x")
    runner = core_model.runner_class(card, "portable")
    assert core_model.compute_dtype(card, runner, "portable", torch.device("mps"), want="float16") == "float16"
    with pytest.raises(OptionsError, match="float16"):
        core_model.compute_dtype(card, runner, "portable", torch.device("cuda"), want="float16")


@pytest.mark.parametrize("task", registry.TASKS)
def test_metal_kernels_have_an_mps_runner(task):
    """A family with Metal kernels has a `kernels_mps` runner in its kernels dtype; `runner_class` picks it on MPS."""
    mps = torch.device("mps")
    for card, _ in registry.cards(task).values():
        if card.mps_kernel_libs:
            runner = core_model.runner_class(card, "kernels", mps)
            assert runner is registry.import_model(card).RUNNERS["kernels_mps"], card.family
            assert card.kernels_dtype_on(mps) in runner.dtypes, card.family
            assert core_model.runner_class(card, "kernels", torch.device("cuda")) is not runner, card.family


def test_metal_library_needs_mps():
    from fastforks.kernels import stereo_metal  # noqa: PLC0415

    with pytest.raises(KernelUnavailableError, match="Apple MPS only"):
        stereo_metal.load(torch.device("cpu"))


@pytest.mark.mps
@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="no MPS")
def test_kernels_on_mps_without_metal_kernels():
    card = stereo.model_card("s2m2-s")
    assert "kernels" in card.modes
    assert not card.mps_kernel_libs
    with pytest.raises(BackendUnavailableError, match="no Metal kernels"):
        stereo.load("s2m2-s", mode="kernels", device="mps")


def test_kernels_one_device_per_process(monkeypatch):
    monkeypatch.setattr(core_model, "_KERNELS_DEVICE", [])
    core_model.claim_kernels_device(torch.device("cuda:1"), check=True)  # a build that may fail claims nothing
    core_model.claim_kernels_device(torch.device("cuda:0"))
    core_model.claim_kernels_device(torch.device("cuda:0"))
    with pytest.raises(BackendUnavailableError, match="one process per GPU"):
        core_model.claim_kernels_device(torch.device("cuda:1"))


@pytest.mark.parametrize(
    ("device", "match"),
    [
        ("gpu", "invalid device 'gpu'"),
        ("cuda", "has no usable CUDA GPU .*device='cpu'"),
        ("cuda:3", "has no usable CUDA GPU"),
    ],
)
def test_device_errors(monkeypatch, device, match):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(OptionsError, match=match):
        core_model.resolve_device(device)
    assert core_model.resolve_device(None) == torch.device("cpu")


@pytest.mark.parametrize(("hip", "user", "want"), [("7.17", None, "1"), ("7.17", "0", "0"), (None, None, None)])
def test_amd_convolutions_keep_channels_last(monkeypatch, hip, user, want):
    """Set for ROCm PyTorch only, and never over the user's own value."""
    name = "PYTORCH_MIOPEN_SUGGEST_NHWC"
    monkeypatch.setenv(name, user or "")  # restores what the call sets
    if user is None:
        monkeypatch.delenv(name)
    monkeypatch.setattr(torch.version, "hip", hip)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    assert core_model.resolve_device(None) == torch.device("cuda", 0)
    assert os.environ.get(name) == want


def test_an_nvidia_gpu_that_torch_cannot_use_is_named_once(monkeypatch, caplog):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    monkeypatch.setattr(core_model, "driver_with_gpu", lambda: (12, 8))
    core_model._explain_cpu.cache_clear()
    core_model.resolve_device("cpu")
    assert not caplog.messages
    for _ in range(2):
        core_model.resolve_device(None)
    assert len(caplog.messages) == 1
    assert "up to CUDA 12.8" in caplog.messages[0]
    assert "whl/cu126`" in caplog.messages[0]
    for hidden, gpu in ((True, (12, 8)), (False, None)):  # hidden on purpose; no GPU
        core_model._explain_cpu.cache_clear()
        monkeypatch.setattr(core_model, "driver_with_gpu", lambda gpu=gpu: gpu)
        with monkeypatch.context() as m:
            if hidden:
                m.setenv("CUDA_VISIBLE_DEVICES", "")
            core_model.resolve_device(None)
    assert len(caplog.messages) == 1
    core_model._explain_cpu.cache_clear()


def test_load_device_error_names_mlx():
    card, _ = registry.resolve("stereo", "psmnet-sceneflow")
    with pytest.raises(OptionsError, match=r"invalid device 'mlx:0'.*'mlx'"):
        core_model.resolve_device("mlx:0", card)


def test_device_index_out_of_range(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    with pytest.raises(OptionsError, match="has 1 CUDA device"):
        core_model.resolve_device("cuda:1")


def test_arguments_are_checked_before_user_weights(fake_runner, tmp_path, caplog):
    weights = tmp_path / "w.pt"
    weights.write_bytes(b"0")
    for bad in ({"mode": "bogus"}, {"dtype": "int3"}, {"nope": 1}):
        with caplog.at_level(logging.WARNING), pytest.raises(OptionsError):
            stereo.load("s2m2-s", device="cpu", weights=weights, **bad)
    with caplog.at_level(logging.WARNING), pytest.raises(OptionsError):
        stereo.load("s2m2-s", device="bogus", weights=weights)
    assert not [r for r in caplog.records if r.levelno >= logging.WARNING]  # no "unverified weights" warning


def test_top_level_load_class_names(monkeypatch):
    import fastforks  # noqa: PLC0415
    from fastforks import classification  # noqa: PLC0415

    with pytest.raises(OptionsError, match="class_names= is for classifiers; 's2m2-s' is a stereo model"):
        fastforks.load("s2m2-s", class_names=["a"])
    seen = {}
    monkeypatch.setattr(classification, "load", lambda model, **kw: seen.update(kw, model=model))
    fastforks.load("alexnet.tv_in1k", class_names=("a", "b"))
    assert seen["model"] == "alexnet.tv_in1k"
    assert seen["class_names"] == ("a", "b")


def test_class_names_are_read_only():
    from fastforks.classification import ClassificationModel  # noqa: PLC0415

    prop = ClassificationModel.class_names
    assert isinstance(prop, property)
    assert prop.fset is None
