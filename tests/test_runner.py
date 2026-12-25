from __future__ import annotations

import types

import pytest
import torch

from fastforks._core import model as core_model
from fastforks._core.cards import Io
from fastforks._core.errors import CardError
from fastforks.stereo._runner import Crop, Runner, crop, pad_to, pad_widths, scale
from fastforks.stereo.models.s2m2.model import Portable as S2M2Portable
from fastforks.stereo.models.s2m2.model import image_pad


class R(Runner):
    dtypes = ("float32", "float16")

    def __call__(self, left, right):  # noqa: ARG002 - test stub
        return {"disparity": left[:, 0]}


def card(dtype, kernels_dtype="float16"):
    return types.SimpleNamespace(
        family="fam", portable_cuda_dtype=dtype, kernels_dtype=kernels_dtype, kernels_dtype_on=lambda _: kernels_dtype
    )


def test_dtype_pick():
    cpu, cuda = torch.device("cpu"), torch.device("cuda:0")
    assert core_model.compute_dtype(card("float16"), R, "portable", cpu) == "float32"
    assert core_model.compute_dtype(card("float16"), R, "portable", cuda) == "float16"
    assert core_model.compute_dtype(card("float16"), R, "kernels", cuda) == "float16"
    with pytest.raises(CardError, match="fam: portable cuda_dtype 'bfloat16' not implemented"):
        core_model.compute_dtype(card("bfloat16"), R, "portable", cuda)


@pytest.mark.parametrize(("h", "w"), [(32, 32), (33, 47), (1, 1)])
@pytest.mark.parametrize("mode", ["centre", "top_right", "bottom_right"])
@pytest.mark.parametrize("fill", ["replicate", "zero"])
def test_pad_roundtrip(h, w, mode, fill):
    io = Io(pad_multiple=32, pad_mode=mode, pad_fill=fill)
    x = torch.randn(1, 2, h, w)
    y, region = pad_to(x, io)
    assert y.shape[-2] % 32 == 0
    assert y.shape[-1] % 32 == 0
    assert torch.equal(crop(y, region), x)


def test_pad_matches_upstream_padder():
    # upstream InputPadder('sintel'): [pw // 2, pw - pw // 2, ph // 2, ph - ph // 2]
    assert pad_widths(33, 47, Io()) == (8, 9, 15, 16)
    assert pad_widths(33, 47, Io(pad_mode="top_right")) == (0, 17, 31, 0)
    assert pad_widths(33, 47, Io(pad_mode="bottom_right")) == (0, 17, 0, 31)


def test_scale():
    x = torch.full((1, 3, 2, 2), 0.5)
    assert torch.equal(scale(x, Io(input="0-255")), x * 255.0)
    assert torch.equal(scale(x, Io(input="0-1")), x)
    want = (0.5 - torch.tensor([0.485, 0.456, 0.406])) / torch.tensor([0.229, 0.224, 0.225])
    torch.testing.assert_close(scale(x, Io(input="imagenet"))[0, :, 0, 0], want)


@pytest.mark.parametrize(("h", "w"), [(5, 7), (31, 64), (40, 33)])
def test_s2m2_image_pad_small(h, w):
    x = torch.rand(1, 3, h, w)
    runner = types.SimpleNamespace(ctx=types.SimpleNamespace(io=Io(pad_multiple=32)))
    y, region = S2M2Portable.pad(runner, x)  # pad reads only ctx.io
    assert y.shape[-2] % 32 == 0
    assert y.shape[-1] % 32 == 0
    assert torch.equal(y, image_pad(x, 32))
    assert torch.equal(crop(y, region), x)
    assert isinstance(region, Crop)


def test_scale_constants_ignore_the_default_dtype():
    x = torch.full((1, 3, 2, 2), 0.5)
    io = Io(input="imagenet")
    want = scale(x, io)
    torch.set_default_dtype(torch.float64)
    try:
        during = scale(x, io)
    finally:
        torch.set_default_dtype(torch.float32)
    after = scale(x, io)
    assert want.dtype == during.dtype == after.dtype == torch.float32
    assert torch.equal(want, during)
    assert torch.equal(want, after)


@pytest.mark.parametrize(
    ("platform", "replay", "sizes"),
    [("win32", True, [1, 1, 1, 1, 1]), ("win32", False, [2, 2, 1]), ("linux", True, [2, 2, 1])],
)
def test_graph_batch_only_while_graphs_replay(monkeypatch, platform, replay, sizes):
    """`graph_batch` (one input per captured graph) applies only while graphs replay; else `batch_pixels` batches.

    On Linux graphs of any batch are timed.
    """
    import contextlib  # noqa: PLC0415
    import functools  # noqa: PLC0415

    monkeypatch.setattr(core_model, "sys", types.SimpleNamespace(platform=platform))
    monkeypatch.setattr(core_model, "graph_replay_allowed", lambda: replay)
    runner = types.SimpleNamespace(batch=None, batch_pixels=2 * 4 * 4, graph_batch=1)
    stub = types.SimpleNamespace(_runner=runner, _session=lambda **_: contextlib.nullcontext(), _fits=None)
    stub._steps = functools.partial(core_model.Model._steps, stub)
    seen = []

    def fn(x):
        seen.append(x.shape[0])
        return {"y": x + 1}

    x = torch.zeros(5, 3, 4, 4)
    out = core_model.Model._batched(stub, fn, x)
    assert seen == sizes
    torch.testing.assert_close(out["y"], x + 1)


def _build_context(device="cuda", **kwargs):
    from fastforks._core.runner import Context  # noqa: PLC0415

    return Context(
        card("float16"), types.SimpleNamespace(ref="net@1"), "portable", torch.device(device), "float16", None, **kwargs
    )


def test_checkpoint_build_direct_storage_and_dtype():
    from fastforks._core.deferred_init import deferred_init  # noqa: PLC0415

    w = torch.eye(3)
    state = {"weight": w, "bias": torch.ones(3, dtype=torch.float16), "other.item": torch.empty(0)}
    with deferred_init(), _build_context().checkpoint_build(unused=("other.",)) as load:
        net = torch.nn.Linear(3, 3)
        load(net, state)
    assert net.weight.data_ptr() == w.data_ptr()
    assert net.bias.dtype == torch.float32
    assert torch.equal(net(torch.ones(3)), torch.full((3,), 2.0))


@pytest.mark.parametrize(
    ("device", "kwargs"), [("cpu", {}), ("cuda", {"user_weights": ()}), ("cuda", {"user_state": {}})]
)
def test_checkpoint_build_private_storage(device, kwargs):
    w = torch.eye(3)
    with _build_context(device, **kwargs).checkpoint_build() as load:
        net = torch.nn.Linear(3, 3, bias=False)
        load(net, {"weight": w})
    assert net.weight.data_ptr() != w.data_ptr()
    assert torch.equal(net.weight, w)


def test_checkpoint_build_rejects_unfilled_and_missing_parameters():
    from fastforks._core.errors import CheckpointMismatchError, WeightsError  # noqa: PLC0415

    with pytest.raises(WeightsError, match="uninitialized tensor"), _build_context().checkpoint_build():
        _net = torch.nn.Linear(3, 3)
    with pytest.raises(CheckpointMismatchError, match="bias"), _build_context().checkpoint_build() as load:
        load(torch.nn.Linear(3, 3), {"weight": torch.eye(3)})


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_checked_checkpoint_build_keeps_user_weight_checks(device):
    from fastforks._core.errors import CheckpointMismatchError  # noqa: PLC0415

    ctx = _build_context(device, user_state={})
    w = torch.eye(3)
    with ctx.checkpoint_build(checked=True) as load:
        net = torch.nn.Linear(3, 3, bias=False)
        load(net, {"net.weight": w})
    assert net.weight.data_ptr() != w.data_ptr()
    assert torch.equal(net.weight, w)
    with pytest.raises(CheckpointMismatchError, match="bias"), ctx.checkpoint_build(checked=True) as load:
        load(torch.nn.Linear(3, 3), {"weight": w})
