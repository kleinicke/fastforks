"""One resident-weight budget per model across independently streamed sequences."""

import threading
from itertools import accumulate

import pytest
import torch

from fastforks._core.model import Model
from fastforks.shared.host_blocks import (
    HostBlocks,
    StreamedModuleList,
    cache_weights,
    collect_blocks,
    image_groups,
    interleave,
)


def _group(sizes: list[int], pinned: int) -> HostBlocks:
    # Metadata alone exercises the planner without allocating or page-locking host memory.
    group = object.__new__(HostBlocks)
    group.sizes = sizes
    group.starts = list(accumulate(sizes, initial=0))[:-1]
    group.pinned = pinned
    group.layout = [[] for _ in sizes]
    group.kept = {}
    group.captured = False
    group._lock = threading.Lock()
    return group


def test_cache_budget() -> None:
    a, b = _group([10] * 4, 40), _group([10] * 4, 20)
    assert cache_weights([a, b], 20) == 20
    assert not a.kept
    assert list(b.kept) == [2, 3]
    assert cache_weights([a, b], 40) == 40
    assert list(a.kept) == [2]
    assert list(b.kept) == [1, 2, 3]
    b.captured = True
    assert cache_weights([a, b], 40) == 40
    with pytest.raises(RuntimeError, match="graph"):
        cache_weights([a, b], 0)
    assert list(a.kept) == [2]  # no partial updates
    b.captured = False
    assert cache_weights([a, b], 0) == 0
    assert not a.kept
    assert not b.kept


def test_unequal_blocks() -> None:
    groups = [_group([24, 12, 24, 76], 200), _group([8, 12, 44, 24, 8], 60)]
    for budget in range(250):
        used = cache_weights(groups, budget)
        kept = sum(group.sizes[i] for group in groups for i in group.kept)
        assert used == kept <= budget
        assert all(
            size > budget - used for group in groups for i, size in enumerate(group.sizes) if i not in group.kept
        )


def test_keep_fills_an_uneven_budget() -> None:
    group = _group([256, 512, 768, 1024], 2560)
    # The evenly spaced choice lands on the last block, which is too large.
    assert group.keep(512) == 512
    assert list(group.kept) == [1]


def test_model_budget() -> None:
    model = object.__new__(Model)
    model._lock = threading.Lock()
    model._streamed_blocks = []
    assert model.cache_streamed_weights(32) == 0
    with pytest.raises(ValueError, match="non-negative"):
        model.cache_streamed_weights(-1)
    model._streamed_blocks = [_group([1 << 20] * 3, 3 << 20)]
    assert model.cache_streamed_weights(2) == 2 << 20
    assert model.cache_streamed_weights(0) == 0


@pytest.mark.gpu
def test_collection_and_staging() -> None:
    def make() -> HostBlocks:
        blocks = [{str(i): (torch.uint8, torch.Size([size]))} for i, size in enumerate([256, 1024, 256, 512])]

        def fill(key: str, dst: torch.Tensor) -> None:
            dst.fill_(int(key) + 1)

        return HostBlocks(blocks, fill)

    with collect_blocks() as groups:
        a = make()
        with collect_blocks() as child:
            b = make()
        c = make()
    assert groups == [a, c]
    assert child == [b]
    streams = [torch.cuda.Stream(), torch.cuda.Stream()]
    for budget in [0, 256, 1024, 1536, 2048, 0]:
        assert cache_weights([a], budget) <= budget
        values = []
        for stream in streams:
            with torch.cuda.stream(stream):
                values.extend(v.clone() for block in a.run(stream.device) for v in block.values())
        for stream in streams:
            stream.synchronize()
        for i, v in enumerate(values):
            assert (v.cpu() == i % 4 + 1).all()
        streamed = [size for i, size in enumerate(a.sizes) if i not in a.kept]
        assert [x.numel() for x in a.dev] == [max(streamed[j::2]) for j in range(min(2, len(streamed)))]


@pytest.mark.gpu
def test_streamed_shell_restores_weights_after_failure() -> None:
    class Block(torch.nn.Module):
        offset: torch.Tensor

        def __init__(self) -> None:
            super().__init__()
            self.linear = torch.nn.Linear(4, 4, bias=False)
            self.tied = self.linear.weight
            self.register_buffer("offset", torch.arange(4.0), persistent=False)

        def forward(self, x: torch.Tensor, *, fail: bool) -> torch.Tensor:
            assert self.linear.weight is self.tied
            assert self.offset.is_cuda
            if fail:
                msg = "interrupt the block"
                raise ValueError(msg)
            return self.linear(x) + self.offset

    block = Block()
    device = torch.device("cuda")
    with torch.inference_mode():
        x = torch.randn(2, 4)
        expected = torch.nn.functional.linear(x.to(device), block.tied.to(device)).cpu() + block.offset
        staged = StreamedModuleList([block], device)
        assert len(staged.host.layout[0]) == 2  # one copy of the tied weight
        for budget in (0, 4096, 0):
            cache_weights([staged.host], budget)
            for run in staged:
                with pytest.raises(ValueError, match="interrupt the block"):
                    run(x.to(device), fail=True)
            assert all(p.is_meta for p in block.parameters())
            assert block.offset.is_meta
            for run in staged:
                torch.testing.assert_close(run(x.to(device), fail=False).cpu(), expected, atol=1e-5, rtol=1e-5)
            assert all(p.is_meta for p in block.parameters())
            assert block.offset.is_meta


@pytest.mark.gpu
def test_cached_block_views_follow_the_upload_buffers() -> None:
    sizes = [256, 512, 768, 1024]
    blocks = [{str(i): (torch.uint8, torch.Size([size]))} for i, size in enumerate(sizes)]

    def fill(key: str, dst: torch.Tensor) -> None:
        dst.fill_(int(key))

    group = HostBlocks(blocks, fill)
    device = torch.device("cuda")
    for budget in (0, 512, sum(sizes), 0):
        group.keep(budget)
        assert not group._view_cache
        for _ in range(2):
            for i, state in enumerate(group.run(device)):
                # Consumers can discard entries without invalidating the next pass.
                data = state.pop(str(i))
                assert data.numel() == sizes[i]
                assert (data == i).all()
        live = [*group.dev, *group.kept.values()]
        assert all(any(buf is t for t in live) for buf, _ in group._view_cache.values())
    group.captured = True
    with pytest.raises(RuntimeError, match="graph"):
        group.keep(sum(sizes))


def test_interleave_frees_the_weights_after_an_error() -> None:
    """The caller may keep the exception (a notebook does) and call again: the lock must not wait for it."""
    group = _group([1, 1], 2)
    group._run = lambda _device: iter(({}, {}))

    def step(*_args: object) -> None:
        raise MemoryError

    with pytest.raises(MemoryError) as error:
        interleave([torch.zeros(1)], group.run(torch.device("cpu")), enter=id, step=step, leave=id, decode=id)
    assert error.value.__traceback__ is not None
    assert not group._lock.locked()


def test_interleave_consumes_views_before_next_upload() -> None:
    """A later upload overwrites the same slot. Every image must finish using it first."""
    images = torch.arange(5).reshape(5, 1)
    events = []

    def blocks():
        slot = torch.empty(1, dtype=torch.int64)
        for i in range(3):
            events.append(("upload", i))
            yield slot.fill_(i + 1)
        slot.zero_()

    def step(i: int, weight: torch.Tensor, states: list[torch.Tensor]) -> None:
        for j, x in enumerate(states):
            events.append(("step", i))
            states[j] = x * 10 + weight

    def leave(x: torch.Tensor) -> torch.Tensor:
        events.append(("project", 0))
        return x

    def decode(x: torch.Tensor) -> torch.Tensor:
        events.append(("decode", 0))
        return x

    result = torch.cat(interleave(images.split(1), blocks(), enter=torch.clone, step=step, leave=leave, decode=decode))
    assert torch.equal(result, images * 1000 + 123)
    expected = []
    for i in range(3):
        expected.extend([("upload", i), *[("step", i)] * 5])
    assert events == expected + [("project", 0)] * 5 + [("decode", 0)] * 5


@pytest.mark.parametrize(
    ("batch", "pixels", "expected"),
    [(1, 200, [1]), (2, 200, [1, 1]), (5, 20, [5]), (9, 10, [5, 4]), (17, 10, [6, 6, 5]), (7, 24, [4, 3])],
)
def test_image_groups_preserve_order_and_bound_peak(batch: int, pixels: int, expected: list[int]) -> None:
    images = torch.arange(batch)
    groups = image_groups(images, pixels=pixels, budget=100)
    assert [len(g) for g in groups] == expected
    assert all(g.untyped_storage().data_ptr() == images.untyped_storage().data_ptr() for g in groups)
    assert torch.equal(torch.cat(groups), images)
