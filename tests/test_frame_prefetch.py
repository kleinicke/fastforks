"""Video loops over frames that arrive one by one."""

import contextlib

import pytest
import torch

from fastforks.shared.frame_prefetch import Arriving, prefetch, stepped
from fastforks.shared.host_copies import collect, host_frames


def test_prefetch_ends_with_an_arriving_video() -> None:
    frames = Arriving(iter("abcde"))
    assert list(prefetch(frames.__getitem__, len(frames))) == list("abcde")
    assert list(prefetch("abcde".__getitem__, 5)) == list("abcde")


def test_prefetch_passes_on_the_iterators_error() -> None:
    def camera():
        yield 0
        msg = "unplugged"
        raise OSError(msg)

    frames = prefetch(Arriving(camera()).__getitem__, 9)
    assert next(frames) == 0
    with pytest.raises(OSError, match="unplugged"):
        next(frames)


def test_stepped_leaves_the_context_between_items() -> None:
    inside = []

    @contextlib.contextmanager
    def context():
        inside.append(1)
        try:
            yield
        finally:
            inside.pop()

    def items():
        for i in range(3):
            assert inside
            yield i

    seen = []
    for i in stepped(items(), context):
        assert not inside
        seen.append(i)
    assert seen == [0, 1, 2]


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.gpu)])
@pytest.mark.parametrize("owned", [False, True])
@pytest.mark.parametrize("n", [1, 2, 7])
def test_frames_reach_the_host_in_order(n: int, device: str, *, owned: bool) -> None:
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("needs CUDA")

    def frames():
        for t in range(n):
            x = torch.full((2, 3), t, device=device, dtype=torch.float16)
            yield {"on": x > 2, "level": x}

    want = torch.arange(n, dtype=torch.float32)[:, None, None].expand(n, 2, 3)
    out = collect(frames(), n, owned=owned)
    assert torch.equal(out["level"], want)
    assert torch.equal(out["on"], want > 2)
    rows = list(host_frames(frames()))
    assert torch.equal(torch.stack([r["level"] for r in rows]), want)
    assert torch.equal(torch.stack([r["on"] for r in rows]), want > 2)
