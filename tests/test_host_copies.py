"""Stream ordering and buffer ownership during video output transfers."""

import pytest
import torch

from fastforks.shared.host_copies import HostCopies


@pytest.mark.gpu
@pytest.mark.parametrize("owned", [True, False])
def test_host_copies_on_caller_stream(*, owned: bool) -> None:
    if not torch.cuda.is_available():
        pytest.skip("needs CUDA")
    frames, pixels = 5, 65_536
    dest = torch.empty(frames, pixels, dtype=torch.int32)
    copies = HostCopies({"result": dest})
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        scratch = torch.empty(pixels, device="cuda", dtype=dest.dtype)
        for t in range(frames):
            value = torch.empty_like(scratch) if owned else scratch
            value.fill_(t + 1)
            if owned:
                copies.put_owned(t, result=value)
            else:
                copies.put(t, result=value)
                value.zero_()  # The producer immediately reuses its own buffer.
        copies.flush()
    expected = torch.arange(1, frames + 1, dtype=dest.dtype)
    torch.testing.assert_close(dest, expected[:, None].expand_as(dest))
