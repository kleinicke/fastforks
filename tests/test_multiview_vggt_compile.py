"""The shared VGGT-style rotary helper (`shared.qk_affine.rope_swap`) remains traceable."""

import pytest
import torch

from fastforks.shared.qk_affine import rope_swap


@pytest.mark.slow
def test_swap_compiles_without_cached_function_warning() -> None:
    x = torch.randn(2, 3, 64)
    compiled = torch.compile(rope_swap, backend="eager", fullgraph=True)
    torch.testing.assert_close(compiled(x), rope_swap(x), rtol=0, atol=0)


def test_vggt_stream_requires_cuda_before_checkpoint_load() -> None:
    from types import SimpleNamespace  # noqa: PLC0415

    from fastforks._core.errors import OptionsError  # noqa: PLC0415
    from fastforks.multiview.models.vggt.model import Params, Portable  # noqa: PLC0415

    ctx = SimpleNamespace(params=Params(long_side=518, stream=True), device=torch.device("cpu"))
    with pytest.raises(OptionsError, match="requires CUDA"):
        Portable(ctx)  # ty: ignore[invalid-argument-type] - the check runs before loading weights
