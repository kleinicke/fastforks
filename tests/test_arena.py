"""`shared.arena.upload`: values, tied weights and views are kept."""

from __future__ import annotations

import pytest
import torch
from torch import nn

from fastforks.shared import arena


@pytest.mark.gpu
def test_upload_preserves_cpu_storage_aliases_and_offsets() -> None:
    module = nn.Module()
    original = torch.arange(40, dtype=torch.float32).view(5, 8)
    module.register_parameter("weight", nn.Parameter(original))
    module.register_parameter("tied", module.get_parameter("weight"))
    module.register_buffer("stride_view", original[1::2, 2::2])
    module.register_buffer("integer", torch.arange(7, dtype=torch.int16))
    arena.upload(module, torch.device("cuda"))
    weight = module.get_parameter("weight")
    stride_view = module.get_buffer("stride_view")
    integer = module.get_buffer("integer")
    assert module.get_parameter("tied") is weight
    assert stride_view.stride() == original[1::2, 2::2].stride()
    # one arena; on an integrated GPU a storage of its own each (`arena._upload_each`)
    separate = torch.cuda.get_device_properties(0).is_integrated
    assert stride_view.untyped_storage().data_ptr() == weight.untyped_storage().data_ptr()
    assert (integer.untyped_storage().data_ptr() != weight.untyped_storage().data_ptr()) == separate
    torch.testing.assert_close(stride_view.cpu(), original[1::2, 2::2])
    torch.testing.assert_close(integer.cpu(), torch.arange(7, dtype=torch.int16))


@pytest.mark.parametrize("separate", [False, True])
def test_storage_upload_keeps_aliases_and_element_offsets(*, separate: bool) -> None:
    """Exercise both upload strategies on CPU, including a nonzero arena and source offset."""
    module = nn.Module()
    module.register_buffer("prefix", torch.arange(5, dtype=torch.uint8))
    whole = torch.arange(72, dtype=torch.float64).view(9, 8)
    weight = nn.Parameter(whole[1:4, 1::2], requires_grad=False)
    module.register_parameter("weight", weight)
    module.register_parameter("alias", weight)
    module.register_buffer("column", whole[:, 3])
    odd = torch.arange(13, dtype=torch.uint8)
    module.register_buffer("odd", odd)
    module.register_buffer("wide", odd[4:12].view(torch.int32))
    module.register_buffer("empty", torch.empty(0))
    device = torch.device("cpu")
    if separate:
        groups = arena._storage_groups(module)
        arena._upload_each(groups, device)
        assert not groups
    else:
        arena.upload(module, device)
    moved = module.get_parameter("weight")
    assert moved is module.get_parameter("alias")
    assert not moved.requires_grad
    assert moved.stride() == weight.stride()
    assert moved.untyped_storage().data_ptr() != whole.untyped_storage().data_ptr()
    assert (moved.untyped_storage().data_ptr() == module.get_buffer("prefix").untyped_storage().data_ptr()) != separate
    torch.testing.assert_close(moved, weight)
    torch.testing.assert_close(module.get_buffer("prefix"), torch.arange(5, dtype=torch.uint8))
    moved[0, 1] = -1
    assert module.get_buffer("column")[1].item() == -1
    assert module.get_buffer("empty").numel() == 0
    torch.testing.assert_close(module.get_buffer("wide"), odd[4:12].view(torch.int32))
    module.get_buffer("wide").zero_()
    assert not module.get_buffer("odd")[4:12].any()
