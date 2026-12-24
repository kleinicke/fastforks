"""Upload of a network's weights into one contiguous CUDA allocation (no holes in the reserved memory)."""

from __future__ import annotations

from typing import TYPE_CHECKING

from fastforks._core.lazy import lazy

if TYPE_CHECKING:
    import torch
    from torch import nn

    _Group = list[tuple[nn.Module, str, torch.Tensor, bool]]
else:
    torch = lazy("torch")
    nn = lazy("torch.nn")

_ALIGN = 512  # bytes: every tensor starts aligned (kernels load 16-byte vectors)


def _storage_groups(module: nn.Module) -> dict[int, _Group]:
    """The module's parameters and buffers by host storage: (owner, name, tensor, is a parameter)."""
    groups: dict[int, _Group] = {}
    for owner in module.modules():
        for param, entries in ((True, owner._parameters), (False, owner._buffers)):  # noqa: SLF001
            for name, tensor in entries.items():
                if tensor is None:
                    continue
                if tensor.device.type != "cpu" or tensor.layout != torch.strided:
                    msg = "Direct arena upload requires dense CPU parameters and buffers"
                    raise ValueError(msg)
                groups.setdefault(tensor.untyped_storage()._cdata, []).append((owner, name, tensor, param))  # noqa: SLF001
    return groups


def upload(module: nn.Module, device: torch.device) -> nn.Module:
    """Upload a dense CPU inference module directly into one aligned CUDA allocation.

    Copy each storage once and reconstruct its registered views, including tied parameters.
    """
    groups = _storage_groups(module)
    if device.type == "cuda" and torch.cuda.get_device_properties(device).is_integrated:
        _upload_each(groups, device)
        return module
    sizes = [items[0][2].untyped_storage().nbytes() for items in groups.values()]
    arena = torch.empty(sum(-(-n // _ALIGN) * _ALIGN for n in sizes), device=device, dtype=torch.uint8)
    offset = 0
    with torch.no_grad():
        for items, nbytes in zip(groups.values(), sizes, strict=True):
            _copy_storage(items, arena.narrow(0, offset, nbytes), non_blocking=True)
            offset += -(-nbytes // _ALIGN) * _ALIGN
    return module


def _copy_storage(items: _Group, dest: torch.Tensor, *, non_blocking: bool) -> None:
    """Copy one host storage and recreate tied weights and strided buffers in its aligned byte range."""
    storage = items[0][2].untyped_storage()
    source = torch.empty(0, dtype=torch.uint8, device="cpu").set_(storage, 0, (dest.numel(),))  # ty: ignore[no-matching-overload]
    dest.copy_(source, non_blocking=non_blocking)
    moved: dict[int, torch.Tensor] = {}
    for owner, name, tensor, param in items:
        if id(tensor) not in moved:
            # A wider view can share a byte storage with a final partial element.
            size = tensor.element_size()
            aligned = dest if dest.numel() % size == 0 else dest[: -(dest.numel() % size)]
            start = dest.storage_offset() // size + tensor.storage_offset()
            view = aligned.view(tensor.dtype).as_strided(tensor.shape, tensor.stride(), start)
            moved[id(tensor)] = (
                nn.Parameter(view, requires_grad=tensor.requires_grad) if isinstance(tensor, nn.Parameter) else view
            )
        if param:
            owner._parameters[name] = moved[id(tensor)]  # noqa: SLF001  # ty: ignore[invalid-assignment]
        else:
            owner._buffers[name] = moved[id(tensor)]  # noqa: SLF001


def _upload_each(groups: dict[int, _Group], device: torch.device) -> None:
    """Integrated GPUs share host RAM. Release each original storage before allocating the next copy."""
    with torch.no_grad():
        while groups:
            _, items = groups.popitem()
            nbytes = items[0][2].untyped_storage().nbytes()
            dest = torch.empty(nbytes, dtype=torch.uint8, device=device)
            _copy_storage(items, dest, non_blocking=False)
            del items
