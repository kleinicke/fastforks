"""One contiguous allocation for a built network's weights (no allocator fragmentation in the reserved memory)."""

from __future__ import annotations

from typing import TYPE_CHECKING

from fastforks._core.lazy import lazy

if TYPE_CHECKING:
    import torch
    from torch import nn
else:
    torch = lazy("torch")
    nn = lazy("torch.nn")


_MIN_BYTES = 64 << 20  # networks below this are left alone (squeezenet / u2netp: reserved +14 MB with an arena)
_ALIGN = 512  # bytes: every tensor starts aligned (kernels load 16-byte vectors)


def _room(device: torch.device) -> int:
    """Bytes a new allocation can use on `device`: the free device memory (less 10 %) plus the cached free blocks."""
    free, _ = torch.cuda.mem_get_info(device)
    return int(free * 0.9) + torch.cuda.memory_reserved(device) - torch.cuda.memory_allocated(device)


def compact(module: nn.Module, min_bytes: int | None = None) -> nn.Module:  # noqa: C901, PLR0912 - one pass, three phases
    """Move the CUDA parameters and buffers of `module` into one arena per device (tensors of any dtype share it).

    A build that casts, folds or packs tensors frees blocks between the live weights; the caching allocator cannot
    return a segment that still holds a live tensor, so the freed holes stay in the *reserved* memory for the life of
    the model (DINOv3 ViT-L: +160 MB over its 616 MB). The copies here leave the old storages unreferenced: the
    allocator's `empty_cache` after the build (done by `load`) frees their segments. A storage is moved whole: tensors
    viewing one storage (tied weights, packed qkv) stay views of one storage; values, dtypes, shapes, strides and
    storage offsets are unchanged. Skipped: networks under `min_bytes` (64 MB), storages with a tensor of another dtype
    than the rest, and a device where the old weights and the arena do not fit at once.

    Args:
        module: The network; its tensors are replaced in place (`Parameter.data`, buffer entries).
        min_bytes: Networks with fewer weight bytes are left alone (default: the module threshold; 0: always compact,
            as DINOv3 does).

    Returns:
        `module`.
    """
    min_bytes = _MIN_BYTES if min_bytes is None else min_bytes
    users: dict[int, list[tuple[nn.Module, str, torch.Tensor, bool]]] = {}  # storage pointer -> the tensors viewing it
    seen: set[int] = set()
    for mod in module.modules():
        for name, t in (*mod._parameters.items(), *mod._buffers.items()):  # noqa: SLF001 - the tensor registries
            if t is None or not t.is_cuda:
                continue
            users.setdefault(t.untyped_storage().data_ptr(), []).append((mod, name, t, name in mod._parameters))  # noqa: SLF001
            seen.add(id(t))
    by_device: dict[torch.device, list[list[tuple[nn.Module, str, torch.Tensor, bool]]]] = {}
    for items in users.values():
        t = items[0][2]
        storage = t.untyped_storage()
        nbytes = storage.nbytes()
        if torch._C._storage_Use_Count(storage._cdata) - 1 != len({id(i[2]) for i in items}):  # noqa: SLF001
            continue  # a tensor outside the registries (an attribute, a kernel's cache) views it: moving would copy it
        if all(i[2].element_size() == t.element_size() and nbytes % t.element_size() == 0 for i in items):
            by_device.setdefault(t.device, []).append(items)
    with torch.no_grad():
        for device, groups in by_device.items():
            sizes = [-(-g[0][2].untyped_storage().nbytes() // _ALIGN) * _ALIGN for g in groups]
            if (
                sum(sizes) < min_bytes
            ):  # the holes of a small network are a few MB: the arena's own rounding costs as much
                continue
            if sum(sizes) > _room(device):  # the copy needs the old weights and the arena at once
                continue
            arena = torch.empty(sum(sizes), dtype=torch.uint8, device=device)
            at = 0
            done: dict[int, torch.Tensor] = {}  # id(old tensor) -> its new view (a tensor in two modules)
            for items, size in zip(groups, sizes, strict=True):
                nbytes = items[0][2].untyped_storage().nbytes()
                flat = arena[at : at + nbytes]
                flat.copy_(
                    torch.empty(0, dtype=torch.uint8, device=device).set_(items[0][2].untyped_storage(), 0, (nbytes,))  # ty: ignore[no-matching-overload]
                )
                at += size
                for mod, name, t, is_param in items:
                    new = done.get(id(t))
                    if new is None:
                        typed = flat.view(t.dtype)
                        new = torch.as_strided(typed, t.size(), t.stride(), typed.storage_offset() + t.storage_offset())
                        done[id(t)] = new
                    if is_param:
                        mod._parameters[name].data = new  # noqa: SLF001  # ty: ignore[invalid-assignment]
                    else:
                        mod._buffers[name] = new  # noqa: SLF001
    return module


def _storage_groups(module: nn.Module) -> dict[int, list[tuple[nn.Module, str, torch.Tensor, bool]]]:
    """The module's parameters and buffers by host storage: (owner, name, tensor, is a parameter)."""
    groups: dict[int, list[tuple[nn.Module, str, torch.Tensor, bool]]] = {}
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
    This avoids keeping individually allocated CUDA weights alongside a compacted copy.
    """
    groups = _storage_groups(module)
    if device.type == "cuda" and torch.cuda.get_device_properties(device).is_integrated:
        _upload_each(groups, device)
        return module
    sizes = [items[0][2].untyped_storage().nbytes() for items in groups.values()]
    arena = torch.empty(sum(-(-n // _ALIGN) * _ALIGN for n in sizes), device=device, dtype=torch.uint8)
    offset = 0
    moved: dict[int, torch.Tensor] = {}
    with torch.no_grad():
        for items, nbytes in zip(groups.values(), sizes, strict=True):
            storage = items[0][2].untyped_storage()
            source = torch.empty(0, dtype=torch.uint8, device="cpu").set_(storage, 0, (nbytes,))  # ty: ignore[no-matching-overload]
            dest = arena.narrow(0, offset, nbytes)
            dest.copy_(source, non_blocking=True)
            for owner, name, tensor, param in items:
                if id(tensor) not in moved:
                    start = offset // tensor.element_size() + tensor.storage_offset()
                    view = arena.view(tensor.dtype).as_strided(tensor.shape, tensor.stride(), start)
                    moved[id(tensor)] = (
                        nn.Parameter(view, requires_grad=tensor.requires_grad)
                        if isinstance(tensor, nn.Parameter)
                        else view
                    )
                if param:
                    owner._parameters[name] = moved[id(tensor)]  # noqa: SLF001  # ty: ignore[invalid-assignment]
                else:
                    owner._buffers[name] = moved[id(tensor)]  # noqa: SLF001
            offset += -(-nbytes // _ALIGN) * _ALIGN
    return module


def _upload_each(groups: dict[int, list[tuple[nn.Module, str, torch.Tensor, bool]]], device: torch.device) -> None:
    """Integrated GPUs (Jetson): one allocation per storage, each host storage released as soon as it is copied.

    Host and GPU share the RAM there: one arena beside the whole host copy held the weights twice (SAM 3D Body's ViT-H
    ran the Orin Nano's 7.6 GB out at load).
    """
    with torch.no_grad():
        while groups:
            _, items = groups.popitem()
            storage = items[0][2].untyped_storage()
            nbytes = storage.nbytes()
            dest = torch.empty(nbytes, dtype=torch.uint8, device=device)
            dest.copy_(torch.empty(0, dtype=torch.uint8, device="cpu").set_(storage, 0, (nbytes,)))  # ty: ignore[no-matching-overload]
            del storage
            moved: dict[int, torch.Tensor] = {}  # per storage: tied parameters share one view
            for owner, name, tensor, param in items:
                if id(tensor) not in moved:
                    view = dest.view(tensor.dtype).as_strided(tensor.shape, tensor.stride(), tensor.storage_offset())
                    moved[id(tensor)] = (
                        nn.Parameter(view, requires_grad=tensor.requires_grad)
                        if isinstance(tensor, nn.Parameter)
                        else view
                    )
                if param:
                    owner._parameters[name] = moved[id(tensor)]  # noqa: SLF001  # ty: ignore[invalid-assignment]
                else:
                    owner._buffers[name] = moved[id(tensor)]  # noqa: SLF001
            del items, moved, tensor


def compact_runner(runner: object) -> None:
    """`compact` every network of a built runner.

    That is `runner.networks()`, else (kernels runners have no exportable module) the `nn.Module`s its attributes hold,
    directly or in a list / tuple / dict.
    """
    try:
        nets = list(runner.networks())  # type: ignore[attr-defined]  # ty: ignore[unresolved-attribute]
    except NotImplementedError:
        nets = []
        for v in vars(runner).values():
            nets += [
                x
                for x in (v.values() if isinstance(v, dict) else v if isinstance(v, (list, tuple)) else (v,))
                if isinstance(x, nn.Module)
            ]
    nested = {id(m) for n in nets for m in n.modules() if m is not n}  # compacting a part again would copy its arena
    for net in {id(n): n for n in nets if id(n) not in nested}.values():
        compact(net)
