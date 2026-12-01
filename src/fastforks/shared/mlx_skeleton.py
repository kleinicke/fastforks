"""A network's structure without PyTorch: the skeleton a hand-written MLX builder reads on a conversion-cache hit.

`mlx_port.recorded` builds an MLX network from a torch network's modules, taking every weight from the cache. On a hit
the builder reads only structure (module attributes, shapes), so any object with the same attributes and tensors of
the same shapes will do. `freeze` records that structure as JSON when the network is first converted (it is stored
with the cache file); `thaw` makes the objects back from it without importing torch:

- a module (or a plain object with attributes) becomes a `Node`: its attributes (numbers, strings, tuples, lists,
  dicts, `None`) and its children by name; a `ModuleList` / `Sequential` is a `Node` that indexes, iterates, slices;
- a tensor (parameter, buffer, attribute) becomes a `Shape`: a zero-stride NumPy view of its shape, so `.t()`,
  `.permute`, slicing and `* 0.5` give the shapes the builder's torch calls would; reading a value (`float`, `item`,
  `tolist`, ...) raises, because the skeleton has none (route such values through `mlx_port.tensor`);
- a function (an activation) becomes a `Fn` with its `__name__`.

What `freeze` cannot capture (a property, a method the builder calls, an unsupported attribute type) is missing in the
`Node`: the builder's `AttributeError` says which, and `recorded` then falls back to the torch skeleton.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Self

import numpy as np

if TYPE_CHECKING:
    import builtins
    from collections.abc import Iterator

__all__ = ["Fn", "Node", "Shape", "class_name", "freeze", "thaw"]

_SCALARS = (bool, int, float, str, type(None))
_TORCH_INTERNAL = frozenset(
    {
        "training",
        "_parameters",
        "_buffers",
        "_non_persistent_buffers_set",
        "_backward_pre_hooks",
        "_backward_hooks",
        "_is_full_backward_hook",
        "_forward_hooks",
        "_forward_hooks_with_kwargs",
        "_forward_hooks_always_called",
        "_forward_pre_hooks",
        "_forward_pre_hooks_with_kwargs",
        "_state_dict_hooks",
        "_state_dict_pre_hooks",
        "_load_state_dict_pre_hooks",
        "_load_state_dict_post_hooks",
        "_modules",
        "forward",
    }
)


class _NoValue(RuntimeError):  # noqa: N818 - a read of a value the skeleton does not have
    pass


class Shape(np.ndarray):
    """A tensor's shape standing in for the tensor: a zero-stride view, no memory, no values."""

    def __new__(cls, shape: tuple[int, ...]) -> Self:
        """The stand-in of a tensor of `shape`."""
        return np.broadcast_to(np.zeros((), np.float32), shape).view(cls)

    def t(self) -> Shape:
        """`Tensor.t`."""
        return self.T

    def permute(self, *dims: int) -> Shape:
        """`Tensor.permute`."""
        order = dims[0] if len(dims) == 1 else dims
        return self.transpose(*order)  # ty: ignore[not-iterable]

    def detach(self) -> Shape:
        """`Tensor.detach`."""
        return self

    double = float = half = cpu = contiguous = detach

    def numel(self) -> int:
        """`Tensor.numel`."""
        return int(self.size)

    def __float__(self) -> builtins.float:  # noqa: D105
        raise _NoValue

    __int__ = __bool__ = __index__ = __float__  # ty: ignore[invalid-method-override]

    def item(self, *_: object) -> builtins.float:
        """No value."""
        raise _NoValue

    def tolist(self) -> list[Any]:
        """No value."""
        raise _NoValue


class Fn:
    """A function attribute (an activation): its `__name__`."""

    def __init__(self, name: str) -> None:
        """The function named `name`."""
        self.__name__ = name

    def __call__(self, *_: object, **__: object) -> None:
        """Not callable: the skeleton has no maths."""
        raise _NoValue


class Node:
    """A module's structure: attributes by name; a `ModuleList` / `Sequential` also acts as a list."""

    def __init__(self, attrs: dict[str, Any], items: list[Any] | None = None) -> None:
        """Set the attributes (children among them) and, for a container, its items."""
        self.__dict__.update(attrs)
        self._items = items

    def __getitem__(self, i: int | slice) -> Any:  # noqa: ANN401 - a child or a list of them
        """Item `i` of a container."""
        if self._items is None:
            raise TypeError
        return self._items[i]

    def __len__(self) -> int:
        """Items of a container."""
        if self._items is None:
            raise TypeError
        return len(self._items)

    def __iter__(self) -> Iterator[Any]:
        """The items of a container."""
        if self._items is None:
            raise TypeError
        return iter(self._items)


def _is_tensor(o: object) -> bool:
    return hasattr(o, "shape") and hasattr(o, "dtype") and hasattr(o, "detach")


def _freeze_value(o: Any, seen: set[int]) -> Any:  # noqa: ANN401, PLR0911 - one return per kind
    """JSON-able description of an attribute value (`{"$": kind, ...}` for what JSON cannot say)."""
    if isinstance(o, _SCALARS):
        return o
    if _is_tensor(o):
        return {"$": "t", "shape": [int(n) for n in o.shape]}
    if isinstance(o, tuple):
        return {"$": "tuple", "items": [_freeze_value(x, seen) for x in o]}
    if isinstance(o, list):
        return [_freeze_value(x, seen) for x in o]
    if isinstance(o, dict):
        return {"$": "dict", "items": {str(k): _freeze_value(v, seen) for k, v in o.items()}}
    if hasattr(o, "_modules") and hasattr(o, "_parameters"):
        return _freeze_module(o, seen)
    if callable(o) and hasattr(o, "__name__"):
        return {"$": "fn", "name": o.__name__}
    return {"$": "skip"}  # an object the builder cannot be reading (it is no structure)


def _freeze_module(m: Any, seen: set[int]) -> dict[str, Any]:  # noqa: ANN401 - a torch module
    if id(m) in seen:  # a module held twice (shared weights): the second is a reference to the first by id
        return {"$": "ref", "id": id(m)}
    seen.add(id(m))
    attrs: dict[str, Any] = {"_cls": type(m).__name__}  # `class_name` reads it back
    for name, value in vars(m).items():
        if name not in _TORCH_INTERNAL and not name.startswith("__"):
            attrs[name] = _freeze_value(value, seen)
    for name, p in m._parameters.items():  # noqa: SLF001 - torch's registry
        attrs[name] = None if p is None else _freeze_value(p, seen)
    for name, b in m._buffers.items():  # noqa: SLF001
        attrs[name] = None if b is None else _freeze_value(b, seen)
    for name, child in m._modules.items():  # noqa: SLF001
        attrs[name] = None if child is None else _freeze_value(child, seen)
    out: dict[str, Any] = {"$": "node", "id": id(m), "attrs": attrs}
    if type(m).__name__ in {"ModuleList", "Sequential"}:
        out["items"] = [_freeze_value(c, seen) for c in m._modules.values()]  # noqa: SLF001
    return out


def class_name(net: Any) -> str:  # noqa: ANN401 - a torch module or a `Node`
    """The class name of a torch module, or of the module a `Node` was frozen from."""
    return getattr(net, "_cls", None) or type(net).__name__


def freeze(net: Any) -> dict[str, Any]:  # noqa: ANN401 - a torch module
    """The structure of `net` (see the module docstring) as a JSON-able dict."""
    return _freeze_value(net, set())


def _thaw(spec: Any, nodes: dict[int, Node]) -> Any:  # noqa: ANN401, PLR0911 - one return per kind
    if not isinstance(spec, dict):
        return [_thaw(x, nodes) for x in spec] if isinstance(spec, list) else spec
    kind = spec["$"]
    if kind == "t":
        return Shape(tuple(spec["shape"]))
    if kind == "tuple":
        return tuple(_thaw(x, nodes) for x in spec["items"])
    if kind == "dict":
        return {k: _thaw(v, nodes) for k, v in spec["items"].items()}
    if kind == "fn":
        return Fn(spec["name"])
    if kind == "ref":
        return nodes[spec["id"]]
    if kind == "node":
        node = Node({})
        nodes[spec["id"]] = node
        node.__dict__.update({k: _thaw(v, nodes) for k, v in spec["attrs"].items()})
        if "items" in spec:
            node._items = [_thaw(x, nodes) for x in spec["items"]]  # noqa: SLF001
        return node
    return None  # "skip"


def thaw(spec: dict[str, Any]) -> Any:  # noqa: ANN401 - a `Node` tree
    """The objects `freeze` described, without torch."""
    return _thaw(spec, {})
