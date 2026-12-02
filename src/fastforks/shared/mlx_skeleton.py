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

import dataclasses
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, Self

import numpy as np

if TYPE_CHECKING:
    import builtins
    from collections.abc import Iterator

__all__ = ["Fn", "Node", "Seq", "Shape", "class_name", "freeze", "fuse_conv_bn", "is_a", "thaw"]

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

    def flatten(self, start: int = 0, end: int = -1) -> Shape:  # ty: ignore[invalid-method-override]
        """`Tensor.flatten(start_dim, end_dim)`."""
        end %= self.ndim
        start %= self.ndim
        return Shape((*self.shape[:start], int(np.prod(self.shape[start : end + 1])), *self.shape[end + 1 :]))

    def unsqueeze(self, dim: int) -> Shape:
        """`Tensor.unsqueeze`."""
        shape = list(self.shape)
        shape.insert(dim if dim >= 0 else dim + self.ndim + 1, 1)
        return Shape(tuple(shape))

    def detach(self) -> Shape:
        """`Tensor.detach`."""
        return self

    def sqrt(self) -> Shape:
        """`Tensor.sqrt`."""
        return Shape(self.shape)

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

    def named_children(self) -> Iterator[tuple[str, Any]]:
        """`Module.named_children`: the child modules by name, in registration order."""
        names = self.__dict__.get("_children", ())
        values = self._items if self._items is not None else [self.__dict__[n] for n in names]
        return iter([(n, v) for n, v in zip(names, values, strict=True) if v is not None])

    def children(self) -> Iterator[Any]:
        """`Module.children`."""
        return iter([v for _, v in self.named_children()])


class Seq(Node):
    """A `ModuleList` / `Sequential`: its items by index, slice and iteration (as in torch)."""

    def __bool__(self) -> bool:
        """A container is falsy when empty, as in torch."""
        return bool(self._items)

    def __getitem__(self, i: int | slice) -> Any:  # noqa: ANN401 - a child or a list of them
        """Item `i` of a container."""
        if isinstance(i, slice):  # a slice of a `Sequential` is one
            return Seq({"_mro": ["Sequential"], "_children": []}, self._items[i])  # ty: ignore[not-subscriptable]
        return self._items[i]  # ty: ignore[not-subscriptable]

    def __len__(self) -> int:
        """Items of a container."""
        return len(self._items)  # ty: ignore[invalid-argument-type]

    def __iter__(self) -> Iterator[Any]:
        """The items of a container."""
        return iter(self._items)  # ty: ignore[no-matching-overload]


def _is_tensor(o: object) -> bool:
    return hasattr(o, "shape") and hasattr(o, "dtype") and hasattr(o, "detach")


def _freeze_value(o: Any, seen: set[int]) -> Any:  # noqa: ANN401, C901, PLR0911 - one return per kind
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
    if isinstance(o, SimpleNamespace):  # a network's argument bag (`net.args`)
        return {"$": "node", "id": id(o), "attrs": {k: _freeze_value(v, seen) for k, v in vars(o).items()}}
    if callable(getattr(o, "to_dict", None)):  # a library's config object (transformers' `PretrainedConfig`)
        return {
            "$": "node",
            "id": id(o),
            "attrs": {k: _freeze_value(getattr(o, k, v), seen) for k, v in o.to_dict().items()},
        }
    if dataclasses.is_dataclass(o) and not isinstance(o, type):  # a module's config (`layer.cfg`)
        attrs = {f.name: _freeze_value(getattr(o, f.name), seen) for f in dataclasses.fields(o)}
        return {"$": "node", "id": id(o), "attrs": attrs}
    if callable(o) and hasattr(o, "__name__"):
        return {"$": "fn", "name": o.__name__}
    return {"$": "skip"}  # an object the builder cannot be reading (it is no structure)


def _freeze_module(m: Any, seen: set[int]) -> dict[str, Any]:  # noqa: ANN401 - a torch module
    if id(m) in seen:  # a module held twice (shared weights): the second is a reference to the first by id
        return {"$": "ref", "id": id(m)}
    seen.add(id(m))
    attrs: dict[str, Any] = {"_cls": type(m).__name__, "_mro": [c.__name__ for c in type(m).__mro__]}  # `is_a` reads it
    for name, value in vars(m).items():
        if name not in _TORCH_INTERNAL and not name.startswith("__"):
            attrs[name] = _freeze_value(value, seen)
    for name, p in m._parameters.items():  # noqa: SLF001 - torch's registry
        attrs[name] = None if p is None else _freeze_value(p, seen)
    for name, b in m._buffers.items():  # noqa: SLF001
        attrs[name] = None if b is None else _freeze_value(b, seen)
    for name, child in m._modules.items():  # noqa: SLF001
        attrs[name] = None if child is None else _freeze_value(child, seen)
    attrs["_children"] = list(m._modules)  # noqa: SLF001 - `named_children()` reads it (`None` children are skipped)
    out: dict[str, Any] = {"$": "node", "id": id(m), "attrs": attrs}
    if attrs["_mro"] and {"ModuleList", "Sequential"} & set(attrs["_mro"]):  # torchvision's stages subclass them
        out["items"] = [_freeze_value(c, seen) for c in m._modules.values()]  # noqa: SLF001
    return out


def class_name(net: Any) -> str:  # noqa: ANN401 - a torch module or a `Node`
    """The class name of a torch module, or of the module a `Node` was frozen from."""
    cls = type(net)
    return getattr(net, "_cls", None) or getattr(cls, "_fastforks_base", cls).__name__  # before any `patch.override`


def is_a(net: Any, *names: str) -> bool:  # noqa: ANN401 - a torch module or a `Node`
    """`isinstance(net, <any of the classes called `names`>)` without importing the classes (a `Node` has no type)."""
    mro = getattr(net, "_mro", None) or [c.__name__ for c in type(net).__mro__]
    return any(n in mro for n in names)


def fuse_conv_bn(conv: Any, bn: Any) -> Any:  # noqa: ANN401 - a torch module or a `Node`
    """`torch.nn.utils.fuse_conv_bn_eval(conv, bn)`: a `Node` pair gives the folded conv's weight and bias shapes."""
    if isinstance(conv, Node):
        return Node({"weight": conv.weight, "bias": Shape((int(conv.weight.shape[0]),))})
    import torch  # noqa: PLC0415 - the torch skeleton

    return torch.nn.utils.fuse_conv_bn_eval(conv, bn)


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
    if kind == "ref":  # the cache file's keys are sorted: a reference can come before the module it names
        return nodes.setdefault(spec["id"], Node({}))
    if kind == "node":
        node = nodes.setdefault(spec["id"], Node({}))
        if "items" in spec:
            node.__class__ = Seq  # a reference may have come first, as a `Node`
        node.__dict__.update({k: _thaw(v, nodes) for k, v in spec["attrs"].items()})
        if "items" in spec:
            node._items = [_thaw(x, nodes) for x in spec["items"]]  # noqa: SLF001
        return node
    return None  # "skip"


def thaw(spec: dict[str, Any]) -> Any:  # noqa: ANN401 - a `Node` tree
    """The objects `freeze` described, without torch."""
    return _thaw(spec, {})
