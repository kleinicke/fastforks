"""torch.fx helpers shared by the passes."""

from __future__ import annotations

import contextlib
import itertools
import operator
import sys
import weakref
from typing import TYPE_CHECKING, Any

import torch
import torch.nn.functional as F
from torch import fx, nn

from fastforks._core.patch import base_type, is_base

from . import ops
from .conv_ops import GELU, GELU_TANH, HARDSWISH, LEAKY, LEAKY_001, RELU, RELU6, SIGMOID, SILU, SLOPE, TANH

if TYPE_CHECKING:
    from collections.abc import Generator

ACTS: dict[object, int] = {
    nn.ReLU: RELU,
    nn.ReLU6: RELU6,
    nn.SiLU: SILU,
    nn.Hardswish: HARDSWISH,
    F.relu: RELU,
    F.relu6: RELU6,
    F.silu: SILU,
    F.hardswish: HARDSWISH,
    torch.relu: RELU,
}
MORE = {nn.Sigmoid: SIGMOID, torch.sigmoid: SIGMOID, F.sigmoid: SIGMOID, nn.Tanh: TANH, torch.tanh: TANH, F.tanh: TANH}
METHODS = {"relu": RELU, "relu_": RELU, "sigmoid": SIGMOID, "tanh": TANH}
ADDS = (operator.add, torch.add, operator.iadd)
MULS = (operator.mul, torch.mul)


def dce(g: fx.Graph) -> None:
    """Dead-code elimination that keeps the ops that write into an argument, whose nodes may have no users."""
    g.eliminate_dead_code(is_impure_node=lambda n: n.is_impure() or "out" in n.kwargs or n.target is ops.chan_gather)


def timm_types(module: str, *names: str) -> tuple[Any, ...] | None:
    """The classes `names` of the imported `timm.<module>` (None if timm or one of them is absent: nothing to match)."""
    mod = sys.modules.get(f"timm.{module}")
    found = tuple(getattr(mod, n, None) for n in names)
    return None if mod is None or None in found else found


def gelu_of(act: object) -> int:
    """GELU / GELU_TANH for torch's and timm's GELU modules (exact or tanh), else 0."""
    if is_base(act, nn.GELU):
        return {"none": GELU, "tanh": GELU_TANH}.get(act.approximate, 0)
    cls = timm_types("layers.activations", "GELU", "GELUTanh")
    if cls is not None and is_base(act, cls[0]):
        return GELU
    return GELU_TANH if cls is not None and is_base(act, cls[1]) else 0


def act_of(node: fx.Node, mods: dict[str, nn.Module], *, every: bool = False) -> int | None:
    """Activation code of `node` if it is a supported activation call, else None.

    `every`: also the codes only `conv_fused`, `epilogue` and `dwconv` have (`SLOPE`: see `slope_of`).
    """
    act = None
    if node.op == "call_module":
        m = mods[str(node.target)]
        act = gelu_of(m) or ACTS.get(base_type(m)) or MORE.get(base_type(m))
    elif node.op == "call_function":
        if node.target is F.gelu:
            act = GELU_TANH if node.kwargs.get("approximate") == "tanh" else GELU
        else:
            act = ACTS.get(node.target) or MORE.get(node.target)
    elif node.op == "call_method":
        act = METHODS.get(str(node.target))
    if act is None and (slope := slope_of(node, mods)) is not None:
        act = {0.2: LEAKY, 0.01: LEAKY_001}.get(slope, SLOPE)
    return act if every or act is None or act <= GELU_TANH else None


def slope_of(node: fx.Node, mods: dict[str, nn.Module]) -> float | None:
    """The slope (0 to less than 1) of a leaky relu, else None."""
    slope = None
    if node.op == "call_module" and is_base(m := mods[str(node.target)], nn.LeakyReLU):
        slope = m.negative_slope
    elif node.op == "call_function" and node.target is F.leaky_relu:
        slope = node.args[1] if len(node.args) > 1 else node.kwargs.get("negative_slope", 0.01)
    return slope if isinstance(slope, float) and 0 <= slope < 1 else None


def attr(gm: fx.GraphModule, node: object) -> torch.Tensor | None:
    """Resolve a parameter or buffer, including after sharing its owner (e.g. EfficientViT-SAM's wide points)."""
    if not isinstance(node, fx.Node):
        return None
    if node.op == "get_attr":
        mod, _, name = str(node.target).rpartition(".")
    elif node.op == "call_function" and node.target is getattr and len(node.args) == 2:  # noqa: PLR2004
        owner, name = node.args
        if not isinstance(owner, fx.Node) or owner.op != "get_attr" or not isinstance(name, str):
            return None
        mod = str(owner.target)
    else:
        return None
    t = getattr(gm.get_submodule(mod) if mod else gm, name)
    return t if isinstance(t, torch.Tensor) else None


def share_module_lookups(gm: fx.GraphModule) -> None:
    """Read the owner of consecutive parameters once in a fused CNN's generated forward.

    Repeated walks from the root to a deeply nested conv cost hundreds of Module.__getattr__ calls per image.
    Keep the lookup in the forward so replacements and device moves stay visible. Never span a call.
    """

    def owner(node: fx.Node) -> str:
        return str(node.target).rpartition(".")[0] if node.op == "get_attr" else ""

    graph = gm.graph
    for path, group in itertools.groupby(list(graph.nodes), owner):
        if "." not in path:
            continue
        nodes = list(group)
        if len(nodes) < 2:  # noqa: PLR2004 - a single attribute needs no shared lookup
            continue
        with graph.inserting_before(nodes[0]):
            module = graph.get_attr(path)
        for node in nodes:
            name = str(node.target).rpartition(".")[2]
            node.op = "call_function"
            node.target = getattr
            node.args = (module, name)


def graph_module(root: nn.Module, graph: fx.Graph) -> fx.GraphModule:
    """`fx.GraphModule(root, graph)` whose graph refers to it weakly.

    fx makes a reference cycle there: the weights of a deleted model then stay on the GPU until Python's garbage
    collector happens to run.
    """
    gm = fx.GraphModule(root, graph)
    gm.graph.owning_module = weakref.proxy(gm)  # ty: ignore[invalid-assignment] - it acts as the module
    return gm


def finish(gm: fx.GraphModule) -> None:
    """Dce + lint + recompile."""
    dce(gm.graph)
    gm.graph.lint()
    recompile(gm)


_deferred: set[int] = set()
"""`id`s of the GraphModules inside `deferred_recompile`."""


def recompile(gm: fx.GraphModule) -> None:
    """`gm.recompile()`, or nothing inside `deferred_recompile(gm)`, which recompiles once at its end."""
    if id(gm) not in _deferred:
        gm.recompile()


@contextlib.contextmanager
def deferred_recompile(gm: fx.GraphModule) -> Generator[None]:
    """Rewrite passes in the block recompile `gm` once, at its end (each recompile costs ~6 ms; none runs `gm`)."""
    if id(gm) in _deferred:
        yield
        return
    _deferred.add(id(gm))
    try:
        yield
    finally:
        _deferred.discard(id(gm))
    gm.recompile()


def ok_conv(m: object, *, stem_ok: bool = False) -> bool:
    """Dense fp16 Conv2d the fused conv covers (groups 1, no dilation, zero padding, C / K multiples of 8)."""
    return (
        is_base(m, nn.Conv2d)
        and m.groups == 1
        and m.dilation == (1, 1)
        and m.padding_mode == "zeros"
        and not isinstance(m.padding, str)
        and (m.in_channels % 8 == 0 or (stem_ok and m.in_channels < 8))  # noqa: PLR2004
        and m.out_channels % 8 == 0
        and m.weight.dtype == torch.half
    )


def pair(v: int | tuple[int, ...] | list[int]) -> list[int]:
    """Two-element list of an int or pair."""
    return list(v) if isinstance(v, (tuple, list)) else [v, v]
