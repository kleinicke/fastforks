"""torch.fx helpers shared by the passes."""

from __future__ import annotations

import contextlib
import itertools
import operator
from typing import TYPE_CHECKING

import torch
import torch.nn.functional as F
from torch import fx, nn

from fastforks._core.patch import base_type, is_base

from . import ops

if TYPE_CHECKING:
    from collections.abc import Callable, Generator

# activation code of the fused ops: 1 relu, 2 relu6, 3 silu, 4 hardswish, 5 gelu, 6 gelu (tanh)
ACTS: dict[object, int] = {
    nn.ReLU: 1,
    nn.ReLU6: 2,
    nn.SiLU: 3,
    nn.Hardswish: 4,
    F.relu: 1,
    F.relu6: 2,
    F.silu: 3,
    F.hardswish: 4,
    torch.relu: 1,
}
ADDS = (operator.add, torch.add, operator.iadd)


# ops that write into an argument: their graph nodes have no users but must stay
INPLACE: frozenset[Callable[..., object]] = frozenset(
    {ops.conv_fused_into, ops.conv_tc_into, ops.pw_into, ops.chan_gather, ops.mbconv_into}
)


def dce(g: fx.Graph) -> None:
    """Dead-code elimination that keeps the in-place ops."""
    g.eliminate_dead_code(is_impure_node=lambda n: n.is_impure() or n.target in INPLACE)


def act_of(node: fx.Node, mods: dict[str, nn.Module]) -> int | None:
    """Activation code of `node` if it is a supported activation call, else None."""
    if node.op == "call_module":
        m = mods[str(node.target)]
        if is_base(m, nn.GELU):
            return 5 if m.approximate == "none" else 6
        return ACTS.get(base_type(m))
    if node.op == "call_function":
        return ACTS.get(node.target)
    if node.op == "call_method" and node.target in {"relu", "relu_"}:
        return 1
    return None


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
