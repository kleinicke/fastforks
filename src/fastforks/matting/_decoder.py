"""Trace a U-Net-style matting decoder and fuse each bilinear resize + skip concatenation into one kernel."""

from __future__ import annotations

import operator

import torch
import torch.nn.functional as F

from fastforks.kernels import resize_cat_px
from fastforks.kernels.resize_cat import resize_cat


def tracer(leaf: type[torch.nn.Module]) -> torch.fx.Tracer:
    """A tracer that keeps each `leaf` instance (the fused convolution) as one node."""

    class _Tracer(torch.fx.Tracer):
        def is_leaf_module(self, m: torch.nn.Module, module_qualified_name: str) -> bool:
            return isinstance(m, leaf) or super().is_leaf_module(m, module_qualified_name)

    return _Tracer()


def fold_residual_adds(net: torch.nn.Module, graph: torch.fx.Graph, leaf: type[torch.nn.Module]) -> None:
    """Replace `leaf_a(x) + leaf_b(...)` (the RSU block tail) by `leaf_a(x, leaf_b(...))`: `leaf_a` adds the residual.

    For leaves whose output is a ReLU's (non-negative), run by `cnn_kernels.conv_relu_add` with a second argument.
    """
    order = {node: i for i, node in enumerate(graph.nodes)}

    def is_leaf(node: object) -> bool:
        return (
            isinstance(node, torch.fx.Node)
            and node.op == "call_module"
            and isinstance(net.get_submodule(str(node.target)), leaf)
        )

    for node in list(graph.nodes):
        if node.target is operator.add and len(node.args) == 2 and not node.kwargs:  # noqa: PLR2004 - two operands
            a, r = node.args
            if is_leaf(a) and is_leaf(r) and len(a.users) == 1 and len(a.args) == 1 and order[r] < order[a]:
                a.args = (a.args[0], r)
                node.replace_all_uses_with(a)
                graph.erase_node(node)


def _resized_for(up: object, skip: object) -> bool:
    if not isinstance(up, torch.fx.Node) or up.target is not F.interpolate:
        return False
    size = up.kwargs.get("size")
    if not isinstance(size, torch.fx.Node) or size.target is not operator.getitem or size.args[1] != slice(2, None):
        return False
    shape = size.args[0]
    return bool(
        isinstance(shape, torch.fx.Node)
        and shape.target is getattr
        and shape.args == (skip, "shape")
        and up.kwargs["mode"] == "bilinear"
        and not up.kwargs["align_corners"]
        and not up.kwargs["antialias"]
    )


def fuse_resize_cat(graph: torch.fx.Graph, *, per_pixel: bool = False) -> None:
    """Replace `cat([interpolate(x, skip.shape[2:]), skip], 1)` by `resize_cat(x, skip)`.

    `per_pixel`: by `resize_cat_px.resize_cat` (same bits; the card lists `resize_cat_px`).
    """
    fused = resize_cat_px.resize_cat if per_pixel else resize_cat
    for node in graph.nodes:
        if node.target == torch.cat:
            operands = node.args[0]
            if isinstance(operands, (tuple, list)) and len(operands) == 2:  # noqa: PLR2004 - resized map, skip
                up, skip = operands
                if isinstance(up, torch.fx.Node) and _resized_for(up, skip):
                    node.target = fused
                    node.args = (up.args[0], skip)
