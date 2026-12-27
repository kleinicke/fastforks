"""fx graph rewrites of BN-folded fp16 CNN graphs onto the fvm kernels (kernels mode).

Order (`fuse_cnn`): conv [+ residual] [+ act] -> fused conv, depthwise convs, unfoldable BN [+ relu], concat buffers,
merged concat convs, max / avg pool, stem conv + pool, then expand 1x1 + depthwise in one kernel, EfficientViT
attention, grouped convs, depthwise with channel multiplier, half2 depthwise, RegNet grouped convs + SE scale.
"""

from __future__ import annotations

import inspect
import operator
from typing import TYPE_CHECKING, Any, cast

import torch
import torch.nn.functional as F
from torch import fx, nn

from fastforks._core.patch import base_type, is_base, on_load, override
from fastforks.shared.bn_fold import bn_scale_shift

from . import conv_ops, ops
from .fold import module_uses
from .graph import ADDS, MULS, act_of, attr, dce, finish, ok_conv, pair, recompile, slope_of

if TYPE_CHECKING:
    from collections.abc import Sequence

MERGE_M = 8192  # cat2: one merged conv up to this many output pixels
_BIN = 2  # binary op argument count


def _rup(v: int, m: int) -> int:
    return (v + m - 1) // m * m


def _flag(gm: fx.GraphModule, name: str, value: int) -> None:
    """Plain (non-tensor) attribute on the GraphModule: pass counts and the input-format flags read by FastModel."""
    object.__setattr__(gm, name, value)
    gm.meta.setdefault("_user_preserved_attributes", {})[name] = value  # torch.fx: a deepcopy keeps these


def _mods(gm: fx.GraphModule) -> dict[str, nn.Module]:
    return dict(gm.named_modules())


def _module(mods: dict[str, nn.Module], node: fx.Node) -> nn.Module | None:
    return mods.get(str(node.target)) if node.op == "call_module" else None


def _users(node: fx.Node) -> list[fx.Node]:
    return list(node.users)


def _take_act(node: fx.Node, mods: dict[str, nn.Module]) -> tuple[fx.Node, int]:
    """(last node, act code): the single activation consumer of `node` if there is one."""
    us = _users(node)
    if len(us) == 1:
        a = act_of(us[0], mods)
        if a is not None:
            return us[0], a
    return node, 0


def _padded(mods: dict[str, nn.Module], node: fx.Node, conv: nn.Conv2d) -> tuple[Any, list[int]]:
    """(input, (top, left, bottom, right)) of a conv, the zeros a `F.pad` or `ZeroPad2d` adds before it included."""
    x, (ph, pw) = cast("fx.Node", node.args[0]), cast("tuple[int, int]", conv.padding)
    source, ends, pad = None, None, _module(mods, x)
    if x.op == "call_function" and x.target is F.pad:
        at = inspect.signature(F.pad).bind(*x.args, **x.kwargs).arguments
        source, ends = at["input"], at["pad"] if at.get("mode", "constant") == "constant" else None
        ends = None if at.get("value") else ends
    elif is_base(pad, nn.ZeroPad2d):
        source, ends = x.args[0], pad.padding
    if not isinstance(ends, (tuple, list)) or len(ends) != 4 or not all(isinstance(i, int) and i >= 0 for i in ends):  # noqa: PLR2004
        return x, [ph, pw, ph, pw]
    left, right, top, bottom = ends
    return source, [ph + top, pw + left, ph + bottom, pw + right]


def _tail(
    gm: fx.GraphModule, node: fx.Node, mods: dict[str, nn.Module], *, add: bool = True
) -> tuple[fx.Node, fx.Node | None, int, dict[str, Any]]:
    """(last node, residual, act code, keywords): what the pass of a conv takes along, [+ map] [act] [* s + t]."""
    last, res = node, None
    us = _users(last)
    if add and len(us) == 1 and us[0].op == "call_function" and us[0].target in ADDS and len(us[0].args) == _BIN:
        a, b = us[0].args
        other = b if a is last else a
        if isinstance(other, fx.Node) and other is not last and not us[0].kwargs:
            last, res = us[0], other
    us = _users(last)
    conv: Any = mods[str(node.target)]
    hard = len(us) == 1 and (us[0].target is F.hardsigmoid or is_base(_module(mods, us[0]), nn.Hardsigmoid))
    if hard and isinstance(conv, nn.Conv2d):
        three = torch.full((conv.out_channels,), 3.0, device=conv.weight.device)
        conv.register_buffer("_three", three, persistent=False)
        with gm.graph.inserting_before(us[0]):  # relu6(y + 3) / 6
            more = {"shift": gm.graph.get_attr(f"{node.target}._three"), "affine": (1 / 6, 0.0)}
        return us[0], res, conv_ops.RELU6, more
    act = act_of(us[0], mods, every=True) if len(us) == 1 else None
    if act == conv_ops.SLOPE:
        return us[0], res, act, {"affine": (slope_of(us[0], mods), 0.0)}
    if act == conv_ops.SIGMOID and any(u.target in MULS for u in us[0].users):
        act = None  # a gate: `fuse_se_scale`
    if act is not None:
        last = us[0]
    last, more = _take_affine(gm, node, last)
    return last, res, act or 0, more


def _take_affine(gm: fx.GraphModule, conv: fx.Node, node: fx.Node) -> tuple[fx.Node, dict[str, Any]]:
    """(last node, `affine` of the kernels): `* s + t` by single numbers after `node` (HGNetV2's learnable ones).

    The names of s and t go into `conv.meta`, for `_load_affines`.
    """
    last, names = node, []
    for ops_ in (MULS, ADDS):
        us = _users(last)
        if len(us) != 1 or us[0].op != "call_function" or us[0].target not in ops_ or len(us[0].args) != _BIN:
            return node, {}
        (other,) = [a for a in us[0].args if a is not last] or [None]
        value = attr(gm, other)
        if value is None or value.numel() != 1 or us[0].kwargs or cast("fx.Node", other).op != "get_attr":
            return node, {}
        names.append(str(cast("fx.Node", other).target))
        last = us[0]
    conv.meta["affine"] = names
    on_load(gm, _load_affines)
    return last, {"affine": _numbers(gm, names)}


def _numbers(gm: fx.GraphModule, names: Sequence[str]) -> tuple[float, ...]:
    return tuple(operator.attrgetter(name)(gm).item() for name in names)


def _load_affines(gm: fx.GraphModule, _keys: object) -> None:
    """After a load of weights: read the learnable numbers again that the calls in the graph hold (`_take_affine`)."""
    for node in gm.graph.nodes:
        if "affine" in node.meta and "affine" in node.kwargs:
            node.kwargs = {**node.kwargs, "affine": _numbers(gm, node.meta["affine"])}
    gm.recompile()


# --- stem -------------------------------------------------------------------------------------------------------


def direct_stem(gm: fx.GraphModule) -> bool:
    """Graph input -> one Conv2d (C <= 4, R*S <= 25, K in STEM_K) [-> act]  ==>  ops.stem_direct (raw input)."""
    mods = _mods(gm)
    ph = [n for n in gm.graph.nodes if n.op == "placeholder"]
    if len(ph) != 1 or len(ph[0].users) != 1:
        return False
    u = next(iter(ph[0].users))
    if not is_base(_module(mods, u), nn.Conv2d) and len(u.users) == 1:  # a pad before it?
        u = next(iter(u.users))
    c = _module(mods, u)
    if not (
        isinstance(c, nn.Conv2d)
        and is_base(c, nn.Conv2d)
        and c.groups == 1
        and c.dilation == (1, 1)
        and c.padding_mode == "zeros"
        and not isinstance(c.padding, str)
        and c.in_channels <= 4  # noqa: PLR2004
        and c.kernel_size[0] * c.kernel_size[1] <= 25  # noqa: PLR2004
        and c.out_channels in ops.STEM_K
        and c.weight.dtype == torch.half
    ):
        return False
    x, (top, left, bottom, right) = _padded(mods, u, c)
    more = max(right - left, 0), max(left - right, 0), max(bottom - top, 0), max(top - bottom, 0)
    weight = F.pad(c.weight.data, more)  # taps of 0 for the kernel, which pads both ends alike
    if x is not ph[0] or weight[0, 0].numel() > 25:  # noqa: PLR2004
        return False
    _flag(gm, "stem_in_chans", c.in_channels)  # the kernel reads any C: FastModel checks the input against it
    c.register_buffer("w_t", weight.permute(2, 3, 1, 0).contiguous())
    last, act = _take_act(u, mods)
    g = gm.graph
    with g.inserting_before(last.next):
        w = g.get_attr(f"{u.target}.w_t")
        b = g.get_attr(f"{u.target}.bias") if c.bias is not None else None
        args = (x, w, b, list(c.stride), [max(top, bottom), max(left, right)], act)
        new = g.call_function(ops.stem_direct, args)
    last.replace_all_uses_with(new)
    new.args = args
    dce(g)
    return True


def pad_stem(gm: fx.GraphModule) -> bool:
    """Graph input -> one Conv2d with C < 8: zero-pad its weight to C = 8 (input from ops.input_nhwc8)."""
    mods = _mods(gm)
    ph = [n for n in gm.graph.nodes if n.op == "placeholder"]
    if len(ph) != 1 or len(ph[0].users) != 1:
        return False
    u = next(iter(ph[0].users))
    c = _module(mods, u)
    if not isinstance(c, nn.Conv2d) or not ok_conv(c, stem_ok=True) or c.in_channels >= 8:  # noqa: PLR2004
        return False
    if module_uses(gm.graph)[str(u.target)] != 1:  # a second call reads fewer than 8 channels
        return False
    _flag(gm, "stem_in_chans", c.in_channels)  # the padded conv takes any C <= 8: FastModel checks the input against it
    w = torch.zeros(c.out_channels, 8, *c.kernel_size, dtype=c.weight.dtype, device=c.weight.device)
    w[:, : c.in_channels] = c.weight.data
    c.weight = nn.Parameter(w, requires_grad=False)
    c.in_channels = 8
    return True


# --- conv fusion ------------------------------------------------------------------------------------------------


def _gamma(other: object) -> object:
    """The parameter node of a per-channel constant: `get_attr`, or its `reshape` / `view` (timm's `LayerScale2d`)."""
    if (
        isinstance(other, fx.Node)
        and other.op == "call_method"
        and other.target in {"reshape", "view"}
        and isinstance(other.args[0], fx.Node)
    ):
        return other.args[0]
    return other


def fold_layer_scale(gm: fx.GraphModule) -> int:
    """Conv2d / Linear / BatchNorm2d -> mul(per-channel constant gamma)  ==>  gamma folded into the weights.

    Lets the following residual add fuse into the conv epilogue (a BatchNorm2d folds into its conv later). Dropout
    calls (eval: identity) are dropped first.
    """
    mods = _mods(gm)
    g = gm.graph
    for node in list(g.nodes):
        if isinstance(_module(mods, node), nn.Dropout):
            node.replace_all_uses_with(node.args[0])
            g.erase_node(node)
    params = dict(gm.named_parameters())
    uses = module_uses(g)
    n = 0
    for node in list(g.nodes):
        m: Any = _module(mods, node)
        fc = is_base(m, nn.Linear)
        if not (fc or is_base(m, nn.Conv2d) or (is_base(m, nn.BatchNorm2d) and m.affine)) or len(node.users) != 1:
            continue
        u = next(iter(node.users))
        if not (u.op == "call_function" and u.target in MULS and len(u.args) == _BIN and not u.kwargs):
            continue
        other = _gamma(u.args[1] if u.args[0] is node else u.args[0])
        if not (isinstance(other, fx.Node) and other.op == "get_attr"):
            continue
        gam = params.get(str(other.target))
        channels = len(m.weight)
        if gam is None or gam.numel() != channels or uses[str(node.target)] != 1 or (fc and gam.shape[-1] != channels):
            continue
        with torch.no_grad():
            gv = gam.detach().reshape(-1).float()
            scale = gv.view(-1, *(1,) * (m.weight.dim() - 1))
            m.weight.data = (m.weight.float() * scale).to(m.weight.dtype)
            if m.bias is not None:
                m.bias.data = (m.bias.float() * gv).to(m.bias.dtype)
        u.replace_all_uses_with(node)
        g.erase_node(u)
        n += 1
    dce(g)
    # Dropout removal and dead-code elimination can change the graph even when
    # no LayerScale was folded; Dynamo needs code and line metadata in sync.
    recompile(gm)
    return n


def _conv_relu(m: nn.Conv2d, x: torch.Tensor) -> torch.Tensor:
    """`relu(m(x))`, in one cuDNN call outside of training and tracing."""
    if (
        x.is_cuda
        and torch.version.hip is None  # `is_cuda` is true on AMD GPUs too, whose PyTorch has no cuDNN
        and x.dtype is m.weight.dtype
        and not (torch.is_grad_enabled() and (x.requires_grad or m.weight.requires_grad))
        and not (torch.compiler.is_compiling() or torch.jit.is_tracing())
    ):
        return torch.cudnn_convolution_relu(x, m.weight, m.bias, pair(m.stride), (0, 0), (1, 1), 1)
    return F.relu(m._conv_forward(x, m.weight, m.bias))  # noqa: SLF001 - `nn.Conv2d.forward` before this override


def join_relu(gm: fx.GraphModule) -> int:
    """1x1 Conv2d -> relu  ==>  one cuDNN call, which also adds the bias (portable fp16: 2 to 20 % of a network).

    Not for 3x3 convs, which cuDNN then runs 2 to 3 times slower. A conv changed here stays right in the model it was
    traced from: a second relu changes nothing.
    """
    mods, uses, n = _mods(gm), module_uses(gm.graph), 0
    for node in list(gm.graph.nodes):
        m: Any = _module(mods, node)
        overridden = type(m) != base_type(m)  # noqa: E721 - an override of its own class
        if not is_base(m, nn.Conv2d) or overridden or m.kernel_size != (1, 1) or m.groups != 1:
            continue
        last, act = _take_act(node, mods)
        if act != conv_ops.RELU or uses[str(node.target)] != 1 or m.padding_mode != "zeros" or m.padding != (0, 0):
            continue
        override(m, _conv_relu)
        last.replace_all_uses_with(node)
        gm.graph.erase_node(last)
        n += 1
    if n:
        recompile(gm)
    return n


def pad_conv_pairs(gm: fx.GraphModule) -> int:
    """Conv2d A (out % 8 != 0) -> [act] -> Conv2d B: zero-pad the channels between them to a multiple of 8.

    SE squeeze / excite convs, so both run on the fused conv. Exact: act(0) = 0, zero weights.
    """
    mods = _mods(gm)
    uses = module_uses(gm.graph)
    n = 0
    for node in list(gm.graph.nodes):
        a = _module(mods, node)
        if not is_base(a, nn.Conv2d) or a.groups != 1 or a.out_channels % 8 == 0 or len(node.users) != 1:
            continue
        u = next(iter(node.users))
        if act_of(u, mods) is not None and len(u.users) == 1:
            u = next(iter(u.users))
        b = _module(mods, u)
        if not is_base(b, nn.Conv2d) or b.groups != 1 or b.in_channels != a.out_channels:
            continue
        if uses[str(node.target)] != 1 or uses[str(u.target)] != 1:
            continue
        c = a.out_channels
        cp = _rup(c, 8)
        with torch.no_grad():
            wa = torch.zeros((cp, *a.weight.shape[1:]), dtype=a.weight.dtype, device=a.weight.device)
            wa[:c] = a.weight
            a.weight = nn.Parameter(wa, requires_grad=False)
            if a.bias is not None:
                ba = torch.zeros(cp, dtype=a.bias.dtype, device=a.bias.device)
                ba[:c] = a.bias
                a.bias = nn.Parameter(ba, requires_grad=False)
            wb = torch.zeros((b.out_channels, cp, *b.weight.shape[2:]), dtype=b.weight.dtype, device=b.weight.device)
            wb[:, :c] = b.weight
            b.weight = nn.Parameter(wb, requires_grad=False)
        a.out_channels = cp
        b.in_channels = cp
        n += 1
    return n


def pad_split_convs(gm: fx.GraphModule) -> int:
    """Conv2d (out % 8 != 0) whose only user is `torch.split(.., sizes, dim=1)`: zero-pad outputs to a multiple of 8.

    FocalNet's modulation projection (2C + L + 1 outputs) otherwise misses the fused conv. The split gets one more chunk
    for the padding, which nothing reads.
    """
    mods = _mods(gm)
    uses = module_uses(gm.graph)
    n = 0
    for node in list(gm.graph.nodes):
        a = _module(mods, node)
        if not is_base(a, nn.Conv2d) or a.groups != 1 or a.out_channels % 8 == 0 or len(node.users) != 1:
            continue
        u = next(iter(node.users))
        if u.op != "call_function" or u.target is not torch.functional.split or uses[str(node.target)] != 1:
            continue
        sizes = u.args[1] if len(u.args) > 1 else u.kwargs.get("split_size_or_sections")
        dim = u.args[2] if len(u.args) > 2 else u.kwargs.get("dim", 0)  # noqa: PLR2004
        if dim != 1 or not isinstance(sizes, list | tuple) or sum(sizes) != a.out_channels:
            continue
        c = a.out_channels
        cp = _rup(c, 8)
        with torch.no_grad():
            wa = torch.zeros((cp, *a.weight.shape[1:]), dtype=a.weight.dtype, device=a.weight.device)
            wa[:c] = a.weight
            a.weight = nn.Parameter(wa, requires_grad=False)
            if a.bias is not None:
                ba = torch.zeros(cp, dtype=a.bias.dtype, device=a.bias.device)
                ba[:c] = a.bias
                a.bias = nn.Parameter(ba, requires_grad=False)
        a.out_channels = cp
        u.args = (node, [*sizes, cp - c], *u.args[2:])
        n += 1
    return n


def fuse_graph(gm: fx.GraphModule) -> int:
    """Conv -> [add(other)] -> [act] -> [* s + t]  ==>  ops.conv_fused(x, w, b, other, pad, stride, act); the count.

    LayerScales are folded before (`fold_layer_scale`, in the portable pipeline), so the residual add follows the conv.
    """
    _flag(gm, "npad", pad_conv_pairs(gm) + pad_split_convs(gm))
    _flag(gm, "raw_input", direct_stem(gm))
    _flag(gm, "pad8", False if gm.raw_input else pad_stem(gm))
    mods = _mods(gm)
    g = gm.graph
    n = 0
    for node in list(g.nodes):
        conv = _module(mods, node)
        if not isinstance(conv, nn.Conv2d) or not ok_conv(conv):
            continue
        conv.weight.data = conv.weight.data.contiguous(memory_format=torch.channels_last)
        last, res, act, more = _tail(gm, node, mods)
        with g.inserting_before(last.next):
            w = g.get_attr(f"{node.target}.weight")
            b = g.get_attr(f"{node.target}.bias") if conv.bias is not None else None
            args = (node.args[0], w, b, res, list(conv.padding), list(conv.stride), act)
            new = g.call_function(ops.conv_fused, args, more)
        last.replace_all_uses_with(new)
        new.args, new.meta = args, node.meta
        n += 1
    finish(gm)
    return n


def dw_add(  # noqa: PLR0913, PLR0917 - `ops.dwconv`'s arguments
    x: torch.Tensor,
    w: torch.Tensor,
    b: torch.Tensor | None,
    stride: Sequence[int],
    pad: Sequence[int],
    act: int,
    dilation: Sequence[int],
    res: torch.Tensor,
    affine: tuple[float, float] = (1.0, 0.0),
    shift: torch.Tensor | None = None,
) -> torch.Tensor:
    """`ops.dwconv` whose output has x's shape, `+ res` before the activation (in its pass if `res` has it too)."""
    if res.shape == x.shape:
        return ops.dwconv(x, w, b, stride, pad, act, dilation, res=res, affine=affine, shift=shift)
    return conv_ops.apart(ops.dwconv(x, w, b, stride, pad, 0, dilation, shift=shift), res, act, affine)


def _ok_dw(m: object) -> bool:
    return (
        is_base(m, nn.Conv2d)
        and m.groups == m.in_channels == m.out_channels
        and m.in_channels % 4 == 0
        and m.padding_mode == "zeros"
        and not isinstance(m.padding, str)
        and m.weight.dtype == torch.half
    )


def fuse_dw(gm: fx.GraphModule) -> int:
    """Depthwise Conv2d [+ map] [-> act] [-> * s + t]  ==>  ops.dwconv (weight as an [R, S, C] buffer)."""
    mods = _mods(gm)
    g = gm.graph
    n = 0
    for node in list(g.nodes):
        conv = _module(mods, node)
        if not isinstance(conv, nn.Conv2d) or not _ok_dw(conv):
            continue
        conv.register_buffer("w_rsc", conv_ops.rsc(conv.weight))
        x, pad = _padded(mods, node, conv)
        ends = zip(pad[:2], pad[2:], conv.dilation, conv.kernel_size, strict=True)
        same = conv.stride == (1, 1) and all(p + e == d * (k - 1) for p, e, d, k in ends)
        last, res, act, more = _tail(gm, node, mods, add=same)
        with g.inserting_before(last.next):
            w = g.get_attr(f"{node.target}.w_rsc")
            b = g.get_attr(f"{node.target}.bias") if conv.bias is not None else None
            args = (x, w, b, list(conv.stride), pad if pad[:2] != pad[2:] else pad[:2], act, list(conv.dilation))
            args += () if res is None else (res,)
            new = g.call_function(ops.dwconv if res is None else dw_add, args, more)
        last.replace_all_uses_with(new)
        new.args, new.meta = args, node.meta
        n += 1
    dce(g)
    return n


def fuse_fc(gm: fx.GraphModule) -> int:
    """Linear [+ map] [-> act]  ==>  conv_ops.linear."""
    mods = _mods(gm)
    g = gm.graph
    n = 0
    for node in list(g.nodes):
        fc = _module(mods, node)
        if not is_base(fc, nn.Linear) or fc.weight.dtype != torch.half:
            continue
        last, res, act, more = _tail(gm, node, mods)
        if more or last is node:
            continue
        with g.inserting_before(last.next):
            w = g.get_attr(f"{node.target}.weight")
            b = g.get_attr(f"{node.target}.bias") if fc.bias is not None else None
            new = g.call_function(conv_ops.linear, (node.args[0], w, b), {"act": act, "every": True})
        last.replace_all_uses_with(new)
        if res is not None:
            new.kwargs = {**new.kwargs, "res": res}
        n += 1
    dce(g)
    return n


def _bn_affine(m: nn.BatchNorm2d, _keys: object) -> None:
    """The eval BatchNorm as one per-channel scale / shift (`_sc`, `_sh`; derived, so not in the state dict)."""
    rv, rm = m.running_var, m.running_mean
    assert rv is not None  # noqa: S101 - checked by the caller
    assert rm is not None  # noqa: S101
    with torch.no_grad():
        sc, sh = bn_scale_shift(m.weight if m.affine else None, m.bias if m.affine else None, rm, rv, m.eps, div=True)
    m.register_buffer("_sc", sc.contiguous(), persistent=False)
    m.register_buffer("_sh", sh.contiguous(), persistent=False)


def replace_bn_act(gm: fx.GraphModule) -> int:
    """Remaining (unfoldable, e.g. pre-activation) eval BatchNorm2d [-> ReLU]  ==>  conv_ops.epilogue."""
    mods = _mods(gm)
    g = gm.graph
    n = 0
    for node in list(g.nodes):
        m = _module(mods, node)
        if not is_base(m, nn.BatchNorm2d) or m.num_features % 8:
            continue
        if m.running_var is None or m.running_mean is None:
            continue
        _bn_affine(m, None)
        on_load(m, _bn_affine)  # a later load of the running stats rederives scale / shift
        last, act = node, 0
        us = _users(node)
        if len(us) == 1 and act_of(us[0], mods) == conv_ops.RELU:
            last, act = us[0], conv_ops.RELU
        with g.inserting_before(last.next):
            s_ = g.get_attr(f"{node.target}._sc")
            t_ = g.get_attr(f"{node.target}._sh")
            new = g.call_function(conv_ops.epilogue, (node.args[0], None, None, act), {"scale": s_, "shift": t_})
        last.replace_all_uses_with(new)
        n += 1
    dce(g)
    return n


def fuse_into(gm: fx.GraphModule) -> int:
    """aten.copy_(buf[idx], conv_fused(...))  ==>  ops.conv_fused(..., out=buf[idx])  (DenseNet buffers)."""
    g = gm.graph
    n = 0
    for node in list(g.nodes):
        if node.op != "call_function" or node.target is not torch.ops.aten.copy_.default:
            continue
        view, val = node.args[:2]
        if not (isinstance(val, fx.Node) and val.target is ops.conv_fused and len(val.users) == 1):
            continue
        with g.inserting_before(node):
            g.call_function(ops.conv_fused, val.args, {**val.kwargs, "out": view}).meta = val.meta
        node.replace_all_uses_with(view)
        g.erase_node(node)
        g.erase_node(val)
        n += 1
    return n


def cat_buffer(
    x: torch.Tensor, taps: Sequence[int], pad: Sequence[int], stride: Sequence[int], channels: int
) -> torch.Tensor:
    """Channels-last fp16 buffer `[N, channels, P, Q]` for the outputs of convs of `x`; `taps`: the span of a filter."""
    n, _, *size = x.shape
    ends = zip(size, taps, pad[:2], pad[-2:], stride, strict=True)
    out = [(i + p + e - t) // s + 1 for i, t, p, e, s in ends]
    return torch.empty((n, channels, *out), device=x.device, dtype=x.dtype, memory_format=torch.channels_last)


def _cat_dim(node: fx.Node) -> object:
    return node.args[1] if len(node.args) > 1 else node.kwargs.get("dim", 0)


def _cat_parts(node: fx.Node) -> list[fx.Node] | None:
    """The convs whose outputs `torch.cat(..., 1)` joins, through nested ones; None: something else is among them."""
    if not (node.op == "call_function" and node.target is torch.cat and node.args and _cat_dim(node) == 1):
        return None
    out: list[fx.Node] = []
    for a in node.args[0]:  # ty: ignore[not-iterable] - torch.cat's tensor list
        if not isinstance(a, fx.Node):
            return None
        if a.target is torch.cat and len(a.users) == 1:
            sub = _cat_parts(a)
            if sub is None:
                return None
            out += sub
        elif a.target in {ops.conv_fused, ops.dwconv} and "out" not in a.kwargs:
            out.append(a)
        else:
            return None
    return out


def _conv_out(gm: fx.GraphModule, node: fx.Node) -> tuple[int, tuple[Any, ...]] | None:
    """The output channels of a fused or depthwise conv, and `cat_buffer`'s arguments for its output's size."""
    x, w = node.args[0], attr(gm, node.args[1])
    if w is None:
        return None
    if node.target is ops.dwconv:  # [R, S, C]
        (r, s, k), (stride, pad, dilation) = w.shape, (node.args[i] for i in (3, 4, 6))
    else:
        (k, _, r, s), (pad, stride), dilation = w.shape, node.args[4:6], (1, 1)
    taps = tuple((n - 1) * d + 1 for n, d in zip((r, s), dilation, strict=True))  # ty: ignore[invalid-argument-type]
    return k, (x, taps, pad, stride)


def cat_into(gm: fx.GraphModule) -> int:
    """torch.cat([conv, ...], 1) of fused and depthwise convs  ==>  one buffer, every conv writes its channel slice.

    No concatenation copies (SqueezeNet Fire, Inception A / C / E, HGNetV2); other readers of a part read the slice.
    """
    g = gm.graph
    n = 0
    for node in list(g.nodes):
        if node.op != "call_function" or node.target is not torch.cat:
            continue
        if any(u.target is torch.cat for u in node.users):  # handled as part of the outer cat
            continue
        ps = _cat_parts(node)
        if not ps or len(ps) < 2 or len({*ps}) < len(ps):  # noqa: PLR2004 - a conv has one output
            continue
        outs = [o for o in (_conv_out(gm, p) for p in ps) if o is not None and o[0] % 8 == 0]
        if len(outs) != len(ps):
            continue
        order = {x: i for i, x in enumerate(g.nodes)}
        first = min(range(len(ps)), key=lambda i: order[ps[i]])
        with g.inserting_before(ps[first]):
            buf = g.call_function(cat_buffer, (*outs[first][1], sum(k for k, _ in outs)))
        off = 0
        for c, (k, _) in zip(ps, outs, strict=True):
            with g.inserting_before(c):
                view = g.call_function(operator.getitem, (buf, (slice(None), slice(off, off + k))))
            c.kwargs = {**c.kwargs, "out": view}
            off += k
        node.replace_all_uses_with(buf)
        dce(g)
        n += 1
    return n


def merge_cat_convs(gm: fx.GraphModule) -> int:  # noqa: C901, PLR0915 - one pattern match
    """torch.cat([conv_fused(x, ...), ...], 1) of convs reading the same x  ==>  one merged conv.

    Same stride / act, no residual, square odd kernels with 'same' padding: ONE conv with the smaller kernels
    zero-embedded at the centre of the largest (SqueezeNet Fire);
    two convs (1x1 + KxK): ops.cat2 decides merged / separate by the problem size.
    """
    g = gm.graph
    n = 0
    for node in list(g.nodes):
        if node.op != "call_function" or node.target is not torch.cat or _cat_dim(node) != 1:
            continue
        ps = node.args[0]
        if not isinstance(ps, (list, tuple)) or len(ps) < 2:  # noqa: PLR2004
            continue
        if not all(
            isinstance(p, fx.Node) and p.target is ops.conv_fused and len(p.users) == 1 and not p.kwargs for p in ps
        ):
            continue
        nodes: list[fx.Node] = list(ps)
        x0 = nodes[0].args[0]
        ws = [attr(gm, p.args[1]) for p in nodes]
        if any(w is None for w in ws):
            continue
        wts: list[torch.Tensor] = ws  # ty: ignore[invalid-assignment] - checked above
        ok = all(
            p.args[0] is x0
            and p.args[3] is None
            and list(p.args[5]) == list(nodes[0].args[5])  # ty: ignore[invalid-argument-type]
            and p.args[6] == nodes[0].args[6]
            for p in nodes
        )
        ok = ok and all(
            w.shape[2] == w.shape[3] and w.shape[2] % 2 == 1 and list(p.args[4]) == [w.shape[2] // 2] * 2  # ty: ignore[invalid-argument-type]
            for w, p in zip(wts, nodes, strict=True)
        )
        if not ok or list(nodes[0].args[5]) != [1, 1]:  # ty: ignore[invalid-argument-type]
            continue
        kk = max(w.shape[2] for w in wts)
        ktot = sum(w.shape[0] for w in wts)
        wm = torch.zeros(ktot, wts[0].shape[1], kk, kk, dtype=wts[0].dtype, device=wts[0].device)
        bm = torch.zeros(ktot, dtype=wts[0].dtype, device=wts[0].device)
        off = 0
        for w, p in zip(wts, nodes, strict=True):
            o = (kk - w.shape[2]) // 2
            wm[off : off + w.shape[0], :, o : o + w.shape[2], o : o + w.shape[2]] = w
            b = attr(gm, p.args[2])
            if b is not None:
                bm[off : off + w.shape[0]] = b
            off += w.shape[0]
        name = f"_merged{n}"
        mod = nn.Module()
        mod.register_buffer("weight", wm.contiguous(memory_format=torch.channels_last))
        mod.register_buffer("bias", bm)
        gm.add_submodule(name, mod)
        two = len(nodes) == 2 and wts[0].shape[2] == 1 and wts[1].shape[2] == kk  # noqa: PLR2004
        with g.inserting_before(node):
            wn = g.get_attr(f"{name}.weight")
            bn = g.get_attr(f"{name}.bias")
            p0, p1 = nodes[0], nodes[-1]
            if two:
                args = (x0, wn, bn, p0.args[1], p0.args[2], p1.args[1], p1.args[2], p0.args[6], MERGE_M)
                new = g.call_function(ops.cat2, args)
            else:
                args = (x0, wn, bn, None, [kk // 2] * 2, list(p0.args[5]), p0.args[6])  # ty: ignore[invalid-argument-type]
                new = g.call_function(ops.conv_fused, args)
        node.replace_all_uses_with(new)
        g.erase_node(node)
        for p in nodes:
            if not p.users:
                g.erase_node(p)
        n += 1
    finish(gm)
    return n


_MAX_ARGS = ("input", "kernel_size", "stride", "padding", "dilation", "ceil_mode", "return_indices")


def replace_maxpool(gm: fx.GraphModule) -> int:
    """nn.MaxPool2d / F.max_pool2d (constant geometry, no dilation / indices)  ==>  ops.maxpool."""
    mods = _mods(gm)
    n = 0
    for node in list(gm.graph.nodes):
        m = _module(mods, node)
        geo = None
        if is_base(m, nn.MaxPool2d):
            if m.dilation in {1, (1, 1)} and not m.return_indices:
                geo = (m.kernel_size, m.stride if m.stride is not None else m.kernel_size, m.padding, m.ceil_mode)
        elif node.op == "call_function" and node.target is F.max_pool2d and node.args:
            a = dict(zip(_MAX_ARGS, node.args, strict=False))
            a.update(node.kwargs)
            if (
                a.get("dilation", 1) in {1, (1, 1)}
                and not a.get("return_indices", False)
                and "kernel_size" in a
                and all(not isinstance(a.get(k), fx.Node) for k in ("kernel_size", "stride", "padding", "ceil_mode"))
            ):
                geo = (
                    a["kernel_size"],
                    a.get("stride") or a["kernel_size"],
                    a.get("padding", 0),
                    a.get("ceil_mode", False),
                )
        if geo is None:
            continue
        with gm.graph.inserting_before(node):
            args = (node.args[0], pair(geo[0]), pair(geo[1]), pair(geo[2]), bool(geo[3]))
            new = gm.graph.call_function(ops.maxpool, args)
        node.replace_all_uses_with(new)
        gm.graph.erase_node(node)
        n += 1
    return n


_MEAN = 1200  # fixed: pixels above which PyTorch's reduction is as fast as `torch_resize`'s


def spatial_mean(x: torch.Tensor, *, keepdim: bool) -> torch.Tensor:
    """`x.mean((2, 3), keepdim)`; of small maps through `F.adaptive_avg_pool2d`, which `torch_resize` stands in for."""
    if x.ndim != 4 or x.shape[2] * x.shape[3] > _MEAN:  # noqa: PLR2004
        return x.mean((2, 3), keepdim=keepdim)
    y = F.adaptive_avg_pool2d(x, 1)
    return y if keepdim else y.flatten(1)


def replace_mean(gm: fx.GraphModule) -> int:
    """x.mean((2, 3)) / torch.mean(x, (2, 3)) (squeeze-and-excite, heads)  ==>  spatial_mean."""
    n = 0
    for node in list(gm.graph.nodes):
        if (node.op, node.target) not in {("call_method", "mean"), ("call_function", torch.mean)}:
            continue
        a = dict(zip(("input", "dim", "keepdim"), node.args, strict=False)) | node.kwargs
        if set(a) - {"input", "dim", "keepdim"} or a.get("dim") not in ((2, 3), [2, 3]):
            continue
        with gm.graph.inserting_before(node):
            new = gm.graph.call_function(spatial_mean, (a["input"],), {"keepdim": a.get("keepdim", False)})
        node.replace_all_uses_with(new)
        gm.graph.erase_node(node)
        n += 1
    return n


def upsample_cl(x: torch.Tensor, scale_factor: float, mode: str, align_corners: bool | None) -> torch.Tensor:  # noqa: FBT001
    """Upsample on a channels_last copy (the NHWC CUDA kernel is ~25x faster than the NCHW one)."""
    return F.interpolate(
        x.contiguous(memory_format=torch.channels_last),
        scale_factor=scale_factor,
        mode=mode,
        align_corners=align_corners,
    )


def replace_upsample(gm: fx.GraphModule) -> int:
    """nn.Upsample (constant scale_factor, bilinear, 4-D)  ==>  upsample_cl."""
    mods = _mods(gm)
    n = 0
    for node in list(gm.graph.nodes):
        m = _module(mods, node)
        if not is_base(m, nn.Upsample) or m.size is not None or m.mode != "bilinear" or m.scale_factor is None:
            continue
        with gm.graph.inserting_before(node):
            new = gm.graph.call_function(upsample_cl, (node.args[0], m.scale_factor, m.mode, m.align_corners))
        node.replace_all_uses_with(new)
        gm.graph.erase_node(node)
        n += 1
    return n


def add_upsampled(a: torch.Tensor, b: torch.Tensor, s: int) -> torch.Tensor:
    """`a + nearest-upsample(b, s)` as one broadcast add on split views (bit-identical; ~3x less traffic in NHWC)."""
    n, c, h, w = a.shape if a.dim() == 4 else (0, 0, 0, 0)  # noqa: PLR2004
    if h % s or w % s or b.shape != (n, c, h // s, w // s):  # not 4-D, or not an exact multiple: the plain ops
        return a + F.interpolate(b, scale_factor=s, mode="nearest")
    return (a.view(n, c, h // s, s, w // s, s) + b.view(n, c, h // s, 1, w // s, 1)).reshape(n, c, h, w)


def fuse_upsample_add(gm: fx.GraphModule) -> int:
    """add(a, nn.Upsample(nearest, integer scale)(b)), the upsample used only there  ==>  add_upsampled(a, b, s)."""
    mods = _mods(gm)
    n = 0
    for node in list(gm.graph.nodes):
        m = _module(mods, node)
        if not is_base(m, nn.Upsample) or m.size is not None or m.mode != "nearest" or len(node.users) != 1:
            continue
        s = m.scale_factor
        u = next(iter(node.users))
        if not isinstance(s, (int, float)) or s != int(s) or s < 2 or u.op != "call_function" or u.target not in ADDS:  # noqa: PLR2004
            continue
        if len(u.args) != 2 or u.kwargs or u.args[0] is u.args[1]:  # noqa: PLR2004
            continue
        other = u.args[1] if u.args[0] is node else u.args[0]
        with gm.graph.inserting_before(u):
            new = gm.graph.call_function(add_upsampled, (other, node.args[0], int(s)))
        u.replace_all_uses_with(new)
        gm.graph.erase_node(u)
        gm.graph.erase_node(node)
        n += 1
    return n


def add_chain(a: torch.Tensor, terms: tuple[torch.Tensor, ...], scales: tuple[int, ...], relu: bool) -> torch.Tensor:  # noqa: FBT001
    """`relu?(((a + up(t0, s0)) + up(t1, s1)) ...)`, up = nearest by an integer s (1: a plain add).

    One halo_conv `up_add` launch where it fits (gated; same bits as the chain: each add rounded to fp16 in turn),
    else the chain's own ops.
    """
    from fastforks.kernels import halo_conv  # noqa: PLC0415 - a gated library: loaded by the models that opt in

    if halo_conv.up_add_supported(a, terms, scales):
        return halo_conv.up_add(a, terms, scales, relu)
    v = a
    for t, s in zip(terms, scales, strict=True):
        v = add_upsampled(v, t, s) if s > 1 else v + t
    return torch.relu(v) if relu else v


def _add_step(node: fx.Node) -> tuple[fx.Node, fx.Node, int] | None:
    """(accumulator, term, scale) of an out-of-place add / add_upsampled node, else None."""
    if node.op != "call_function" or node.kwargs:
        return None
    a = node.args
    if (
        node.target is add_upsampled
        and isinstance(a[0], fx.Node)
        and isinstance(a[1], fx.Node)
        and isinstance(a[2], int)
    ):
        return a[0], a[1], a[2]
    if node.target not in {operator.add, torch.add} or len(a) != 2 or a[0] is a[1]:  # noqa: PLR2004
        return None
    x, y = a
    if not (isinstance(x, fx.Node) and isinstance(y, fx.Node)):
        return None
    if _add_step(x) is None and _add_step(y) is not None and len(y.users) == 1:  # continue the chain through y
        x, y = y, x
    return x, y, 1


def fuse_add_chains(gm: fx.GraphModule) -> int:
    """Chains of add / add_upsampled nodes (single users, at most `UP_TERMS` terms) [-> ReLU]  ==>  add_chain.

    halo_conv is a gated library: models whose card lists it call this after `optimize` (HRNet's fuse layers).
    """
    from fastforks.kernels.halo_conv import UP_TERMS  # noqa: PLC0415

    g = gm.graph
    n = 0
    for node in list(g.nodes):
        if node.graph is not g or _add_step(node) is None:
            continue
        users = list(node.users)
        if len(users) == 1 and (step := _add_step(users[0])) is not None and step[0] is node:
            continue  # not the chain's end
        relu = len(users) == 1 and users[0].op == "call_function" and users[0].target in {F.relu, torch.relu}
        relu = relu and not users[0].args[1:] and set(users[0].kwargs) <= {"inplace"}
        chain, terms, scales, cur = [node], [], [], node
        while True:
            acc, t, s = _add_step(cur)  # ty: ignore[not-iterable] - checked
            terms.append(t)
            scales.append(s)
            if len(terms) == UP_TERMS or _add_step(acc) is None or len(acc.users) != 1:
                break
            chain.append(acc)
            cur = acc
        if len(chain) == 1 and not relu:
            continue
        end = users[0] if relu else node
        with g.inserting_before(end):
            new = g.call_function(add_chain, (acc, tuple(reversed(terms)), tuple(reversed(scales)), relu))
        end.replace_all_uses_with(new)
        if relu:
            g.erase_node(end)
        for c in chain:
            g.erase_node(c)
        n += 1
    g.lint()
    recompile(gm)
    return n


def fuse_stem_pool(gm: fx.GraphModule) -> int:
    """ops.stem_direct -> ops.maxpool (square, only consumer)  ==>  ops.stem_pool."""
    g = gm.graph
    for node in g.nodes:
        if node.op != "call_function" or node.target is not ops.stem_direct or len(node.users) != 1:
            continue
        u = next(iter(node.users))
        if u.op != "call_function" or u.target is not ops.maxpool:
            return 0
        _, k, s, p, ceil = u.args
        x, w, b, st, pad, act = node.args
        if k[0] != k[1] or s[0] != s[1] or p[0] != p[1] or act > conv_ops.HARDSWISH:
            return 0
        with g.inserting_before(u):
            new = g.call_function(ops.stem_pool, (x, w, b, st, pad, act, k[0], s[0], p[0], bool(ceil)))
        u.replace_all_uses_with(new)
        g.erase_node(u)
        g.erase_node(node)
        g.lint()
        recompile(gm)
        return 1
    return 0


def fuse_all(gm: fx.GraphModule) -> int:
    """Base rewrites (fused conv, depthwise, BN+act, concat buffers, pools, stem + pool); returns the conv count."""
    n = fuse_graph(gm)
    n += fuse_dw(gm)
    _flag(gm, "nfc", fuse_fc(gm))
    _flag(gm, "nbnact", replace_bn_act(gm))
    _flag(gm, "ninto", fuse_into(gm))
    _flag(gm, "nmergecat", merge_cat_convs(gm))
    _flag(gm, "ncatinto", cat_into(gm))
    _flag(gm, "npool", replace_maxpool(gm) + replace_mean(gm))
    _flag(gm, "nstempool", fuse_stem_pool(gm))
    gm.graph.lint()
    recompile(gm)
    return n


# --- fvm_mb passes ----------------------------------------------------------------------------------------------


def widen_groups(gm: fx.GraphModule) -> int:
    """Grouped (not depthwise) Conv2d of a group width off the multiples of 16: neighbouring groups become one.

    With zero weights between them, for `fuse_gconv`, or for the fused conv where one group is left. cuDNN copies the
    maps to another layout and back for a grouped conv: 104 channels in 8 groups at 26 x 26 take 7 us instead of 43.
    """
    n = 0
    for m in gm.modules():
        if not (
            is_base(m, nn.Conv2d)
            and 1 < m.groups < m.in_channels
            and m.in_channels == m.out_channels
            and m.in_channels % 8 == 0
            and m.weight.dtype == torch.half
        ):
            continue
        k, width, *taps = m.weight.shape
        at = next((i for i in (1, 2, 4, 8, 16) if m.groups % i == 0 and i * width % 16 == 0), m.groups)
        if at == 1 or at > 16:  # noqa: PLR2004 - more zeros than cuDNN's layout copies cost
            continue
        groups = m.groups // at
        w = m.weight.new_zeros(groups, at, k // m.groups, at, width, *taps)
        w.diagonal(dim1=1, dim2=3).copy_(m.weight.detach().reshape(groups, at, -1, width, *taps).movedim(1, -1))
        w = w.view(k, at * width, *taps).contiguous(memory_format=torch.channels_last)
        m.groups, m.weight = groups, nn.Parameter(w, requires_grad=False)
        n += 1
    return n


def fuse_gconv(gm: fx.GraphModule) -> int:
    """Grouped (not depthwise) Conv2d [-> act], equal in / out group width % 16 == 0  ==>  ops.gconv."""
    mods = _mods(gm)
    g = gm.graph
    n = 0
    for node in list(g.nodes):
        m = _module(mods, node)
        if not (
            isinstance(m, nn.Conv2d)
            and is_base(m, nn.Conv2d)
            and 1 < m.groups < m.in_channels
            and m.in_channels == m.out_channels
            and (m.in_channels // m.groups) % 16 == 0
            and m.dilation == (1, 1)
            and m.padding_mode == "zeros"
            and not isinstance(m.padding, str)
            and m.weight.dtype == torch.half
        ):
            continue
        m.weight.data = m.weight.data.contiguous(memory_format=torch.channels_last)
        last, act = _take_act(node, mods)
        with g.inserting_before(last.next):
            w = g.get_attr(f"{node.target}.weight")
            b = g.get_attr(f"{node.target}.bias") if m.bias is not None else None
            args = (node.args[0], w, b, list(m.stride), list(m.padding), m.groups, act)
            new = g.call_function(ops.gconv, args)
        last.replace_all_uses_with(new)
        new.args = args
        n += 1
    finish(gm)
    return n


def fuse_dwmult(gm: fx.GraphModule) -> int:
    """Conv2d with groups == C_in and C_out = mult * C_in (mult > 1) [-> act]  ==>  ops.dwmult (FastViT)."""
    mods = _mods(gm)
    g = gm.graph
    n = 0
    for node in list(g.nodes):
        m = _module(mods, node)
        if not (
            isinstance(m, nn.Conv2d)
            and is_base(m, nn.Conv2d)
            and m.groups == m.in_channels
            and m.out_channels % m.in_channels == 0
            and m.out_channels > m.in_channels
            and m.out_channels % 8 == 0
            and m.dilation == (1, 1)
            and m.padding_mode == "zeros"
            and not isinstance(m.padding, str)
            and m.weight.dtype == torch.half
        ):
            continue
        m.register_buffer("w_rsk", conv_ops.rsc(m.weight))
        last, act = _take_act(node, mods)
        with g.inserting_before(last.next):
            w = g.get_attr(f"{node.target}.w_rsk")
            b = g.get_attr(f"{node.target}.bias") if m.bias is not None else None
            args = (node.args[0], w, b, list(m.stride), list(m.padding), act)
            new = g.call_function(ops.dwmult, args)
        last.replace_all_uses_with(new)
        new.args = args
        n += 1
    finish(gm)
    return n


# --- fvm_r3 passes ----------------------------------------------------------------------------------------------


def fuse_se_scale(gm: fx.GraphModule) -> int:
    """sigmoid(s) * x  ==>  ops.se_scale."""
    mods = _mods(gm)
    g = gm.graph
    n = 0

    def is_sig(v: object) -> bool:
        return isinstance(v, fx.Node) and act_of(v, mods, every=True) == conv_ops.SIGMOID

    for node in list(g.nodes):
        if not (node.op == "call_function" and node.target in MULS and len(node.args) == 2):  # noqa: PLR2004
            continue
        a, b = node.args
        s_, x_ = (a, b) if is_sig(a) else (b, a) if is_sig(b) else (None, None)
        if not isinstance(s_, fx.Node) or len(s_.users) != 1 or not isinstance(x_, fx.Node) or x_ is s_:
            continue
        with g.inserting_before(node):
            new = g.call_function(ops.se_scale, (x_, s_.args[0]))
        node.replace_all_uses_with(new)
        g.erase_node(node)
        g.erase_node(s_)
        n += 1
    finish(gm)
    return n


def fuse_products(gm: fx.GraphModule) -> int:
    """conv_fused(...) * map  ==>  conv_fused(..., times=map) (StarNet, FocalNet)."""
    g = gm.graph
    n = 0
    for node in list(g.nodes):
        if node.target is not ops.conv_fused or len(node.users) != 1 or node.kwargs:
            continue
        u = next(iter(node.users))
        if u.op != "call_function" or u.target not in MULS or len(u.args) != _BIN or u.args[0] is u.args[1]:
            continue
        other = u.args[1] if u.args[0] is node else u.args[0]
        if not isinstance(other, fx.Node) or other.op == "get_attr":
            continue
        with g.inserting_before(u):
            new = g.call_function(ops.conv_fused, node.args, {"times": other})
        u.replace_all_uses_with(new)
        g.erase_node(u)
        g.erase_node(node)
        n += 1
    return n


def fuse_blends(gm: fx.GraphModule) -> int:
    """`x + (y - x) * gamma`  ==>  one pass (the pooling blocks of PoolFormer and EfficientFormer, y = pool(x))."""
    g = gm.graph
    n = 0
    for node in list(g.nodes):
        if node.op != "call_function" or node.target is not operator.sub or len(node.users) != 1:
            continue
        (y, x), mul = node.args, next(iter(node.users))
        add = next(iter(mul.users), None)
        if (
            not isinstance(y, fx.Node)
            or mul.target not in MULS
            or len(mul.users) != 1
            or add is None
            or add.target not in ADDS
        ):
            continue
        gamma = attr(gm, _gamma(mul.args[1] if mul.args[0] is node else mul.args[0]))
        if gamma is None or set(add.args) != {x, mul} or len(y.users) != 1 or gamma.numel() % 8:
            continue
        keep = (1 - gamma.detach().flatten().float()).half()
        if keep.abs().min() < 1e-2:  # noqa: PLR2004 - it divides gamma
            continue
        name = f"_blend{n}"
        mod = nn.Module()
        mod.register_buffer("scale", gamma.detach().flatten().float() / keep.float())
        mod.register_buffer("times", keep.view(1, -1, 1, 1))
        gm.add_submodule(name, mod)
        with g.inserting_before(add):
            more: dict[str, Any] = {k: g.get_attr(f"{name}.{k}") for k in ("scale", "times")}
            new = g.call_function(conv_ops.epilogue, (y, None, x), more)
        add.replace_all_uses_with(new)
        for old in (add, mul, node):
            g.erase_node(old)
        n += 1
    dce(g)
    return n


def to_halo3(gm: fx.GraphModule) -> int:
    """3x3 stride-1 convs with C = K in (32, 48)  ==>  ops.halo3 (halo_conv kernel).

    halo_conv is a gated library: models whose card lists it call this after `optimize`.
    """
    g = gm.graph
    n = 0
    for node in list(g.nodes):
        if node.op != "call_function" or node.target is not ops.conv_fused or node.kwargs.keys() - {"out"}:
            continue
        x, wn, bias, res, pad, stride, act = node.args
        w = attr(gm, wn)
        if (
            w is None
            or w.shape[0] not in {32, 48}
            or tuple(w.shape) != (w.shape[0], w.shape[0], 3, 3)
            or w.dtype != torch.float16
            or not w.is_contiguous(memory_format=torch.channels_last)
            or tuple(stride) != (1, 1)
            or tuple(pad) != (1, 1)
        ):
            continue
        with g.inserting_before(node):
            new = g.call_function(ops.halo3, (x, wn, bias, res, act), node.kwargs)
        node.replace_all_uses_with(new)
        g.erase_node(node)
        n += 1
    g.lint()
    recompile(gm)
    return n
