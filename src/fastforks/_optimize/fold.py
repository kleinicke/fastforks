# ruff: noqa: SLF001 - patches library modules in place
"""Generic passes: re-parameterization, BatchNorm folding, fx flattening, fp16-accumulate cuDNN copy."""

from __future__ import annotations

import contextlib
import copy
import dis
import functools
import inspect
import itertools
import logging
import sys
import threading
import warnings
import weakref
from collections import Counter
from typing import TYPE_CHECKING, cast

import torch
from torch import fx, nn

from fastforks._core.patch import base_type, is_base
from fastforks.shared.bn_fold import fold_conv_bn, fuse_conv_bn

from .graph import graph_module, separate_writes

if TYPE_CHECKING:
    from collections.abc import Callable, Generator, Iterator
    from typing import TypeGuard

log = logging.getLogger(__name__)

# modules with data-dependent Python control flow: kept as leaf calls inside the fx graph
FX_LEAVES = ("LiteMLA",)


_HOOKS = ("_forward_hooks", "_forward_pre_hooks", "_backward_hooks", "_backward_pre_hooks")
# transformers' output-capture hooks only record outputs (inactive unless asked); `output_hidden_states` through a
# rewritten block works as before this check
_RECORDER = "transformers.utils.output_capturing"


class Float32Block(nn.Module):
    """Compute a single-input CNN subnetwork in float32 with the usual rounded weights."""

    def __init__(self, layers: nn.Module) -> None:
        """Wrap layers whose internal activations exceed the range of float16."""
        super().__init__()
        self.layers = layers

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Restore the input dtype at the block boundary."""
        return self.layers(x.float()).to(x.dtype)


def widen_blocks(net: nn.Module) -> None:
    """Widen compute after normal weight rounding so original and compact files still agree."""
    for module in net.modules():
        if isinstance(module, Float32Block):
            module.float()


def hooked(m: nn.Module) -> bool:
    """`m` has forward or backward hooks of its own (e.g. weight_norm): a pass must keep the module as is."""
    return any(getattr(f, "__module__", None) != _RECORDER for h in _HOOKS for f in getattr(m, h, {}).values())


def _iter_proxy(proxy: fx.Proxy) -> Iterator[fx.Proxy]:
    """`fx.Proxy.__iter__` (`a, b = proxy`) without torch's reference to its own frame.

    That cycle keeps the whole call stack until the garbage collector runs: the traced network and the runner.
    """
    caller = sys._getframe(1)
    inst = next(i for i in dis.get_instructions(caller.f_code) if i.offset >= caller.f_lasti)
    if inst.opname == "UNPACK_SEQUENCE":
        return (proxy[k] for k in range(inst.argval))  # ty: ignore[not-subscriptable]
    return proxy.tracer.iter(proxy)


_FOLD_LOCK = threading.RLock()  # fx tracing patches `nn.Module.__call__` process-wide: loads trace one at a time


def trace(tracer: fx.Tracer, model: nn.Module) -> fx.Graph:
    """`tracer.trace(model)` that leaves no fx Proxy behind in a module's dict, and no reference cycle.

    A forward that caches a derived tensor per device (timm's attention bias tables: EfficientFormer, LeViT) stores a
    Proxy of this graph there; the next trace would read it back as a node of another graph.
    """
    with _FOLD_LOCK:
        torchs = fx.Proxy.__iter__
        fx.Proxy.__iter__ = _iter_proxy  # ty: ignore[invalid-assignment]
        try:
            return tracer.trace(model)
        finally:
            fx.Proxy.__iter__ = torchs
            for m in model.modules():
                for d in vars(m).values():
                    if isinstance(d, dict):
                        for k in [k for k, v in d.items() if isinstance(v, fx.Proxy)]:
                            del d[k]
            vars(tracer).clear()  # `trace` leaves closures that refer to themselves and hold the tracer, thus the model


def _reparam_tree(module: nn.Module) -> None:
    """The walk of timm's `reparameterize_model` (timm.utils.model), without importing timm."""
    for name, child in module.named_children():
        if hasattr(child, "fuse"):  # blocks that return a fused module
            p = next(child.parameters(), None)
            fused = child.fuse()  # ty: ignore[call-non-callable]
            # some `fuse()` (timm TinyViT ConvNorm) build the new conv on the CPU: back to the block's device
            setattr(module, name, fused.to(p.device) if p is not None and isinstance(fused, nn.Module) else fused)
        elif hasattr(child, "reparameterize"):
            child.reparameterize()
        elif hasattr(child, "switch_to_deploy"):
            child.switch_to_deploy()
        _reparam_tree(child)


def _timm_fuse(m: nn.Module) -> bool:
    """A timm block with a `fuse()` method (the class's, not a submodule named `fuse` as other libraries have)."""
    return type(m).__module__.startswith("timm.") and callable(getattr(type(m), "fuse", None))


def _conv_bn(m: nn.Module) -> TypeGuard[nn.Sequential]:
    """A timm `Sequential(conv, BatchNorm)` with `fuse()` (RepViT / SHViT / TinyViT ConvNorm)."""
    match list(m) if _timm_fuse(m) and isinstance(m, nn.Sequential) else None:
        case [nn.Conv2d(), nn.BatchNorm2d()]:
            return True
    return False


def reparam(model: nn.Module) -> bool:
    """Re-parameterize timm blocks (FastViT / MobileOne: `reparameterize` / `switch_to_deploy`; RepViT: `fuse`).

    A conv-BatchNorm `fuse()` folds with the core (`fuse_conv_bn`, also where a block's `fuse()` calls it): a pre-folded
    file's stand-ins are exact there, and `fp16_autokeep --fold` sees the fold.
    """
    for m in model.modules():
        if _conv_bn(m):
            m.fuse = functools.partial(fuse_conv_bn, cast("nn.Conv2d", m[0]), cast("nn.BatchNorm2d", m[1]))  # ty: ignore[invalid-assignment]
    if any(hasattr(m, "reparameterize") or hasattr(m, "switch_to_deploy") or _timm_fuse(m) for m in model.modules()):
        _reparam_tree(model)
        return True
    return False


def _probe(model: nn.Module, size: int) -> tuple[torch.Tensor, torch.Tensor] | None:
    t = next(itertools.chain(model.parameters(), model.buffers()), None)
    dev = t.device if t is not None else torch.device("cpu")
    for sz in (size, 224):
        try:
            x0 = torch.randn(1, 3, sz, sz, device=dev, generator=torch.Generator(dev).manual_seed(0))
            with torch.inference_mode():
                ref = model(x0)
        except Exception:  # noqa: BLE001, S112 - fixed-size models fail at the small size
            continue
        if isinstance(ref, torch.Tensor):
            return x0, ref
        return None
    return None


class _PairTracer(fx.Tracer):
    """Conv2d and BatchNorm2d (with subclasses such as timm BatchNormAct2d) as leaf calls, and the modules `leaves`."""

    def __init__(self, leaves: set[int]) -> None:
        super().__init__()
        self.leaves = leaves

    def is_leaf_module(self, m: nn.Module, module_qualified_name: str) -> bool:
        return (
            isinstance(m, (nn.Conv2d, nn.BatchNorm2d, Float32Block))
            or type(m).__name__ in FX_LEAVES
            or id(m) in self.leaves
            or super().is_leaf_module(m, module_qualified_name)
        )


def _sequential_pairs(model: nn.Module) -> set[tuple[int, int]]:
    """(id(conv), id(bn)): a conv directly followed by its BN in an `nn.Sequential`, each module used only there."""
    seen: dict[int, int] = {}
    for parent in model.modules():
        for ch in parent._modules.values():
            if ch is not None:
                seen[id(ch)] = seen.get(id(ch), 0) + 1
    proven: set[tuple[int, int]] = set()
    for parent in model.modules():
        # nn.Sequential or a subclass with its forward (torchvision Conv2dNormActivation), not replaced on the instance
        if (
            isinstance(parent, nn.Sequential)
            and base_type(parent).forward is nn.Sequential.forward
            and ("forward" not in parent.__dict__)
        ):
            for c, bn in itertools.pairwise(parent._modules.values()):
                if is_base(c, nn.Conv2d) and isinstance(bn, nn.BatchNorm2d) and seen[id(c)] == seen[id(bn)] == 1:
                    proven.add((id(c), id(bn)))
    return proven


def _graph_pairs(model: nn.Module, graph: fx.Graph) -> set[tuple[int, int]]:
    """(id(conv), id(bn)) from an fx graph: each called once, the BN's only argument the conv's only consumer."""
    mods = dict(model.named_modules(remove_duplicate=False))
    calls: dict[int, int] = {}
    for n in graph.nodes:
        if n.op == "call_module":
            calls[id(mods[n.target])] = calls.get(id(mods[n.target]), 0) + 1
    proven: set[tuple[int, int]] = set()
    for n in graph.nodes:
        if n.op != "call_module" or not isinstance(bn := mods[n.target], nn.BatchNorm2d) or len(n.args) != 1:
            continue
        src = n.args[0]
        if n.kwargs or not isinstance(src, fx.Node) or src.op != "call_module":
            continue
        c = mods[src.target]
        if is_base(c, nn.Conv2d) and len(src.users) == 1 and calls[id(c)] == calls[id(bn)] == 1:
            proven.add((id(c), id(bn)))
    return proven


_CONV_BN = (nn.Conv2d, nn.BatchNorm2d)


def _pair_graph(m: nn.Module, leaves: set[int]) -> fx.Graph | None:
    try:
        return trace(_PairTracer(leaves), m)
    except Exception as e:  # noqa: BLE001 - untraceable (e.g. input-shape dependent control flow)
        log.debug("BN fold: fx trace of %s failed (%s)", type(m).__name__, type(e).__name__)
        return None


def _proven_pairs(model: nn.Module) -> set[tuple[int, int]]:
    """(id(conv), id(bn)) pairs whose BN provably reads only the conv's output, for every input.

    Structural, not from a probe input: fx graphs with Conv2d / BatchNorm2d as leaves (`_graph_pairs`) and plain
    `nn.Sequential` pairs (`_sequential_pairs`). A module whose trace fails is traced again with its untraceable
    descendants as leaves; if it still fails, its own Python code (e.g. input-shape dependent control flow) may call any
    module below it directly, on a path no probe saw, so no pair below it counts. Only the untraceable FX_LEAVES (known
    code) and containers without a forward (ModuleList) have their children traced instead. Leaves of a graph are
    traced on their own. Without pairs whose conv or BN parameters a traced forward also reads directly (`get_attr`).
    """
    proven = _sequential_pairs(model)
    unsafe: set[int] = set()
    opaque: set[int] = set()  # modules whose own code is untraceable
    done: set[int] = set()

    def visit(m: nn.Module) -> None:
        nonlocal proven
        if id(m) in done:
            return
        done.add(id(m))
        graph = _pair_graph(m, set())
        if graph is None:
            for c in m.children():
                if not isinstance(c, _CONV_BN):
                    visit(c)
            if type(m).__name__ in FX_LEAVES or type(m).forward is nn.Module.forward:
                return  # known library code calling each child once per path, or no code (ModuleList)
            below = opaque.intersection(id(d) for d in m.modules())
            graph = _pair_graph(m, below) if below else None
            if graph is None:
                opaque.add(id(m))
                unsafe.update(id(d) for d in m.modules())
                return
        proven |= _graph_pairs(m, graph)
        unsafe.update(id(m.get_submodule(str(n.target).rpartition(".")[0])) for n in graph.nodes if n.op == "get_attr")
        for n in graph.nodes:  # leaves with children (FX_LEAVES, e.g. timm LiteMLA): traced on their own
            leaf = m.get_submodule(n.target) if n.op == "call_module" else None
            if leaf is not None and not isinstance(leaf, _CONV_BN) and next(leaf.children(), None) is not None:
                visit(leaf)

    visit(model)
    return {p for p in proven if p[0] not in unsafe and p[1] not in unsafe}


def fold_bn_hooks(model: nn.Module, size: int = 64) -> int:  # noqa: C901, PLR0912, PLR0915 - one search + validate loop
    """Fold every eval BatchNorm2d whose input is provably exactly the output of a Conv2d.

    Candidates come from one tiny fp32 forward with hooks (works for timm BatchNormAct2d); each must also be proven
    structurally (`_proven_pairs`: fx graph or plain `nn.Sequential`), since one probe input does not show
    input-dependent paths. The BN module is replaced by its activation (timm BatchNormAct2d: drop + act) or
    nn.Identity. A fold that changes the probe output is undone (an extra check). Returns the number folded.
    """
    if not any(isinstance(m, nn.BatchNorm2d) for m in model.modules()):
        return 0  # nothing to fold: no probe forward (a load-time cost, e.g. a network whose BN the card folded)
    convs: dict[int, tuple[nn.Module, weakref.ref[torch.Tensor]]] = {}  # weak: the outputs of all convs are large
    pairs: list[tuple[nn.Conv2d, nn.BatchNorm2d]] = []
    hooks = []

    def conv_hook(m: nn.Module, _inp: object, out: torch.Tensor) -> None:
        convs[id(out)] = (m, weakref.ref(out))

    def bn_hook(m: nn.Module, inp: tuple[torch.Tensor, ...], _out: object) -> None:
        c = convs.get(id(inp[0]))
        if c is not None and c[1]() is inp[0]:
            pairs.append((c[0], m))  # ty: ignore[invalid-argument-type] - registered on Conv2d / BatchNorm2d only

    for m in model.modules():
        if is_base(m, nn.Conv2d):
            hooks.append(m.register_forward_hook(conv_hook))
        elif isinstance(m, nn.BatchNorm2d):
            hooks.append(m.register_forward_hook(bn_hook))
    try:
        probe = _probe(model, size)
    finally:
        for h in hooks:
            h.remove()
    if probe is None:
        return 0
    x0, ref = probe
    parent_of: dict[int, list[tuple[nn.Module, str]]] = {}
    for parent in model.modules():
        for k, ch in parent._modules.items():
            if ch is not None:
                parent_of.setdefault(id(ch), []).append((parent, k))
    nparam = Counter(id(p) for _, p in model.named_parameters(remove_duplicate=False))
    nbn: dict[int, int] = {}
    ncv: dict[int, int] = {}
    for c, bn in pairs:
        nbn[id(bn)] = nbn.get(id(bn), 0) + 1
        ncv[id(c)] = ncv.get(id(c), 0) + 1
    cand: list[tuple[nn.Conv2d, nn.BatchNorm2d]] = []
    seen: set[int] = set()
    proven = _proven_pairs(model) if pairs else set()
    for c, bn in pairs:
        if bn.running_var is None or bn.running_mean is None:
            continue  # no running stats (track_running_stats=False): normalizes with batch stats, stays as is
        if hooked(c) or hooked(bn):
            continue  # a hook sees (or changes) the conv output / the BN module: both stay as they are
        if any(nparam[id(p)] > 1 for p in (c.weight, c.bias) if p is not None):
            continue  # a Parameter shared with another module (tied weights): folding would change that module too
        if nbn[id(bn)] == 1 and ncv[id(c)] == 1 and id(bn) not in seen and (id(c), id(bn)) in proven:
            seen.add(id(bn))
            cand.append((c, bn))

    def apply(c: nn.Conv2d, bn: nn.BatchNorm2d) -> Callable[[], None]:
        old_w, old_b = c.weight.data, c.bias
        with torch.no_grad():
            rv, rm = bn.running_var, bn.running_mean
            assert rv is not None  # noqa: S101 - eval BN with running stats (hooked above)
            assert rm is not None  # noqa: S101
            w, cb = fold_conv_bn(
                c.weight, c.bias, bn.weight if bn.affine else None, bn.bias if bn.affine else None, rm, rv, bn.eps,
                div=True, dtype_out=c.weight.dtype,
            )  # fmt: skip
            c.weight.data = w
            c.bias = nn.Parameter(cb)
        act, drop = getattr(bn, "act", None), getattr(bn, "drop", None)
        if isinstance(act, nn.Module) and not isinstance(act, nn.Identity):
            r = act if not isinstance(drop, nn.Module) or isinstance(drop, nn.Identity) else nn.Sequential(drop, act)
        else:
            r = nn.Identity()
        for parent, k in parent_of.get(id(bn), []):
            parent._modules[k] = r

        def undo() -> None:
            c.weight.data, c.bias = old_w, old_b
            for parent, k in parent_of.get(id(bn), []):
                parent._modules[k] = bn

        return undo

    def ok() -> bool:
        with torch.inference_mode():
            y = model(x0)
        return bool(((y - ref).abs().max() <= 1e-3 * (ref.abs().max() + 1e-6)).item())

    if not cand:
        return 0
    undos = [apply(c, bn) for c, bn in cand]
    if ok():
        return len(cand)
    for u in reversed(undos):  # some conv output has a second consumer: fold one by one, keep the exact ones
        u()
    n = 0
    for c, bn in cand:
        u = apply(c, bn)
        if ok():
            n += 1
        else:
            u()
    return n


def _plain_bn(m: nn.Module) -> bool:
    """A BatchNorm2d subclass that is a BN [-> activation] (timm BatchNormAct2d without dropout)."""
    return (
        isinstance(m, nn.BatchNorm2d)
        and base_type(m) is not nn.BatchNorm2d
        and isinstance(getattr(m, "drop", nn.Identity()), nn.Identity)
        and not m._forward_hooks
        and not m._forward_pre_hooks
    )


class _BnLeafTracer(fx.Tracer):
    """torch's default tracer, but a plain BN subclass stays one call (inlined as `F.batch_norm` it is unfoldable)."""

    def is_leaf_module(self, m: nn.Module, module_qualified_name: str) -> bool:
        return isinstance(m, Float32Block) or _plain_bn(m) or super().is_leaf_module(m, module_qualified_name)


class _Tracer(fx.Tracer):
    """Modules with hooks stay calls (their hooks run), as do FX_LEAVES."""

    def is_leaf_module(self, m: nn.Module, module_qualified_name: str) -> bool:
        return (
            isinstance(m, Float32Block)
            or type(m).__name__ in FX_LEAVES
            or hooked(m)
            or _plain_bn(m)
            or super().is_leaf_module(m, module_qualified_name)
        )


def flatten(model: nn.Module) -> fx.GraphModule | None:
    """Fx symbolic trace without nn.Identity calls (no nn.Module call overhead), `view` as `reshape`.

    None if untraceable or if the model itself has hooks (a GraphModule would not run them).
    """
    if hooked(model):
        return None
    try:
        graph = trace(_Tracer(), model)
        gm = graph_module(model, graph)
    except Exception as e:  # noqa: BLE001 - any trace failure keeps the eager module
        log.debug("fx trace failed (%s: %s), eager modules kept", type(e).__name__, str(e)[:80])
        return None
    mods = dict(gm.named_modules())
    for n in list(gm.graph.nodes):
        if n.op == "call_module" and isinstance(mods.get(n.target), nn.Identity) and not hooked(mods[n.target]):
            n.replace_all_uses_with(n.args[0])
            gm.graph.erase_node(n)
        elif (
            n.op == "call_method"
            and n.target == "view"
            and not any(isinstance(a, torch.dtype) for a in (*n.args, *n.kwargs.values()))
        ):
            n.target = "reshape"  # channels-last activations: `view` can fail where `reshape` (a view if it can) works
    gm.graph.lint()
    gm.recompile()
    return gm


@contextlib.contextmanager
def _exact_sums() -> Generator[None]:
    """True float32 convs / GEMMs inside the block (restored after).

    The fold check compares fp32 forwards at 1e-3 of the output range; with PyTorch's default TF32 convolutions on CUDA
    the rounding alone failed it for some convs (ResNet-18: 5 of 20), which fx `fuse` then folded into new modules,
    leaving the user's fp32 originals on the device (+20 MB). On AMD GPUs MIOpen's Winograd rounds as much
    (EfficientViT-SAM-XL0: 0 to 44 of 44 folded, RegNetY-160: 0 of 59) and takes 2 to 4 s to set up: there PyTorch's own
    convs run. Process-wide flags: a concurrent float32 call only
    gets more precise for the moment.
    """
    cudnn, matmul = torch.backends.cudnn, torch.backends.cuda.matmul
    old = cudnn.allow_tf32, matmul.allow_tf32, cudnn.enabled
    cudnn.allow_tf32 = matmul.allow_tf32 = False
    cudnn.enabled = old[2] and not torch.version.hip  # PyTorch's switch for MIOpen too
    try:
        yield
    finally:
        cudnn.allow_tf32, matmul.allow_tf32, cudnn.enabled = old


def fold_bn(model: nn.Module, *, unknown: bool = False) -> tuple[nn.Module, dict[str, int]]:
    """Re-parameterize, fold BatchNorms, flatten and fuse via FX.

    `unknown`: a network that nobody has compared with its graph, which is made only where it `repeats`.
    """
    with _FOLD_LOCK:
        return _fold_bn(model, unknown=unknown)


def repeats(model: nn.Module) -> bool:
    """Whether a graph of `model` computes what its forward does, as far as one can tell without an input.

    A trace runs the Python code once. It takes the branch of a given argument for an optional one, and keeps random
    numbers, counters and caches as constants.
    """
    parameters = inspect.signature(model.forward).parameters.values()
    if any(p.default is not p.empty or p.kind not in {p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD} for p in parameters):
        return False
    from .calls import _shared_copy, _State  # noqa: PLC0415 - it imports this module

    def random_states() -> list[torch.Tensor]:
        return [torch.get_rng_state(), *(torch.cuda.get_rng_state_all() if torch.cuda.is_initialized() else ())]

    try:
        copied = _shared_copy(model)  # a forward may leave proxies in its modules
        state, before = _State(copied), random_states()
        trace(_Tracer(), copied)
        return state.same(values=True) and all(map(torch.equal, before, random_states()))
    except Exception as e:  # noqa: BLE001 - any failure keeps the eager module
        log.debug("no graph of %s (%s: %s)", type(model).__name__, type(e).__name__, str(e)[:80])
        return False


def module_uses(graph: fx.Graph) -> Counter[str]:
    """Graph nodes per module path: its calls plus its parameter / buffer reads (`get_attr`).

    A pass that changes a module's weights needs exactly one: a shared (tied) module would change its other uses too.
    """
    return Counter(
        str(n.target) if n.op == "call_module" else str(n.target).rpartition(".")[0]
        for n in graph.nodes
        if n.op in {"call_module", "get_attr"}
    )


_FUSE_PATTERNS = (
    (nn.Conv1d, nn.BatchNorm1d),
    (nn.Conv2d, nn.BatchNorm2d),
    (nn.Conv3d, nn.BatchNorm3d),
)


def _fuse(model: fx.GraphModule) -> fx.GraphModule:
    """`torch.fx.experimental.optimization.fuse` (conv + BN), minus layers with more than one use or hooks.

    Not Linear + BatchNorm1d: for [N, C, L] input the BN normalizes axis 1, the Linear acts on the last.
    """
    with warnings.catch_warnings():  # torch 2.11: its import warns (torch.jit), an error under -W error = no fold
        warnings.simplefilter("ignore", DeprecationWarning)
        from torch.fx.experimental.optimization import matches_module_pattern, replace_node_module  # noqa: PLC0415

    if any(hooked(m) for m in model.modules()):
        return model  # the retrace below would inline modules with hooks
    gm = graph_module(model, trace(_BnLeafTracer(), model))  # as torch's fuse: the same graph, so the same fusions
    modules = dict(gm.named_modules())
    for n in list(gm.graph.nodes):  # plain BN subclasses ==> nn.BatchNorm2d [-> act] so the exact-type pattern matches
        if n.op == "call_module" and _plain_bn(modules[str(n.target)]):
            bn = modules[str(n.target)]
            plain = nn.BatchNorm2d(bn.num_features, bn.eps, bn.momentum, bn.affine, bn.track_running_stats)
            plain.load_state_dict(bn.state_dict())
            plain.to(bn.running_mean.device).eval()
            replace_node_module(n, modules, plain)
            act = getattr(bn, "act", None)
            if act is not None and not isinstance(act, nn.Identity):
                name = f"{n.target}_act".replace(".", "_")
                gm.add_submodule(name, act)
                modules[name] = act
                with gm.graph.inserting_after(n):
                    an = gm.graph.call_module(name, (n,))
                n.replace_all_uses_with(an)
                an.args = (n,)
    graph = copy.deepcopy(gm.graph)
    uses = module_uses(graph)
    for pattern in _FUSE_PATTERNS:
        for node in graph.nodes:
            if not matches_module_pattern(pattern, node, modules):
                continue
            src, bn = node.args[0], modules[str(node.target)]
            if len(src.users) > 1 or uses[str(src.target)] > 1 or not bn.track_running_stats:
                continue
            layer = modules[str(src.target)]
            fused = fuse_conv_bn(layer, bn)
            replace_node_module(src, modules, fused)
            node.replace_all_uses_with(src)
            graph.erase_node(node)
    return graph_module(gm, graph)


def _fold_bn(model: nn.Module, *, unknown: bool) -> tuple[nn.Module, dict[str, int]]:
    with _exact_sums():
        rep = {"reparam": int(reparam(model)), "bn_folded": fold_bn_hooks(model)}
    gm = flatten(model) if not unknown or repeats(model) else None
    if unknown and gm is not None and not separate_writes(gm):
        gm = None
    rep["fx"] = int(gm is not None)
    if gm is None:
        return model, rep
    try:
        gm = _fuse(gm)
    except Exception as e:  # noqa: BLE001 - optional extra fold
        log.debug("fx conv/bn fuse skipped (%s)", type(e).__name__)
    return gm, rep
