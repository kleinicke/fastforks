"""`fastforks.patch(model, mode=...)`: fast inference for classifiers built with timm, torchvision or HF transformers.

The model stays the user's model: the passes fold, cast and patch it in place (BatchNorm folded into convs, fp16
channels-last weights, block forwards replaced) and the returned `FastModel` wraps it: fp32 NCHW images in, fp32
outputs out, any batch and image size, nothing compiled or tuned per shape.

Modes (`mode="auto"`, the default: kernels where it applies, else portable; the choice is logged at INFO and recorded in
`FastModel.backend`):
    portable: plain PyTorch only (exportable to ONNX / TensorRT): BatchNorm folding (timm re-parameterization
        first), torch.fx flattening, fp16 + channels-last, SDPA attention, LayerScale folding, fp16-accumulate
        cuBLAS GEMMs (`torch.backends.cuda.matmul.allow_fp16_accumulation`). Any model; the passes that do not apply
        are skipped and `FastModel.report` lists what was applied. On CPU the model stays fp32.
    kernels: everything in portable plus the prebuilt fvm_* CUDA kernels (fused conv + bias + residual + activation,
        depthwise / grouped / stem / pooling kernels, fused GEMMs for the linear layers) and fp16-accumulate cuDNN
        convs for large inputs. The covered architectures (`COVERED`) have passes of their own. `patch` gives any other
        network what does not depend on its class: fused convs in its torch.fx graph, or conv by conv where it cannot
        be traced, fused linear layers, and our attention, norms, pooling and resizes in place of PyTorch's.

Covered architectures (kernels; validated on the fast-vision-models zoo checkpoints):
    torchvision: AlexNet, VGG, Inception3, ResNet, DenseNet, SqueezeNet, MobileNetV2 / V3, ShuffleNetV2, EfficientNet
        (V1 / V2), RegNet.
    timm: ResNet, EfficientNet / MobileNetV3-class nets (MobileNet V1 / V4, EfficientNet), FastVit, EfficientVit (MIT),
        RepVit, ConvNeXt (V1 / V2), Swin, VisionTransformer-style `Block`s (ViT, DeiT, DINOv2, SigLIP), Eva (EVA-02).
    transformers: SigLIP / SigLIP 2 vision towers (`SiglipEncoderLayer`).
"""

from __future__ import annotations

import copy
import functools
import itertools
import logging
import platform
from typing import TYPE_CHECKING, Any

import torch
from torch import fx, nn

from fastforks._core.deferred_init import torch_defaults
from fastforks._core.errors import BackendUnavailableError, KernelUnavailableError, OptionsError
from fastforks._core.half import fp16_accumulate  # re-exported: `fastforks._optimize.fp16_accumulate`
from fastforks._core.kernels import cuda_device
from fastforks._core.model import Backend, claim_kernels_device, dtype_name, resolve_device

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping

    from .calls import Calls

__all__ = ["COVERED", "FastModel", "optimize", "patch"]

log = logging.getLogger(__name__)

MODES = ("portable", "kernels")

_CNN = frozenset({
    # torchvision
    "AlexNet", "VGG", "Inception3", "ResNet", "DenseNet", "SqueezeNet", "MobileNetV2", "MobileNetV3", "ShuffleNetV2",
    "EfficientNet", "RegNet",
    # timm (ResNet / EfficientNet / MobileNetV3 shared above)
    "FastVit", "EfficientVit", "MobileNetV4", "RepVit",
})  # fmt: skip
UNKNOWN = "generic"  # the family of a user's network whose classes no pass knows
# timm, for users' models: the runners of the registry's own pass `family="cnn"` where it applies
_CNN_PATCHED = _CNN | {
    "DaVit", "EfficientFormer", "EfficientFormerV2", "FocalNet", "HighPerfGpuNet", "MaxxVit", "SHViT", "StarNet",
    "TinyVit",
}  # fmt: skip
COVERED: dict[str, tuple[str, ...]] = {
    "cnn": tuple(sorted(_CNN_PATCHED)),
    "convnext": ("ConvNeXtBlock",),
    "swin": ("SwinTransformerStage",),
    "vit": ("Block (timm, packed qkv)", "EvaBlock", "SiglipEncoderLayer"),
}


def mapped(y: Any, leaf: Callable[[torch.Tensor], Any], other: Callable[[Any], Any] = lambda v: v) -> Any:  # noqa: ANN401 - an output tree
    """The output `y` of a network with `leaf` applied to its tensors, `other` to anything else, in the same types."""
    if isinstance(y, torch.Tensor):
        return leaf(y)
    if isinstance(y, dict):  # also HF ModelOutput (an OrderedDict)
        out = copy.copy(y)
        for k, v in y.items():
            out[k] = mapped(v, leaf, other)
        return out
    if isinstance(y, tuple):
        vals = [mapped(v, leaf, other) for v in y]
        if hasattr(y, "_fields"):
            return y._make(vals)  # namedtuple
        return tuple(vals) if type(y) is tuple else type(y)(vals)  # exact type: not a module (structseq)
    if isinstance(y, list):
        return [mapped(v, leaf, other) for v in y]
    return other(y)


def to_float(y: torch.Tensor) -> torch.Tensor:
    """An output tensor as the caller gets it: float32, plain NCHW maps from the CPU."""
    y = y.float() if y.is_floating_point() else y
    # CPU nets run channels_last; hand back plain NCHW maps (CUDA keeps its strides, no copy there)
    return y.contiguous() if y.dim() == 4 and not y.is_cuda else y  # noqa: PLR2004


class FastModel(nn.Module):
    """The optimized model: fp32 NCHW in, fp32 out (same output structure as the wrapped model).

    Attributes:
        net: The rewritten network (fp16 channels-last on CUDA).
        mode: `"portable"` or `"kernels"` (what ran; `backend.mode`).
        backend: What runs: mode, device, compute dtype and the kernel libraries (`name@build:target`) of `kernels`.
        report: The passes applied and their counts.
        original: The user's module (folded / cast in place; attribute lookups that miss on `FastModel` go there,
            e.g. `.config`, `.pretrained_cfg`).
    """

    def __init__(self, net: nn.Module, original: nn.Module, mode: str, report: dict[str, Any]) -> None:
        """Wrap `net`."""
        super().__init__()
        self.net = net
        self.mode = mode
        self.report = report
        self._orig = [original]
        self._half = bool(report.get("fp16"))
        self._acc = bool(report.get("fp16_accumulate"))
        self.eval()  # inference only: `module()` and export must not see training-mode branches
        hacc = (report["cudnn_hacc"],) if "cudnn_hacc" in report else ()
        dtype = "float16" if self._half else "float32"
        self.backend = Backend(mode, report["device"], dtype, (*report.get("kernels", ()), *hacc))  # ty: ignore[invalid-argument-type]
        self._calls: Calls | None = None  # how a user's own model runs on CUDA (`patch`)

    @property
    def original(self) -> nn.Module:
        """The user's module."""
        return self._orig[0]

    def __getattr__(self, name: str) -> Any:  # noqa: ANN401 - forwards to the wrapped model
        """Fall back to the user's module for attributes the wrapper does not have."""
        try:
            return super().__getattr__(name)
        except AttributeError:
            orig = self.__dict__.get("_orig")
            if orig is None:
                raise
            return getattr(orig[0], name)

    def traceable(self) -> FastModel:
        """The same model (shared weights) without the fp16-accumulate switch, for `torch.compile` / `torch.export`.

        `allow_fp16_accumulation` is a process-global cuBLAS flag, which tracing cannot capture: set
        `torch.backends.cuda.matmul.allow_fp16_accumulation = True` around the compiled / exported call to keep it.
        """
        m = copy.copy(self)
        m.__dict__.update(_acc=False, _calls=None)
        return m

    def release_graphs(self) -> None:
        """Free the CUDA graphs that repeated input shapes replay, and their memory; later calls capture again."""
        if self._calls is not None:
            self._calls.release()

    def _input(self, net: nn.Module, x: torch.Tensor) -> torch.Tensor:
        c = getattr(net, "stem_in_chans", None)  # a rewritten stem (kernels) reads any channel count: check as conv2d
        if c is not None and (x.dim() != 4 or x.shape[1] != c):  # noqa: PLR2004
            msg = f"{type(self.original).__name__}: expected input [B, {c}, H, W], got {list(x.shape)}"
            raise RuntimeError(msg)
        if getattr(net, "raw_input", False):  # the stem kernel reads the fp32 NCHW input itself
            return x.float().contiguous()
        if getattr(net, "pad8", False):
            from . import ops  # noqa: PLC0415

            return ops.input_nhwc8(x.float().contiguous())
        if x.device.type == "cpu":  # CPU stays NCHW float32
            return x.float()
        if not x.is_cuda:  # MPS: NCHW (channels-last is not faster there)
            return x.half() if self._half else x.float()
        mf = torch.channels_last if x.dim() == 4 else torch.contiguous_format  # noqa: PLR2004
        return x.to(torch.float16 if self._half else torch.float32, memory_format=mf)

    def _apply(self, fn: Callable[[torch.Tensor], torch.Tensor], recurse: bool = True) -> FastModel:  # noqa: FBT001, FBT002 - torch's signature
        """`.half()` / `.float()` / `.to()` / `.cuda()` / `.cpu()`: only what keeps the built dtype, device and layout.

        The passes fixed them (folded fp16 weights, kernels for one device, `backend` / `report`): another one would
        run wrong or report wrong, so it raises; patch the original model again for it.
        """
        dt = torch.float16 if self._half else torch.float32
        probe = torch.empty((1, 2, 2, 2), dtype=dt, device=torch.device(self.report["device"]))
        if self.report.get("channels_last"):
            probe = probe.contiguous(memory_format=torch.channels_last)
        out = fn(probe)
        if not isinstance(out, torch.Tensor) or (out.dtype, out.device, out.stride()) != (
            dt,
            probe.device,
            probe.stride(),
        ):
            msg = (
                f"FastModel runs {self.backend.dtype} on {self.backend.device} as built; it cannot change dtype, "
                "device or memory format. Patch the original model again for another one (`patch(model, "
                "device=..., dtype=...)`)."
            )
            raise RuntimeError(msg)
        return super()._apply(fn, recurse)

    def train(self, mode: bool = True) -> FastModel:  # noqa: FBT001, FBT002 - torch's signature
        """`eval()` / `train(False)` only: the model is inference only (BatchNorm folded, fused and fp16 weights).

        Args:
            mode: Must be False; True raises RuntimeError (train the original model and patch it again).
        """
        if mode:
            msg = "FastModel is inference only (BatchNorm folded, fused weights); train the original model and patch it"
            raise RuntimeError(msg)
        return super().train(mode=False)

    def load_state_dict(self, state_dict: Mapping[str, Any], strict: bool = True, assign: bool = False) -> Any:  # noqa: ANN401, FBT001, FBT002 - torch's signature
        """Load weights in place (cast to the built dtype; the derived fused copies follow).

        Args:
            state_dict: Weights with the FastModel's keys (`net.` prefix).
            strict: As in `torch.nn.Module.load_state_dict`.
            assign: Must be False; True raises RuntimeError (it would replace the built, cast tensors).
        """
        if assign:
            msg = (
                "FastModel.load_state_dict: assign=True would replace the built (cast, fused) tensors; use assign=False"
            )
            raise RuntimeError(msg)
        return super().load_state_dict(state_dict, strict=strict)

    def forward(self, x: torch.Tensor | None = None, *args: object, **kwargs: object) -> object:
        """Run the model; the image batch is `x` or the `pixel_values` keyword (HF).

        Args:
            x: Image batch `[B, 3, H, W]` (transformed as the model expects).
            *args: Passed on to the model's forward.
            **kwargs: Passed on to the model's forward (`pixel_values=` instead of `x`).
        """
        return self._call(x, args, kwargs, native=False)

    def forward_native(self, x: torch.Tensor | None = None, *args: object, **kwargs: object) -> Any:  # noqa: ANN401 - network-dependent tensor tree
        """Run in the built precision and retain its output dtype for an attached inference head.

        Args:
            x: Input image tensor, or the first argument required by the optimized module.
            *args: Additional positional arguments for the module.
            **kwargs: Additional named arguments, including the alternative image input `pixel_values`.
        """
        return self._call(x, args, kwargs, native=True)

    def _call(self, x: torch.Tensor | None, args: tuple, kwargs: dict, *, native: bool) -> Any:  # noqa: ANN401
        key = None
        if x is None:
            key = "pixel_values"
            x = kwargs.pop(key, None)
        if not isinstance(x, torch.Tensor):
            msg = f"{type(self.original).__name__}: pass the image batch as a tensor (`x` or `pixel_values=`)"
            raise TypeError(msg)
        if self.mode == "kernels" and x.requires_grad and torch.is_grad_enabled():  # kernels have no backward (TG-3)
            msg = (
                f"{type(self.original).__name__}: the kernels have no backward, so gradients to the input would be "
                "wrong; patch a fresh copy with mode='portable' (differentiable) or run under torch.no_grad()"
            )
            raise RuntimeError(msg)
        if self._calls is not None and not torch.compiler.is_compiling():
            return self._calls(self, key, x, (args, kwargs), native=native)
        y = self._run(key, x, (args, kwargs))
        return y if native else mapped(y, to_float)

    def _run(self, key: str | None, x: torch.Tensor, inputs: tuple[tuple, dict]) -> Any:  # noqa: ANN401
        """The network's own output for the image batch `x`, its argument `key` (None: the first)."""
        xi = self._input(self.net, x)
        if any(inputs) and self.report["family"] == UNKNOWN:  # more images, e.g. the second one of a pair
            inputs = mapped(inputs, lambda t: self._input(self.net, t) if t.dtype == x.dtype and t.dim() == 4 else t)  # noqa: PLR2004
        args, kwargs = inputs
        if not self._acc:  # see `traceable()`
            return self.net(*args, **{key: xi}, **kwargs) if key else self.net(xi, *args, **kwargs)
        with fp16_accumulate():
            return self.net(*args, **{key: xi}, **kwargs) if key else self.net(xi, *args, **kwargs)


def _family(model: nn.Module, cnn: frozenset[str] = _CNN) -> str | None:
    names = {type(m).__name__ for m in model.modules()}
    if "ConvNeXtBlock" in names:
        return "convnext"
    if "SwinTransformerStage" in names:
        return "swin"
    if names & {"EvaBlock", "SiglipEncoderLayer"}:
        return "vit"
    if "Block" in names:  # also the name of many other blocks, in ViTs and CNNs
        from .transformer import plain_vit_block  # noqa: PLC0415 - as the passes

        if any(map(plain_vit_block, model.modules())):
            return "vit"
    return "cnn" if names & cnn else None


def _device(model: nn.Module, device: torch.device | str | None) -> torch.device:
    """`device` as `load` resolves it (CUDA with an index; `OptionsError` if unusable), else the parameters' device."""
    if device is not None:
        return resolve_device(device)
    p = next(model.parameters(), None)
    return cuda_device(p.device) if p is not None else torch.device("cpu")


def _repatch(fast: FastModel, mode: str, device: torch.device | str | None, dtype: str | None) -> FastModel:
    """`patch` of a `FastModel`: itself if `mode`, `device` and `dtype` agree with what it runs, else `OptionsError`."""
    b = fast.backend
    if mode in {"auto", b.mode} and _device(fast, device) == torch.device(b.device) and dtype in {None, b.dtype}:
        return fast
    msg = (
        f"patch: the model is already patched ({b.mode}, {b.device}, {b.dtype}); for other settings patch a fresh"
        f" copy of the original model (mode={mode!r}, device={device!r}, dtype={dtype!r} were asked)"
    )
    raise OptionsError(msg)


def patch(
    model: nn.Module,
    *,
    mode: str = "auto",
    device: torch.device | str | None = None,
    dtype: str | torch.dtype | None = None,
) -> FastModel:
    """Patch an image network (timm, torchvision, HF transformers, your own) for fast inference, in place.

    On CUDA the model then runs as a `load` model does: on its own device, without the caller's autocast, one call at
    a time, and from a CUDA graph where a repeated input shape gains from one (portable: without autograd only).

    Args:
        model: The model (weights loaded). It is modified in place: eval mode, BatchNorm folded, cast to fp16 on CUDA,
            block forwards replaced. Keep a copy if you need the original.
        mode: `"auto"` (kernels where it applies, else portable; logged at INFO), `"portable"` (plain PyTorch, any
            model) or `"kernels"` (custom kernels; raises where it cannot run). A network of an architecture outside
            `COVERED` runs on kernels only if its outputs on test images are as close to float32 as float16 allows
            (`"auto"`: else portable, with a WARNING).
        device: Device to run on; default: where the model's parameters are.
        dtype: `None` (fp16 on CUDA, float32 on the CPU and Apple MPS) or `"float32"` (portable only; `"auto"` mode
            then runs portable). fp16 outputs are compared with float32 on test images: a network that leaves the
            range of fp16 runs in portable float32 (WARNING).

    Returns:
        The wrapped model; `.backend` records what runs, `.report` the applied passes and that comparison.

    Raises:
        OptionsError: Unknown mode or dtype, `dtype="float32"` with `mode="kernels"`, an invalid or unavailable
            `device`, or a `FastModel` with other settings (a `FastModel` whose mode, device and dtype match is
            returned as it is).
        BackendUnavailableError: `mode="kernels"` on CPU, on a model with module hooks (portable keeps them: modules
            with hooks are not rewritten), where no fast path applies, on a network that leaves the range of fp16, or
            on one outside `COVERED` that fails the comparison or that no test image fits;
            KernelUnavailableError (a subclass) when the kernel libraries cannot load. Never for `"auto"`.
            The CPU and hook checks run before the model is touched; when no fast path applies or the
            `cudnn_hacc` library fails to load, the model is already modified (eval, moved, BatchNorm folded, cast).
    """
    want = dtype_name(dtype)
    if want not in {None, "float32"}:
        msg = f"patch: dtype must be None or 'float32' (torch.float32), got {dtype!r}"
        raise OptionsError(msg)
    if mode not in {*MODES, "auto"}:
        msg = f"patch: mode must be 'auto', 'portable' or 'kernels', got {mode!r}"
        raise OptionsError(msg)
    if mode == "kernels" and want is not None:
        msg = "patch(mode='kernels') runs its own mixed precision: dtype must be None"
        raise OptionsError(msg)
    if isinstance(device, str) and device.lower() == "mlx":
        msg = (
            "patch uses a PyTorch device. Use device='mps' for Apple Metal, "
            "or fastforks.load(..., device='mlx') for MLX."
        )
        raise OptionsError(msg)
    if isinstance(model, FastModel):  # wrapping it again would convert inputs and outputs twice
        return _repatch(model, mode, device, want)
    fp16 = want is None and _device(model, device).type != "mps"  # MPS: float32 by default, as for `load`
    name = type(model).__name__
    family = _family(model, _CNN_PATCHED) or UNKNOWN
    portable = functools.partial(optimize, mode="portable", user=True, family=UNKNOWN if family == UNKNOWN else None)
    if mode == "kernels":
        return _replaced(optimize(model, mode=mode, device=device, family=family, user=True), name)
    if mode == "portable" or not fp16:
        if mode == "auto":
            log.info("%s: dtype='float32'; using portable", name)
        return _replaced(portable(model, device=device, fp16=fp16), name)
    try:  # the kernels checks run before the model is touched; a covered model without a kernels pass returns portable
        fast = optimize(model, mode="kernels", device=device, auto=True, family=family, user=True)
    except BackendUnavailableError as e:
        # as `load`: a kernel library failing on the GPU is a WARNING; by design (architecture, CPU, hooks) INFO
        level = logging.WARNING if isinstance(e, KernelUnavailableError) else logging.INFO
        log.log(level, "%s: %s; using portable", name, e)
        return _replaced(portable(model, device=device), name)
    log.info("%s: using %s", name, fast.mode)
    return _replaced(fast, name)


def _replaced(fast: FastModel, name: str) -> FastModel:
    """Say once when no block of `fast` was rewritten: an architecture outside `COVERED` only gets cast (TG-5)."""
    if "kernels_check" in fast.report:  # an unknown network: on kernels, or its WARNING says why not
        return fast
    passes = [v for v in fast.report.values() if type(v) is int]  # exact type: not a module
    if fast.report["family"] == UNKNOWN or not any(passes):
        log.warning(
            "%s: no covered block found, so no forward was replaced: only BatchNorm folding, the dtype cast and "
            "channels-last apply (`.report` lists the passes; covered classes: docs/usage.md, 'Patching your own')",
            name,
        )
    return fast


def _move_weights(model: nn.Module, device: torch.device, *, cast_cpu_weights: bool) -> nn.Module:
    if cast_cpu_weights and all(t.device.type == "cpu" for t in itertools.chain(model.parameters(), model.buffers())):
        # Transformer rewrites run after the half conversion. Upload the final dtype directly.
        return model.float().to(device=device, dtype=torch.float16)
    model = model.to(device)
    if any(
        t.is_floating_point() and t.dtype != torch.float32 for t in itertools.chain(model.parameters(), model.buffers())
    ):
        model = model.float()  # BatchNorm folds and probes require float32
    return model


def optimize(  # noqa: C901, PLR0913 - the one entry point: argument checks, then the pass pipeline
    model: nn.Module,
    *,
    mode: str = "portable",
    device: torch.device | str | None = None,
    fp16: bool = True,
    auto: bool = False,
    family: str | None = None,
    fuse_convs: bool = True,
    cast_cpu_weights: bool = False,
    probe_batchnorm: bool = True,
    retain_original: bool = True,
    user: bool = False,
) -> FastModel:
    """Optimize a timm / torchvision / HF transformers classifier in place (the engine behind `patch`).

    `fp16=False` keeps portable CUDA / MPS weights float32 (no fp16 GEMMs; the registry runners' `dtype="float32"`);
    `kernels` is always fp16. `auto`: a covered model on which no kernels pass applies comes back portable instead of
    raising (`patch(mode="auto")`). `family` (a `COVERED` key): the architecture family of a registry network that its
    class names do not reveal (e.g. `"cnn"`: a plain conv / SiLU / concat / pool net of our own).
    `UNKNOWN`: none of them; kernels then need the comparison of `user`.
    `cast_cpu_weights`: upload trusted registry transformer weights directly in fp16 on CUDA.
    `retain_original`: keep the source module for user attribute lookups. Registry classifiers only need the
    rewritten network and can drop weights left behind by tracing or fusion.
    `probe_batchnorm`: try hook-based folding before FX; the checked CoAtNet-0 path only needs FX folding.
    `user`: a network of the user's, not the registry's: on CUDA its float16 outputs are checked against float32, and it
    runs as a `load` model does (`calls.serve`).
    """
    if mode not in MODES:
        msg = f"optimize: mode must be one of {MODES}, got {mode!r}"
        raise OptionsError(msg)
    if mode == "kernels" and not fp16:
        msg = "optimize(mode='kernels') runs in float16 only"
        raise OptionsError(msg)
    dev = _device(model, device)
    names = {type(m).__name__ for m in model.modules()}
    if family not in {None, UNKNOWN, *COVERED}:
        msg = f"optimize: family must be one of {sorted(COVERED)}, got {family!r}"
        raise OptionsError(msg)
    family = family or _family(model)
    if mode == "kernels":
        if dev.type != "cuda":
            msg = f"optimize(mode='kernels') needs a CUDA device, got {dev}"
            raise BackendUnavailableError(msg)
        if family is None:
            msg = (
                f"optimize(mode='kernels') does not cover {type(model).__name__}; covered: "
                f"{', '.join(sorted({n for v in COVERED.values() for n in v}))}. Use mode='portable'."
            )
            raise BackendUnavailableError(msg)
        from . import fold  # noqa: PLC0415

        if any(fold.hooked(m) for m in model.modules()):
            msg = f"optimize(mode='kernels'): {type(model).__name__} has module hooks, which the kernel rewrites drop"
            raise BackendUnavailableError(msg)
        from . import ops  # noqa: PLC0415 - loads the kernel libraries (raises KernelUnavailableError)

        libs = ops.libraries(dev)
        claim_kernels_device(dev)
    else:
        libs = []
    # after the kernels checks: a refusal up to here leaves the user's model as it was; the refusals after the passes
    # (no fast path applies, cudnn_hacc fails to load) leave it modified (see `patch`)
    direct_half = cast_cpu_weights and fp16 and dev.type == "cuda" and family in {"vit", "swin"}
    model = _move_weights(model.eval(), dev, cast_cpu_weights=direct_half)
    if user and dev.type == "cuda":
        from .calls import serve  # noqa: PLC0415 - users' models only

        build = functools.partial(optimize, device=dev, auto=auto, family=family)
        strict = mode == "kernels" and not auto
        return serve(model, build, mode, fp16=fp16, strict=strict, unknown=family == UNKNOWN)
    report: dict[str, Any] = {"mode": mode, "family": family or UNKNOWN, "device": str(dev)}
    if libs:
        report["kernels"] = libs
    with torch.no_grad(), torch_defaults():  # tensors made by the passes: float32 whatever the caller's default
        if mode == "kernels" and type(model).__name__ == "ShuffleNetV2" and hasattr(model, "stage2"):
            from .blocks import FastShuffleNetV2  # noqa: PLC0415

            net = FastShuffleNetV2(copy.deepcopy(model).float().cpu()).to(dev)
            report.update(fp16=True, shufflenet_units=len(net.units))
            return FastModel(net, model if retain_original else net, mode, report)
        return _optimize(
            model,
            mode,
            family,
            names,
            dev,
            report,
            half=fp16 and dev.type in {"cuda", "mps"},
            auto=auto,
            fuse_convs=fuse_convs,
            probe_batchnorm=probe_batchnorm,
            retain_original=retain_original,
        )


def _optimize(  # noqa: C901, PLR0912, PLR0913, PLR0915, PLR0917 - one pass pipeline
    model: nn.Module,
    mode: str,
    family: str | None,
    names: set[str],
    dev: torch.device,
    report: dict[str, Any],
    *,
    half: bool,
    fuse_convs: bool = True,
    auto: bool = False,
    probe_batchnorm: bool = True,
    retain_original: bool = True,
) -> FastModel:
    from . import blocks, fold, transformer  # noqa: PLC0415

    is_kernels = mode == "kernels"
    cuda = dev.type == "cuda"
    unknown = family == UNKNOWN
    conv_like = family == "cnn" or (family in {None, UNKNOWN} and "BatchNorm2d" in names) or (unknown and is_kernels)
    if is_kernels and "_DenseBlock" in names:
        report["densenet_blocks"] = blocks.patch_densenet(model)
    net: nn.Module = model
    if names & {
        "RelPosMlp",
        "RelPosBias",
    }:  # before the FX trace: the bias becomes a constant instead of an MLP + gather per call
        report["relpos_cached"] = blocks.cache_relpos_bias(model)
    if conv_like:
        net, rep = fold.fold_bn(model, probe=probe_batchnorm, unknown=unknown)
        net.to(dev)  # timm's re-parameterization (TinyViT `ConvNorm.fuse`) builds its fused convs on the CPU
        report.update(rep)
        if report.get("relpos_cached") and net is not model:
            blocks.uncache_relpos_bias(model)  # the traced net holds the table as a constant
        if isinstance(net, fx.GraphModule):  # before `.half()`: the LayerScale gammas fold into float32 weights
            from . import cnn  # noqa: PLC0415

            report["nls"] = cnn.fold_layer_scale(net)  # portable too: one broadcast multiply fewer per block
    if half:
        net = net.half()
        if "Float32Block" in names:
            fold.widen_blocks(net)
    # oneDNN (x86): channels_last convs run 12-30 % faster (cpu_speed.md); on Apple / ARM CPUs far slower
    # (depthwise convs fall to `_slow_conv2d`: YuNet 9x, NAFNet 5x)
    cpu_cl = dev.type == "cpu" and conv_like and platform.machine().lower() in {"x86_64", "amd64"}
    if cuda or cpu_cl:
        net = net.to(memory_format=torch.channels_last)
        if report.get("relpos_cached"):
            blocks.relpos_mask_layout(net)
    report["fp16"] = half
    report["channels_last"] = cuda or cpu_cl
    report["fp16_accumulate"] = half and cuda and (unknown or not is_kernels)
    nmax = 0
    if family == "convnext":
        n = transformer.patch_convnext(net, mode)
        report["convnext_blocks"] = n
        nmax += n if is_kernels else 0
    elif family == "swin":
        report["swin_sdpa"] = transformer.patch_swin_portable(net)
        if is_kernels:
            n = transformer.patch_swin_kernels(net)
            report["swin_stages"] = n
            nmax += n
    if is_kernels and "SiglipEncoderLayer" in names:
        n = transformer.patch_hf_siglip(net)
        report["siglip_layers"] = n
        nmax += n
    if is_kernels and "EvaBlock" in names:
        n = transformer.patch_eva(net)
        report["eva_blocks"] = n
        nmax += n
        n = transformer.patch_pe(net, mode)
        report["pe_blocks"] = n
        nmax += n
    elif "EvaBlock" in names:
        report["pe_blocks"] = transformer.patch_pe(net, mode)
    if "Block" in names:
        n = transformer.patch_vit_blocks(net, mode)
        report["vit_blocks"] = n
        nmax += n if is_kernels else 0
    if is_kernels and unknown:
        report["fused_convs"] = _fuse_cnn(net, names, report) if isinstance(net, fx.GraphModule) else 0
        report["routed_convs"] = _route_rest(net, dev)
        nmax += 1  # our attention, norms and resizes in any case
    if is_kernels and family == "cnn":
        nfused = 0
        if isinstance(net, fx.GraphModule):
            if fuse_convs:
                nfused = _fuse_cnn(net, names, report)
            else:
                from . import cnn  # noqa: PLC0415 - CUDA graph rewrites

                nfused = cnn.replace_maxpool(net)
                report["npool"] = nfused
        report["fused_convs"] = nfused
        if not nfused:  # untraceable / nothing fused: conv by conv instead
            from fastforks.kernels import cudnn_hacc  # noqa: PLC0415

            try:
                report["cudnn_hacc"] = cudnn_hacc.load(dev).tag
            except BackendUnavailableError as e:
                if not auto:
                    raise
                log.info("%s: cudnn_hacc: %s", type(model).__name__, e)
            else:
                nmax += cudnn_hacc.route_convs(net.modules())
        else:
            nmax += 1
    if is_kernels and not nmax:
        msg = (
            f"optimize(mode='kernels'): no fast path applies to {type(model).__name__} ({family}); use mode='portable'"
        )
        if not auto:
            raise BackendUnavailableError(msg)
        # every pass above that ran in kernels mode without a kernel left the portable form: the net IS the portable
        # result
        log.info("%s; using portable", msg.removeprefix("optimize(mode='kernels'): "))
        mode = report["mode"] = "portable"
        report.pop("kernels", None)
        report["fp16_accumulate"] = half
    if mode == "kernels":
        from .conv_ops import fuse_linears  # noqa: PLC0415 - loads the kernel library

        fuse_linears(net)
    log.info("optimize(%s): %s", mode, report)
    return FastModel(net, model if retain_original else net, mode, report)


def _route_rest(net: nn.Module, dev: torch.device) -> int:
    """The convs that `net` still calls as modules on our kernels, one by one; returns how many."""
    from fastforks.kernels import cudnn_hacc  # noqa: PLC0415

    try:
        cudnn_hacc.load(dev)
    except BackendUnavailableError as e:
        log.info("cudnn_hacc: %s", e)
        return 0
    cudnn_hacc.route_patches(net)
    called = {n.target for n in net.graph.nodes if n.op == "call_module"} if isinstance(net, fx.GraphModule) else None
    return cudnn_hacc.route_convs(
        m
        for name, m in net.named_modules()
        if (called is None or name in called)
        and "_exact" not in vars(m)  # routed as a patch embedding
        # its weight would become several tensors, which a load of weights does not follow
        and not (isinstance(m, nn.ConvTranspose2d) and any(k % s for k, s in zip(m.kernel_size, m.stride, strict=True)))
    )


def _fuse_cnn(gm: fx.GraphModule, names: set[str], report: dict[str, Any]) -> int:
    from . import blocks, cnn, graph  # noqa: PLC0415

    with graph.deferred_recompile(gm):  # the passes recompile once, at the end
        report["wide_groups"] = cnn.widen_groups(gm)
        n = cnn.fuse_all(gm)
        for k in ("npad", "raw_input", "pad8", "nfc", "nbnact", "ninto", "nmergecat", "ncatinto", "npool", "nstempool"):
            report[k] = int(getattr(gm, k, 0))
        if "LiteMLA" in names:
            report["litemla"] = blocks.patch_litemla(gm)
        report["gconv"] = cnn.fuse_gconv(gm)
        report["dwmult"] = cnn.fuse_dwmult(gm)
        report["se_scale"] = cnn.fuse_se_scale(gm)
        report["products"] = cnn.fuse_products(gm)
        report["blends"] = cnn.fuse_blends(gm)
        report["upsample_cl"] = cnn.replace_upsample(gm)
        report["upsample_add"] = cnn.fuse_upsample_add(gm)
        graph.share_module_lookups(gm)
        return n
