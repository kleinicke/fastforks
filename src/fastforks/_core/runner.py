"""What every model family implements, whatever the task: one `Runner` per backend, listed in `model.py` as `RUNNERS`.

A task package (`fastforks.stereo`, `fastforks.depth`, ...) subclasses `Runner` once to fix the call signature and
the input handling of its task (see the `_runner.py` of each task); families subclass that.

```python
# <task>/models/<family>/model.py
@dataclass(frozen=True)
class Params:  # card [params] + variant params + [options] (+ load(**options)), checked at load
    iters: int


class Portable(TaskRunner):
    dtypes = ("float32", "float16")  # CUDA dtypes this code implements; the card picks the validated one
    Params = Params

    def __init__(self, ctx: Context) -> None:
        super().__init__(ctx)
        self.net = ...  # build from ctx.state_dict(), move to ctx.device


RUNNERS = {"portable": Portable, "kernels": Kernels}
```
"""

from __future__ import annotations

import abc
import contextlib
import functools
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, ClassVar, Literal

from fastforks._core import registry
from fastforks._core.errors import WeightsError
from fastforks._core.lazy import lazy

if TYPE_CHECKING:
    from collections.abc import Callable, Generator, Mapping
    from pathlib import Path

    import numpy as np
    import torch

    from fastforks._core.cards import Dtype, Io, Mode, ModelCard, Variant
else:
    torch = lazy("torch")


@dataclass(frozen=True)
class NoParams:
    """Params of a family without parameters."""


@dataclass(frozen=True)
class Context:
    """Everything a runner is built from.

    Attributes:
        card: The family's card.
        variant: The variant to load.
        mode: The backend.
        device: Target device (`fastforks._core.arrays.HOST` for an array runner: `Runner.arrays`).
        dtype: Main compute dtype (portable: the card's validated CUDA dtype, or float32 on CPU; kernels: the card's).
        params: The runner's `Params`, filled from the card and the load options.
        kernels: Kernel library tags of `kernels` (`name@build:target`), empty for portable.
        user_weights: The files of `load(weights=...)`, used instead of the variant's (not hash-checked).
        user_state: The state dict of `user_weights`, already read and mapped by the task (`load_variant`); then
            `state_dict()` returns it whatever its arguments (during the build only: `drop_state`).
    """

    card: ModelCard
    variant: Variant
    mode: Mode
    device: torch.device  # or `arrays.HOST` (typed as a torch device: torch runners never see it)
    dtype: Dtype
    params: Any
    kernels: tuple[str, ...] = ()
    user_weights: tuple[Path, ...] | None = None
    user_state: Mapping[str, torch.Tensor] | None = None

    @property
    def official(self) -> bool:
        """The variant's own files are loaded, not the user's: every tensor is there, in the released dtype."""
        return self.user_weights is None and self.user_state is None

    @property
    def assigns(self) -> bool:
        """The network takes the tensors of the memory-mapped file: no random init and no second copy on the host."""
        return self.device.type == "cuda" and self.official

    @contextlib.contextmanager
    def checkpoint_build(
        self, *, unused: tuple[str, ...] = (), checked: bool = False
    ) -> Generator[Callable[[torch.nn.Module, Mapping[str, torch.Tensor]], None]]:
        """Yield a strict loader for a network fully covered by its checkpoints.

        On CUDA, avoid filling temporary CPU parameters before replacing them with the
        released weights. Reject any untouched random parameter, even one the architecture
        omits from the state dict. For other devices and user weights, keep the original
        initialization and copy semantics. Use `checked` to retain `load_strict` checks
        on those paths too. Scope this to construction and loading only.
        """
        from fastforks._core.checkpoint import load_strict  # noqa: PLC0415 - torch runners only
        from fastforks._core.deferred_init import skipped_init  # noqa: PLC0415 - torch runners only

        assign = self.assigns

        def load(module: torch.nn.Module, state: Mapping[str, torch.Tensor]) -> None:
            if assign or checked or unused:
                load_strict(module, state, f"{self.variant.ref} checkpoint", unused=unused, assign=assign)
            else:
                module.load_state_dict(state)

        if not assign:
            yield load
            return
        with skipped_init() as skipped, torch.inference_mode(False):  # noqa: FBT003 - positional for dynamo
            yield load
        for ref, version in skipped.values():
            param = ref()
            if param is not None and param._version == version:  # noqa: SLF001 - see skipped_init
                msg = f"{self.variant.ref} checkpoint left an uninitialized tensor of shape {tuple(param.shape)}"
                raise WeightsError(msg)

    def drop_state(self) -> None:
        """Forget `user_state` once the runner is built: the model must not keep the read checkpoint alive."""
        object.__setattr__(self, "user_state", None)  # frozen for the runners; the build's input only

    @property
    def io(self) -> Io:
        """Effective input handling of the variant (the card's `[io]` plus the variant's overrides)."""
        return self.variant.io

    @property
    def torch_dtype(self) -> torch.dtype:
        """`dtype` as a `torch.dtype`."""
        return getattr(torch, self.dtype)

    def weights(self, *, allow_download: bool = True) -> list[Path]:
        """Local paths of the variant's weight files: verified (downloaded if needed), or the user's."""
        if self.user_weights is not None:
            return list(self.user_weights)
        # a float16 CUDA network may get the float16 copy of a file (bit-identical after the load's cast)
        half = self.dtype == "float16" and self.device.type == "cuda"
        return registry.weights(self.card, self.variant, allow_download=allow_download, half=half)

    def state_arrays(
        self,
        index: int = 0,
        *,
        key: str | tuple[str, ...] | None = None,
        strip: str = "module.",
        extra: Mapping[tuple[str, str], object] | None = None,
    ) -> dict[str, np.ndarray]:
        """`state_dict` as NumPy arrays (bfloat16 widened to float32), read without importing torch where possible.

        Safetensors and torch zip files (the formats of nearly every weight file) are read by
        `fastforks._core.np_checkpoint`, memory-mapped; any other file (legacy pickles, TorchScript) and the
        user's `state_dict` fall back to `state_dict` (imports torch) and are converted. The arguments and errors are
        `state_dict`'s.
        """
        from fastforks._core.np_checkpoint import UnsupportedFormatError, load_arrays  # noqa: PLC0415

        if self.user_state is None:
            try:
                return load_arrays(self.weights()[index], key=key, strip=strip, extra=extra)
            except UnsupportedFormatError:
                pass  # another format: torch reads it
            except Exception:
                if self.user_weights is None:
                    raise
                # the user's file: `state_dict` words the error
        state = self.state_dict(index, key=key, strip=strip, extra=extra)
        return {k: (v.float() if v.dtype == torch.bfloat16 else v).numpy() for k, v in state.items()}

    def state_dict(
        self,
        index: int = 0,
        *,
        key: str | tuple[str, ...] | None = None,
        strip: str = "module.",
        extra: Mapping[tuple[str, str], object] | None = None,
    ) -> dict[str, torch.Tensor]:
        """Weight file `index` (hash-checked, or the user's) as a flat state dict on the CPU.

        Zip files are memory-mapped and the legacy format is read normally (detected, not flagged); safetensors files
        are read with `safetensors`; TorchScript archives give their tensors only (no code is loaded). Only tensors and
        plain containers are unpickled, plus the globals in `extra` (see `fastforks._core.checkpoint`).

        Args:
            index: Which of the variant's weight files.
            key: Entry of the checkpoint that holds the state dict (`"model"`, `"state_dict"`; a tuple for nested
                entries, e.g. `("ema", "module")`); `None` if the file is the state dict.
            strip: Prefix removed from every key (`DataParallel`'s `"module."`); `""` keeps the keys.
            extra: Further allowed globals, `{(module, name): object}` (`Inert` stands in for config classes).

        Raises:
            WeightsError: Missing, unverifiable or unsafe weights, or a user's file that cannot be read (empty,
                truncated, another format): the message names it and the variant.
        """
        from fastforks._core.checkpoint import load_state_dict  # noqa: PLC0415 - imports torch

        if self.user_state is not None:
            return dict(self.user_state)
        path = self.weights()[index]
        if self.user_weights is None:
            return load_state_dict(path, key=key, strip=strip, extra=extra)
        try:
            return load_state_dict(path, key=key, strip=strip, extra=extra)
        except (MemoryError, torch.OutOfMemoryError):
            raise
        except Exception as e:  # any reader's error: the file is the user's
            detail = str(e) if isinstance(e, WeightsError) else f"{type(e).__name__}: {e}"
            msg = f"weights={path} for {self.variant.ref} cannot be read as its checkpoint: {detail}"
            raise WeightsError(msg) from e


def host(fn: Any) -> Any:  # noqa: ANN401 - any function
    """Mark an entry-point override as host code that `Model.compile()` leaves eager.

    For overrides that are not one graph: loops over the networks (video windows, tracking), tokenizers and text
    caches, data-dependent solvers (RANSAC, intrinsics fitting). The family lists the methods they call in
    `compiled_methods`; the policy test checks that every other override of a task entry point is compiled.
    """
    fn.ff_host = True
    return fn


class RunnerFallback(Exception):  # noqa: N818 - a signal, not an error
    """An array runner (`mlx.py`) says its constructor cannot serve this load: use `MLX_FALLBACK[<mode>_mlx]`.

    For a torch-free MLX runner that covers the catalogue's own variants only; a load it does not fit (a user's
    `weights=`, another checkpoint format) goes to the family's PyTorch-glue runner. Raised before any weight is read.
    """


class Runner(abc.ABC):  # noqa: B024 - abstract `__call__` is declared by each task's Runner
    """One backend of a model family (task-agnostic part).

    Class attributes:
        dtypes: Compute dtypes the portable code implements on CUDA (the card's `cuda_dtype` must be one of them).
        batch: Inputs per call (`None`: any number); the core splits larger batches.
        batch_pixels: With `batch = None`, as many inputs per call as fit in this many pixels (inputs x H x W of the
            task API's input; at least one); `None`: no limit. For families whose eager call is launch bound at small
            sizes but gains nothing from a large batch.
        graph_batch: Inputs per call while CUDA graphs may replay (`graph_replay_allowed`), in place of `batch` and
            `batch_pixels`; `None`: no difference. For runners that capture one input per graph: eagerly (on Linux
            every workload without a measured graph receipt) they keep the launch-bound batching.
        Params: Frozen dataclass of the family's parameters.
        deterministic_cudnn: Run each CUDA call with `torch.backends.cudnn.deterministic = True` (restored after).
            Set on the portable runners where cuDNN's default algorithms (atomics in transposed convs) made repeated
            calls differ and the deterministic ones cost nothing (measured on IGEV++, LAS2 and the other GRU families).
        sdpa_auto: This family's SDPA backend priority (`efficient,cudnn,math`) in place of cuDNN first under
            `FASTFORKS_SDPA=auto` where PyTorch has no flash (`fastforks.shared.sdpa`); `None`: the shared policy.
        uint8_input: The task API passes uint8 images on as uint8 `[B, 3, H, W]` (levels 0..255) instead of float32 in
            `[0, 1]` (other inputs stay float32): for families that resize the 8-bit levels themselves, so no full-size
            float32 round trip is needed.
        arrays: `"numpy"`: the runner takes and returns NumPy arrays (`[B, 3, H, W]` float32 images on the host)
            instead of torch tensors, so a call never imports torch (MLX ports; `fastforks._core.arrays`). The task
            API then prepares the images and post-processes the outputs with NumPy.
        compiled_methods: The methods the task API calls, which `Model.compile()` wraps in `torch.compile` (one
            calling another runs inside the caller's graph). A family whose API path calls other methods (a
            multi-view `scene` override) lists those; an override that is host code (`@host`) lists the methods it
            calls instead.
        replays: CUDA graphs replay the network in kernels mode (also with the option `cuda_graphs = false`, which must
            compute the same), so its short calls take our kernels too: `fuse_linears`, `route_patches` and
            `ops_of(every=)`. `False` for a runner without graphs, or whose graphs cover a small part of a call:
            there the host time of a short call counts, and PyTorch's launch is faster.
    """

    dtypes: ClassVar[tuple[Dtype, ...]] = ("float32",)
    mps_dtypes: ClassVar[tuple[Dtype, ...] | None] = None
    batch: ClassVar[int | None] = 1
    batch_pixels: ClassVar[int | None] = None
    graph_batch: ClassVar[int | None] = None
    Params: ClassVar[type[Any]] = NoParams
    deterministic_cudnn: ClassVar[bool] = False
    sdpa_auto: ClassVar[str | None] = None
    uint8_input: ClassVar[bool] = False
    arrays: ClassVar[Literal["torch", "numpy"]] = "torch"
    compiled_methods: ClassVar[tuple[str, ...]] = ("__call__",)
    replays: ClassVar[bool] = True
    extra_kernel_tags: tuple[str, ...] = ()  # optional libraries loaded by a runner

    def __init__(self, ctx: Context) -> None:
        """Build the network for `ctx`; subclasses call this first."""
        self.ctx = ctx

    def module(self) -> torch.nn.Module:
        """The plain-PyTorch network as an `nn.Module`, as `torch.export` / ONNX export see it.

        The task's `_runner.py` says which inputs and outputs. Portable runners implement it.

        Raises:
            NotImplementedError: The backend has no exportable module (e.g. `kernels`).
        """
        msg = f"{type(self).__name__} has no exportable module"
        raise NotImplementedError(msg)

    @classmethod
    def input_use(cls, params: Any) -> dict[str, Any]:  # noqa: ANN401, ARG003 - the family's `Params`
        """Which optional inputs a variant takes and how many (the task's class attributes; no weights are loaded).

        Read by `ModelCard.contract()`. Task runners return their class attributes (depth: `intrinsics`; multi-view:
        the cameras and view counts; promptable segmentation: `prompts`); a family whose use differs per variant
        overrides this and sets the attributes from it in `__init__`.

        Args:
            params: The variant's `Params`.
        """
        return {}

    def release_graphs(self) -> None:
        """Free the CUDA graphs and their memory pools (`Model.release_graphs`); later calls capture again.

        Default: each `GraphCache` and `SmallShapeGraphs` that is an attribute of the runner. A runner that keeps
        graphs elsewhere (in its network, in a dict) overrides it.
        """
        from fastforks.shared.cuda_graphs import GraphCache, SmallShapeGraphs  # noqa: PLC0415 - runners with graphs

        for value in tuple(vars(self).values()):
            if isinstance(value, (GraphCache, SmallShapeGraphs)):
                value.release()

    def networks(self) -> tuple[torch.nn.Module, ...]:
        """Every network a call runs, for device adaptations (Apple MPS: `mps.adapt` on the portable runners).

        Default: `(module(),)`. Runners whose `module()` covers only part of a call (e.g. SAM's image encoder without
        its mask decoder) override it.
        """
        return (self.module(),)


def __getattr__(name: str) -> Any:  # noqa: ANN401 - `Forward`, made on first use (it subclasses `torch.nn.Module`)
    if name == "Forward":
        return _forward()
    msg = f"module {__name__!r} has no attribute {name!r}"
    raise AttributeError(msg)


@functools.cache
def _forward() -> type[torch.nn.Module]:
    """The `Forward` class: defined at its first use, since it needs torch (array runners never use it)."""

    class Forward(torch.nn.Module):
        """`nn.Module` wrapper for `Runner.module()`: `forward(*inputs) = fn(net, *inputs)`."""

        def __init__(
            self,
            net: torch.nn.Module,
            fn: Callable[..., Any],
            output_names: tuple[str, ...] = (),
            query_scores: Callable[[torch.Tensor], torch.Tensor] | None = None,
            input_names: tuple[str, ...] = (),
        ) -> None:
            """Wrap `net`; `fn` is called as `fn(net, *inputs)`. `output_names` name a tuple output in an ONNX export.

            `input_names` name the inputs in an ONNX export where they are not the task's (`TaskSpec.inputs`).

            `query_scores` (detection transformers): `logits [B, Q, C]` -> the per-query score `[B, Q]`; the CLI's
            TensorRT check then matches the scored queries by box (an encoder top-k may pick or order them differently).
            """
            super().__init__()
            self.net = net
            self.fn = fn
            self.output_names = output_names
            self.input_names = input_names
            self.query_scores = query_scores
            self.training = net.training  # a new Module starts in training mode; only this flag, no recursion

        def forward(self, *inputs: torch.Tensor) -> Any:  # noqa: ANN401 - whatever the task's module returns
            """`fn(net, *inputs)`."""
            return self.fn(self.net, *inputs)

    Forward.__qualname__ = "Forward"  # pickles as `fastforks._core.runner.Forward` (served by `__getattr__`)
    return Forward
