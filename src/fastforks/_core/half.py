"""fp16 weights for the portable runners of networks that otherwise run under `torch.autocast`.

Plain PyTorch only, so the converted network still exports (`torch.export`, ONNX). Two levels:

- `half_weights(net)`: Linear / Conv weights stored in fp16. Autocast casts exactly these weights to fp16 on every call
  (and caches the copy only inside one autocast region), so under autocast the outputs are bit-identical; the fp32
  copy and the per-call cast disappear. Everything else (norms, layer scales, embeddings) stays fp32.
- `pure_half(net)`: the whole network in fp16 without autocast (norms, softmax and sums run in the kernels' fp32
  accumulators, residual streams in fp16); inputs are cast to fp16 and `keep_fp32` modules (e.g. a 1-channel
  output conv) run in fp32. Faster and smaller still, but the outputs differ from autocast at the 1e-4 level.
"""

from __future__ import annotations

import contextlib
import threading
from typing import TYPE_CHECKING, Any

import torch
from torch import nn

from fastforks._core.kernels import half_rate_fp32_acc
from fastforks._core.patch import base_type, override

if TYPE_CHECKING:
    from collections.abc import Generator, Iterable

_WEIGHTED = (nn.Linear, nn.Conv1d, nn.Conv2d, nn.Conv3d, nn.ConvTranspose2d)


_ACC_LOCK = threading.Lock()
_acc = [0, False]  # threads inside `fp16_accumulate`, the flag before the first one entered


@contextlib.contextmanager
def fp16_accumulate() -> Generator[None]:
    """fp16-accumulate cuBLAS GEMMs (`allow_fp16_accumulation`, 2x tensor-core rate) inside the block, on GeForce cards.

    Portable mode only: kernels mode runs its GEMMs through `_optimize.conv_ops.lin`, which keeps the rounding errors of
    its fp16 sums. A device that sums in fp32 at full rate keeps fp32 sums: fp16 ones gain no speed there and are
    ~15x less exact.

    The flag is process-wide: refcounted under a lock, so a thread leaving never resets it under another one still
    inside, and the last one out restores the value from before the first one entered.
    """
    with _ACC_LOCK:
        if _acc[0] == 0:
            _acc[1] = torch.backends.cuda.matmul.allow_fp16_accumulation
            torch.backends.cuda.matmul.allow_fp16_accumulation = not torch.cuda.is_initialized() or half_rate_fp32_acc(
                torch.device("cuda")
            )
        _acc[0] += 1
    try:
        yield
    finally:
        with _ACC_LOCK:
            _acc[0] -= 1
            if _acc[0] == 0:
                torch.backends.cuda.matmul.allow_fp16_accumulation = _acc[1]


_TF32_LOCK = threading.Lock()
_tf32 = [0, False]  # threads inside `tf32_matmul`, the flag before the first one entered


@contextlib.contextmanager
def tf32_matmul() -> Generator[None]:
    """float32 cuBLAS GEMMs as TF32 tensor-core GEMMs (fp32 range and sums, 10-bit mantissa inputs) in the block.

    For the float32 heads of an otherwise float16 network (kernels only). Process-wide and refcounted like
    `fp16_accumulate`: another thread's float32 GEMMs inside the window also run as TF32. A CUDA graph captured inside
    the block keeps the TF32 kernels, and the flag is back to its old value outside (graph admission reads it there).
    """
    m = torch.backends.cuda.matmul
    with _TF32_LOCK:
        if _tf32[0] == 0:
            _tf32[1] = m.allow_tf32
            m.allow_tf32 = True
        _tf32[0] += 1
    try:
        yield
    finally:
        with _TF32_LOCK:
            _tf32[0] -= 1
            if _tf32[0] == 0:
                m.allow_tf32 = _tf32[1]


def half_weights(net: nn.Module, *, channels_last: bool = True) -> None:
    """Store the Linear / Conv weights of `net` in fp16 (use under `torch.autocast`; see the module docstring)."""
    for m in net.modules():
        if isinstance(m, _WEIGHTED):
            m.half()
        for name in ("in_proj_weight", "in_proj_bias"):  # an attention's packed q, k, v projection: a linear's too
            if isinstance(p := getattr(m, name, None), torch.Tensor):
                p.data = p.data.half()
    if channels_last:
        net.to(memory_format=torch.channels_last)


def _cast(x: Any, dtype: torch.dtype) -> Any:  # noqa: ANN401 - any forward argument
    return x.to(dtype) if isinstance(x, torch.Tensor) and x.is_floating_point() else x


def half_forward(self: nn.Module, *args: Any, **kwargs: Any) -> Any:  # noqa: ANN401 - any forward signature
    """The module's own `forward` on fp16 inputs with autocast off."""
    with torch.autocast("cuda", enabled=False):
        return base_type(self).forward(
            self, *(_cast(a, torch.float16) for a in args), **{k: _cast(v, torch.float16) for k, v in kwargs.items()}
        )


def _fp32_forward(self: nn.Module, *args: Any, **kwargs: Any) -> Any:  # noqa: ANN401 - any forward signature
    """The module's own `forward` on fp32 inputs with autocast off."""
    with torch.autocast("cuda", enabled=False):
        return base_type(self).forward(
            self, *(_cast(a, torch.float32) for a in args), **{k: _cast(v, torch.float32) for k, v in kwargs.items()}
        )


def pure_half(net: nn.Module, *, fp32: Iterable[nn.Module] = (), channels_last: bool = True) -> None:
    """Convert `net` to fp16 without autocast; `net` casts its floating inputs to fp16, `fp32` modules stay fp32.

    Args:
        net: The network (its `forward` is overridden per instance, see `fastforks._core.patch`).
        fp32: Submodules of `net` that keep fp32 weights and compute (their input is cast up, output stays fp32).
        channels_last: Also store 4-D weights channels-last.
    """
    net.half()
    if channels_last:
        net.to(memory_format=torch.channels_last)
    for m in fp32:
        m.float()
        override(m, _fp32_forward)
    override(net, half_forward)
