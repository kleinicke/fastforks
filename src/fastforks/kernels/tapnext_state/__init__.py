"""TAPNext's one-frame convolution history and recurrent state on CUDA."""

from pathlib import Path

import torch

from fastforks._core.kernels import cubin_library, linear

SIGNATURES = {"history_update": "ppppppli", "history_eager": "ppppppli", "recurrent_update": "pppppppppii"}
_AMD = {"recurrent_update_amd": SIGNATURES["recurrent_update"]}  # state.hip.cu: a wave for 16 rows of a gate's block
load = cubin_library(Path(__file__).with_name("manifest.toml"), SIGNATURES | (_AMD if torch.version.hip else {}))
_HEAD, _ROWS = 64, 64  # channels of a gate's block, rows of a CUDA block (state.cu)


def history_update(
    x: torch.Tensor, weights: torch.Tensor, bias: torch.Tensor, order: torch.Tensor, history: torch.Tensor
) -> torch.Tensor:
    """Convolve one half projection with its ring history, replacing the oldest entry in place."""
    conv = torch.empty_like(x, dtype=torch.float32)
    load(x.device).launch(
        "history_update",
        *linear(x.numel()),
        x,
        weights,
        bias,
        order,
        history,
        conv,
        x.numel(),
        x.shape[-1],
    )
    return conv


def history_eager(
    x: torch.Tensor, weights: torch.Tensor, bias: torch.Tensor, history: torch.Tensor | None
) -> tuple[torch.Tensor, torch.Tensor]:
    """Convolve one half projection and return the three latest entries in chronological order."""
    conv = torch.empty_like(x, dtype=torch.float32)
    next_history = x.new_empty((3, *x.shape[1:]))
    load(x.device).launch(
        "history_eager",
        *linear(x.numel()),
        x,
        weights,
        bias,
        history,
        next_history,
        conv,
        x.numel(),
        x.shape[-1],
    )
    return conv, next_history


def recurrent_update(  # noqa: PLR0913, PLR0917
    y: torch.Tensor,
    conv: torch.Tensor,
    gates: tuple[torch.Tensor, torch.Tensor],
    a_param: torch.Tensor,
    first: torch.Tensor | None,
    h: torch.Tensor | None,
    *,
    inplace: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Advance the float32 hidden state by `conv` and apply the half output projection gate `y`.

    `gates`: the fp16 weights `[heads, 128, 64]` and float32 biases `[heads, 128]` of the block-diagonal products of
    `conv` that give the logits of the input gate (the first 64 rows of a head) and of the decay.
    """
    heads = y.shape[-1] // _HEAD
    if gates[0].shape != (heads, 2 * _HEAD, _HEAD) or gates[0].dtype is not torch.float16:
        msg = f"Expected fp16 gate weights {(heads, 2 * _HEAD, _HEAD)}, got {tuple(gates[0].shape)}"
        raise ValueError(msg)
    out = torch.empty_like(y)
    state = h if h is not None and inplace else y.new_empty(y.shape[1:], dtype=torch.float32)
    if rows := y.numel() // y.shape[-1]:
        name, block, threads = (
            ("recurrent_update_amd", 16, 32) if torch.version.hip else ("recurrent_update", _ROWS, 128)
        )
        args = y, conv, *gates, a_param, first, h, state, out, rows, heads
        load(y.device).launch(name, (-(-rows // block), heads, 1), (threads, 1, 1), *args)
    return out, state
