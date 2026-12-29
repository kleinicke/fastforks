"""Networks of Hugging Face checkpoints (`config.json` + weights), built from our own definitions.

The definitions (here and in the families' `net.py`) keep the module and parameter names of transformers 5.19, which
the published checkpoints use, but do not import it: other programs in the same environment (ComfyUI and its node packs)
need versions of transformers of their own. The tests compare every definition with transformers' network.
"""

from __future__ import annotations

import json
import re
from types import MappingProxyType, SimpleNamespace
from typing import TYPE_CHECKING, Any

import torch
import torch.nn.functional as F

if TYPE_CHECKING:
    from collections.abc import Mapping
    from pathlib import Path

    from fastforks._core.runner import Context

__all__ = ["Config", "Network", "QuickGELU", "activation", "build", "read_config", "skeleton"]


class Config(SimpleNamespace):
    """A checkpoint's `config.json`: its entries as attributes, nested `*_config` entries as `Config`s."""


def read_config(data: Mapping[str, Any], defaults: Mapping[str, Any]) -> Config:
    """`data` over `defaults` (the values a `config.json` leaves out), nested configs merged the same way."""
    out = {**defaults, **data}
    for k, v in out.items():
        if k.endswith("_config") and isinstance(v, dict):
            out[k] = read_config(v, defaults.get(k, {}))
    if "id2label" in data:
        out["num_labels"] = len(data["id2label"])
    return Config(**out)


class Network(torch.nn.Module):
    """A network that `build` builds from a `Config`."""

    DEFAULTS: Mapping[str, Any] = MappingProxyType({})  # what the checkpoints' configs leave out
    RENAMES: tuple[tuple[str, str], ...] = ()  # regular expressions, applied in order to the keys ("": unused)
    UNUSED: tuple[str, ...] = ()  # prefixes of checkpoint tensors that inference does not read


def _config(cls: type[Network], path: Path) -> Config:
    return read_config(json.loads(path.read_text(encoding="utf-8")), cls.DEFAULTS)


def renamed(cls: type[Network], state: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """The checkpoint's tensors under the names of the network `cls`."""
    out = {}
    for key, value in state.items():
        name = key
        for pattern, new in cls.RENAMES:
            name = re.sub(pattern, new, name)
        if name:
            out[name] = value
    return out


def build(ctx: Context, cls: type[Network], config: int = 0, weights: int = 1) -> Any:  # noqa: ANN401 - the network, attributes unchecked
    """The network `cls` with the variant's files `config` (its `config.json`) and `weights`: CPU, float32, eval mode.

    Raises:
        CheckpointMismatchError: The weights do not fit the network.
    """
    cfg = _config(cls, ctx.weights()[config])
    with ctx.checkpoint_build(checked=True, unused=cls.UNUSED) as put:
        net = cls(cfg)
        put(net, renamed(cls, ctx.state_dict(weights, strip="")))
    return net.float().eval().requires_grad_(requires_grad=False)


def skeleton(ctx: Context, cls: type[Network], config: int = 0) -> Any:  # noqa: ANN401 - as `build`
    """The network `cls` without its weights."""
    return cls(_config(cls, ctx.weights()[config])).eval()


class QuickGELU(torch.nn.Module):
    """OpenAI CLIP's approximation of GELU."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # noqa: D102
        return x * torch.sigmoid(1.702 * x)


def activation(name: str) -> torch.nn.Module:
    """The activation a config names."""
    if name == "quick_gelu":
        return QuickGELU()
    if name == "gelu_pytorch_tanh":
        return torch.nn.GELU(approximate="tanh")
    return {"gelu": torch.nn.GELU, "relu": torch.nn.ReLU, "silu": torch.nn.SiLU}[name]()


def attention(  # noqa: PLR0913 - an attention's inputs
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    heads: int,
    *,
    mask: torch.Tensor | None = None,
    causal: bool = False,
) -> torch.Tensor:
    """Multi-head attention of projected `[B, N, C]` queries, keys and values."""
    q, k, v = (t.unflatten(-1, (heads, -1)).transpose(1, 2) for t in (q, k, v))
    return F.scaled_dot_product_attention(q, k, v, mask, is_causal=causal).transpose(1, 2).flatten(2)
