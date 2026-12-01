"""WD Tagger v3 card `[params]` (torch-free)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from fastforks.shared import libnet

if TYPE_CHECKING:
    from collections.abc import Mapping


@dataclass(frozen=True)
class Params(libnet.Params):
    """Card `[params]`: `arch` is the bare timm architecture, `model_args` the tagger's `config.json` `model_args`."""

    model_args: Mapping[str, Any]
