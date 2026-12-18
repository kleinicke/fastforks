"""Model options."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Params:
    """Enable vision encoder capture on eligible devices."""

    cuda_graphs: bool
