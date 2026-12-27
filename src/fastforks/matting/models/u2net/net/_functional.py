"""`torch.nn.functional` for the vendored network, with the deprecated `upsample` as `interpolate` (same arguments).

`F.upsample(x, size, mode="bilinear")` warns on every call; `interpolate` with the same arguments (`align_corners`
None = False) gives the same result.
"""

from torch.nn import functional
from torch.nn.functional import sigmoid

__all__ = ["interpolate", "sigmoid", "upsample"]


def interpolate(*args, **kwargs):
    """Looked up at the call: during a `kernels` call the name holds `torch_resize`'s function."""
    return functional.interpolate(*args, **kwargs)


upsample = interpolate
