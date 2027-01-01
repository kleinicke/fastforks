"""Switches of AMD's runtime that `import fastforks` sets, because its defaults lose results or the GPU.

The runtime reads them once, when it starts, which `torch.cuda.is_available()` already does. A value the user has set
stays.

WSL2, `ROCR_DISABLE_WAIT_TIMEOUT`: ROCm 10.2 takes a pause for a hung kernel. If a launch follows a pause of more than
30 s and does not end at once, the runtime reports `HSA_STATUS_ERROR_MEMORY_APERTURE_VIOLATION`
(`hipErrorIllegalAddress`) and the process cannot use the GPU any more: its check counts the time in which nothing was
launched (docs/plans/amd-kernels.md, "Hangs under WSL2").

Windows, `PAL_DISABLE_SDMA`: HIP 7.17 copies between host and GPU on an engine of its own, which does not always wait
for the kernels ahead of the copy, nor the kernels for the copy. Results then hold what was in the memory before, in
`portable` too (docs/plans/amd-kernels.md, "Native Windows"). Without that engine the GPU's shaders copy, in order.
"""

from __future__ import annotations

import logging
import os
import sys
from pathlib import Path

_WSL_SWITCH = "ROCR_DISABLE_WAIT_TIMEOUT"
_WINDOWS_SWITCH = "PAL_DISABLE_SDMA"
_GPU = Path("/dev/dxg")  # exists under WSL2 only
_MAPS = Path("/proc/self/maps")


def set_switches() -> None:
    """Set the variable of this system; a warning if AMD's runtime has started without it."""
    if sys.platform == "win32":
        _set(_WINDOWS_SWITCH, "on Windows, copies to and from the GPU can lose data")
    elif _GPU.exists():
        _set(_WSL_SWITCH, "under WSL2, ROCm 10.2 can fail with hipErrorIllegalAddress after a pause of 30 s")


def _set(switch: str, risk: str) -> None:
    if switch in os.environ:
        return
    os.environ[switch] = "1"
    if _started():
        logging.getLogger("fastforks").warning(
            "the AMD GPU was in use before `import fastforks`: %s. Import fastforks first or set %s=1 before Python "
            "starts.",
            risk,
            switch,
        )


def _started() -> bool:
    """Whether AMD's runtime runs in this process; on Windows only if PyTorch has used the GPU already."""
    if sys.platform != "win32":
        return "librocdxg" in _MAPS.read_text()
    torch = sys.modules.get("torch")
    return torch is not None and bool(torch.version.hip) and torch.cuda.is_initialized()
