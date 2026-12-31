"""AMD GPUs under WSL2: ROCm 10.2 takes a pause for a hung kernel; `import fastforks` turns that check off.

If a launch follows a pause of more than 30 s and does not end at once, the runtime reports
`HSA_STATUS_ERROR_MEMORY_APERTURE_VIOLATION` (`hipErrorIllegalAddress`) and the process cannot use the GPU any more: its
check counts the time in which nothing was launched (docs/plans/amd-kernels.md, "Hangs under WSL2"). It reads
`ROCR_DISABLE_WAIT_TIMEOUT` once, when it starts, which `torch.cuda.is_available()` already does. A value the user has
set stays.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path

_SWITCH = "ROCR_DISABLE_WAIT_TIMEOUT"
_GPU = Path("/dev/dxg")  # exists under WSL2 only
_MAPS = Path("/proc/self/maps")


def pauses_are_no_hangs() -> None:
    """Set the variable under WSL2; a warning if AMD's runtime has started without it."""
    if _SWITCH in os.environ or not _GPU.exists():
        return
    os.environ[_SWITCH] = "1"
    if "librocdxg" in _MAPS.read_text():
        logging.getLogger("fastforks").warning(
            "the AMD GPU was in use before `import fastforks`: under WSL2, ROCm 10.2 can fail with "
            "hipErrorIllegalAddress after a pause of 30 s. Import fastforks first or set %s=1 before Python starts.",
            _SWITCH,
        )
