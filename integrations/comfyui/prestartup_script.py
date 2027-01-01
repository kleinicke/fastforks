"""ComfyUI runs this before it loads PyTorch: a switch of AMD's runtime, which reads it once, when it starts.

Without it, copies to and from an AMD GPU on Windows can lose data (`fastforks._core.amd_runtime`, which comes too late
here). It changes nothing on other GPUs and systems.
"""

import os
import sys

if sys.platform == "win32":
    os.environ.setdefault("PAL_DISABLE_SDMA", "1")
