"""Image restoration (super-resolution): `load(model_id)` returns a callable `RestorationModel`.

```python
from fastforks import restoration

model = restoration.load("realesrgan-x4plus", mode="kernels")
result = model("photo.png")  # tile=512 for large images
result.image  # [3, 4H, 4W] float32 RGB in [0, 1]

model = restoration.load("4x-UltraSharp.pth")  # a checkpoint file of a supported architecture (spandrel formats)
restoration.remove_objects("clip/frames", text="person").frames  # video object removal (flow + LaMa)
```

Classical multi-photo merges (matching or flow models only for the alignment):
`merge_exposures` (bracketed exposures -> exposure fusion or an HDR radiance map), `focus_stack` (focus brackets ->
all-in-focus + depth from focus), `merge_burst` (noisy burst -> one clean photo) and `clean_plate` (photos with
people passing -> the empty background and the movers).
"""

from fastforks._core.arguments import renamed_attributes
from fastforks._core.shared_types import OLD_TASK_NAMES
from fastforks.restoration._api import (
    RestorationModel,
    RestorationResult,
    list_models,
    load,
    model_card,
)
from fastforks.restoration.burst import MergedBurst, merge_burst
from fastforks.restoration.exposure import MergedExposures, merge_exposures
from fastforks.restoration.focus import FocusStack, focus_stack
from fastforks.restoration.plate import CleanPlate, clean_plate
from fastforks.restoration.remove import RemovedVideo, remove_objects

__all__ = [
    "CleanPlate",
    "FocusStack",
    "MergedBurst",
    "MergedExposures",
    "RemovedVideo",
    "RestorationModel",
    "RestorationResult",
    "clean_plate",
    "focus_stack",
    "list_models",
    "load",
    "merge_burst",
    "merge_exposures",
    "model_card",
    "remove_objects",
]

__getattr__ = renamed_attributes(__name__, OLD_TASK_NAMES)  # the shared types: `fastforks.<Name>`
