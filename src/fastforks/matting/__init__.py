"""Matting / background removal: `load(model_id)` returns a callable `MattingModel` producing a `MattingResult`.

```python
from fastforks import matting

model = matting.load("birefnet", mode="kernels")
result = model("photo.jpg")
result.alpha  # [H, W] float32 foreground alpha in [0, 1]
```
"""

from fastforks.matting._api import (
    MattingModel,
    MattingResult,
    VideoMattingResult,
    list_models,
    load,
    model_card,
)

__all__ = [
    "MattingModel",
    "MattingResult",
    "VideoMattingResult",
    "list_models",
    "load",
    "model_card",
]
