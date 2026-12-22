"""Semantic segmentation: `load(model_id)` returns a callable `SegmentationModel` producing a `SegmentationResult`.

```python
from fastforks import segmentation

model = segmentation.load("segformer-b0-ade20k", mode="kernels")
result = model("street.jpg")
result.labels  # [H, W] int64 class indices; result.class_names[i] names class i
```
"""

from fastforks.segmentation._api import (
    SegmentationModel,
    SegmentationResult,
    list_models,
    load,
    model_card,
)

__all__ = [
    "SegmentationModel",
    "SegmentationResult",
    "list_models",
    "load",
    "model_card",
]
