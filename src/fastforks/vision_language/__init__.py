"""Prompt-driven image captioning, recognition, grounding and segmentation.

```python
from fastforks import vision_language

model = vision_language.load("florence-2-base")
image = model.encode_image("photo.jpg")
print(model(image).parsed["<CAPTION>"])
print(model(image, prompt="<OPEN_VOCABULARY_DETECTION>red car").parsed)
```
"""

from fastforks.vision_language._api import (
    EncodedImage,
    VisionLanguageModel,
    VisionLanguageResult,
    list_models,
    load,
    model_card,
)

__all__ = [
    "EncodedImage",
    "VisionLanguageModel",
    "VisionLanguageResult",
    "list_models",
    "load",
    "model_card",
]
