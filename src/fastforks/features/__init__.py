"""Backbone features: `load(model_id)` returns a callable `FeaturesModel` producing a `FeaturesResult`.

```python
from fastforks import features

model = features.load("dinov2-vitl14", mode="kernels")
r = model("photo.jpg", size=518, layers=(-1, 12))
r.last_hidden_state  # [N, C]: cls (+ registers) + patch tokens, as Hugging Face's `last_hidden_state`
r.pooler_output  # [C]
r.feature_map()  # [C, h, w] patch grid
r.hidden_states[12]  # [N, C] output of block 12 (HF indexing; unselected entries are None)
```

`features.anomaly.fit(good_images)` builds a training-free anomaly inspector from a few normal images (patch-feature
memory bank, PatchCore style): `bank.score(image)` gives a heat map and an image score.
"""

from fastforks.features import anomaly
from fastforks.features._api import (
    FeaturesModel,
    FeaturesResult,
    list_models,
    load,
    model_card,
)

__all__ = [
    "FeaturesModel",
    "FeaturesResult",
    "anomaly",
    "list_models",
    "load",
    "model_card",
]
