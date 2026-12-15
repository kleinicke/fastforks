"""Promptable segmentation (SAM-style): `load(model_id)` returns a `PromptableSegmentationModel`.

```python
from fastforks import promptable_segmentation as ps

model = ps.load("sam-vit-h", mode="kernels")
emb = model.get_image_embeddings("street.jpg")  # once per image (the expensive part)
r = model(emb, input_points=[[500, 375]], input_labels=[1])  # cheap per prompt
r.masks  # [3, H, W] bool candidates (multimask_output=True), r.iou_scores [3] ranks them
r = model(emb, input_boxes=[[425, 600, 700, 875], [1375, 550, 1650, 800]], multimask_output=False)
r.masks  # [2, 1, H, W]: one mask per box
embs = model.get_image_embeddings(batch)  # BHWC / BCHW: one object, embs[i] per image
```

SAM 3 segments every instance of a concept: a text prompt and / or exemplar boxes (1 positive, 0 negative);
`load` returns a `ConceptSegmentationModel` for it (`ConceptModelId`), whose calls give `ConceptSegmentationResult`:

```python
model = ps.load("sam3", mode="kernels")
r = model("kitchen.jpg", text="mug")  # ConceptSegmentationResult: r.boxes [N, 4] px, r.scores [N], r.masks [N, H, W]
r = model("kitchen.jpg", input_boxes=[[40, 60, 120, 150]])  # every object like the one in the box
r = model("kitchen.jpg", text="mug", input_boxes=[[40, 60, 120, 150], [300, 80, 380, 170]], input_boxes_labels=[1, 0])
```

SAM 3.1 can track a text concept throughout a clip, including instances that enter after the first frame.
Each frame contains stable object IDs, scores, normalized XYWH boxes and boolean masks at the original resolution.

```python
model = ps.load("sam3.1", mode="kernels")
tracks = model.concept_video(frames, text="mug", max_objects=16)
for frame in tracks:
    for object_id, mask in zip(frame.ids, frame.masks, strict=True):
        process_mask(object_id, mask)
```

INSID3 segments in a target image what reference masks mark in reference images (`InContextModelId`,
`InContextSegmentationModel`, `InContextSegmentationResult`):

```python
model = ps.load("insid3-vitl16", mode="kernels")
r = model("target.jpg", reference_images=["cat.jpg"], reference_masks=[cat_mask])  # r.masks [H, W] bool
```

SAM 2 also tracks objects through a video (`video`; prompts on the first frame, `VideoSegmentationResult`):

```python
model = ps.load("sam2.1-hiera-tiny", mode="kernels")
r = model.video(frames, input_points=[[[210, 350]], [[600, 300]]], input_labels=[[1], [1]])  # two objects
r.masks  # [T, 2, H, W] bool; or input_boxes=[[x0, y0, x1, y1]], input_masks=frame0_mask ([H, W])
```

`segment_instances(frames, "person, dog")` segments every instance of the named classes through a video with stable
ids (a detector, ByteTrack, SAM 2 per frame; `VideoInstances`).

`model.module()` (portable) is the image encoder only (image -> `image_embeddings`; SAM 3: `fpn0` .. `fpn2`), not the
prompt side.
"""

from fastforks._core.arguments import renamed_attributes
from fastforks._core.shared_types import OLD_TASK_NAMES
from fastforks.promptable_segmentation._api import (
    ConceptModelId,
    ConceptSegmentationModel,
    ConceptSegmentationResult,
    ConceptVideoFrame,
    ImageEmbeddings,
    InContextModelId,
    InContextSegmentationModel,
    InContextSegmentationResult,
    PromptableSegmentationModel,
    PromptableSegmentationResult,
    PromptLike,
    VideoEmbeddings,
    VideoSegmentationResult,
    list_models,
    load,
    model_card,
)
from fastforks.promptable_segmentation.video_instances import VideoInstances, segment_instances

__all__ = [
    "ConceptModelId",
    "ConceptSegmentationModel",
    "ConceptSegmentationResult",
    "ConceptVideoFrame",
    "ImageEmbeddings",
    "InContextModelId",
    "InContextSegmentationModel",
    "InContextSegmentationResult",
    "PromptLike",
    "PromptableSegmentationModel",
    "PromptableSegmentationResult",
    "VideoEmbeddings",
    "VideoInstances",
    "VideoSegmentationResult",
    "list_models",
    "load",
    "model_card",
    "segment_instances",
]

__getattr__ = renamed_attributes(__name__, OLD_TASK_NAMES)  # the shared types: `fastforks.<Name>`
