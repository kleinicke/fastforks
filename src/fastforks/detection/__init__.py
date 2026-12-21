"""Object detection: `load(model_id)` returns a callable `DetectionModel` producing a `DetectionResult` per image.

```python
from fastforks import detection

model = detection.load("mask-rcnn-r50-fpn-3x-coco", mode="kernels")
result = model("street.jpg", score_threshold=0.5)  # default 0.05: up to 100 boxes, most of them spurious
for d in result.to_list():  # best first
    print(d["class_name"], d["score"], d["box"])  # d["mask"]: [H, W] bool (mask models)
```

A batch (BHWC numpy / BCHW torch) gives a list with one result per image. RT-DETRv2, D-FINE, LW-DETR, RF-DETR (box
models), YOLOX and RTMDet run it as one network call (portable at 640x480, batch 8, RTX 5060 Ti under Windows: 3.3-8x
less time per image; kernels 1.4-1.7x); the results match per-image calls within the compute dtype's precision. The
result fields are the keys of the Hugging Face transformers `post_process_object_detection` dicts (`scores`, `labels`,
`boxes`, + `masks`). Detectors need torchvision's NMS / ROIAlign operators: `pip install 'fastforks-core[torchvision]'`.

For aerial imagery, use overlapping tiles so the detector sees individual crowns at the survey scale.
Box detectors return one result in full-image coordinates after class-wise duplicate removal.

```python
trees = detection.load("deepforest-tree", mode="portable")
crowns = trees.detect_tiled("survey.png", tile_size=400, overlap=0.05, iou_threshold=0.15)
```

Multi-object tracking by detection (ByteTrack, on any detector; CPU):

```python
detector = detection.load("dfine-x-coco", score_threshold=0.1)  # ByteTrack also uses low-score boxes
per_frame = detection.track_objects(video, detector, classes=["person"])  # one ObjectTracks per frame
per_frame[10].ids, per_frame[10].boxes  # [K] int64 track ids, [K, 4] (x0, y0, x1, y1) pixels

tracker = detection.ByteTracker(frame_rate=30)  # online: one update per frame
tracks = tracker.update(detector(frame))  # a DetectionResult, or [N, 5] (x0, y0, x1, y1, score)
```
"""

from fastforks._core.arguments import renamed_attributes
from fastforks._core.shared_types import OLD_TASK_NAMES
from fastforks.detection._api import (
    DetectionModel,
    DetectionResult,
    list_models,
    load,
    model_card,
)
from fastforks.detection._tracks import ByteTracker, ObjectTracks, track_objects

__all__ = [
    "ByteTracker",
    "DetectionModel",
    "DetectionResult",
    "ObjectTracks",
    "list_models",
    "load",
    "model_card",
    "track_objects",
]

__getattr__ = renamed_attributes(__name__, OLD_TASK_NAMES)  # the shared types: `fastforks.<Name>`
