"""2D human pose estimation: `load(model_id)` returns a callable `PoseModel` producing a `PoseResult` per image.

```python
from fastforks import detection, pose

people = detection.load("rtdetrv2-s-coco")("street.jpg")
people = people[people.labels == 0]  # the "person" class of coco-80
model = pose.load("vitpose-plus-base", mode="kernels")
result = model("street.jpg", boxes=people.boxes)
result.keypoints, result.keypoint_scores  # [P, 17, 2] input pixels, [P, 17]
result.keypoint_names, result.skeleton  # COCO names and the limbs (pairs of keypoint indices)
```

Top-down models (ViTPose) estimate one person per box: pass the boxes from a detector (or ground truth). A batch
(BHWC numpy / BCHW torch) takes a list of box arrays, one per image, and gives a list of results. RTMPose, DWPose,
RTMW, ViTPose and HRNet run the people of a batch (up to 32 boxes per call) through one network call: 8 frames with
one person each, 640x480, RTX 5060 Ti under Windows, rtmpose-m 9.9 -> 3.2 ms per frame portable and 1.6 -> 0.6 kernels;
hrnet-w32 31.1 -> 5.9 portable. A person's keypoints can differ from a call with fewer people in it by the network's
float16 batch-size differences (as with several people in one image).

`track_poses(frames)` tracks the people of a video (detector, ByteTrack, top-down pose, One-Euro smoothing) and
writes OpenPose JSON (`PoseVideo.save_openpose`); `anonymize(images)` blurs or pixelates faces (RetinaFace / YuNet,
optionally whole people), tracked through a video with `video=True`; `align_faces(image, keypoints)` cuts out the
aligned faces for face recognition (`retrieval`, LVFace).

`mediapipe-hand-landmarker` finds the hands itself and also returns each hand's 3D shape in metres and whether it is a
right hand (`HandPoseResult`). `mediapipe-face-landmarker` finds the faces and returns 478 landmarks with their relative
depth and, loaded with `blendshapes=True`, 52 expression scores (`FaceMeshResult`).

The 3D body models (experimental) take person boxes too. `sam-3d-body-dinov3-h` and `gem-x-body` return a body mesh,
joints and the body model's parameters; `nlf-l` returns the 24 SMPL joints in 2D and in metres with the expected error
of each (non-commercial weights: set `FASTFORKS_NONCOMMERCIAL=1`). They run the people of a batch of images or video
frames together too: 8 images with one person each, RTX 5060 Ti, `sam-3d-body-dinov3-h` 822 -> 660 ms, `gem-x-body`
162 -> 65 ms, `nlf-l` 48 -> 24 ms; `sam-3d-body-dinov3-h` takes 0.4 GB more memory for it.
"""

from fastforks.pose._api import (
    FaceMeshResult,
    HandPoseResult,
    MHRPoseResult,
    Pose3DResult,
    PoseMeshResult,
    PoseModel,
    PoseResult,
    SOMAPoseResult,
    UncertainPose3DResult,
    list_models,
    load,
    model_card,
)
from fastforks.pose.anonymize import Anonymized, anonymize
from fastforks.pose.faces import align_faces
from fastforks.pose.video import PoseVideo, openpose_people, track_poses

__all__ = [
    "Anonymized",
    "FaceMeshResult",
    "HandPoseResult",
    "MHRPoseResult",
    "Pose3DResult",
    "PoseMeshResult",
    "PoseModel",
    "PoseResult",
    "PoseVideo",
    "SOMAPoseResult",
    "UncertainPose3DResult",
    "align_faces",
    "anonymize",
    "list_models",
    "load",
    "model_card",
    "openpose_people",
    "track_poses",
]
