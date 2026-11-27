"""Single-image camera calibration: `load(model_id)` returns a callable `CalibrationModel` (a `CalibrationResult`).

```python
from fastforks import calibration

model = calibration.load("geocalib-pinhole", mode="kernels")
cam = model("photo.jpg")
cam.intrinsics  # [3, 3] float32 pinhole matrix in pixels of the image
cam.roll, cam.pitch, cam.vfov  # radians; cam.gravity: unit vector in the camera frame
```

Checkerboard / ChArUco calibration (no model; corners on the GPU, Zhang + Levenberg-Marquardt), see `calibration.board`:

```python
cal = calibration.calibrate_board("photos/", board=(9, 6), square=0.025)  # inner corners, metres
cal.camera, cal.rms; cal.save("camera.yaml")  # OpenCV FileStorage, "ros" or "kalibr"
rig = calibration.calibrate_rig(["left/", "right/"], board=(9, 6), square=0.025)
rig.stereo()  # stereo.geometry.StereoRig; rig.save("stereo.yaml")
charuco = calibration.Charuco((11, 8), square=0.03, marker=0.022, dictionary="5x5_100")
cal = calibration.calibrate_board("photos/", charuco)  # partial views count
```

Hand-eye calibration (AX = XB) from robot poses and board poses, eye in hand or eye to hand, see `calibration.hand_eye`:

```python
he = calibration.hand_eye(gripper_to_base, board_to_camera, mode="eye_in_hand")  # [N, 4, 4] each
he.matrix  # camera -> gripper; with object_points / image_points / intrinsics the corners are fitted directly
```
"""

from fastforks._core.arguments import renamed_attributes
from fastforks._core.shared_types import OLD_TASK_NAMES
from fastforks.calibration._api import (
    CalibrationModel,
    CalibrationResult,
    list_models,
    load,
    model_card,
)
from fastforks.calibration._charuco import Charuco
from fastforks.calibration._hand_eye import HandEye, hand_eye
from fastforks.calibration.board import (
    BoardCalibration,
    RigCalibration,
    calibrate_board,
    calibrate_rig,
    find_board,
)

__all__ = [
    "BoardCalibration",
    "CalibrationModel",
    "CalibrationResult",
    "Charuco",
    "HandEye",
    "RigCalibration",
    "calibrate_board",
    "calibrate_rig",
    "find_board",
    "hand_eye",
    "list_models",
    "load",
    "model_card",
]

__getattr__ = renamed_attributes(__name__, OLD_TASK_NAMES)  # the shared types: `fastforks.<Name>`
