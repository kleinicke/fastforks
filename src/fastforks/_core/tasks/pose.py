"""2D human pose estimation (`fastforks.pose`): keypoints of every person, in input pixels.

Top-down models take one box per person (from a detector, or ground truth) and return the keypoints inside it; the
keypoint names come from the card's label set (`[output] label_set`, e.g. `coco-keypoints-17`). 3D models add a 3D
position per keypoint, body mesh recovery models also a 3D mesh and its body-model parameters per person.
"""

from fastforks._core.tasks._base import LABELS, VALUE_KEYS, TaskSpec

SPEC = TaskSpec(
    standard=(
        "keypoints",
        "keypoint_scores",
        "boxes",
        "scores",
        # body mesh recovery
        "keypoints_3d",
        "vertices",
        "translation",
        "focal",
        "global_rot",
        "body_pose",
        "hand_pose",
        "scale_params",
        "shape_params",
        "expression_params",
        "model_params",
        "joint_coords",
        "joint_rotations",
        "local_rotations",
        "hand_boxes",
        "hands_used",
        # MediaPipe hands
        "right_hand",
        # MediaPipe faces
        "keypoint_depths",
        "blendshapes",
        # NLF
        "keypoint_uncertainties",
    ),
    bool_outputs=frozenset({"hands_used"}),
    extras=False,
    required=frozenset({"keypoints"}),
    output_keys=LABELS,
    io_keys=VALUE_KEYS,
    order=55,
    inputs=("image",),  # module(): person crops RGB in [0, 1] at the network size -> heatmaps
    export_size=(256, 192),  # the crop size of the top-down models
)
