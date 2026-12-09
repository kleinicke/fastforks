"""SAM 3D Body's sizes, constants and parameter layouts: no torch (the torch and the MLX code import them)."""

from __future__ import annotations

# the networks
DIM = 1024  # fixed: SAM 3D Body decoder width
CONTEXT = 1280  # fixed: DINOv3 ViT-H+ feature width
DEPTH = 6  # fixed: decoder layers
HEADS = 8  # fixed: decoder attention heads
HEAD_DIM = 64  # fixed: decoder attention head width
KEYPOINTS = 70  # fixed: MHR70 keypoint set, the first of the keypoint mapping's 308 points
POSE = 519  # fixed: pose parameters (6 global rotation, 260 body, 45 shape, 28 scale, 108 hand, 72 face)
CAMERA = 3  # fixed: weak-perspective camera (scale, x, y)
CONDITION = 3  # fixed: CLIFF condition (centre x, centre y, size of the box, over the focal length)
GRID = 32  # fixed: feature grid of the 512 px crop
RAY_BANDS = 16  # fixed: Fourier bands of the ray encoding
RAY_MAX_FREQUENCY = 32.0  # fixed: highest ray frequency (reference max_resolution / 2)
PELVIS = (9, 10)  # fixed: MHR70 hips
NOT_A_POINT, INVALID = -1, -2  # fixed: prompt labels (reference)
BEHIND = 1e-5  # fixed: smallest depth of a keypoint in front of the camera (reference)
CROP_EDGE = 0.5  # fixed: crop coordinates run from -0.5 to 0.5
POSE_TOKEN, PREVIOUS, PROMPTS = 0, 1, 2  # fixed: token slots

# the rig
BODY_CONT = 260  # fixed: MHR continuous body pose
HAND_CONT = 54  # fixed: MHR hand PCA components per hand
SHAPE, SCALE, FACE = 45, 28, 72  # fixed: MHR parameter counts
RIGHT_HAND = slice(21, 42)  # fixed: MHR70 keypoints of the right hand, its wrist (41) last
WRIST_LIMITS = ((-2.2, 1.0), (-2.2, 1.5), (-1.2, 1.5))  # fixed: x, z, y radians (reference)

# fixed: MHR's layout of the 133 body pose parameters and of their continuous form
TRIPLES = (
    (0, 2, 4), (6, 8, 10), (12, 13, 14), (15, 16, 17), (18, 19, 20), (21, 22, 23), (24, 25, 26), (27, 28, 29),
    (34, 35, 36), (37, 38, 39), (44, 45, 46), (53, 54, 55), (64, 65, 66), (85, 69, 73), (86, 70, 79), (87, 71, 82),
    (88, 72, 76), (91, 92, 93), (112, 96, 100), (113, 97, 106), (114, 98, 109), (115, 99, 103), (130, 131, 132),
)  # fmt: skip
SINGLES = (
    1, 3, 5, 7, 9, 11, 30, 31, 32, 33, 40, 41, 42, 43, 47, 48, 49, 50, 51, 52, 56, 57, 58, 59, 60, 61, 62, 63, 67, 68,
    74, 75, 77, 78, 80, 81, 83, 84, 89, 90, 94, 95, 101, 102, 104, 105, 107, 108, 110, 111, 116, 117, 118, 119, 120,
    121, 122, 123,
)  # fmt: skip
TRANSLATIONS = (124, 125, 126, 127, 128, 129)
HAND_DOFS = (3, 1, 1, 3, 1, 1, 3, 1, 1, 3, 1, 1, 2, 3, 1, 1)  # fixed: MHR hand joints in parameter order
BODY_HAND = slice(62, 116)  # fixed: MHR hand entries of the body pose (the hand PCA drives them)
JAW = slice(130, 133)
AXES = 3  # fixed: joints with three degrees of freedom are 6D in the continuous form
SINGULAR = 1e-6  # fixed: reference (gimbal lock threshold)


def _hand_layout() -> tuple[list[int], list[int], list[int], list[int]]:
    """(continuous indices of the 6D joints, their parameters, continuous indices of the pairs, their parameters)."""
    six, three, pairs, one = [], [], [], []
    cont = param = 0
    for k in HAND_DOFS:
        if k == AXES:
            six += range(cont, cont + 6)
            three += range(param, param + 3)
        else:
            pairs += range(cont, cont + 2 * k)
            one += range(param, param + k)
        cont += 2 * k
        param += k
    return six, three, pairs, one


HAND_SIX, HAND_THREE, HAND_PAIRS, HAND_ONE = _hand_layout()


# the body model
JOINT_PARAMS = 7  # fixed: MHR (translation 3, rotation 3, log2 scale 1)
ROOT_JOINTS = 2  # fixed: MHR (the first two joints drive no pose correctives)


def levels(parents: list[int]) -> list[tuple[list[int], list[int]]]:
    """(joints, their parents) per tree depth below the roots, shallowest first."""
    depth = [0] * len(parents)
    for j in range(len(parents)):
        p = parents[j]
        while p >= 0:
            depth[j] += 1
            p = parents[p]
    return [
        ([j for j in range(len(parents)) if depth[j] == d], [parents[j] for j in range(len(parents)) if depth[j] == d])
        for d in range(1, max(depth) + 1)
    ]


# the pipeline
SIZE = 512  # fixed: the crops the network was trained on
BODY_PADDING, HAND_PADDING = 1.25, 0.9  # fixed: crop side per box side (reference)
ASPECT = 0.75  # fixed: boxes are widened to this width / height before they are squared (reference)
MIN_SIDE = 1.0  # fixed: pixels; an empty box would give an infinite crop scale (the reference gives NaN)
HAND_FACTOR = 10.0  # fixed: camera scale factor of the hand branch (model_config.yaml)
WRIST_ANGLE = 1.4  # fixed: largest wrist rotation between body and hand decoder, radians (reference)
HAND_PIXELS = 64.0  # fixed: smallest hand crop, image pixels (reference)
WRIST_DISTANCE = 0.25  # fixed: largest wrist distance between body and hand decoder, per crop size (reference)
CHUNK = 8  # fixed: people per backbone call (memory bound)
ELBOWS = (7, 8)  # fixed: MHR70 left, right elbow
RIGHT_WRIST, LEFT_WRIST = 41, 62  # fixed: MHR70
LOWARMS, TWISTS = (76, 40), (77, 41)  # fixed: MHR joints left, right: forearm, wrist twist
HAND_WRISTS = (78, 42)  # fixed: MHR wrist joints left, right
WRIST_PARAMS = (41, 43, 42, 31, 33, 32)  # fixed: body pose entries of the left, right wrist (x, z, y)
RIGHT_SCALE, LEFT_SCALE, SHARED_SCALE, HAND_SHAPE = 8, 9, 18, 40  # fixed: MHR scale / shape components


def mesh_shapes(vertices: int, joints: int) -> dict[str, tuple[int, ...]]:
    """Per-person shape of every mesh output (`MeshRunner.extra_shapes`) of a body model of this size."""
    return {
        "keypoints_3d": (KEYPOINTS, 3),
        "vertices": (vertices, 3),
        "translation": (3,),
        "focal": (),
        "global_rot": (3,),
        "body_pose": (133,),
        "hand_pose": (2 * HAND_CONT,),
        "scale_params": (SCALE,),
        "shape_params": (SHAPE,),
        "expression_params": (FACE,),
        "model_params": (204,),
        "joint_coords": (joints, 3),
        "joint_rotations": (joints, 3, 3),
        "hand_boxes": (2, 4),
        "hands_used": (2,),
    }
