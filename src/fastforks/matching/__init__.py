"""Matching: `load(model_id)` returns a callable `MatchingModel` giving a `MatchingResult` or `SparseMatchingResult`.

Dense models give a warp of every pixel, keypoint matchers (LightGlue) a `SparseMatchingResult`.

```python
from fastforks import matching

model = matching.load("romav2")
result = model("view_a.jpg", "view_b.jpg")  # the two images may differ in size
result.warp  # [2, H1, W1] float32: (x, y) in pixels of the second image for every pixel of the first
result.certainty  # [H1, W1] float32 in [0, 1]: how likely the pixel is visible in the second image

points1, points2 = result.matches(5000)  # [N, 2] pixel keypoints in each image, sampled where certain
pose = matching.estimate_pose(points1, points2, K1, K2)  # relative pose on the GPU: RANSAC on the essential matrix
pose.R, pose.t, pose.inliers  # camera 1 -> camera 2, unit translation, [N] inlier mask
fund = matching.estimate_fundamental(points1, points2)  # unknown intrinsics: 7-point RANSAC, fund.F, fund.inliers
pose = matching.estimate_absolute_pose(points2d, points3d, K)  # 2D-3D matches: P3P RANSAC, x_cam = R X + t
h = matching.estimate_homography(points1, points2)  # planar scene or pure rotation: h.H (x2 ~ H x1), h.inliers

sparse = matching.load("aliked-lightglue")("view_a.jpg", "view_b.jpg")
sparse.keypoints1, sparse.keypoints2  # [N, 2], [M, 2] detected keypoints (x, y) in pixels of each image
sparse.pairs, sparse.scores  # [K, 2] int64 index pairs (as COLMAP / pycolmap take them), [K] confidence
points1, points2 = sparse.matches()  # the matched points, for estimate_pose
```

Geometric verification for structure from motion, in one call on the result of any matcher (nothing is computed
before it is called), and many pairs of an image set:

```python
v = result.verify()  # sampled matches + RANSAC; verify(K1, K2) estimates the relative pose instead
v.points1, v.points2, v.scores  # [N, 2], [N, 2] pixels of the two input images, [N] confidence
v.inliers, v.geometry.F  # [N] bool inlier mask, the fundamental matrix (geometry.R, .t with intrinsics)

verified = {}
for (i, j), result in zip(pairs, model.match_pairs(paths, pairs)):  # pairs: (i, j) indices into paths
    v = result.verify()
    verified[i, j] = v.points1[v.inliers], v.points2[v.inliers], v.geometry.F  # keep these, drop the result
```

Keep only what the pipeline needs (points, mask, geometry) and let the dense result go: it holds the warp and the
certainty of every pixel on the GPU (about 144 MB for a 3000x4000 image), `v` holds neither them nor the model.

`match_pairs` computes each image's own part once (RoMa v2: its DINOv3 descriptor) and gives the same results as
single calls; for a stream of frames without a known pair list, RoMa v2 has the option `keep_descriptors=N`.

`estimate_pose` is batched (`[P, N, 2]` points, `[P, 3, 3]` intrinsics: all pairs in one call) and has a `portable`
(plain PyTorch), a `kernels` (CUDA) and an `mlx` (Metal kernels on Apple silicon, no torch needed) backend;
`mode="auto"` picks the CUDA kernels for CUDA inputs, MLX on Apple silicon otherwise (logged; `FASTFORKS_MLX=0` keeps
it on PyTorch). `estimate_fundamental` and `estimate_absolute_pose` take the same modes.
`estimate_homography` is the same batched RANSAC for planar transforms (plain PyTorch on any device): a homography
(planar scene, or a camera that only rotates), an affine map or a similarity (rotation, scale and shift).

`stitch` turns photos taken from one standpoint into a panorama (matches, homographies, bundle adjustment of the
rotations and focal lengths, exposure gains, multi-band blending): `matching.stitch(paths).image`. `mosaic` does
the same for photos of a flat scene taken from different places (wall, whiteboard, map, flat ground from above).

`localize` finds the pose of a new photo in a COLMAP model (`read_colmap_model`, pure Python: no pycolmap):
retrieval of similar registered images, matching, 2D-3D matches through their triangulated keypoints, P3P RANSAC.
`visual_odometry` tracks the camera of an RGB-D sequence (matcher, depth lookup, P3P RANSAC over keyframes):
`matching.visual_odometry(model, rgb_frames, depth_frames, K).poses`.

`bundle_adjust` refines cameras (pose, focal length, k1, k2) and 3D points on the GPU (Levenberg-Marquardt, Schur
complement; `read_bal` reads Bundle Adjustment in the Large files): `matching.bundle_adjust(cams, pts, ci, pi, pixels)`.
`detect_changes` aligns two photos of the same place and marks what differs (mask + boxes).
"""

from fastforks._core.arguments import renamed_attributes
from fastforks._core.shared_types import OLD_TASK_NAMES
from fastforks.matching._api import (
    MatchingModel,
    MatchingResult,
    SparseMatchingResult,
    VerifiedMatches,
    list_models,
    load,
    model_card,
)
from fastforks.matching.absolute_pose import AbsolutePose, estimate_absolute_pose
from fastforks.matching.bundle_adjust import BundleAdjustment, bundle_adjust, read_bal, reprojection_errors
from fastforks.matching.changes import Changes, detect_changes
from fastforks.matching.colmap import ColmapImage, ColmapModel, read_colmap_model
from fastforks.matching.homography import Homography, estimate_homography
from fastforks.matching.localize import Localization, Localizer, localize
from fastforks.matching.mosaic import Mosaic, mosaic
from fastforks.matching.odometry import Trajectory, visual_odometry
from fastforks.matching.relative_pose import FundamentalMatrix, RelativePose, estimate_fundamental, estimate_pose
from fastforks.matching.stitch import Panorama, stitch

__all__ = [
    "AbsolutePose",
    "BundleAdjustment",
    "Changes",
    "ColmapImage",
    "ColmapModel",
    "FundamentalMatrix",
    "Homography",
    "Localization",
    "Localizer",
    "MatchingModel",
    "MatchingResult",
    "Mosaic",
    "Panorama",
    "RelativePose",
    "SparseMatchingResult",
    "Trajectory",
    "VerifiedMatches",
    "bundle_adjust",
    "detect_changes",
    "estimate_absolute_pose",
    "estimate_fundamental",
    "estimate_homography",
    "estimate_pose",
    "list_models",
    "load",
    "localize",
    "model_card",
    "mosaic",
    "read_bal",
    "read_colmap_model",
    "reprojection_errors",
    "stitch",
    "visual_odometry",
]

__getattr__ = renamed_attributes(__name__, OLD_TASK_NAMES)  # the shared types: `fastforks.<Name>`
