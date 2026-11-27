"""Stereo geometry: camera models, calibration files, rectification, depth and point clouds.

Runtime dependencies are numpy and torch only. Typical use::

    from fastforks.stereo import geometry as g

    rig = g.read_calib("calib_cam_to_cam.txt", "kitti-unrectified")  # or build g.StereoRig(left, right, R, T)
    g.write_calib("stereo.yaml", rig)  # OpenCV K1 D1 K2 D2 R T; also "ros" / "kalibr" (calibration.calibrate_rig)
    rect = g.rectify(rig)  # rotations, rectified intrinsics; maps are built on first use and reused
    left_r, right_r = rect.remap(left, right)
    disparity = ...  # any fastforks stereo model on (left_r, right_r)
    cloud = rect.point_cloud(disparity, colors=left_r, frame="camera")

Already rectified data (KITTI `P_rect`, Middlebury, ETH3D) reads as a `RectifiedRig` with the same `depth` and
`point_cloud` methods and needs no remapping.

Fits on points and depth maps (plain PyTorch, any device)::

    sim = g.umeyama(points_a, points_b)  # Sim(3): points_b ~ sim.scale * sim.R @ a + sim.t; sim.apply(points_a)
    fit = g.fit_scale_shift(depth_rel, depth_metric, mask=valid)  # robust: metric ~ fit.scale * rel + fit.shift
    plane = g.fit_plane(cloud, threshold=0.01)  # RANSAC + PCA: plane.normal, plane.offset, plane.inliers
    box = g.oriented_box(cloud, mask=object_mask, up=plane.normal)  # box.center, .axes, .size, .corners()
    X = g.triangulate(tracks, projections)  # DLT: [V, N, 2] pixels, [V, 3, 4] cameras K [R | t] -> [N, 3]

Point-cloud registration (FPFH + spatial-compatibility consensus + point-to-plane ICP, GPU or CPU)::

    xyz_a, rgb_a = g.read_ply("scan_a.ply")
    reg = g.register(xyz_a, xyz_b)  # global, any start pose: xyz_b ~ reg.R @ a + reg.t; reg.matrix, reg.apply(xyz_a)
    reg = g.icp(xyz_a, xyz_b, threshold=0.05, init=reg.matrix)  # local refinement from a rough pose

Each cloud's origin should be its sensor position (as for a depth-map cloud): normals are oriented towards it.

Uncalibrated pairs (no intrinsics, used by `stereo.from_photos`)::

    H1, H2, size, mirrored = g.rectify_uncalibrated(F, inliers1, inliers2, (h, w))  # Hartley's method
    left, right = g.warp_homography(img1, H1, size), g.warp_homography(img2, H2, size)
"""

from fastforks.stereo.geometry.calib import read_calib
from fastforks.stereo.geometry.calib_write import write_calib
from fastforks.stereo.geometry.cameras import (
    EUCM,
    FOV,
    KB4,
    UCM,
    Camera,
    DoubleSphere,
    E57Cylindrical,
    E57Pinhole,
    E57Spherical,
    Fisheye624,
    Pinhole,
    PinholeOpenCV,
    ThinPrismFisheye,
    camera,
)
from fastforks.stereo.geometry.fit import (
    OrientedBox,
    Plane,
    ScaleShift,
    Sim3,
    fit_plane,
    fit_scale_shift,
    oriented_box,
    triangulate,
    umeyama,
)
from fastforks.stereo.geometry.homography import rectify_uncalibrated, warp_homography
from fastforks.stereo.geometry.mesh import Mesh, marching_cubes
from fastforks.stereo.geometry.ply import read_ply, write_las, write_ply
from fastforks.stereo.geometry.rectify import Rectification, rectify
from fastforks.stereo.geometry.register import Registration, icp, register
from fastforks.stereo.geometry.rig import PointCloud, RectifiedRig, StereoRig

__all__ = [
    "EUCM",
    "FOV",
    "KB4",
    "UCM",
    "Camera",
    "DoubleSphere",
    "E57Cylindrical",
    "E57Pinhole",
    "E57Spherical",
    "Fisheye624",
    "Mesh",
    "OrientedBox",
    "Pinhole",
    "PinholeOpenCV",
    "Plane",
    "PointCloud",
    "Rectification",
    "RectifiedRig",
    "Registration",
    "ScaleShift",
    "Sim3",
    "StereoRig",
    "ThinPrismFisheye",
    "camera",
    "fit_plane",
    "fit_scale_shift",
    "icp",
    "marching_cubes",
    "oriented_box",
    "read_calib",
    "read_ply",
    "rectify",
    "rectify_uncalibrated",
    "register",
    "triangulate",
    "umeyama",
    "warp_homography",
    "write_calib",
    "write_las",
    "write_ply",
]
