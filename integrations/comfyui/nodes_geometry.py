"""Nodes of the geometry tasks: image matching, multi-view reconstruction, depth completion, cloud registration."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch

import fastforks
from fastforks import calibration, matching
from fastforks.stereo import geometry

from . import convert
from .nodes import (
    _PREVIEW_TIP,
    _RAW_TIP,
    BATCH,
    _inputs,
    _mm,
    _Node,
    _out_device,
    at,
    common,
    each,
    each_result,
    load,
    model_id,
    node_errors,
)


def _folder(kind: str) -> str:
    """ComfyUI's output (`kind` "output") or input folder."""
    import folder_paths  # noqa: PLC0415 - ComfyUI only

    return str(folder_paths.get_output_directory() if kind == "output" else folder_paths.get_input_directory())


def _planar(
    p1: torch.Tensor, p2: torch.Tensor, frame: torch.Tensor, focal: float
) -> tuple[dict[str, Any], dict[str, Any] | None]:
    """The homography and (with a focal length) the relative pose of one pair of matches; failures give ok False."""
    from fastforks.matching import estimate_homography, estimate_pose  # noqa: PLC0415 - the node's only use

    try:
        h = estimate_homography(p1, p2)
        homography = {"H": h.H, "inliers": int(h.inliers.sum()), "ok": bool(h.ok)}
    except fastforks.FastforksError as e:
        homography = {"H": None, "inliers": 0, "ok": False, "error": str(e)}
    if focal <= 0:
        return homography, None
    height, width = int(frame.shape[-2]), int(frame.shape[-1])
    k = p1.new_tensor([[focal, 0, width / 2], [0, focal, height / 2], [0, 0, 1]])
    try:
        r = estimate_pose(p1, p2, k, k)
        pose = {"R": r.R, "t": r.t, "inliers": int(r.inliers.sum()), "ok": bool(r.ok)}
    except fastforks.FastforksError as e:
        pose = {"R": None, "t": None, "inliers": 0, "ok": False, "error": str(e)}
    return homography, pose


class Match(_Node):
    """Matches between two images (RoMa, LoFTR, LightGlue, ...) drawn as lines, and as JSON for further use."""

    DESCRIPTION = (
        "Matches of image 1 in image 2, verified with a fundamental matrix: the pair side by side with the inliers"
        " green and the outliers red, and per pair JSON with the points (pixels of each image), scores, inlier flags"
        " and the matrix. The homography output is the planar transform image 1 to 2 (RANSAC on the matches); with a"
        " focal length the pose output is the relative camera pose (essential matrix, unit translation)."
    )
    RETURN_TYPES = ("IMAGE", "STRING", "STRING", "STRING")
    RETURN_NAMES = ("preview", "matches", "homography", "pose")
    OUTPUT_TOOLTIPS = (
        _PREVIEW_TIP,
        "JSON list (one per pair): points, scores, inlier flags, fundamental matrix.",
        "JSON list (one per pair): {H: 3x3 with x2 ~ H x1 in pixels, inliers (count), ok}.",
        "JSON list (one per pair): {R, t (unit), inliers (count), ok}, or null without a focal length.",
    )
    TASK = "matching"
    DEFAULT = "romav2"
    TAKES = frozenset({"image1", "image2"})

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:  # noqa: N802 - ComfyUI's name
        """ComfyUI inputs."""
        n_tip = "Matches sampled per pair from a dense model (RoMa); keypoint models return all theirs."
        return {
            "required": {
                "image1": ("IMAGE",),
                "image2": (
                    "IMAGE",
                    {"tooltip": "One image, or a batch of the same length as image 1 (paired in order)."},
                ),
                **common(cls),
                "max_matches": ("INT", {"default": 2000, "min": 8, "max": 20000, "tooltip": n_tip}),
                "max_lines": ("INT", {"default": 150, "min": 1, "max": 5000, "tooltip": "Lines drawn per pair."}),
                "line_width": ("INT", {"default": 1, "min": 1, "max": 16}),
            },
            "optional": {
                "focal": (
                    "FLOAT",
                    {
                        "default": 0.0,
                        "min": 0.0,
                        "max": 1e5,
                        "step": 1.0,
                        "tooltip": "Focal length in pixels of both images (principal point at the centre) for the"
                        " pose output; 0: no pose.",
                    },
                ),
            },
        }

    def run(  # noqa: PLR0913 - the node's inputs
        self,
        *,
        image1: torch.Tensor,
        image2: torch.Tensor,
        model: str,
        backend: str,
        dtype: str,
        max_matches: int,
        max_lines: int,
        line_width: int,
        focal: float = 0.0,
    ) -> tuple[torch.Tensor, str, str, str]:
        """Match every pair (image 2 may be a single image used for all of image 1)."""
        if image2.shape[0] == 1 and image1.shape[0] > 1:
            image2 = image2.expand(image1.shape[0], -1, -1, -1)
        if image1.shape[0] != image2.shape[0]:
            msg = f"image1 has {image1.shape[0]} images but image2 has {image2.shape[0]}: a pair needs one of each"
            raise ValueError(msg)
        m = load(model, backend, dtype)
        sparse = m.sparse  # ty: ignore[unresolved-attribute]

        maps = convert.Batch(image1.shape[0], _out_device())

        def one(i: int) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any] | None]:
            a, b = convert.frame(image1, i, m.device), convert.frame(image2, i, m.device)
            r = m(a, b)
            try:
                v = r.verify() if sparse else r.verify(n=max_matches)
            except fastforks.FastforksError as e:  # too few matches for a geometry: show them all as outliers
                p1, p2 = r.matches() if sparse else r.matches(max_matches)
                none = p1.new_zeros(p1.shape[0], dtype=torch.bool)
                maps.add(convert.draw_matches(a, b, p1, p2, none, max_lines=max_lines, width=line_width))
                info = {"points1": p1, "points2": p2, "scores": [], "inliers": none, "inlier_ratio": 0.0}
                return {**info, "fundamental": None, "ok": False, "error": str(e)}, *_planar(p1, p2, a, focal)
            maps.add(convert.draw_matches(a, b, v.points1, v.points2, v.inliers, max_lines=max_lines, width=line_width))
            info = {
                "points1": v.points1,
                "points2": v.points2,
                "scores": v.scores,
                "inliers": v.inliers,
                "inlier_ratio": float(v.inlier_ratio),
                "fundamental": getattr(v.geometry, "F", None),
                "ok": bool(v.geometry.ok),
                "error": None,
            }
            return info, *_planar(v.points1, v.points2, a, focal)

        out = each(image1.shape[0], one)
        return maps.result(), *(convert.to_json([o[k] for o in out]) for k in range(3))


_CLOUDS = ("ply", "las")  # Multiview exports that are one point cloud file

_REFERENCE_TIP = (
    "Index of the view (0-based, in the image batch) whose camera is the world frame: identity pose at the origin."
)


class Multiview(_Node):
    """Cameras, depth and a point cloud from several photos of one scene (VGGT, Pi3, MapAnything, ...)."""

    DESCRIPTION = (
        "Treats the image batch as views of one scene: depth maps (near = white, one scale for all views), the"
        " estimated cameras (intrinsics and camera-to-world, OpenCV axes, in the frame of the reference view) as JSON,"
        " and a file in ComfyUI's output folder: a PLY point cloud, or a COLMAP / nerfstudio scene folder for Gaussian"
        " splatting training."
    )
    RETURN_TYPES = ("IMAGE", "STRING", "STRING", "IMAGE")
    RETURN_NAMES = ("depth", "cameras", "path", "raw")
    OUTPUT_TOOLTIPS = (
        "A 0-1 gray preview (near = white), one scale for all views: not metric values.",
        "",
        "",
        _RAW_TIP,
    )
    TASK = "multiview"
    DEFAULT = "vggt-1b"
    COMMERCIAL_DEFAULT = "mapanything-apache"
    TAKES = frozenset({"images"})
    OUTPUT_NODE = True
    EXPORTS = ("ply", "las", "colmap_scene", "nerfstudio_scene", "none")

    @classmethod
    def lists(cls, mid: str) -> bool:
        """The models that need nothing but the images (the others need cameras or a depth range) and give depth."""
        outputs = fastforks.model_card(mid).contract().to_dict()["outputs"]
        return "depth" in outputs and cls.runs(mid)  # triposr (a mesh from one view) belongs to the image-to-3D node

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:  # noqa: N802 - ComfyUI's name
        """ComfyUI inputs."""
        return {
            "required": {
                "images": ("IMAGE", {"tooltip": "The views of one scene, all the same size (a batch)."}),
                **common(cls),
                "reference_view": (
                    "INT",
                    {"default": 0, "min": 0, "max": 4096, "tooltip": _REFERENCE_TIP},
                ),
                "export": (
                    list(cls.EXPORTS),
                    {
                        "default": "ply",
                        "tooltip": "ply / las: the coloured point cloud (las needs laspy); scenes: cameras + images.",
                    },
                ),
                "filename_prefix": ("STRING", {"default": "fastforks/scene"}),
            }
        }

    def run(  # noqa: PLR0913 - the node's inputs
        self,
        *,
        images: torch.Tensor,
        model: str,
        backend: str,
        dtype: str,
        reference_view: int,
        export: str,
        filename_prefix: str,
    ) -> tuple[torch.Tensor, str, str, torch.Tensor]:
        """Reconstruct the scene and write the export."""
        m = load(model, backend, dtype)
        n = images.shape[0]
        if reference_view >= n:
            msg = f"reference_view: {reference_view} is not one of the {n} views of the batch; pick 0 to {n - 1}"
            raise ValueError(msg)
        _mm().throw_exception_if_processing_interrupted()
        views = convert.frames(images, 0, n, m.device)
        with node_errors():
            r = m(views, reference=reference_view)
        stack = convert.depth_image(r.depth, None)  # [3, V, H, W]: one scale for all views, so they compare
        maps = [stack[:, i] for i in range(stack.shape[1])]
        cameras = {
            "kind": r.kind,
            "views": list(r.views),
            "intrinsics": None if r.intrinsics is None else r.intrinsics.tolist(),
            "cam_to_world": None if r.cam_to_world is None else r.cam_to_world.tolist(),
        }
        path = ""
        if export != "none":
            prefix = convert.output_prefix(filename_prefix, "fastforks/scene")
            base = convert.unique_path(
                Path(_folder("output")) / prefix.parent, prefix.name, f".{export}" if export in _CLOUDS else ""
            )
            if export in _CLOUDS:
                r.save(base)
            else:
                r.save_scene(base, export.removesuffix("_scene"))
            path = str(base)
        raw = convert.gray_image(torch.as_tensor(r.depth).float().to(_out_device()))
        return convert.to_image(maps, _out_device()), convert.to_json(cameras), path, raw


class DepthCompletion(_Node):
    """Dense metric depth from an image plus a sparse or low-resolution depth map (Prompt Depth Anything, ...)."""

    DESCRIPTION = (
        "Completes a measured depth map (LiDAR, ToF, SfM points; holes = 0 / NaN) to a dense map at the image's"
        " resolution. Prompt Depth Anything needs a hole-free (low-resolution) map. The depth file is a .npy / .npz, .tif or 16-bit .png in ComfyUI's input folder. Output: the dense"  # noqa: E501
        " depth as a gray map (near = white)."
    )
    RETURN_TYPES = ("IMAGE", "IMAGE")
    RETURN_NAMES = ("depth", "raw")
    OUTPUT_TOOLTIPS = (_PREVIEW_TIP, _RAW_TIP)
    TASK = "depth"
    DEFAULT = "any2full-s"
    TAKES = frozenset({"image", "prompt_depth"})

    @classmethod
    def lists(cls, mid: str) -> bool:
        """The depth models that require a depth prompt."""
        return _inputs.of(mid).get("prompt_depth") == "required" and cls.runs(mid)

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:  # noqa: N802 - ComfyUI's name
        """ComfyUI inputs."""
        tip = "Depth map file shared by all images, in ComfyUI's input folder: .npy / .npz, .tif, or 16-bit .png."
        return {
            "required": {
                "image": ("IMAGE",),
                "depth_file": ("STRING", {"default": "depth.npy", "tooltip": tip}),
                "unit": (list(convert._DEPTH_UNITS), {"default": "m"}),  # noqa: SLF001
                **common(cls),
            },
            "optional": BATCH,
        }

    def run(  # noqa: PLR0913 - the node's inputs
        self,
        *,
        image: torch.Tensor,
        depth_file: str,
        unit: str,
        model: str,
        backend: str,
        dtype: str,
        batch_size: int = 1,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Complete the depth for every image."""
        prompt = convert.read_depth(convert.resolve_path(depth_file, "depth_file"), unit)
        m = load(model, backend, dtype)
        maps, raw = (convert.Batch(image.shape[0], _out_device(), clamp=c) for c in (True, False))

        def add(r: Any, k: int | None) -> None:  # noqa: ANN401 - a depth result
            depth, inverse = at(r.depth, k), at(r.inverse_depth, k)
            maps.add(convert.depth_image(depth, inverse))
            raw.add(torch.as_tensor(inverse if depth is None else depth))

        each_result(image, m, batch_size, add, call=lambda x: m(x, prompt_depth=prompt))
        return maps.result(), convert.gray_image(raw.result())


class RegisterClouds(_Node):
    """Align two overlapping point clouds (FPFH features, consensus, ICP) and write them as one PLY."""

    DESCRIPTION = (
        "Finds the rigid transform that moves the source cloud onto the target cloud (two scans, or two Multiview /"
        " stereo PLY exports of one scene in the same units) without a starting guess; they should overlap by about"
        " 30 % or more. mode icp only refines clouds that are already roughly aligned. Reads PLY files from ComfyUI's"
        " input folder and writes the moved source plus the target as one PLY to the output folder."
    )
    RETURN_TYPES = ("STRING", "STRING")
    RETURN_NAMES = ("transform", "path")
    OUTPUT_TOOLTIPS = (
        "JSON: matrix 4x4 (target ~ matrix @ source), fitness, rmse, matches (below about 10: unreliable).",
        "The merged PLY (moved source + target) in the output folder.",
    )
    NO_MODEL = "it matches geometric features and refines with ICP"
    OUTPUT_NODE = True
    MODES = ("global", "icp")

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:  # noqa: N802 - ComfyUI's name
        """ComfyUI inputs."""
        tip = "PLY file in ComfyUI's input folder (ascii or binary; faces are ignored)."
        return {
            "required": {
                "source_file": ("STRING", {"default": "source.ply", "tooltip": "The cloud that is moved. " + tip}),
                "target_file": ("STRING", {"default": "target.ply", "tooltip": "The fixed cloud. " + tip}),
                "mode": (
                    list(cls.MODES),
                    {
                        "default": "global",
                        "tooltip": "global: any relative pose; icp: refine clouds that are already roughly aligned"
                        " (off by less than a few voxels).",
                    },
                ),
                "voxel": (
                    "FLOAT",
                    {
                        "default": 0.0,
                        "min": 0.0,
                        "max": 1e6,
                        "step": 0.001,
                        "tooltip": "Sampling step in the clouds' units, about 1 % of the scene (0.05 for a room in"
                        " metres); 0: 1 % of the source's bounding-box diagonal.",
                    },
                ),
                "filename_prefix": (
                    "STRING",
                    {"default": "fastforks/registered", "tooltip": "Name of the merged cloud in the output folder."},
                ),
            },
            "optional": {
                "format": (
                    ["ply", "las", "laz"],
                    {"default": "ply", "tooltip": "File format of the merged cloud (las / laz need laspy; laz lazrs)."},
                ),
            },
        }

    def run(  # noqa: PLR0913 - the node's inputs
        self,
        *,
        source_file: str,
        target_file: str,
        mode: str,
        voxel: float,
        filename_prefix: str,
        format: str = "ply",  # noqa: A002 - the input's name
    ) -> tuple[str, str]:
        """Register the clouds and write the merged PLY."""
        src, src_rgb = geometry.read_ply(convert.resolve_path(source_file, "source_file"))
        tgt, tgt_rgb = geometry.read_ply(convert.resolve_path(target_file, "target_file"))
        device = _mm().get_torch_device()
        with node_errors():
            a, b = src.to(device, torch.float32), tgt.to(device, torch.float32)
            if mode == "icp":
                finite = a[torch.isfinite(a).all(1)]
                v = voxel or float((finite.max(0).values - finite.min(0).values).norm()) / 100
                reg = geometry.icp(a, b, threshold=2 * v, voxel=v)
            else:
                reg = geometry.register(a, b, voxel=voxel or None)
        out = {
            "matrix": reg.matrix.tolist(),
            "fitness": float(reg.fitness),
            "rmse": float(reg.rmse),
            "matches": int(reg.matches),
        }
        prefix = convert.output_prefix(filename_prefix, "fastforks/registered")
        file = convert.unique_path(Path(_folder("output")) / prefix.parent, prefix.name, f".{format}")
        moved = reg.apply(src.to(reg.R.device)).cpu()
        colors = None if src_rgb is None or tgt_rgb is None else torch.cat([src_rgb, tgt_rgb])
        (geometry.write_ply if format == "ply" else geometry.write_las)(
            file, torch.cat([moved, tgt.float()]), colors, frame="target"
        )
        return convert.to_json(out), str(file)


class HandEyeCalibration(_Node):
    """Find the camera-to-gripper (or camera-to-base) transform from robot poses and board poses (AX = XB)."""

    DESCRIPTION = (
        "Hand-eye calibration: from N robot poses (gripper in the robot base frame) and the N poses of a calibration"
        " board seen by the camera, finds where the camera sits on the gripper (eye in hand) or in the robot's base"
        " frame (eye to hand). Take 8 or more views with the robot rotating about different axes. Reads one JSON"
        ' file from ComfyUI\'s input folder: {"robot_poses": [[4x4], ...], "board_poses": [[4x4], ...]} (same order,'
        " translations in the same unit, e.g. metres). The result is in that unit."
    )
    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("calibration",)
    OUTPUT_TOOLTIPS = (
        (
            "JSON: matrix 4x4 (camera -> gripper, or camera -> base), board 4x4, rmse (metres; rotation counted at the"
            " board distance), used (views kept), method."
        ),
    )
    NO_MODEL = "it solves the transform from the poses"
    MODES = ("eye_in_hand", "eye_to_hand")

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:  # noqa: N802 - ComfyUI's name
        """ComfyUI inputs."""
        return {
            "required": {
                "poses_file": (
                    "STRING",
                    {
                        "default": "hand_eye.json",
                        "tooltip": "JSON in ComfyUI's input folder with robot_poses and board_poses.",
                    },
                ),
                "mode": (
                    list(cls.MODES),
                    {
                        "default": "eye_in_hand",
                        "tooltip": "eye_in_hand: the camera moves with the gripper; eye_to_hand: the camera is fixed"
                        " and sees a board held by the gripper.",
                    },
                ),
                "refine": (
                    ["auto", "pose", "none"],
                    {
                        "default": "auto",
                        "tooltip": "none: closed form (Park and Martin); pose / auto: also a robust joint refinement.",
                    },
                ),
            }
        }

    def run(self, *, poses_file: str, mode: str, refine: str) -> tuple[str]:
        """Solve the hand-eye transform."""
        path = convert.resolve_path(poses_file, "poses_file")
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            g, b = (torch.tensor(data[k], dtype=torch.float64) for k in ("robot_poses", "board_poses"))
        except (ValueError, KeyError, TypeError) as err:
            msg = f'{poses_file} must be JSON with "robot_poses" and "board_poses" lists of 4x4 matrices ({err})'
            raise ValueError(msg) from err
        with node_errors():
            res = calibration.hand_eye(g, b, mode=mode, refine=refine)
        out = {
            "matrix": res.matrix.tolist(),
            "board": res.board.tolist(),
            "rmse": float(res.rmse),
            "used": int(res.used.sum()),
            "method": res.method,
        }
        return (json.dumps(out),)


class TrackCamera(_Node):
    """Camera path of an RGB-D sequence: a keypoint matcher, depth and the GPU P3P solver over keyframes."""

    DESCRIPTION = (
        "RGB-D visual odometry: the image batch is a video (frames in order, already undistorted) and a folder in"
        " ComfyUI's input folder holds one depth file per frame (sorted by name; .npy / .npz, .tif or 16-bit .png)."
        " Every frame is matched to a keyframe, the keypoints are lifted to 3D with the depth and the camera pose is"
        " solved with P3P RANSAC. Output: JSON with the 4x4 camera-to-world pose of every frame (metric, frame 0 is the"
        " identity), the inliers per frame, the keyframes and the frames that were lost."
    )
    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("trajectory",)
    OUTPUT_TOOLTIPS = ("JSON: poses (N x 4x4 camera -> world), inliers, keyframes, lost (one entry per frame).",)
    TASK = "matching"
    DEFAULT = "xfeat"
    TAKES = frozenset({"image1", "image2"})

    @classmethod
    def lists(cls, mid: str) -> bool:
        """The keypoint matchers."""
        return "pairs" in fastforks.model_card(mid).outputs and cls.runs(mid)

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:  # noqa: N802 - ComfyUI's name
        """ComfyUI inputs."""
        pix = {"default": 500.0, "min": 1.0, "max": 100000.0, "step": 0.1}
        return {
            "required": {
                "images": ("IMAGE", {"tooltip": "The frames in order, all the same size and undistorted."}),
                "depth_folder": (
                    "STRING",
                    {"default": "depth", "tooltip": "Folder in ComfyUI's input folder, one depth file per frame."},
                ),
                "unit": (list(convert._DEPTH_UNITS), {"default": "m"}),  # noqa: SLF001
                "fx": ("FLOAT", {**pix, "tooltip": "Focal length in pixels (x) of the frames."}),
                "fy": ("FLOAT", {**pix, "tooltip": "Focal length in pixels (y) of the frames."}),
                "cx": ("FLOAT", {**pix, "default": 320.0, "tooltip": "Principal point x in pixels."}),
                "cy": ("FLOAT", {**pix, "default": 240.0, "tooltip": "Principal point y in pixels."}),
                **common(cls),
                "threshold": (
                    "FLOAT",
                    {"default": 1.0, "min": 0.1, "max": 10.0, "tooltip": "Pose inlier threshold in pixels."},
                ),
                "max_depth": (
                    "FLOAT",
                    {
                        "default": 5.0,
                        "min": 0.1,
                        "max": 1000.0,
                        "tooltip": "Keypoints deeper than this (m) are ignored.",
                    },
                ),
            }
        }

    def run(  # noqa: PLR0913 - the node's inputs
        self,
        *,
        images: torch.Tensor,
        depth_folder: str,
        unit: str,
        fx: float,
        fy: float,
        cx: float,
        cy: float,
        model: str,
        backend: str,
        dtype: str,
        threshold: float,
        max_depth: float,
    ) -> tuple[str]:
        """Track the camera through the frames."""
        folder = convert.resolve_path(depth_folder, "depth_folder", kind="folder")
        files = sorted(p for p in folder.iterdir() if p.suffix.lower() in {".npy", ".npz", ".tif", ".tiff", ".png"})
        n = images.shape[0]
        if len(files) != n:
            msg = f"depth_folder: {len(files)} depth files for {n} frames; one per frame is needed"
            raise ValueError(msg)
        m = load(model, backend, dtype)
        frames = [convert.frame(images, i, m.device) for i in range(n)]
        depths = [convert.read_depth(p, unit) for p in files]
        k = torch.tensor([[fx, 0, cx], [0, fy, cy], [0, 0, 1]])
        with node_errors():
            traj = matching.visual_odometry(m, frames, depths, k, threshold=threshold, max_depth=max_depth)  # ty: ignore[invalid-argument-type]
        out = {
            "poses": traj.poses,
            "inliers": traj.inliers,
            "keyframes": traj.keyframes,
            "lost": traj.lost,
        }
        return (convert.to_json(out),)


class BundleAdjust(_Node):
    """Refine cameras and 3D points of a structure-from-motion problem (a BAL file) on the GPU."""

    DESCRIPTION = (
        "Bundle adjustment: reads a problem in the Bundle Adjustment in the Large text format (.txt or .bz2 in the"
        " input folder: cameras with angle-axis, translation, focal length, k1, k2; 3D points; observations) and"
        " minimises the reprojection error on the GPU (Levenberg-Marquardt, Schur complement). Output: JSON with the"
        " refined cameras and points and the reprojection error (root mean square pixel distance) before and after."
    )
    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("result",)
    OUTPUT_TOOLTIPS = ("JSON: cameras [C x 9], points [P x 3], rmse, initial_rmse, iterations, seconds.",)
    NO_MODEL = "it solves the problem with Levenberg-Marquardt"

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:  # noqa: N802 - ComfyUI's name
        """ComfyUI inputs."""
        return {
            "required": {
                "bal_file": (
                    "STRING",
                    {"default": "problem.txt", "tooltip": "BAL problem (.txt or .txt.bz2) in ComfyUI's input folder."},
                ),
                "refine_intrinsics": (
                    "BOOLEAN",
                    {"default": True, "tooltip": "Also refine the focal length and the two distortion terms."},
                ),
                "loss": (["huber", "l2"], {"default": "huber", "tooltip": "huber ignores outlier observations."}),
                "iterations": ("INT", {"default": 50, "min": 1, "max": 1000, "tooltip": "Maximum accepted steps."}),
            }
        }

    def run(self, *, bal_file: str, refine_intrinsics: bool, loss: str, iterations: int) -> tuple[str]:
        """Read the problem and adjust it."""
        path = convert.resolve_path(bal_file, "bal_file")
        with node_errors():
            problem = matching.read_bal(path)
            ba = matching.bundle_adjust(*problem, refine_intrinsics=refine_intrinsics, loss=loss, iterations=iterations)
        out = {
            "cameras": ba.cameras,
            "points": ba.points,
            "rmse": ba.rmse,
            "initial_rmse": ba.initial_rmse,
            "iterations": ba.iterations,
            "seconds": ba.seconds,
        }
        return (convert.to_json(out),)


NODES = (
    ("Match", Match, "Match images ({pack})"),
    ("Multiview", Multiview, "Multi-view scene (VGGT / Pi3, {pack})"),
    ("DepthCompletion", DepthCompletion, "Depth completion ({pack})"),
    ("RegisterClouds", RegisterClouds, "Register point clouds ({pack})"),
    ("HandEyeCalibration", HandEyeCalibration, "Hand-eye calibration ({pack})"),
    ("TrackCamera", TrackCamera, "Track camera, RGB-D odometry ({pack})"),
    ("BundleAdjust", BundleAdjust, "Bundle adjustment ({pack})"),
)
_ = model_id
