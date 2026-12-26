"""Audit: every public pipeline / geometry capability of the library has a ComfyUI node or a recorded reason.

The capabilities are read from the source (`__all__` of the task packages, `stereo.geometry`, `matching.sfm`, the CLI
commands), without importing torch. `CAPABILITIES` maps each to the node keys (`Fastforks<key>` in
`integrations/comfyui`) that run it, or to a reason why it has none: `internal` (a building block the nodes call),
`io` (a file / array helper), `inputs` (needs inputs a graph cannot supply), `cli` (admin command), or `missing` (a
node still to build, with an effort: S = a day or less, M = a few days). A new public capability without an entry, an
entry for a name that no longer exists, and a node key that is not registered all fail. The report is
dev-repo results 2026-11-28_python_vs_comfyui_audit.md.
"""

from __future__ import annotations

import ast
import re
from pathlib import Path
from typing import Any

from test_comfyui import pack  # noqa: F401 - the `pack` fixture

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src" / "fastforks"
PLUMBING = {"list_models", "load", "model_card"}  # every task has them; the model nodes are `load`

# Capabilities that are classes (result types are not listed: they are outputs, not capabilities).
EXTRA_CLASSES = ("volume.VolumeInteractive", "volume.VolumeEncoder", "multiview.Gaussians")

# name -> ("node", keys) | ("internal" | "io" | "inputs" | "cli", why) | ("missing", "S: what to build")
CAPABILITIES: dict[str, tuple[str, Any]] = {
    # fastforks (top level)
    "fastforks.base_type": ("internal", "Python typing helper for patched models"),
    "fastforks.get_outputs": (
        "internal",
        "result container (torch or numpy) for Python callers; nodes return ComfyUI types",
    ),
    "fastforks.set_outputs": (
        "internal",
        "result container (torch or numpy) for Python callers; nodes return ComfyUI types",
    ),
    "fastforks.describe_models": ("io", "model table; ComfyUI's dropdowns list the installed models"),
    "fastforks.patch": ("inputs", "speeds up the user's own PyTorch model object; a graph has no such object"),
    "fastforks.read_images": ("io", "file reader; ComfyUI loads images itself"),
    "fastforks.save": ("io", "writes a result object to a file; every node returns the data as ComfyUI types"),
    # calibration
    "calibration.hand_eye": ("node", ("HandEyeCalibration",)),
    "calibration.calibrate_board": ("node", ("CalibrateBoard",)),
    "calibration.calibrate_rig": ("node", ("CalibrateBoard",)),  # several folders, one per camera
    "calibration.find_board": (
        "internal",
        "corner detection of calibrate_*; CalibrateBoard's preview shows the corners",
    ),
    # depth
    "depth.measure": ("node", ("Measure",)),
    "depth.parallax": ("node", ("Parallax",)),
    "depth.refocus": ("node", ("Refocus",)),
    "depth.relight": ("node", ("Relight",)),
    # detection / tracking
    "detection.track_objects": ("node", ("TrackObjects",)),
    "tracking.smooth_path": ("internal", "array filter used inside track_poses / stabilize"),
    # flow
    "flow.stabilize": ("node", ("Stabilize",)),
    # matching
    "matching.bundle_adjust": ("node", ("BundleAdjust",)),
    "multiview.object_view": ("node", ("ImageTo3D",)),
    "matching.read_bal": ("internal", "reads the BAL file the Bundle adjustment node takes"),
    "matching.reprojection_errors": ("internal", "the Bundle adjustment node reports its errors"),
    "matching.visual_odometry": ("node", ("TrackCamera",)),
    "matching.detect_changes": ("node", ("ChangeDetection",)),
    "matching.estimate_absolute_pose": ("internal", "P3P RANSAC on 2D-3D matches; Localize runs it"),
    "matching.estimate_fundamental": ("internal", "RANSAC on match arrays; Match reports the verified F and inliers"),
    "matching.estimate_homography": ("node", ("Match",)),
    "matching.estimate_pose": ("node", ("Match",)),
    "matching.localize": ("node", ("Localize",)),
    "matching.mosaic": ("node", ("Mosaic",)),
    "matching.read_colmap_model": ("io", "model reader; Localize takes the model folder as model_path"),
    "matching.stitch": ("node", ("Stitch",)),
    # matching.sfm
    "sfm.colmap_database": ("node", ("SfM",)),
    "sfm.reconstruct": ("node", ("SfM",)),
    # multiview
    "multiview.fuse": ("node", ("MultiviewMesh",)),
    "multiview.keyframes": ("node", ("VideoScene",)),
    "multiview.mvs_views": ("internal", "COLMAP model + photo folder to model inputs, one set per photo; Python only"),
    "multiview.unproject": (
        "internal",
        "depth + cameras to points; Multiview / MultiviewMesh / TwoPhotoDepth write them",
    ),
    "multiview.video_scene": ("node", ("VideoScene",)),
    # ocr
    "ocr.extract_tables": ("node", ("ExtractTables",)),
    "ocr.scan": ("node", ("ScanDocument",)),
    "ocr.scan_codes": ("node", ("ScanCodes",)),
    # pose
    "pose.align_faces": ("internal", "aligned face crops for the recognition models; FaceRestore aligns faces itself"),
    "pose.anonymize": ("node", ("Anonymize",)),
    "pose.openpose_people": ("node", ("TrackPoses",)),  # its `openpose` output
    "pose.track_poses": ("node", ("TrackPoses",)),
    # promptable segmentation
    "promptable_segmentation.segment_instances": ("node", ("TrackSegment",)),
    # restoration
    "restoration.clean_plate": ("node", ("MergePhotos",)),
    "restoration.focus_stack": ("node", ("MergePhotos",)),
    "restoration.merge_burst": ("node", ("MergePhotos",)),
    "restoration.merge_exposures": ("node", ("MergePhotos",)),
    "restoration.remove_objects": ("node", ("RemoveObjects",)),
    "restoration.restore_faces": ("node", ("FaceRestore",)),
    # retrieval
    "retrieval.curate": ("node", ("Curate",)),
    "features.anomaly": ("node", ("AnomalyInspector",)),
    "retrieval.pairs": ("node", ("RetrieveImages",)),
    "retrieval.top_k": ("node", ("RetrieveImages",)),
    # stereo
    "stereo.from_photos": ("node", ("TwoPhotoDepth",)),
    "stereo.run_many": ("node", ("Stereo",)),  # a batch of pairs; its Python form only pipelines a folder
    "stereo.natural_key": ("io", "file name sort key of the folder pipeline"),
    # volume
    "volume.clean": ("node", ("VolumePost",)),
    "volume.connected_components": ("node", ("VolumePost",)),  # inside clean / statistics
    "volume.meshes": ("node", ("VolumePost",)),
    "volume.read_dicom": ("node", ("VolumeSegment", "VolumePost")),
    "volume.read_nifti": ("node", ("VolumeSegment", "VolumePost")),
    "volume.statistics": ("node", ("VolumePost",)),
    "volume.write_nifti": ("node", ("VolumeSegment", "VolumePost")),
    "volume.VolumeInteractive": ("node", ("VolumeInteractive",)),
    "volume.VolumeEncoder": ("node", ("VolumeFeatures",)),
    "multiview.Gaussians": ("node", ("Gaussians",)),
    # stereo.geometry
    "geometry.camera": ("internal", "factory of the camera classes; calibration files carry cameras"),
    "geometry.fit_plane": ("internal", "used by depth.measure (Measure)"),
    "geometry.fit_scale_shift": ("internal", "aligns depth to depth inside from_photos (TwoPhotoDepth)"),
    "geometry.icp": ("node", ("RegisterClouds",)),
    "geometry.marching_cubes": ("internal", "meshing inside VolumePost / MultiviewMesh"),
    "geometry.oriented_box": ("internal", "used by depth.measure (Measure)"),
    "geometry.read_calib": ("node", ("Stereo",)),  # its `calibration` input (YAML / JSON / OpenCV / KITTI / Middlebury)
    "geometry.read_ply": ("node", ("RegisterClouds",)),
    "geometry.rectify": ("node", ("Stereo",)),  # a calibration makes it rectify an unrectified pair
    "geometry.rectify_uncalibrated": ("internal", "Hartley rectification inside from_photos (TwoPhotoDepth)"),
    "geometry.register": ("node", ("RegisterClouds",)),
    "geometry.triangulate": ("inputs", "needs two cameras and matched points; no node output carries both as a type"),
    "geometry.umeyama": ("internal", "similarity alignment inside video_scene / register"),
    "geometry.warp_homography": ("internal", "image warp inside Stitch / Mosaic / ChangeDetection"),
    "geometry.write_calib": ("node", ("CalibrateBoard",)),  # its `calibration` output
    "geometry.write_las": (
        "node",
        (
            "RegisterClouds",
            "Multiview",
        ),
    ),
    "geometry.write_ply": ("node", ("RegisterClouds",)),
    # CLI commands
    "cli.calibrate": ("node", ("CalibrateBoard",)),
    "cli.sfm": ("node", ("SfM",)),
    "cli.stereo": ("node", ("Stereo",)),  # `stereo run`
    "cli.list": ("cli", "model list; the dropdowns"),
    "cli.info": ("cli", "model card; the node tooltips"),
    "cli.download": ("cli", "ComfyUI nodes download weights on first use"),
    "cli.cache": ("cli", "cache folder admin"),
    "cli.bench": ("cli", "timing tool"),
    "cli.export": ("cli", "ONNX / TensorRT export tool"),
    "cli.env": ("cli", "bug-report info"),
    "cli.doctor": ("cli", "install self-check for bug reports"),
    "fastforks.sam3d": ("inputs", "needs Meta's checkout in a separate environment (docs/usage.md Troubleshooting)"),
}

# Nodes of CAPABILITIES that the commercial pack does not have (every model of the node is non-commercial) are
# listed here with the reason; any other node must exist in both packs.
NOT_IN_COMMERCIAL: dict[str, str] = {
    "VolumeInteractive": "nnInteractive weights are CC-BY-NC-SA-4.0 (its only model)",
    "Gaussians": "AnySplat weights derive from the CC-BY-NC-4.0 VGGT-1B (its only splat model)",
}


def _all_of(path: Path) -> list[str]:
    names: list[str] = []
    for n in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(n, ast.Assign | ast.AugAssign):
            target = n.targets[0] if isinstance(n, ast.Assign) else n.target
            if isinstance(target, ast.Name) and target.id == "__all__" and isinstance(n.value, ast.List):
                names += [e.value for e in n.value.elts if isinstance(e, ast.Constant)]
    return names


def discover() -> set[str]:
    """Public capability names read from the source: lowercase `__all__` names plus the extras."""
    found: set[str] = set()
    for init in SRC.glob("*/__init__.py"):
        task = init.parent.name
        if task.startswith("_") or task in {"shared", "kernels"}:
            continue
        found |= {f"{task}.{n}" for n in _all_of(init) if n[0].islower() and n not in PLUMBING}
    found |= {f"geometry.{n}" for n in _all_of(SRC / "stereo" / "geometry" / "__init__.py") if n[0].islower()}
    found |= {f"sfm.{n}" for n in _all_of(SRC / "matching" / "sfm.py") if n[0].islower()}
    found |= {f"stereo.{n}" for n in _all_of(SRC / "stereo" / "pipeline.py") if n[0].islower()}
    found |= {f"fastforks.{n}" for n in _all_of(SRC / "__init__.py") if n[0].islower() and n not in PLUMBING}
    found |= {"fastforks.sam3d"}
    cli = (SRC / "_core" / "cli.py").read_text(encoding="utf-8")
    found |= {f"cli.{m}" for m in re.findall(r"sub\.add_parser\(\s*\"([a-z]+)\"", cli)}
    found |= set(EXTRA_CLASSES)
    return found


def test_every_public_capability_has_a_node_or_a_reason() -> None:
    """A new public function / CLI command fails here until it has a node or a written reason."""
    found = discover()
    assert len(found) > 70, f"discovery broke: {len(found)} capabilities"
    unrecorded = sorted(found - CAPABILITIES.keys())
    assert not unrecorded, f"no ComfyUI node and no recorded reason (add to CAPABILITIES): {unrecorded}"
    stale = sorted(CAPABILITIES.keys() - found)
    assert not stale, f"CAPABILITIES lists names that no longer exist: {stale}"


def test_capability_entries_are_well_formed() -> None:
    """Node entries name nodes, every other kind carries a reason sentence; `missing` states an effort."""
    for name, (kind, what) in CAPABILITIES.items():
        assert kind in {"node", "internal", "io", "inputs", "cli", "missing"}, name
        if kind == "node":
            assert isinstance(what, tuple), name
            assert what, name
        else:
            assert isinstance(what, str), name
            assert len(what) > 9, f"{name}: write the reason"
        if kind == "missing":
            assert re.match(r"[SML]: ", what), f"{name}: start with the effort (S / M / L)"


def test_recorded_nodes_exist_in_the_packs(pack: Any) -> None:  # noqa: F811
    """Every node key is registered in the full pack, and in the commercial pack unless a reason says why not."""
    full = set(pack.NODE_CLASS_MAPPINGS)
    commercial = set(pack.commercial.NODE_CLASS_MAPPINGS)
    used = {f"Fastforks{k}" for kind, what in CAPABILITIES.values() if kind == "node" for k in what}
    assert used <= full, f"not registered in integrations/comfyui: {sorted(used - full)}"
    assert used - commercial == {f"Fastforks{k}" for k in NOT_IN_COMMERCIAL}, sorted(used - commercial)
