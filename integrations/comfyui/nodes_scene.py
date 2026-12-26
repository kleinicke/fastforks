"""Nodes that turn photos or a video into a 3D scene: a fused mesh of posed views, a posed video scene."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import torch

import fastforks
from fastforks import multiview

from . import convert
from .nodes import _mm, _Node, _out_device, common, each, load, node_errors, pose_boxes
from .nodes_geometry import _REFERENCE_TIP, _folder

if TYPE_CHECKING:
    from fastforks.pose import PoseMeshResult, PoseModel
    from fastforks.stereo.geometry import Mesh

MESH_FORMATS = ("glb", "ply", "obj", "stl")
_GLB_UP = torch.tensor([1.0, -1.0, -1.0])  # OpenCV axes (y down, z forward) -> glTF's y up
_MODEL_3D_TIP = "The mesh file for Preview 3D (Advanced), Save 3D and other 3D nodes."
_PREVIEWS = 16  # depth maps the video node previews (evenly spaced keyframes)
_TIPS = {
    "voxel_size": "Voxel edge in the model's world units (0: the longest side of the scene / 256). Smaller: finer and"
    " slower; the grid has at most 2^27 voxels.",
    "min_agree": "Neighbour views a depth pixel must agree with to be kept (0: no filter). Raise it for noisy depth.",
    "tolerance": "Relative depth difference that still agrees (0.01 = 1 %).",
    "min_weight": "Views that must see a voxel for it to be meshed (raise it for noisy depth).",
    "remove_islands": "Drop the mesh pieces of fewer faces (0: keep all).",
    "smooth": "Taubin smoothing iterations (0: none); removes the voxel steps without shrinking.",
    "resolution": "Marching-cubes grid samples per axis: the mesh detail. 256 is about 0.4 s on a recent GPU; 512 ~6x"
    " as long (and more memory).",
    "size": "Longest side of the mesh in `unit` (0: the model's own frame, a cube of half-side 0.87). The model cannot"
    " know the real scale: give the object's size.",
    "format": "glb: glTF viewers, Blender (turned to y up); ply / obj: MeshLab, Blender (colours); stl: no colours.",
}


def _geometry(mid: str) -> bool:
    """Whether a multi-view model returns depth with cameras (what fusion and window chaining need)."""
    return {"depth", "intrinsics", "cam_to_world"} <= set(fastforks.model_card(mid).outputs)


def save_mesh(mesh: Mesh, filename_prefix: str, default: str, fmt: str, *, opencv: bool = True) -> str:
    """Write `mesh` as a unique `<prefix>_00001.<fmt>` in ComfyUI's output folder (a glb is turned to y up)."""
    if fmt == "glb" and opencv:
        mesh = type(mesh)(mesh.vertices * _GLB_UP.to(mesh.vertices.device), mesh.faces, mesh.colors)
    prefix = convert.output_prefix(filename_prefix, default)
    path = convert.unique_path(Path(_folder("output")) / prefix.parent, prefix.name, f".{fmt}")
    with node_errors():
        mesh.save(path)
    return str(path)


def file_3d(path: str) -> object:
    """The written mesh as ComfyUI's FILE_3D (for Preview 3D (Advanced) and Save 3D); the path on older ComfyUI."""
    try:
        from comfy_api.latest import Types  # noqa: PLC0415 - ComfyUI's, only inside ComfyUI  # ty: ignore[unresolved-import]
    except ImportError:
        return path
    return Types.File3D(path) if hasattr(Types, "File3D") else path


def _cameras(r: multiview.MultiViewResult) -> str:
    return convert.to_json(
        {"kind": r.kind, "views": list(r.views), "intrinsics": r.intrinsics, "cam_to_world": r.cam_to_world}
    )


class MultiviewMesh(_Node):
    """A coloured surface mesh from several photos of one scene: feed-forward depth and cameras, fused (TSDF)."""

    DESCRIPTION = (
        "Treats the image batch as views of one scene, estimates depth and cameras (VGGT, MapAnything, ...), keeps the"
        " depth the neighbour views agree on and fuses it into one coloured mesh (TSDF fusion + marching cubes) in"
        " ComfyUI's output folder. Also gives the depth maps (near = white) and the cameras as JSON, as Multi-view"
        " scene does. The mesh is in the reference view's camera frame and the model's units."
    )
    RETURN_TYPES = ("IMAGE", "STRING", "STRING", "FILE_3D")
    RETURN_NAMES = ("depth", "cameras", "mesh_path", "model_3d")
    OUTPUT_TOOLTIPS = (
        "A 0-1 gray preview (near = white), one scale for all views: not metric values.",
        "",
        "",
        _MODEL_3D_TIP,
    )
    TASK = "multiview"
    DEFAULT = "vggt-1b"
    COMMERCIAL_DEFAULT = "mapanything-apache"
    TAKES = frozenset({"images"})
    OUTPUT_NODE = True

    @classmethod
    def lists(cls, mid: str) -> bool:
        """The models that need nothing but the images and return depth with cameras."""
        return _geometry(mid) and cls.runs(mid)

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:  # noqa: N802 - ComfyUI's name
        """ComfyUI inputs."""
        return {
            "required": {
                "images": ("IMAGE", {"tooltip": "The views of one scene, all the same size (a batch)."}),
                **common(cls),
                "reference_view": ("INT", {"default": 0, "min": 0, "max": 4096, "tooltip": _REFERENCE_TIP}),
                "voxel_size": (
                    "FLOAT",
                    {"default": 0.0, "min": 0.0, "max": 1e6, "step": 0.001, "tooltip": _TIPS["voxel_size"]},
                ),
                "min_agree": ("INT", {"default": 1, "min": 0, "max": 8, "tooltip": _TIPS["min_agree"]}),
                "tolerance": (
                    "FLOAT",
                    {"default": 0.01, "min": 0.001, "max": 1.0, "step": 0.001, "tooltip": _TIPS["tolerance"]},
                ),
                "min_weight": (
                    "FLOAT",
                    {"default": 1.0, "min": 0.0, "max": 1000.0, "step": 0.5, "tooltip": _TIPS["min_weight"]},
                ),
                "remove_islands": (
                    "INT",
                    {"default": 0, "min": 0, "max": 10**7, "tooltip": _TIPS["remove_islands"]},
                ),
                "smooth": ("INT", {"default": 0, "min": 0, "max": 100, "tooltip": _TIPS["smooth"]}),
                "format": (list(MESH_FORMATS), {"default": "glb", "tooltip": _TIPS["format"]}),
                "filename_prefix": ("STRING", {"default": "fastforks/mesh"}),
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
        voxel_size: float,
        min_agree: int,
        tolerance: float,
        min_weight: float,
        remove_islands: int,
        smooth: int,
        format: str,  # noqa: A002 - the widget's name
        filename_prefix: str,
    ) -> tuple[torch.Tensor, str, str, object]:
        """Reconstruct the views, fuse their depth and write the mesh."""
        m = load(model, backend, dtype)
        n = images.shape[0]
        if reference_view >= n:
            msg = f"reference_view: {reference_view} is not one of the {n} views of the batch; pick 0 to {n - 1}"
            raise ValueError(msg)
        _mm().throw_exception_if_processing_interrupted()
        with node_errors():
            r = m(convert.frames(images, 0, n, m.device), reference=reference_view)
            mesh = multiview.fuse(
                r,
                voxel_size=voxel_size or None,
                min_weight=min_weight,
                min_agree=min(min_agree, n - 1),
                tolerance=tolerance,
            )
            if remove_islands:
                mesh = mesh.remove_islands(remove_islands)
            if smooth and len(mesh.faces):
                mesh = mesh.smooth(smooth)
        path = save_mesh(mesh, filename_prefix, "fastforks/mesh", format)
        stack = convert.depth_image(r.depth, None)  # [3, V, H, W]: one scale for all views
        depth = convert.to_image([stack[:, i] for i in range(n)], _out_device())
        cameras = _cameras(r)
        del r, mesh
        _mm().soft_empty_cache()
        return depth, cameras, path, file_3d(path)


_OBJECT_TO_GLB = torch.tensor([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, -1.0, 0.0]])  # z up -> glTF's y up (x, z, -y)
_UNIT_M = {"m": 1.0, "mm": 1e-3}


class ImageTo3D(_Node):
    """One object photo to a coloured mesh in well under a second (TripoSR): feed-forward, no per-object fit."""

    DESCRIPTION = (
        "Turns one photo of a single object into a coloured triangle mesh (TripoSR: image encoder, triplane NeRF,"
        " marching cubes), written to ComfyUI's output folder. For a clean result the object should be centred on a"
        " plain background: connect a mask (e.g. from Remove background) or give an RGBA image (Remove background's"
        " rgba output); the node cuts the object out and centres it on grey as the model expects. Without either the"
        " photo is used as it is. The mesh is in the model's own object frame (z up) at an unknown scale: set `size`"
        " to give its longest side in `unit`."
    )
    RETURN_TYPES = ("STRING", "FILE_3D")
    RETURN_NAMES = ("mesh_path", "model_3d")
    OUTPUT_TOOLTIPS = ("The mesh in ComfyUI's output folder (metres for a set `size`).", _MODEL_3D_TIP)
    TASK = "multiview"
    DEFAULT = "triposr"
    TAKES = frozenset({"images"})
    OUTPUT_NODE = True

    @classmethod
    def lists(cls, mid: str) -> bool:
        """The image-to-3D models (they return a mesh)."""
        return "mesh" in fastforks.model_card(mid).outputs and cls.runs(mid)

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:  # noqa: N802 - ComfyUI's name
        """ComfyUI inputs."""
        return {
            "required": {
                "image": ("IMAGE", {"tooltip": "One photo (or RGBA image) of a single object."}),
                **common(cls),
                "resolution": (
                    "INT",
                    {"default": 256, "min": 16, "max": 1024, "step": 16, "tooltip": _TIPS["resolution"]},
                ),
                "size": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 1e6, "step": 0.01, "tooltip": _TIPS["size"]}),
                "unit": (
                    list(_UNIT_M),
                    {"default": "m", "tooltip": "The unit of `size`; the file is written in metres."},
                ),
                "format": (list(MESH_FORMATS), {"default": "glb", "tooltip": _TIPS["format"]}),
                "filename_prefix": ("STRING", {"default": "fastforks/object"}),
            },
            "optional": {
                "mask": ("MASK", {"tooltip": "The object (1 = object); overrides the image's alpha channel."})
            },
        }

    def run(  # noqa: PLR0913, C901 - the node's inputs and checks
        self,
        *,
        image: torch.Tensor,
        model: str,
        backend: str,
        dtype: str,
        resolution: int,
        size: float,
        unit: str,
        format: str,  # noqa: A002 - the widget's name
        filename_prefix: str,
        mask: torch.Tensor | None = None,
    ) -> tuple[str, object]:
        """Prepare the object view, reconstruct it and write the mesh."""
        if image.shape[0] != 1:
            msg = f"image: {image.shape[0]} images; the node reconstructs one object per run (pick one image)"
            raise ValueError(msg)
        if mask is not None and tuple(mask.shape[-2:]) != tuple(image.shape[1:3]):
            msg = f"mask: {mask.shape[-1]}x{mask.shape[-2]} pixels, the image {image.shape[2]}x{image.shape[1]}"
            raise ValueError(msg)
        m = load(model, backend, dtype, {"resolution": resolution})

        def one(_i: int) -> Mesh:
            rgb = image[0, ..., :3].detach().cpu()
            alpha = None
            if mask is not None:
                alpha = mask.reshape(-1, *mask.shape[-2:])[0].detach().cpu()
            elif image.shape[-1] == 4:  # noqa: PLR2004 - RGBA
                alpha = image[0, ..., 3].detach().cpu()
            view = (rgb.numpy().clip(0, 1) * 255).round().astype("uint8")
            if alpha is not None:
                with node_errors():
                    view = multiview.object_view(view, alpha.float().clamp(0, 1).numpy())
            mesh = m([view]).mesh
            if mesh is None:
                msg = f"{model} returned no mesh: pick an image-to-3D model (TripoSR)"
                raise ValueError(msg)
            return mesh

        (mesh,) = each(1, one)
        if size and len(mesh.vertices):
            extent = float((mesh.vertices.max(0).values - mesh.vertices.min(0).values).max())
            if extent > 0:
                mesh = type(mesh)(mesh.vertices * (size * _UNIT_M[unit] / extent), mesh.faces, mesh.colors)
        if format == "glb":
            mesh = type(mesh)(mesh.vertices @ _OBJECT_TO_GLB.to(mesh.vertices.device).T, mesh.faces, mesh.colors)
        path = save_mesh(mesh, filename_prefix, "fastforks/object", format, opencv=False)
        del mesh
        _mm().soft_empty_cache()
        return path, file_3d(path)


class PoseMesh(_Node):
    """3D meshes of the heads (GNM) or bodies (SAM 3D Body, GEM-X) in photos: drawn over them and as a file."""

    DESCRIPTION = (
        "3D meshes of the people in an image, drawn over it and written to ComfyUI's output folder. GNM Head: a head"
        " with eyes, teeth and expression; without detections it looks for one face itself. SAM 3D Body and GEM-X:"
        " whole bodies; connect the detections of a Detect node. The file holds everyone in the first image, in"
        " metres in front of the camera."
    )
    RETURN_TYPES = ("IMAGE", "STRING", "FILE_3D")
    RETURN_NAMES = ("preview", "mesh_path", "model_3d")
    OUTPUT_TOOLTIPS = ("The meshes over the images.", "Empty if the first image shows nobody.", _MODEL_3D_TIP)
    TASK = "pose"
    DEFAULT = "gnm-head"
    OUTPUT_NODE = True

    @classmethod
    def lists(cls, mid: str) -> bool:
        """The pose models that return a mesh."""
        return "vertices" in fastforks.model_card(mid).outputs and cls.runs(mid)

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:  # noqa: N802 - ComfyUI's name
        """ComfyUI inputs."""
        tip = (
            "The 'detections' output of a Detect node (people), or for GNM Head the 'keypoints' output of a Pose node"
            " with a face detector (yunet, retinaface). Empty: one face for GNM Head, else the whole image."
        )
        return {
            "required": {
                "image": ("IMAGE",),
                **common(cls),
                "format": (list(MESH_FORMATS), {"default": "glb", "tooltip": _TIPS["format"]}),
                "filename_prefix": ("STRING", {"default": "fastforks/person"}),
            },
            "optional": {"detections": ("STRING", {"forceInput": True, "tooltip": tip})},
        }

    def run(  # noqa: PLR0913 - the node's inputs
        self,
        *,
        image: torch.Tensor,
        model: str,
        backend: str,
        dtype: str,
        format: str,  # noqa: A002 - the widget's name
        filename_prefix: str,
        detections: str = "",
    ) -> tuple[torch.Tensor, str, object]:
        """Estimate every image, draw the meshes and write the first image's."""
        m = cast("PoseModel", load(model, backend, dtype))
        n, size = image.shape[0], (image.shape[1], image.shape[2])
        # GNM Head needs a face box: without detections Google's way, the box its landmark network finds
        finds = m.variant.ref.startswith("gnm-head") and not detections.strip()
        finder = load("gnm-landmarks-s", backend, dtype) if finds else None
        previews = convert.Batch(n, _out_device())

        def one(i: int) -> Mesh | None:
            x = convert.frame(image, i, m.device)
            boxes = pose_boxes(detections, i, m, size) if finder is None else finder(x).boxes
            r = cast("PoseMeshResult", m(x, boxes=boxes))
            previews.add(r.render(x))
            if i or not len(r):
                return None
            people = [r.mesh(p) for p in range(len(r))]
            faces = [p.faces + k * len(p.vertices) for k, p in enumerate(people)]
            return type(people[0])(torch.cat([p.vertices for p in people]), torch.cat(faces))

        mesh = each(n, one)[0]
        path = "" if mesh is None else save_mesh(mesh, filename_prefix, "fastforks/person", format)
        return previews.result(), path, file_3d(path) if path else None


class _Checked:
    """Frames read on demand (`[3, H, W]` tensors or file paths) with ComfyUI's cancel and a progress bar."""

    def __init__(self, items: torch.Tensor | list[str]) -> None:
        import comfy.utils  # noqa: PLC0415 - ComfyUI only

        self.items = items
        self.bar = comfy.utils.ProgressBar(len(items))  # the keyframe pass; the model's windows read again

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, t: int) -> torch.Tensor | str:
        _mm().throw_exception_if_processing_interrupted()
        self.bar.update(1)
        item = self.items[t]
        return item if isinstance(item, str) else item[..., :3].permute(2, 0, 1)


_FRAME_SUFFIXES = (".png", ".jpg", ".jpeg")


class VideoScene(_Node):
    """Cameras, depth and a mesh of a video: sharp keyframes, a multi-view model in overlapping windows, chained."""

    DESCRIPTION = (
        "Picks sharp, overlapping keyframes of a video (a frame batch, e.g. from Load Video, or a folder of"
        " .png / .jpg frames in ComfyUI's input folder), runs the model on windows of keyframes and chains the windows"
        " (similarity fit on the shared keyframes). Writes a COLMAP or nerfstudio scene folder for Gaussian splatting"
        " training and / or a fused mesh into ComfyUI's output folder; gives the cameras of the keyframes as JSON and"
        " a depth preview of up to 16 of them. Everything is in the first keyframe's camera frame."
    )
    RETURN_TYPES = ("IMAGE", "STRING", "STRING", "STRING", "FILE_3D")
    RETURN_NAMES = ("depth", "cameras", "scene_path", "mesh_path", "model_3d")
    OUTPUT_TOOLTIPS = (
        "Up to 16 evenly spaced keyframes, 0-1 gray (near = white), one scale for all: not metric values.",
        "JSON: kind, views (the keyframes' frame indices), intrinsics, cam_to_world (OpenCV axes).",
        "",
        "",
        _MODEL_3D_TIP + " Empty without a mesh.",
    )
    TASK = "multiview"
    DEFAULT = "vggt-1b"
    COMMERCIAL_DEFAULT = "mapanything-apache"
    TAKES = frozenset({"images"})
    OUTPUT_NODE = True
    EXPORTS = ("colmap_scene", "nerfstudio_scene", "none")

    @classmethod
    def lists(cls, mid: str) -> bool:
        """The models that need nothing but the images and return depth with cameras."""
        return _geometry(mid) and cls.runs(mid)

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:  # noqa: N802 - ComfyUI's name
        """ComfyUI inputs."""
        return {
            "required": {
                **common(cls),
                "step": (
                    "FLOAT",
                    {
                        "default": 0.1,
                        "min": 0.0,
                        "max": 1.0,
                        "step": 0.01,
                        "tooltip": "Image motion between keyframes as a fraction of the long side (smaller: more"
                        " keyframes; 0: every frame).",
                    },
                ),
                "max_gap": (
                    "INT",
                    {"default": 30, "min": 1, "max": 10000, "tooltip": "Most frames between two keyframes."},
                ),
                "window": (
                    "INT",
                    {
                        "default": 24,
                        "min": 2,
                        "max": 1024,
                        "tooltip": "Keyframes per model call; memory grows with it (VGGT: about 4.6 GB at 24, 6.5 GB"
                        " at 48 on 518 px frames).",
                    },
                ),
                "overlap": (
                    "INT",
                    {"default": 12, "min": 1, "max": 1023, "tooltip": "Keyframes shared by consecutive windows."},
                ),
                "export": (list(cls.EXPORTS), {"default": "colmap_scene"}),
                "mesh": (["none", *MESH_FORMATS], {"default": "glb", "tooltip": _TIPS["format"]}),
                "voxel_size": (
                    "FLOAT",
                    {"default": 0.0, "min": 0.0, "max": 1e6, "step": 0.001, "tooltip": _TIPS["voxel_size"]},
                ),
                "filename_prefix": ("STRING", {"default": "fastforks/video_scene"}),
            },
            "optional": {
                "frames": ("IMAGE", {"tooltip": "The video frames in time order (used instead of frames_folder)."}),
                "frames_folder": (
                    "STRING",
                    {
                        "default": "",
                        "tooltip": "A folder of .png / .jpg frames (sorted by name) in ComfyUI's input folder, used"
                        " when no frames are linked. Extract them first: ffmpeg -i clip.mp4 frames/%05d.png",
                    },
                ),
            },
        }

    def run(  # noqa: PLR0913 - the node's inputs
        self,
        *,
        model: str,
        backend: str,
        dtype: str,
        step: float,
        max_gap: int,
        window: int,
        overlap: int,
        export: str,
        mesh: str,
        voxel_size: float,
        filename_prefix: str,
        frames: torch.Tensor | None = None,
        frames_folder: str = "",
    ) -> tuple[torch.Tensor, str, str, str, object]:
        """Pick the keyframes, reconstruct them window by window and write the scene and the mesh."""
        if frames is None:
            folder = convert.resolve_path(frames_folder, "frames_folder", kind="folder")
            items: torch.Tensor | list[str] = sorted(
                str(p) for p in folder.iterdir() if p.suffix.lower() in _FRAME_SUFFIXES
            )
            if not items:
                msg = f"frames_folder: {folder} has no {' / '.join(_FRAME_SUFFIXES)} frames"
                raise ValueError(msg)
        else:
            items = frames
        m = load(model, backend, dtype)
        with node_errors():
            r = multiview.video_scene(
                m,  # ty: ignore[invalid-argument-type]
                _Checked(items),  # ty: ignore[invalid-argument-type]
                step=step or None,
                max_gap=max_gap,
                window=window,
                overlap=overlap,
            )
        if len(r.views) < 2:  # noqa: PLR2004 - a scene needs two views
            msg = (
                f"only {len(r.views)} keyframe was picked: the frames barely move. Lower `step` (0 takes every frame) "
                "or give frames from further apart"
            )
            raise ValueError(msg)
        prefix = convert.output_prefix(filename_prefix, "fastforks/video_scene")
        scene_path = mesh_path = ""
        if export != "none":
            base = convert.unique_path(Path(_folder("output")) / prefix.parent, prefix.name)
            with node_errors():
                r.save_scene(base, export.removesuffix("_scene"))  # ty: ignore[invalid-argument-type]
            scene_path = str(base)
        if mesh != "none":
            _mm().throw_exception_if_processing_interrupted()
            with node_errors():  # the maps are on the CPU; fusion runs on the model's device
                surface = multiview.fuse(r.to(m.device), voxel_size=voxel_size or None)
            mesh_path = save_mesh(surface, filename_prefix, "fastforks/video_scene", mesh)
            del surface
        k = len(r.views)
        shown = sorted({round(i * (k - 1) / max(_PREVIEWS - 1, 1)) for i in range(min(k, _PREVIEWS))})
        stack = convert.depth_image(r.depth[shown], None)  # ty: ignore[not-subscriptable]
        depth = convert.to_image([stack[:, i] for i in range(len(shown))], _out_device())
        cameras = _cameras(r)
        del r
        _mm().soft_empty_cache()
        return depth, cameras, scene_path, mesh_path, file_3d(mesh_path) if mesh_path else None


class Gaussians(_Node):
    """A 3D Gaussian splatting scene from unposed photos (AnySplat), written as a .ply for splat viewers."""

    DESCRIPTION = (
        "Treats the image batch as views of one scene and predicts the 3D Gaussians of the scene in one forward pass"
        " (feed-forward splatting, no training): written as a standard 3DGS .ply (SuperSplat, gsplat, 3DGS viewers) in"
        " ComfyUI's output folder, with the depth maps and the model_3d output for ComfyUI's 3D viewer nodes."
    )
    RETURN_TYPES = ("STRING", "IMAGE", "FILE_3D")
    RETURN_NAMES = ("path", "depth", "model_3d")
    OUTPUT_TOOLTIPS = (
        "The .ply in ComfyUI's output folder (x y z, f_dc / f_rest SH colour, logit opacity, log scale, quaternion).",
        "A 0-1 gray preview (near = white), one scale for all views: not metric values.",
        "The splat file for 3D viewer nodes that read .ply.",
    )
    TASK = "multiview"
    DEFAULT = "anysplat"
    TAKES = frozenset({"images"})
    OUTPUT_NODE = True

    @classmethod
    def lists(cls, mid: str) -> bool:
        """The splatting models that need nothing but the images."""
        return "gaussians" in fastforks.model_card(mid).outputs and cls.runs(mid)

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:  # noqa: N802 - ComfyUI's name
        """ComfyUI inputs."""
        return {
            "required": {
                "images": ("IMAGE", {"tooltip": "The views of one scene, all the same size (a batch)."}),
                **common(cls),
                "reference_view": ("INT", {"default": 0, "min": 0, "max": 4096, "tooltip": _REFERENCE_TIP}),
                "filename_prefix": ("STRING", {"default": "fastforks/splat"}),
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
        filename_prefix: str,
    ) -> tuple[str, torch.Tensor, object]:
        """Predict the Gaussians and write the .ply."""
        m = load(model, backend, dtype)
        n = images.shape[0]
        if reference_view >= n:
            msg = f"reference_view: {reference_view} is not one of the {n} views of the batch; pick 0 to {n - 1}"
            raise ValueError(msg)
        _mm().throw_exception_if_processing_interrupted()
        with node_errors():
            r = m(convert.frames(images, 0, n, m.device), reference=reference_view)
        if r.gaussians is None:
            msg = f"{model} returned no Gaussians: pick a splatting model (AnySplat)"
            raise ValueError(msg)
        prefix = convert.output_prefix(filename_prefix, "fastforks/splat")
        out = convert.unique_path(Path(_folder("output")) / prefix.parent, prefix.name, ".ply")
        r.gaussians.save(out)
        stack = convert.depth_image(r.depth, None)
        maps = [stack[:, i] for i in range(stack.shape[1])]
        return str(out), convert.to_image(maps, _out_device()), file_3d(str(out))


NODES = (
    ("MultiviewMesh", MultiviewMesh, "Multi-view mesh ({pack})"),
    ("Gaussians", Gaussians, "Gaussian splats from photos ({pack})"),
    ("ImageTo3D", ImageTo3D, "Image to 3D mesh (TripoSR, {pack})"),
    ("PoseMesh", PoseMesh, "Head / body mesh ({pack})"),
    ("VideoScene", VideoScene, "Video to 3D scene ({pack})"),
)
