"""Generate the example ComfyUI workflows (UI format) next to this file.

Usage: python make_workflows.py [--only=w30,w31] OBJECT_INFO_JSON [OUT_DIR ...]
OBJECT_INFO_JSON is the output of `curl localhost:8188/object_info` (or `tools/comfyui_run_workflows.py
objinfo`); it supplies widget order and slot names so the files match the installed nodes. `--only` writes only
those (the comparison examples need the other packs' nodes installed).
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

if TYPE_CHECKING:
    from types import FunctionType

NOTES = {"Note", "MarkdownNote"}
GAP_X, GAP_Y, PAD, TITLE = 80, 40, 30, 60  # between columns / rows, group padding, group title bar
NOTE_W, NOTE_CHARS = 640, 75  # note width in px, characters per line it holds (with a margin)
GROUP_TITLES = {"in": "Inputs", "ff": "fastforks", "tp": "Other packs (install them, or delete this group)"}
GROUP_COLORS = {"in": "#88A", "ff": "#3f789e", "tp": "#b58b2a"}
PRIMS = {"STRING", "INT", "FLOAT", "BOOLEAN", "COLORCODE", "COMBO", "LOAD_3D"}  # LOAD_3D: the 3D viewer widget
OI: dict[str, Any] = {}  # ComfyUI's /object_info, read in `main`
Node = dict[str, Any]
Src = tuple[Node, int]  # (source node, output slot)


class WF:
    """One workflow in ComfyUI's UI format: nodes and links."""

    def __init__(self) -> None:
        """Start an empty workflow."""
        self.nodes: list[Node] = []
        self.links: list[list[Any]] = []
        self.nid = self.lid = 0
        self.third_party: set[int] = set()  # ids of nodes that belong to another pack's branch

    def add(  # noqa: C901, PLR0913 - the widget bookkeeping of one node
        self,
        typ: str,
        x: int,
        y: int,
        *,
        title: str | None = None,
        size: tuple[int, int] = (300, 200),
        third_party: bool = False,
        **vals: object,
    ) -> Node:
        """Add a node. vals: widget overrides by name, link inputs (also into a widget) as (node, slot).

        x, y only say where the node roughly sits: `arrange` lays the graph out again on save.
        third_party: the node belongs to another pack's branch (its own group).
        """
        self.nid += 1
        if third_party:
            self.third_party.add(self.nid)
        spec = OI.get(typ)
        node = {
            "id": self.nid,
            "type": typ,
            "pos": [x, y],
            "size": list(size),
            "flags": {},
            "order": self.nid,
            "mode": 0,
            "inputs": [],
            "outputs": [],
            "properties": {},
        }
        if title:
            node["title"] = title
        widgets = []
        if spec:
            ins = {**spec["input"]["required"], **spec["input"].get("optional", {})}
            for name, t in ins.items():
                kind = t[0]
                forced = len(t) > 1 and t[1].get("forceInput")
                if not forced and (isinstance(kind, list) or kind in PRIMS):
                    default = t[1].get("default") if len(t) > 1 else None
                    if isinstance(kind, list) and default is None:
                        default = kind[0]
                    if kind == "COMBO" and default is None:
                        default = (t[1].get("options") or [None])[0]
                    if isinstance(vals.get(name), tuple):  # a link into a widget: ComfyUI's converted input
                        node["inputs"].append({"name": name, "type": kind, "widget": {"name": name}, "link": None})
                        widgets.append(default)
                    else:
                        widgets.append(vals.pop(name, default))
                else:
                    node["inputs"].append({"name": name, "type": kind, "link": None})
            for i, (n, ty) in enumerate(zip(spec["output_name"], spec["output"], strict=True)):
                node["outputs"].append({"name": n, "type": ty, "links": [], "slot_index": i})
        node["widgets_values"] = vals.pop("_widgets", widgets)
        for name, src in vals.items():  # remaining = link inputs
            self.link(cast("Src", src), node, name)
        self.nodes.append(node)
        return node

    def link(self, src: Src, node: Node, name: str) -> None:
        """Connect output `src` to the input `name` of `node`."""
        s_node, s_slot = src
        self.lid += 1
        slot = [i["name"] for i in node["inputs"]].index(name)
        node["inputs"][slot]["link"] = self.lid
        s_node["outputs"][s_slot]["links"].append(self.lid)
        self.links.append([self.lid, s_node["id"], s_slot, node["id"], slot, node["inputs"][slot]["type"]])

    def stages(self) -> dict[int, str]:
        """The stage of every graph node.

        `in`: loaders and batching; `ff`: fastforks and ComfyUI's own nodes; `tp`: another pack's branch.
        """
        prod: dict[int, set[int]] = {n["id"]: set() for n in self.nodes}
        for _, src, _, dst, _, _ in self.links:
            prod[dst].add(src)
        stage: dict[int, str] = {}
        for n in self.nodes:
            i = n["id"]
            if n["type"] in NOTES:
                continue
            if i in self.third_party or (prod[i] and all(stage.get(q) == "tp" for q in prod[i])):
                stage[i] = "tp"
            elif n["type"] in {"LoadImage", "ImageBatch"} and all(stage.get(q) == "in" for q in prod[i]):
                stage[i] = "in"
            else:
                stage[i] = "ff"
        return stage

    def arrange(self) -> list[dict[str, Any]]:  # noqa: C901, PLR0912 - one pass: stages, columns, groups, notes
        """Lay the graph out in three stages and return their groups.

        Inputs left, fastforks right of them, other packs below: columns by depth, no overlaps, the notes above.
        """
        stage = self.stages()
        byid = {n["id"]: n for n in self.nodes}
        prod: dict[int, set[int]] = {i: set() for i in stage}
        for _, src, _, dst, _, _ in self.links:
            if src in stage and dst in stage:
                prod[dst].add(src)
        rank: dict[int, int] = {}
        for i in stage:  # producers have lower ids
            rank[i] = 1 + max((rank[q] for q in prod[i] if stage[q] == stage[i]), default=-1)
        boxes: dict[str, tuple[float, float, float, float]] = {}
        x0 = 0.0
        y_next = 0.0
        for st in ("in", "ff", "tp"):
            ids = [i for i in stage if stage[i] == st]
            if not ids:
                continue
            top = min(byid[i]["pos"][1] for i in ids)
            x = x0
            bottom = y_next
            for r in sorted({rank[i] for i in ids}):
                col = sorted((i for i in ids if rank[i] == r), key=lambda i: (byid[i]["pos"][1], i))
                y = y_next
                for i in col:
                    node = byid[i]
                    y = max(y, y_next + node["pos"][1] - top)
                    node["pos"] = [x, y]
                    y += node["size"][1] + GAP_Y
                bottom = max(bottom, y - GAP_Y)
                x += max(byid[i]["size"][0] for i in col) + GAP_X
            boxes[st] = (x0, y_next, x - GAP_X - x0, bottom - y_next)
            if st == "in":
                x0 = x + 2 * GAP_X  # fastforks and the other packs start right of the inputs
            else:
                y_next = bottom + PAD + TITLE + 3 * GAP_Y  # the other packs below the fastforks block
        groups: list[dict[str, Any]] = [
            {
                "id": k,
                "title": GROUP_TITLES[st],
                "bounding": [bx - PAD, by - PAD - TITLE, bw + 2 * PAD, bh + 2 * PAD + TITLE],
                "color": GROUP_COLORS[st],
                "font_size": 24,
                "flags": {},
            }
            for k, (st, (bx, by, bw, bh)) in enumerate(boxes.items(), 1)
        ]
        notes = [n for n in self.nodes if n["type"] in NOTES]
        if notes:
            files = _input_files([n["widgets_values"][0] for n in self.nodes if n["type"] == "LoadImage"])
            head = f"**Needs in ComfyUI's `input` folder:** {files}\n\n" if files else ""
            tail = (
                "\n\n**Orange group:** the same task in another pack; install it, or delete the group."
                if "tp" in boxes
                else ""
            )
            notes[0]["widgets_values"][0] = head + notes[0]["widgets_values"][0] + tail
        for k, n in enumerate(notes):  # side by side above the groups
            text = n["widgets_values"][0]
            lines = sum(-(-max(len(par), 1) // NOTE_CHARS) for par in text.split("\n"))
            n["size"] = [NOTE_W, 70 + 22 * lines]
            n["pos"] = [k * (NOTE_W + GAP_X), 0]
        if notes:
            top = min((g["bounding"][1] for g in groups), default=0)
            for n in notes:
                n["pos"][1] = top - max(m["size"][1] for m in notes) - 2 * GAP_Y
        return groups

    def save(self, path: Path) -> None:
        """Write the workflow JSON."""
        groups = self.arrange()
        data = {
            "last_node_id": self.nid,
            "last_link_id": self.lid,
            "nodes": self.nodes,
            "links": self.links,
            "groups": groups,
            "config": {},
            "extra": {},
            "version": 0.4,
        }
        Path(path).write_text(json.dumps(data, indent=1), encoding="utf-8", newline="\n")  # LF on Windows too


def _input_files(names: list[str]) -> str:
    """The input files as Markdown; a run of three or more numbered names is `clip0.png` .. `clip3.png`."""
    out: list[str] = []
    runs: dict[tuple[str, str], list[int]] = {}
    for name in dict.fromkeys(names):
        m = re.fullmatch(r"(.*?)(\d+)(\.\w+)", name)
        if m:
            runs.setdefault((m.group(1), m.group(3)), []).append(int(m.group(2)))
        else:
            out.append(f"`{name}`")
    for (pre, suf), nums in runs.items():
        if len(nums) >= 3 and nums == list(range(nums[0], nums[0] + len(nums))):  # noqa: PLR2004
            out.append(f"`{pre}{nums[0]}{suf}` .. `{pre}{nums[-1]}{suf}`")
        else:
            out += [f"`{pre}{n}{suf}`" for n in nums]
    return ", ".join(out)


def _hit(a: list[float], b: list[float]) -> bool:
    """Whether the boxes [x, y, w, h] a and b overlap."""
    return a[0] < b[0] + b[2] and b[0] < a[0] + a[2] and a[1] < b[1] + b[3] and b[1] < a[1] + a[3]


def _inside(inner: list[float], outer: list[float]) -> bool:
    """Whether box `inner` lies fully in box `outer`."""
    return (
        outer[0] <= inner[0]
        and outer[1] <= inner[1]
        and inner[0] + inner[2] <= outer[0] + outer[2]
        and inner[1] + inner[3] <= outer[1] + outer[3]
    )


def overlaps(data: dict[str, Any]) -> list[str]:
    """What is wrong with a workflow JSON's layout; an empty list = fine.

    Overlapping nodes or groups, and nodes that are not in exactly one group (the notes are in none).
    """
    nodes = data["nodes"]
    box = {n["id"]: [*n["pos"], *n["size"]] for n in nodes}
    ids = list(box)
    bad = [f"nodes {a} and {b} overlap" for k, a in enumerate(ids) for b in ids[k + 1 :] if _hit(box[a], box[b])]
    groups = data["groups"]
    bad += [
        f"groups {a['title']!r} and {b['title']!r} overlap"
        for k, a in enumerate(groups)
        for b in groups[k + 1 :]
        if _hit(a["bounding"], b["bounding"])
    ]
    for n in nodes:
        if n["type"] not in NOTES:
            inside = [g for g in groups if _inside(box[n["id"]], g["bounding"])]
            if len(inside) != 1:
                bad.append(f"node {n['id']} ({n['type']}) is in {len(inside)} groups")
    return bad


def note(g: WF, text: str, x: int = 0, y: int = -260) -> None:
    """A note above the graph (a MarkdownNote: ComfyUI renders its text as Markdown; its size is set on save)."""
    del x, y  # the layout places the notes
    g.add("MarkdownNote", 0, 0, _widgets=[text])


def load(g: WF, img: str, x: int, y: int) -> Node:
    """A LoadImage node for `img` (in ComfyUI's input folder)."""
    return g.add("LoadImage", x, y, size=(300, 340), _widgets=[img, "image"])


def preview(  # noqa: PLR0913 - position, output slot and kind of the previewed output
    g: WF, src: Node, x: int, y: int, *, slot: int = 0, mask: bool = False
) -> Node:
    """Preview output `slot` of `src` (a MASK through MaskToImage)."""
    if mask:
        m = g.add("MaskToImage", x, y, size=(200, 30), mask=(src, slot))
        src, slot = m, 0
        x += 230
    return g.add("PreviewImage", x, y, size=(300, 300), images=(src, slot))


def preview_3d(g: WF, src: Node, x: int, y: int, *, slot: int) -> Node:
    """ComfyUI's Preview 3D (Advanced) of the FILE_3D output `slot` of `src`."""
    return g.add("Preview3DAdvanced", x, y, size=(500, 600), model_3d=(src, slot), viewport_state="")


def shootout(  # noqa: PLR0913 - layout knobs of the one helper all shoot-outs share
    g: WF,
    node_type: str,
    img_input: str,
    branches: list[dict[str, Any]],
    *,
    img: Node,
    mask_out: bool = False,
    img_slot: int = 0,
    out_slot: int = 0,
    step: int = 420,
    **common: object,
) -> None:
    """One loader feeding N Fastforks nodes (different model/backend), each with a preview."""
    same_model = len({br["model"] for br in branches}) == 1  # a backend comparison: the backend names the branch

    def title(br: dict[str, Any], k: int) -> str:
        return f"{role(node_type)}, backend {br.get('backend', 'auto')}" if same_model else role(node_type, k)

    for k, br in enumerate(branches):
        y = k * step
        vals: dict[str, Any] = {**common, **br, img_input: (img, img_slot)}
        n = g.add(node_type, 380, y, size=(330, 230), title=title(br, k), **vals)
        preview(g, n, 740, y, slot=out_slot, mask=mask_out)


# file name stems: category-first, so ComfyUI's alphabetical template list groups related workflows; the builder
# functions keep their old wNN prefix (the numbers of earlier releases)
NAMES = {
    "w01": "depth-01_depth_vs_cn_aux",
    "w02": "depth-02_backend_compare",
    "w39": "depth-03_video_depth",
    "w41": "depth-04_normals_vs_cn_aux",
    "w30": "preprocess-01_controlnet_hints",
    "w11": "preprocess-02_edges_line_art",
    "w04": "segmentation-01_vs_sam2",
    "w13": "segmentation-02_like_ref",
    "w33": "segmentation-03_mask_by_words",
    "w40": "segmentation-04_video_vs_sam2",
    "w43": "segmentation-05_clothes_mask",
    "w17": "segmentation-06_volume_organs",
    "w49": "segmentation-07_volume_features",
    "w03": "background-01_removal_vs_rmbg",
    "w14": "background-02_video_matte",
    "w31": "background-03_portrait_blur",
    "w05": "detection-01_detection",
    "w35": "detection-02_anomalies",
    "w06": "pose-01_pose_vs_cn_aux",
    "w07": "restoration-01_upscale_vs_comfy",
    "w32": "restoration-02_upscale_faces",
    "w12": "restoration-03_inpaint_remove",
    "w24": "restoration-04_photo_effects",
    "w08": "video-01_interpolate_vs_rife",
    "w22": "video-02_people",
    "w42": "video-03_point_tracking",
    "w09": "stereo-flow-01_stereo",
    "w10": "stereo-flow-02_flow_vs_cn_aux",
    "w38": "stereo-flow-03_calibrated_rig",
    "w25": "ocr-documents-01_scan_codes",
    "w37": "ocr-documents-02_scan_batch",
    "w36": "ocr-documents-03_find_codes",
    "w34": "tagging-01_describe_photo",
    "w44": "tagging-02_nsfw_vs_wd14",
    "w15": "geometry-3d-01_sfm",
    "w16": "geometry-3d-02_match_pair",
    "w20": "geometry-3d-03_multiview_mesh",
    "w21": "geometry-3d-04_video_scene",
    "w18": "geometry-3d-05_panorama",
    "w19": "geometry-3d-06_stabilize",
    "w23": "geometry-3d-07_localize_changes",
    "w26": "geometry-3d-08_calibrate_mosaic",
    "w27": "geometry-3d-09_track_retrieve",
    "w28": "geometry-3d-10_cameras",
    "w29": "geometry-3d-11_image_to_3d",
    "w45": "geometry-3d-12_splat_dataset",
    "w46": "video-04_clean_plate",
    "w47": "restoration-05_relight_portrait",
    "w48": "depth-05_parallax_clip",
}

WORKFLOWS: dict[str, FunctionType] = {}


def role(node_type: str, k: int | None = None) -> str:
    """A title that names the node's job, not its model (the dropdown changes the model): 'depth 2 (fastforks)'."""
    words = re.sub(r"(?<!^)(?=[A-Z])", " ", node_type.removeprefix("Fastforks")).lower()
    return f"{words}{'' if k is None else f' {k + 1}'} (fastforks)"


def other(  # noqa: PLR0913, PLR0917 - position, title, input wiring and widget values of one foreign node
    g: WF,
    typ: str,
    x: int,
    y: int,
    title: str,
    src: Src,
    *,
    link: str = "image",
    out: int = 0,
    mask: bool = False,
    extra: dict[str, Src] | None = None,
    **vals: object,
) -> Node:
    """A node of another ComfyUI pack (installed separately) as one more competing branch, with its preview."""
    n = g.add(typ, x, y, size=(330, 260), title=title, third_party=True, **{link: src}, **vals)
    for name, s in (extra or {}).items():
        g.link(s, n, name)
    return preview(g, n, x + 360, y, slot=out, mask=mask)


def wf(fn: FunctionType) -> FunctionType:
    """Register a workflow builder under its function name."""
    WORKFLOWS[NAMES[fn.__name__[:3]]] = fn
    return fn


@wf
def w01_depth_shootout() -> WF:
    """Example 01: depth shootout."""
    g = WF()
    note(
        g,
        "Depth: four fastforks models on one image, plus two from the comfyui_controlnet_aux pack (right column). "
        "Change `model` in any node (32 depth models) or "
        "right-click > Bypass a branch. Mute branches you do not want to run.",
    )
    img = load(g, "example.png", 0, 0)
    shootout(
        g,
        "FastforksDepth",
        "image",
        [
            {"model": "depth-anything-v2-s"},
            {"model": "distill-any-depth-s"},
            {"model": "da3mono-large"},
            {"model": "zoedepth-nk"},
        ],
        img=img,
    )
    # the same task in other packs (comfyui_controlnet_aux)
    other(
        g,
        "DepthAnythingV2Preprocessor",
        1160,
        0,
        "controlnet_aux: Depth Anything V2 vits",
        (img, 0),
        ckpt_name="depth_anything_v2_vits.pth",
        resolution=518,
    )
    other(g, "MiDaS-DepthMapPreprocessor", 1160, 420, "controlnet_aux: MiDaS", (img, 0), resolution=512)
    return g


@wf
def w02_backend_compare() -> WF:
    """Example 02: backend compare (the backends every platform lists, a model both packs have)."""
    g = WF()
    note(
        g,
        "Same model, three backends: auto (what fastforks picks on this machine), portable (plain PyTorch) and "
        "kernels (our CUDA or Metal kernels where there are any; on a Mac, the MLX port's kernels if the model "
        "has no PyTorch Metal ones). The fourth entry of the backend dropdown, mlx, is "
        "the model's Apple MLX port (Apple silicon only): pick it in a copy of a branch on a Mac. "
        "Results should match; time and memory differ. "
        "Run the queue twice: the first run includes loading and compilation.",
    )
    img = load(g, "example.png", 0, 0)
    branches = [{"model": "depth-anything-v2-s", "backend": b} for b in ("auto", "portable", "kernels")]
    shootout(g, "FastforksDepth", "image", branches, img=img)
    return g


@wf
def w03_background_removal() -> WF:
    """Example 03: background removal."""
    g = WF()
    note(g, "Background removal: five matting/saliency models. The IMAGE output is the cut-out (RGBA).")
    img = load(g, "example.png", 0, 0)
    shootout(
        g,
        "FastforksRemoveBackground",
        "image",
        [{"model": m} for m in ("birefnet-lite", "isnet-general-use", "inspyrenet-fast", "u2net", "ben2")],
        img=img,
        step=380,
    )
    # the same task in the ComfyUI-RMBG pack
    other(g, "RMBG", 1160, 0, "ComfyUI-RMBG: INSPYRENET", (img, 0), model="INSPYRENET")
    other(g, "RMBG", 1160, 380, "ComfyUI-RMBG: BEN2", (img, 0), model="BEN2")
    return g


@wf
def w04_segment_prompted() -> WF:
    """Example 04: segment prompted."""
    g = WF()
    note(
        g,
        "Promptable segmentation: a click at the image centre (positive_points = 384,384). "
        "Edit the point in pixels, add a box 'x0,y0,x1,y1' or negative points. "
        "The click lands on the dress only because the image centre happens to be there: "
        "move it to pick another object. "
        "Only the two bottom nodes (SAM 3, CLIPSeg) take a text prompt: edit `text` there ('pink dress', 'grass'); "
        "the point-based SAM nodes error on text, leave it empty. "
        "Compare SAM 2.1, MobileSAM and EfficientViT-SAM.",
    )
    img = load(g, "example.png", 0, 0)
    shootout(
        g,
        "FastforksSegment",
        "image",
        [{"model": m} for m in ("sam2.1-hiera-small", "mobile-sam", "efficientvit-sam-l0", "sam-vit-b")],
        img=img,
        mask_out=True,
        positive_points="384,384",
    )
    # text prompt: no points, the `text` field says what to segment (SAM 3 and CLIPSeg understand it)
    for k, m in enumerate(("sam3", "clipseg")):
        y = 1700 + k * 420
        n = g.add(
            "FastforksSegment",
            380,
            y,
            size=(330, 230),
            title=f"{m}: text prompt",
            model=m,
            image=(img, 0),
            text="pink dress",
        )
        preview(g, n, 740, y, mask=True)
    # SAM 2.1 small in ComfyUI-segment-anything-2 (kijai)
    sam = g.add(
        "DownloadAndLoadSAM2Model",
        1160,
        0,
        size=(300, 160),
        third_party=True,
        model="sam2.1_hiera_small.safetensors",
        segmentor="single_image",
        device="cuda",  # the pack's first entry; pick mps or cpu on a Mac
        precision="fp16",
    )
    pt = g.add(
        "PrimitiveString",
        1160,
        700,
        size=(300, 80),
        third_party=True,
        title="click point (JSON)",
        value='[{"x": 384, "y": 384}]',
    )
    other(
        g,
        "Sam2Segmentation",
        1160,
        220,
        "segment-anything-2: SAM 2.1 small",
        (img, 0),
        mask=True,
        extra={"sam2_model": (sam, 0), "coordinates_positive": (pt, 0)},
        keep_model_loaded=False,
    )
    return g


@wf
def w05_detection() -> WF:
    """Example 05: detection."""
    g = WF()
    note(
        g,
        "Object detection: DETR-family, YOLOX and RTMDet. Output is a mask of the boxes and a "
        "text list. Load a photo with people and objects to see more than example.png's one figure. "
        "Set `classes` (e.g. 'person, car') to filter, raise score_threshold to cut noise. "
        "For open-vocabulary detection swap in grounding-dino-tiny (it needs transformers >= 5.19) and type what to "
        "find in `classes`.",
    )
    img = load(g, "example.png", 0, 0)
    for k, m in enumerate(["dfine-l-coco", "yolox-s", "rtdetrv2-s-coco", "rtmdet-m-coco"]):
        y = k * 420
        n = g.add("FastforksDetect", 380, y, size=(330, 260), title=role("FastforksDetect", k), model=m, image=(img, 0))
        preview(g, n, 740, y, slot=0, mask=True)
        g.add("PreviewAny", 1260, y, size=(300, 200), source=(n, 1))
    return g


@wf
def w06_pose() -> WF:
    """Example 06: pose."""
    g = WF()
    note(
        g,
        "Pose estimation, drawn as pose ControlNets need it (`style` openpose). Top-down models "
        "(rtmpose/vitpose/dwpose) need person boxes, the one-stage rtmo-m finds people itself (the detector node on "
        "the left feeds the others). "
        "dwpose-l is the same network as the DWPose of comfyui_controlnet_aux (dw-ll), so those two compare "
        "like for like; switch `model` to rtmw-x for whole body.",
    )
    img = load(g, "scene.png", 0, 0)
    det = g.add(
        "FastforksDetect",
        0,
        400,
        size=(330, 260),
        title="person detector (feeds top-down models)",
        model="rtmdet-m-person",
        image=(img, 0),
    )
    for k, m in enumerate(["rtmo-m", "rtmpose-m", "vitpose-plus-small", "dwpose-l"]):
        y = k * 420
        vals: dict[str, Any] = {"model": m, "image": (img, 0)}
        if m != "rtmo-m":
            vals["detections"] = (det, 1)
        n = g.add("FastforksPose", 380, y, size=(330, 260), title=role("FastforksPose", k), **vals)
        preview(g, n, 740, y)
    other(g, "DWPreprocessor", 1160, 0, "controlnet_aux: DWPose", (img, 0))
    other(g, "OpenposePreprocessor", 1160, 420, "controlnet_aux: OpenPose", (img, 0))
    return g


@wf
def w07_upscale() -> WF:
    """Example 07: upscale."""
    g = WF()
    note(
        g,
        "4x upscaling of a small image (here example.png scaled down to a quarter; load your own small image and "
        "delete or bypass Upscale Image By): GAN (Real-ESRGAN), light CNN (SPAN), transformer (SwinIR). "
        "tile limits memory; 0 runs one pass.",
    )
    full = load(g, "example.png", 0, 0)
    img = g.add("ImageScaleBy", 0, 400, size=(300, 100), upscale_method="lanczos", scale_by=0.25, image=(full, 0))
    shootout(
        g,
        "FastforksUpscale",
        "image",
        [{"model": m} for m in ("realesrgan-x4plus", "realesr-general-x4v3", "span-x4", "swinir-m-x4-real")],
        img=img,
        step=480,
    )
    # ComfyUI's own upscale-model nodes with the same Real-ESRGAN checkpoint (models/upscale_models)
    up = g.add("UpscaleModelLoader", 1160, 0, size=(300, 60), third_party=True, model_name="RealESRGAN_x4plus.pth")
    other(
        g,
        "ImageUpscaleWithModel",
        1160,
        120,
        "ComfyUI built-in: RealESRGAN_x4plus",
        (img, 0),
        extra={"upscale_model": (up, 0)},
    )
    return g


@wf
def w08_interpolation() -> WF:
    """Example 08: interpolation."""
    g = WF()
    note(
        g,
        "Frame interpolation: four frames are batched, each model doubles the frame count "
        "(multiplier 2; raise it for slow motion). The preview shows the frames; use Save Image/Video nodes "
        "to export. The other pack's RIFE is version 4.9 and ours 4.26, so they are different networks, not a "
        "speed test: run on the same RIFE version, fastforks is no faster (about 0.9x), its gain here is "
        "FILM (about 10x).",
    )
    ys = [0, 360, 720, 1080]
    imgs = [load(g, f"clip{i}.png", 0, y) for i, y in enumerate(ys)]
    b = g.add("ImageBatch", 330, 0, size=(200, 50), image1=(imgs[0], 0), image2=(imgs[1], 0))
    b = g.add("ImageBatch", 330, 120, size=(200, 50), image1=(b, 0), image2=(imgs[2], 0))
    b = g.add("ImageBatch", 330, 240, size=(200, 50), image1=(b, 0), image2=(imgs[3], 0))
    for k, m in enumerate(["rife-4.26", "film", "ema-vfi-small", "rife-4.25-lite"]):
        y = k * 520
        n = g.add(
            "FastforksInterpolate",
            600,
            y,
            size=(330, 260),
            title=role("FastforksInterpolate", k),
            model=m,
            frames=(b, 0),
        )
        preview(g, n, 960, y)
    other(
        g,
        "RIFE VFI",
        1330,
        0,
        "Frame-Interpolation: RIFE 4.9 (another version than ours)",
        (b, 0),
        link="frames",
        ckpt_name="rife49.pth",
    )
    other(g, "FILM VFI", 1330, 520, "Frame-Interpolation: FILM", (b, 0), link="frames", ckpt_name="film_net_fp32.pt")
    return g


@wf
def w09_stereo() -> WF:
    """Example 09: stereo."""
    g = WF()
    note(
        g,
        "Stereo depth from a left/right pair (rectified): recurrent (RAFT-Stereo, IGEV), cost-volume "
        "(Fast-ACVNet+) and warping transformer (WAFT-Stereo). Output is a disparity visualisation.",
    )
    left = load(g, "stereo_left.png", 0, 0)
    right = load(g, "stereo_right.png", 0, 400)
    for k, m in enumerate(
        ["raft-stereo-middlebury", "igev-stereo-middlebury", "fast-acvnet-plus-generalization", "waft-stereo-s"]
    ):
        y = k * 420
        n = g.add(
            "FastforksStereo",
            380,
            y,
            size=(330, 260),
            title=role("FastforksStereo", k),
            model=m,
            left=(left, 0),
            right=(right, 0),
        )
        preview(g, n, 740, y)
    return g


@wf
def w10_optical_flow() -> WF:
    """Example 10: optical flow."""
    g = WF()
    note(
        g,
        "Optical flow between neighbouring frames (colour-coded) and, bottom, a warp: frame 1 is pushed "
        "along the flow of the chosen model, so a good flow gives a copy of frame 2. "
        "Compare RAFT, SEA-RAFT, GMFlow and WAFT. The controlnet_aux GMFlow branch is resized to 848 x 480 first: "
        "that pack does not pad, and its scale-1 model fails on sizes that are not multiples of 16.",
    )
    imgs = [load(g, f"clip{i}.png", 0, i * 360) for i in range(3)]
    b = g.add("ImageBatch", 330, 0, size=(200, 50), image1=(imgs[0], 0), image2=(imgs[1], 0))
    b = g.add("ImageBatch", 330, 120, size=(200, 50), image1=(b, 0), image2=(imgs[2], 0))
    for k, m in enumerate(["raft-small", "sea-raft-s", "gmflow-scale1-mixdata", "waft-a1"]):
        y = k * 360
        n = g.add("FastforksFlow", 600, y, size=(330, 260), title=role("FastforksFlow", k), model=m, frames=(b, 0))
        preview(g, n, 960, y)
        if k == 0:
            w = g.add("FastforksWarp", 1300, y, size=(200, 50), image=(b, 0), flow=(n, 1))
            preview(g, w, 1540, y)
    sc = g.add(  # the pack does not pad: gmflow-scale1 asserts that width and height are multiples of 16
        "ImageScale", 1000, 720, size=(240, 130), image=(b, 0), upscale_method="bilinear", width=848, height=480
    )
    other(
        g,
        "Unimatch_OptFlowPreprocessor",
        1330,
        720,
        "controlnet_aux: GMFlow",
        (sc, 0),
        out=1,
        ckpt_name="gmflow-scale1-mixdata.pth",
    )
    return g


@wf
def w11_edges(*, commercial: bool = False) -> WF:
    """Example 11: line art and edges (`commercial`: only the models the commercial pack has)."""
    g = WF()
    models = ["anyline", "hed", "teed", "mlsd"]
    if commercial:
        text = (
            "Line art and edge maps (white on black), the hints of soft-edge and M-LSD ControlNets: "
            "AnyLine, HED, TEED (soft edges) and M-LSD (straight line segments)."
        )
    else:
        models = ["lineart [non-commercial]", "lineart-anime [non-commercial]", *models]
        text = (
            "Line art and edge maps (white on black), the hints of lineart, soft-edge and M-LSD ControlNets: "
            "lineart, anime line art, AnyLine, HED, TEED (soft edges) and M-LSD (straight line segments)."
        )
    note(g, text)
    img = load(g, "example.png", 0, 0)
    shootout(g, "FastforksEdges", "image", [{"model": m} for m in models], img=img, step=380)
    return g


@wf
def w12_inpaint() -> WF:
    """Example 12: inpainting and object removal."""
    g = WF()
    note(
        g,
        "Inpainting with LaMa. Top: the object under a click (Segment, SAM 2.1) is removed; the mask is grown a "
        "little so no outline is left. Bottom: a 200 x 200 square near the centre of a 768 px image is filled. "
        "To paint your own mask, open the image in the mask editor (right-click > Open in MaskEditor) "
        "and connect the MASK output of Load Image to `mask` instead.",
    )
    img = load(g, "example.png", 0, 0)
    seg = g.add(
        "FastforksSegment",
        380,
        0,
        size=(330, 230),
        title="object under the click",
        image=(img, 0),
        positive_points="384,384",
    )
    grow = g.add("GrowMask", 740, 0, size=(240, 80), mask=(seg, 0), expand=12)
    n = g.add("FastforksInpaint", 1010, 0, size=(330, 230), title="remove the object", image=(img, 0), mask=(grow, 0))
    preview(g, grow, 1010, 300, mask=True)
    preview(g, n, 1370, 0)
    red = g.add("ImageToMask", 380, 560, size=(240, 80), image=(img, 0), channel="red")
    base = g.add(  # an empty mask of the image's own size, whatever the image is
        "MaskComposite", 380, 640, size=(240, 130), destination=(red, 0), source=(red, 0), _widgets=[0, 0, "subtract"]
    )
    box = g.add("SolidMask", 380, 780, size=(240, 100), value=1.0, width=200, height=200)
    sq = g.add(
        "MaskComposite",
        740,
        640,
        size=(240, 130),
        destination=(base, 0),
        source=(box, 0),
        _widgets=[284, 284, "add"],  # x, y (they would clash with the node position), operation
    )
    n = g.add("FastforksInpaint", 1010, 640, size=(330, 230), title="fill a square", image=(img, 0), mask=(sq, 0))
    preview(g, n, 1370, 640)
    return g


@wf
def w13_segment_like() -> WF:
    """Example 13: segment like a reference."""
    g = WF()
    note(
        g,
        "Segment like a reference (INSID3): one example image with a mask of a concept (here the object under a "
        "click on example.png, from Segment) finds the same concept in other images, no prompt per image. "
        "Batch more reference images and masks (one mask each) for a broader concept.",
    )
    ref = load(g, "example.png", 0, 0)
    seg = g.add(
        "FastforksSegment",
        380,
        0,
        size=(330, 230),
        title="reference mask (click)",
        image=(ref, 0),
        positive_points="384,384",
    )
    preview(g, seg, 740, 0, mask=True)
    imgs = [load(g, f"clip{i}.png", 0, 420 + i * 360) for i in range(3)]
    b = g.add("ImageBatch", 380, 420, size=(200, 50), image1=(imgs[0], 0), image2=(imgs[1], 0))
    b = g.add("ImageBatch", 380, 540, size=(200, 50), image1=(b, 0), image2=(imgs[2], 0))
    n = g.add(
        "FastforksSegmentLike",
        620,
        420,
        size=(330, 230),
        image=(b, 0),
        reference_image=(ref, 0),
        reference_mask=(seg, 0),
    )
    preview(g, n, 980, 420, mask=True)
    return g


@wf
def w14_video_matte() -> WF:
    """Example 14: video matting."""
    g = WF()
    note(
        g,
        "Video matting (MatAnyone, non-commercial weights): a mask of the first frame (here the object under a "
        "click on the bear, from Segment; move the click to pick another object) is followed through the clip, "
        "giving an alpha per frame. Only the first mask of a batch is used. Frames are read one at a time, "
        "so long clips fit.",
    )
    imgs = [load(g, f"clip{i}.png", 0, i * 360) for i in range(4)]
    b = g.add("ImageBatch", 330, 0, size=(200, 50), image1=(imgs[0], 0), image2=(imgs[1], 0))
    b = g.add("ImageBatch", 330, 120, size=(200, 50), image1=(b, 0), image2=(imgs[2], 0))
    b = g.add("ImageBatch", 330, 240, size=(200, 50), image1=(b, 0), image2=(imgs[3], 0))
    first = g.add(
        "FastforksSegment",
        600,
        0,
        size=(330, 230),
        title="first-frame mask (click)",
        image=(imgs[0], 0),
        positive_points="280,290",
    )
    n = g.add("FastforksVideoMatte", 960, 0, size=(330, 230), frames=(b, 0), mask=(first, 0))
    preview(g, n, 1320, 0, slot=1, mask=True)
    return g


@wf
def w15_structure_from_motion() -> WF:
    """Example 15: structure from motion (a folder of photos to a COLMAP model)."""
    g = WF()
    note(
        g,
        "Structure from motion from a folder of photos: retrieval picks the likely pairs, the matcher (RoMa, LoMa, "
        "LightGlue, ...) matches them, pycolmap maps. Writes a COLMAP model (cameras, poses, sparse cloud) under "
        "output/fastforks/sfm_00001 and returns its path and statistics. Put your photos into ComfyUI's "
        "input/sfm_photos folder (or type another folder of input/); it is a batch job of minutes. Needs pycolmap "
        "(pip line in the README).",
    )
    sfm = g.add("FastforksSfM", 0, 0, size=(400, 420), images_folder="sfm_photos", filename_prefix="fastforks/sfm")
    g.add("PreviewAny", 460, 0, size=(300, 120), source=(sfm, 0), title="model path")
    g.add("PreviewAny", 460, 200, size=(300, 200), source=(sfm, 1), title="statistics")
    return g


@wf
def w16_match_pair() -> WF:
    """Example 16: matching two images."""
    g = WF()
    note(
        g,
        "Dense / sparse matching of two views (RoMa v2, LoMa, LoFTR, ALIKED + LightGlue): the lines join the "
        "matched points (green = geometrically consistent, red = outliers), the JSON holds the points. Try two "
        "frames of one clip. The homography and the relative pose come from the same matches.",
    )
    a = load(g, "clip0.png", 0, 0)
    b = load(g, "clip3.png", 0, 360)
    for k, m in enumerate(["romav2", "loftr-outdoor"]):
        y = k * 420
        n = g.add(
            "FastforksMatch",
            380,
            y,
            size=(330, 260),
            title=role("FastforksMatch", k),
            model=m,
            image1=(a, 0),
            image2=(b, 0),
        )
        preview(g, n, 740, y)
        g.add("PreviewAny", 1070, y, size=(300, 120), source=(n, 2), title="homography")
        g.add("PreviewAny", 1070, y + 150, size=(300, 200), source=(n, 3), title="pose")
    return g


@wf
def w17_volume_segmentation() -> WF:
    """Example 17: 3D medical volume segmentation."""
    g = WF()
    note(
        g,
        "TotalSegmentator on a CT / MR volume: put a .nii / .nii.gz file (here ct.nii.gz) or a DICOM series folder "
        "into ComfyUI's input folder and type its name. "
        "The labels are written as NIfTI (spacing and orientation kept) under output/fastforks; the preview shows "
        "one slice, the JSON lists the classes found.",
    )
    n = g.add("FastforksVolumeSegment", 0, 0, size=(400, 340), volume_path="ct.nii.gz")
    preview(g, n, 460, 0, slot=2)
    g.add("PreviewAny", 460, 400, size=(300, 160), source=(n, 1), title="classes")
    note(
        g,
        "Volume post-processing (no model): drops islands under 5 ml, keeps each label's largest part, fills holes, "
        "measures every class (millilitres, bounding box, centroid in mm, mean HU) and writes one STL mesh per class "
        "under output/fastforks/organs_meshes_00001 (scanner coordinates in mm: open them together in 3D Slicer, "
        "Blender or MeshLab).",
        x=860,
    )
    p = g.add(
        "FastforksVolumePost",
        860,
        0,
        size=(400, 380),
        labels_path=(n, 0),
        label_names=(n, 1),
        volume_path="ct.nii.gz",
        min_ml=5.0,
        largest=True,
        fill_holes=True,
        meshes="stl",
        filename_prefix="fastforks/organs",
    )
    preview(g, p, 1320, 0, slot=3)
    g.add("PreviewAny", 1320, 400, size=(360, 260), source=(p, 1), title="statistics")
    g.add("PreviewAny", 1320, 720, size=(360, 100), source=(p, 2), title="mesh folder")
    return g


@wf
def w20_multiview_mesh() -> WF:
    """Example 20: a mesh from a few views of one scene."""
    g = WF()
    note(
        g,
        "Multi-view mesh: the model (here MapAnything, Apache-2.0; VGGT, LingBot-Map, ... in the dropdown) predicts "
        "depth and cameras of the batched views, the depth maps are fused (TSDF) and meshed (marching cubes). The GLB "
        "lands under output/fastforks/mesh_00001.glb and shows in Preview 3D: open it in Blender or any glTF viewer. "
        "Use views from around the scene (here clip0..clip3); more views give a fuller mesh.",
    )
    imgs = [load(g, f"clip{i}.png", 0, y) for i, y in enumerate([0, 360, 720, 1080])]
    b = g.add("ImageBatch", 330, 0, size=(200, 50), image1=(imgs[0], 0), image2=(imgs[1], 0))
    b = g.add("ImageBatch", 330, 120, size=(200, 50), image1=(b, 0), image2=(imgs[2], 0))
    b = g.add("ImageBatch", 330, 240, size=(200, 50), image1=(b, 0), image2=(imgs[3], 0))
    n = g.add("FastforksMultiviewMesh", 600, 0, size=(380, 520), model="mapanything-apache", images=(b, 0))
    preview(g, n, 1020, 0)
    g.add("PreviewAny", 1020, 400, size=(300, 100), source=(n, 2), title="mesh path")
    g.add("PreviewAny", 1020, 560, size=(300, 200), source=(n, 1), title="cameras")
    preview_3d(g, n, 1360, 0, slot=3)
    return g


@wf
def w21_video_scene() -> WF:
    """Example 21: a video to a 3D scene (keyframes, cameras, COLMAP export, mesh)."""
    g = WF()
    note(
        g,
        "Video to 3D scene: put the frames of a video (.png / .jpg, e.g. from ffmpeg -i clip.mp4 "
        "input/video_frames/%05d.png) into ComfyUI's input/video_frames folder. Keyframes are picked by camera "
        "motion, the model runs on overlapping windows of them and the windows are joined into one scene. Writes "
        "a COLMAP scene (images, cameras, poses, points: for gsplat / nerfstudio training) under "
        "output/fastforks/video_scene_00001 and a GLB mesh (shown in Preview 3D). Scale long 4K videos down "
        "first; it is a batch job.",
    )
    n = g.add("FastforksVideoScene", 0, 0, size=(400, 520), model="mapanything-apache", frames_folder="video_frames")
    preview(g, n, 460, 0)
    g.add("PreviewAny", 460, 400, size=(300, 100), source=(n, 2), title="scene folder")
    g.add("PreviewAny", 460, 560, size=(300, 100), source=(n, 3), title="mesh path")
    g.add("PreviewAny", 460, 720, size=(300, 200), source=(n, 1), title="cameras")
    preview_3d(g, n, 800, 0, slot=4)
    return g


@wf
def w18_panorama_measure() -> WF:
    """Example 18: stitching a panorama and measuring an object."""
    g = WF()
    note(
        g,
        "Panorama: three overlapping photos from one spot (pano0.png .. pano2.png, turn the camera between shots) "
        "are matched and blended; the JSON holds the cameras. Measure: the object under a click on example.png "
        "(Segment) gets its dimensions from DA3 Metric. Set focal_px to your camera "
        "focal length in pixels for scale. Add point pairs in `between` for distances.",
    )
    imgs = [load(g, f"pano{i}.png", 0, i * 360) for i in range(3)]
    b = g.add("ImageBatch", 330, 0, size=(200, 50), image1=(imgs[0], 0), image2=(imgs[1], 0))
    b = g.add("ImageBatch", 330, 120, size=(200, 50), image1=(b, 0), image2=(imgs[2], 0))
    pano = g.add("FastforksStitch", 600, 0, size=(330, 300), images=(b, 0))
    preview(g, pano, 960, 0)
    g.add("PreviewAny", 960, 340, size=(300, 160), source=(pano, 2), title="cameras")
    y = 1140
    img = load(g, "example.png", 0, y)
    seg = g.add(
        "FastforksSegment", 380, y, size=(330, 230), title="object (click)", image=(img, 0), positive_points="384,384"
    )
    m = g.add("FastforksMeasure", 740, y, size=(330, 300), image=(img, 0), mask=(seg, 0), model="da3metric-large")
    preview(g, m, 1100, y)
    g.add("PreviewAny", 1100, y + 340, size=(300, 160), source=(m, 1), title="measurements")
    return g


@wf
def w19_stabilize_two_photos() -> WF:
    """Example 19: video stabilization and depth from two photos."""
    g = WF()
    note(
        g,
        "Stabilize: optical flow follows the camera through the frames (clip0.png .. clip3.png), the smoothed path "
        "is applied and the borders are cropped. Depth from two photos: two shots of one scene from a step apart "
        "(here rig_left0.png and rig_right0.png, a sideways step) are matched, rectified and run through a stereo "
        "net; give focal_px and the baseline for metric depth and a point cloud.",
    )
    imgs = [load(g, f"clip{i}.png", 0, i * 360) for i in range(4)]
    b = g.add("ImageBatch", 330, 0, size=(200, 50), image1=(imgs[0], 0), image2=(imgs[1], 0))
    b = g.add("ImageBatch", 330, 120, size=(200, 50), image1=(b, 0), image2=(imgs[2], 0))
    b = g.add("ImageBatch", 330, 240, size=(200, 50), image1=(b, 0), image2=(imgs[3], 0))
    st = g.add("FastforksStabilize", 600, 0, size=(330, 300), frames=(b, 0))
    preview(g, st, 960, 0)
    g.add("PreviewAny", 960, 340, size=(300, 160), source=(st, 2), title="stats")
    first = load(g, "rig_left0.png", 0, 1440)
    second = load(g, "rig_right0.png", 0, 1800)
    d = g.add("FastforksTwoPhotoDepth", 600, 760, size=(330, 360), first=(first, 0), second=(second, 0))
    preview(g, d, 960, 760)
    g.add("PreviewAny", 960, 1100, size=(300, 160), source=(d, 1), title="cameras")
    return g


@wf
def w22_video_people() -> WF:
    """Example 22: tracked objects, tracked poses and anonymised faces in a video."""
    g = WF()
    note(
        g,
        "People in a video (clip0.png .. clip3.png, consecutive frames): Track and segment finds the named classes "
        "in every frame, gives each object one id over the clip and segments it (SAM 2; one colour per id). Track "
        "poses keeps one id per person, smooths the keypoints over time and writes OpenPose JSON (person_id = "
        "id). Anonymize blurs every face; with video on, a face the detector misses in a few frames stays covered.",
    )
    imgs = [load(g, f"clip{i}.png", 0, i * 360) for i in range(4)]
    b = g.add("ImageBatch", 330, 0, size=(200, 50), image1=(imgs[0], 0), image2=(imgs[1], 0))
    b = g.add("ImageBatch", 330, 120, size=(200, 50), image1=(b, 0), image2=(imgs[2], 0))
    b = g.add("ImageBatch", 330, 240, size=(200, 50), image1=(b, 0), image2=(imgs[3], 0))
    seg = g.add("FastforksTrackSegment", 600, 0, size=(330, 380), frames=(b, 0))
    preview(g, seg, 960, 0)
    g.add("PreviewAny", 1290, 0, size=(300, 200), source=(seg, 2), title="tracks")
    pose = g.add("FastforksTrackPoses", 600, 460, size=(330, 380), frames=(b, 0))
    preview(g, pose, 960, 460)
    g.add("PreviewAny", 1290, 460, size=(300, 200), source=(pose, 2), title="openpose")
    anon = g.add("FastforksAnonymize", 600, 920, size=(330, 380), images=(b, 0), video=True)
    preview(g, anon, 960, 920)
    return g


@wf
def w23_localize_changes_curate() -> WF:
    """Example 23: localising a photo in an SfM model, change detection and curating a photo folder."""
    g = WF()
    note(
        g,
        "Localize: the pose of a new photo of a scene (sfm_query.png) in the COLMAP model Structure from motion "
        "(the structure-from-motion example) wrote to output/fastforks/sfm_00001; retrieval picks the model photos to "
        "match, the JSON holds the "
        "camera pose and inliers. Change detection: two photos of one place from about the same spot "
        "(before.png, after.png) are aligned and compared; the preview tints and boxes what changed. Curate: "
        "near-duplicates and outliers of the input/sfm_photos folder (lists only; no file is deleted).",
    )
    q = load(g, "sfm_query.png", 0, 0)
    loc = g.add("FastforksLocalize", 380, 0, size=(330, 380), images=(q, 0))
    g.add("PreviewAny", 740, 0, size=(300, 200), source=(loc, 0), title="poses")
    y = 460
    a = load(g, "before.png", 0, y)
    b = load(g, "after.png", 0, y + 360)
    ch = g.add("FastforksChangeDetection", 380, y, size=(330, 380), before=(a, 0), after=(b, 0))
    preview(g, ch, 740, y, slot=2)
    preview(g, ch, 740, y + 340, slot=0, mask=True)
    g.add("PreviewAny", 1070, y, size=(300, 200), source=(ch, 4), title="changes")
    y = 1320
    cur = g.add("FastforksCurate", 380, y, size=(330, 330), images_folder="sfm_photos")
    g.add("PreviewAny", 740, y, size=(300, 200), source=(cur, 0), title="report")
    return g


@wf
def w24_photo_effects_remove() -> WF:
    """Example 24: refocus, relight and a parallax clip from one photo; an object removed from a video."""
    g = WF()
    note(
        g,
        "One photo (example.png): Refocus blurs by depth (focus: a pixel 'x,y', a nearness 0-1, or empty = the "
        "subject). Relight shades it with a new light from the normals (no cast shadows). Parallax renders a short "
        "camera move from its depth; the holes are stretched or filled with LaMa. Remove video objects "
        "(clip0.png .. clip3.png): SAM 2 tracks the named object, its background is copied from other frames along "
        "the optical flow and only what no frame shows is filled with LaMa.",
    )
    img = load(g, "example.png", 0, 0)
    rf = g.add("FastforksRefocus", 380, 0, size=(330, 300), image=(img, 0))
    preview(g, rf, 740, 0)
    rl = g.add("FastforksRelight", 380, 360, size=(330, 380), image=(img, 0), model="lotus-normal-d-v1-1")
    preview(g, rl, 740, 360)
    px = g.add("FastforksParallax", 380, 800, size=(330, 340), image=(img, 0), model="da3metric-large")
    preview(g, px, 740, 800)
    g.add("PreviewAny", 1070, 800, size=(300, 160), source=(px, 2), title="cameras")
    y = 1300
    imgs = [load(g, f"clip{i}.png", 0, y + i * 360) for i in range(4)]
    b = g.add("ImageBatch", 330, y, size=(200, 50), image1=(imgs[0], 0), image2=(imgs[1], 0))
    b = g.add("ImageBatch", 330, y + 120, size=(200, 50), image1=(b, 0), image2=(imgs[2], 0))
    b = g.add("ImageBatch", 330, y + 240, size=(200, 50), image1=(b, 0), image2=(imgs[3], 0))
    rm = g.add("FastforksRemoveObjects", 600, y, size=(330, 420), frames=(b, 0), text="person", detector="dfine-l-coco")
    preview(g, rm, 960, y)
    preview(g, rm, 960, y + 360, slot=1, mask=True)
    return g


@wf
def w25_scan_document_codes() -> WF:
    """Example 25: a photo of a page scanned (found, rectified, upright, read); barcodes / QR codes decoded."""
    g = WF()
    note(
        g,
        "A photo of a document page (example.png): Scan document finds the page (BiRefNet lite), rectifies its "
        "perspective, turns it upright (PP-LCNet) and reads it (PP-OCRv5). Switch on dewarp for curved pages (UVDoc), "
        "clean = binarize for a black-on-white page, codes for the barcodes on it. Scan codes decodes barcodes and QR "
        "/ Data Matrix codes in any image on the CPU (tapirscan: pip install tapirscan).",
    )
    img = load(g, "example.png", 0, 0)
    sc = g.add("FastforksScanDocument", 380, 0, size=(330, 380), image=(img, 0))
    preview(g, sc, 740, 0)
    g.add("PreviewAny", 1070, 0, size=(300, 200), source=(sc, 1), title="text")
    g.add("PreviewAny", 1070, 240, size=(300, 200), source=(sc, 2), title="scan")
    cd = g.add("FastforksScanCodes", 380, 440, size=(330, 220), image=(img, 0))
    preview(g, cd, 740, 440)
    g.add("PreviewAny", 1070, 480, size=(300, 160), source=(cd, 1), title="codes")
    return g


@wf
def w26_calibrate_merge_mosaic() -> WF:
    """Example 26: a camera calibrated from chessboard photos, an exposure bracket merged, a flat wall mosaicked."""
    g = WF()
    note(
        g,
        "Calibrate: photos of a printed chessboard (board0.png .. board3.png; better 10-20, tilted, also near the "
        "image corners); set columns x rows to its inner corners and the square size, save_as writes an OpenCV / "
        "ROS / Kalibr file. Merge photos: an exposure bracket (bracket0.png .. bracket2.png, dark to bright) fused "
        "into one photo; switch merge for focus stacks, noisy bursts or a clean plate. Mosaic: overlapping photos "
        "of a flat scene (flat0.png .. flat2.png: a wall, a whiteboard, a map).",
    )
    for row, (stem, n) in enumerate((("board", 4), ("bracket", 3), ("flat", 3))):
        y = row * 900
        imgs = [load(g, f"{stem}{i}.png", 0, y + i * 220) for i in range(n)]
        b = g.add("ImageBatch", 330, y, size=(200, 50), image1=(imgs[0], 0), image2=(imgs[1], 0))
        for i, img in enumerate(imgs[2:]):
            b = g.add("ImageBatch", 330, y + 120 * (i + 1), size=(200, 50), image1=(b, 0), image2=(img, 0))
        if stem == "board":
            node = g.add("FastforksCalibrateBoard", 600, y, size=(330, 300), images=(b, 0))
            preview(g, node, 960, y)
            g.add("PreviewAny", 1290, y, size=(300, 300), source=(node, 1), title="calibration")
            continue
        typ = "FastforksMergePhotos" if stem == "bracket" else "FastforksMosaic"
        node = g.add(typ, 600, y, size=(330, 300), images=(b, 0))
        preview(g, node, 960, y)
        preview(g, node, 960, y + 340, slot=1, mask=True)
        g.add("PreviewAny", 1290, y, size=(300, 200), source=(node, 2), title="info")
    return g


def clip_batch(g: WF, n: int = 4) -> Node:
    """The frames clip0.png .. clip{n-1}.png as one image batch."""
    imgs = [load(g, f"clip{i}.png", 0, i * 360) for i in range(n)]
    b = g.add("ImageBatch", 330, 0, size=(200, 50), image1=(imgs[0], 0), image2=(imgs[1], 0))
    for i, img in enumerate(imgs[2:], 1):
        b = g.add("ImageBatch", 330, 120 * i, size=(200, 50), image1=(b, 0), image2=(img, 0))
    return b


@wf
def w27_track_retrieve_splat() -> WF:
    """Example 27: objects tracked over a clip, similar images retrieved, Gaussian splats from the frames."""
    g = WF()
    note(
        g,
        "Four frames of one clip (clip0.png .. clip3.png). Track objects: the named classes get one id over the clip "
        "(boxes; the JSON holds the tracks). Retrieve similar images: the nearest neighbours of each frame by "
        "global descriptor (pairs mode lists the pairs a matcher should try). Gaussian splats from photos: AnySplat "
        "predicts a 3D Gaussian scene from the unposed views without training; the .ply opens in SuperSplat / "
        "gsplat and shows in Preview 3D. Use views of one scene; more views from around it give more.",
    )
    b = clip_batch(g)
    tr = g.add("FastforksTrackObjects", 600, 0, size=(330, 380), frames=(b, 0))
    preview(g, tr, 960, 0)
    g.add("PreviewAny", 1290, 0, size=(300, 200), source=(tr, 1), title="tracks")
    rt = g.add("FastforksRetrieveImages", 600, 460, size=(330, 300), image=(b, 0))
    g.add("PreviewAny", 960, 460, size=(300, 200), source=(rt, 0), title="neighbours")
    sp = g.add("FastforksGaussians", 600, 840, size=(330, 300), images=(b, 0))
    preview(g, sp, 960, 840, slot=1)
    g.add("PreviewAny", 1290, 840, size=(300, 100), source=(sp, 0), title="ply path")
    preview_3d(g, sp, 1290, 1000, slot=2)
    return g


@wf
def w28_camera_geometry() -> WF:
    """Example 28: a camera tracked with RGB-D odometry, a hand-eye calibration and a bundle adjustment."""
    g = WF()
    note(
        g,
        "Three geometry tools that read their data from ComfyUI's input folder. Track camera: RGB-D odometry over "
        "frames clip0.png .. clip3.png with one depth file per frame in input/depth (set fx, fy, cx, cy to your "
        "camera); the JSON is the trajectory. Hand-eye calibration: input/hand_eye.json holds the robot poses and "
        "the board poses the camera saw; eye in hand or eye to hand gives the camera transform. Bundle adjustment: "
        "a BAL problem file (input/problem.txt or .txt.bz2) is refined (cameras, points, optionally focal length "
        "and distortion).",
    )
    b = clip_batch(g)
    tc = g.add("FastforksTrackCamera", 600, 0, size=(330, 520), images=(b, 0))
    g.add("PreviewAny", 960, 0, size=(300, 300), source=(tc, 0), title="trajectory")
    he = g.add("FastforksHandEyeCalibration", 600, 600, size=(330, 160))
    g.add("PreviewAny", 960, 600, size=(300, 300), source=(he, 0), title="calibration")
    ba = g.add("FastforksBundleAdjust", 600, 960, size=(330, 200))
    g.add("PreviewAny", 960, 960, size=(300, 300), source=(ba, 0), title="result")
    return g


@wf
def w29_image_to_3d() -> WF:
    """Example 29: one object photo to a coloured mesh (TripoSR), cut out by Remove background."""
    g = WF()
    note(
        g,
        "Image to 3D mesh: one photo of a single object (here example.png; use a photo of one object) becomes a "
        "coloured triangle mesh in well under a second (TripoSR, MIT). Remove background's mask (or an RGBA image) "
        "lets the node cut the object out and centre it on grey as the model expects. "
        "The GLB lands under "
        "output/fastforks/object_00001.glb and shows in Preview 3D; set `size` to give its longest side in m or mm "
        "(the model's own scale is arbitrary).",
    )
    img = load(g, "example.png", 0, 0)
    rb = g.add("FastforksRemoveBackground", 320, 400, size=(330, 230), image=(img, 0), model="birefnet-lite")
    n = g.add("FastforksImageTo3D", 600, 0, size=(380, 400), image=(img, 0), mask=(rb, 1))
    g.add("PreviewAny", 1020, 0, size=(300, 100), source=(n, 0), title="mesh path")
    preview_3d(g, n, 1020, 160, slot=1)
    return g


@wf
def w30_controlnet_preprocessors() -> WF:
    """Example 30: the ControlNet conditioning images of one photo (depth, normals, edges, pose, segmentation)."""
    g = WF()
    note(
        g,
        "One photo, five conditioning images for ControlNet: depth, surface normals, soft edges (HED), a pose skeleton "
        "and an ADE20K segmentation map. Wire any IMAGE output into ComfyUI's Apply ControlNet instead of the preview. "
        "Every node takes a `model` dropdown (depth 32 models, normals, edges, pose, 25 semantic segmenters).",
    )
    img = load(g, "example.png", 0, 0)
    cases: list[tuple[str, str, dict[str, Any]]] = [
        ("FastforksDepth", "depth", {"model": "depth-anything-v2-s"}),
        ("FastforksNormals", "normals", {"model": "lotus-normal-d-v1-1"}),
        ("FastforksEdges", "soft edges", {"model": "hed"}),
        ("FastforksPose", "pose skeleton", {"model": "dwpose-l"}),
        ("FastforksSemanticSegment", "segmentation map", {"model": "segnext-mscan-t-ade20k"}),
    ]
    for k, (typ, title, vals) in enumerate(cases):
        n = g.add(typ, 380, k * 400, size=(330, 260), title=title, image=(img, 0), **vals)
        preview(g, n, 740, k * 400)
    return g


@wf
def w31_portrait_blur() -> WF:
    """Example 31: a blurred background behind a sharp subject."""
    g = WF()
    note(
        g,
        "Portrait mode: Remove background gives the subject's alpha; the photo is blurred (ComfyUI's Image Blur) and "
        "the sharp photo is composited back through the alpha, softened with Grow Mask. Raise `blur_radius` for a "
        "stronger blur; switch `model` to ben2 or birefnet for finer hair.",
    )
    img = load(g, "example.png", 0, 0)
    rb = g.add("FastforksRemoveBackground", 380, 0, size=(330, 230), image=(img, 0), model="birefnet-lite")
    blur = g.add("ImageBlur", 380, 320, size=(300, 110), image=(img, 0), blur_radius=24, sigma=12.0)
    soft = g.add("GrowMask", 740, 0, size=(240, 80), mask=(rb, 1), expand=-2)
    out = g.add(
        "ImageCompositeMasked",
        1040,
        0,
        size=(300, 150),
        destination=(blur, 0),
        source=(img, 0),
        mask=(soft, 0),
    )
    preview(g, rb, 740, 160, slot=1, mask=True)
    preview(g, out, 1380, 0)
    return g


@wf
def w32_upscale_faces() -> WF:
    """Example 32: upscale a photo 4x, then restore its faces."""
    g = WF()
    note(
        g,
        "Real-ESRGAN x4 upscaling, then GFPGAN on the faces of the result. The two branches show what the face model "
        "adds: the top is the plain upscale, the bottom restores the faces afterwards. Swap `model` for DAT, SwinIR, "
        "HAT or any of the 30 upscalers; `tile` bounds the memory.",
    )
    img = load(g, "example.png", 0, 0)
    up = g.add("FastforksUpscale", 380, 0, size=(330, 200), image=(img, 0), model="realesrgan-x4plus", tile=512)
    fr = g.add("FastforksFaceRestore", 740, 360, size=(330, 280), image=(up, 0), model="gfpgan-v1.4")
    preview(g, up, 740, 0)
    preview(g, fr, 1100, 360)
    return g


@wf
def w33_mask_by_words() -> WF:
    """Example 33: a mask from a phrase, then the object removed."""
    g = WF()
    note(
        g,
        "Segment by words: CLIPSeg turns the phrase in `text` into a mask (edit it: 'dress', 'person', 'hair'), "
        "Grow Mask widens it a little and LaMa fills the hole. Replace the phrase node with Segment (SAM) and a click "
        "for a sharper mask (see example 04).",
    )
    img = load(g, "example.png", 0, 0)
    seg = g.add("FastforksSegment", 380, 0, size=(330, 260), image=(img, 0), model="clipseg", text="the dress")
    grow = g.add("GrowMask", 740, 0, size=(240, 80), mask=(seg, 0), expand=10)
    inp = g.add("FastforksInpaint", 1040, 0, size=(330, 200), image=(img, 0), mask=(grow, 0))
    preview(g, seg, 380, 320, mask=True)
    preview(g, inp, 1400, 0)
    return g


@wf
def w34_describe_photo() -> WF:
    """Example 34: tags, classes, text and a text query for one photo."""
    g = WF()
    note(
        g,
        "What is in this photo, four ways: the WD tagger's tags, the top ImageNet classes, a zero-shot choice between "
        "your own labels (edit `text`: comma-separated labels) and the text found in the image. Each result is plain "
        "text, so it can feed any prompt node.",
    )
    img = load(g, "example.png", 0, 0)
    tag = g.add("FastforksTag", 380, 0, size=(330, 220), image=(img, 0), model="wd-eva02-large-tagger-v3")
    cls = g.add("FastforksClassify", 380, 300, size=(330, 200), image=(img, 0), model="convnext_tiny.fb_in22k_ft_in1k")
    tq = g.add(
        "FastforksTextQuery",
        380,
        560,
        size=(330, 300),
        image=(img, 0),
        model="clip-b16-openai-text",
        text="a dress, a dog, a car, a pair of shoes",
        mode="zero_shot",
    )
    ocr = g.add("FastforksOCR", 380, 940, size=(330, 200), image=(img, 0), model="ppocrv5-mobile")
    g.add("PreviewAny", 740, 0, size=(420, 200), source=(tag, 0), title="tags")
    g.add("PreviewAny", 740, 300, size=(420, 200), source=(cls, 0), title="classes")
    g.add("PreviewAny", 740, 560, size=(420, 200), source=(tq, 0), title="zero-shot choice")
    g.add("PreviewAny", 740, 940, size=(420, 200), source=(ocr, 0), title="text in the image")
    return g


@wf
def w35_anomaly_inspection() -> WF:
    """Example 35: what differs from a few reference photos."""
    g = WF()
    note(
        g,
        "Anomaly inspection without training: the first three frames are the 'normal' references (a few good "
        "samples are enough), the fourth is checked. The heat map shows where it looks unlike the references, the "
        "mask thresholds it (`threshold`, 0 = automatic) and the scores rank images. Use your own good and suspect "
        "photos in place of the clip frames.",
    )
    refs = [load(g, f"clip{i}.png", 0, i * 360) for i in range(3)]
    b = g.add("ImageBatch", 330, 0, size=(200, 50), image1=(refs[0], 0), image2=(refs[1], 0))
    b = g.add("ImageBatch", 330, 120, size=(200, 50), image1=(b, 0), image2=(refs[2], 0))
    test = load(g, "clip3.png", 0, 1080)
    an = g.add("FastforksAnomalyInspector", 600, 0, size=(360, 330), references=(b, 0), images=(test, 0))
    preview(g, an, 1000, 0, slot=0, mask=True)
    preview(g, an, 1000, 340, slot=2)
    g.add("PreviewAny", 1000, 680, size=(420, 160), source=(an, 3), title="scores")
    return g


@wf
def w36_find_codes() -> WF:
    """Example 36: barcodes and 2D codes in one image and in a long page."""
    g = WF()
    note(
        g,
        "Scan codes finds barcodes and 2D codes (QR, Data Matrix, EAN / UPC, Code 128 ...) on the CPU (tapirscan: "
        "pip install tapirscan): the preview outlines them, codes holds text, format and corners, first the first "
        "text. Top: one label (codes_single.png). Below: a long page (codes_long.png, 1400 x 3600) is scanned whole, "
        "the node has no tiling and reads at full resolution; the two overlapping crops (ImageCrop) show how to "
        "scan parts of a huge page or scan with a higher effort only where codes are tiny. formats = 1D / 2D / "
        "retail narrows the search and is faster.",
    )
    single = load(g, "codes_single.png", 0, 0)
    sc = g.add("FastforksScanCodes", 380, 0, size=(330, 230), image=(single, 0))
    preview(g, sc, 740, 0)
    g.add("PreviewAny", 1070, 0, size=(300, 200), source=(sc, 1), title="codes")
    g.add("PreviewAny", 1070, 240, size=(300, 100), source=(sc, 2), title="first")
    page = load(g, "codes_long.png", 0, 500)
    whole = g.add("FastforksScanCodes", 380, 500, size=(330, 230), title="whole page", image=(page, 0))
    preview(g, whole, 740, 500)
    g.add("PreviewAny", 1070, 500, size=(300, 200), source=(whole, 1), title="codes")
    for k, y0 in enumerate((0, 1500)):  # two overlapping crops of the long page: 2100 px high each
        y = 1000 + k * 420
        crop = g.add(
            "ImageCrop",
            380,
            y,
            size=(330, 130),
            title=f"crop {k + 1}",
            image=(page, 0),
            _widgets=[1400, 2100, 0, y0],
        )
        n = g.add("FastforksScanCodes", 740, y, size=(330, 230), title=f"crop {k + 1}", image=(crop, 0), effort="high")
        preview(g, n, 1100, y)
        g.add("PreviewAny", 1430, y, size=(300, 200), source=(n, 1), title="codes")
    return g


@wf
def w37_scan_pages_batch() -> WF:
    """Example 37: a batch of page photos scanned to text per page and one combined text."""
    g = WF()
    note(
        g,
        "The multi-page variant of the scan-document example: three photos of text pages (page0.png .. page2.png, "
        "on a table, turned and in "
        "perspective) are batched. Scan document finds each page, rectifies it, turns it upright and reads it: the "
        "pages come out as one image batch, the text as one string (pages separated by a blank line) and the JSON "
        "has one entry per page. Below: plain OCR on the same batch (no page finding) for text the page finder "
        "does not need to cut out; the quads show where each line was read. Switch on dewarp for curved pages.",
    )
    imgs = [load(g, f"page{i}.png", 0, i * 360) for i in range(3)]
    b = g.add("ImageBatch", 330, 0, size=(200, 50), image1=(imgs[0], 0), image2=(imgs[1], 0))
    b = g.add("ImageBatch", 330, 120, size=(200, 50), image1=(b, 0), image2=(imgs[2], 0))
    sc = g.add("FastforksScanDocument", 600, 0, size=(330, 380), image=(b, 0))
    preview(g, sc, 960, 0)
    g.add("PreviewAny", 1290, 0, size=(400, 400), source=(sc, 1), title="all pages: text")
    g.add("PreviewAny", 1290, 440, size=(400, 300), source=(sc, 2), title="scan (per page)")
    ocr = g.add("FastforksOCR", 600, 800, size=(330, 230), image=(b, 0))
    preview(g, ocr, 960, 800, slot=2)
    g.add("PreviewAny", 1290, 800, size=(400, 300), source=(ocr, 0), title="text (no page finding)")
    return g


@wf
def w38_stereo_from_calibration() -> WF:
    """Example 38: stereo depth from a calibrated rig, and from several uncalibrated photos, pair by pair."""
    g = WF()
    note(
        g,
        "Left: calibrate a stereo rig from chessboard photos of both cameras (rig_left0..3 / rig_right0..3), "
        "save_as writes output/fastforks_stereo_opencv.yaml (the kind of file the Stereo node reads as "
        "`calibration`; run once, then type its name). Stereo here reads input/rig_stereo.yaml (the same rig, "
        "calibrated by the stager) and rectifies the unrectified pair itself (output depth = metric, shown as "
        "inverse depth). Right: photos without a rig (sfm_photos/00000..00002): Depth from two photos "
        "matches each ordered pair, estimates the pose, rectifies and runs stereo; 3 images = 6 pairs, depth for "
        "both images of every pair. Camera profile of one photo: Calibrate (intrinsics from the single image). "
        "Gap: the profile of Calibrate / the board file cannot feed focal_px or the Stereo calibration by a link "
        "(JSON text, path typed by hand).",
    )
    left = [load(g, f"rig_left{i}.png", 0, i * 340) for i in range(4)]
    right = [load(g, f"rig_right{i}.png", 320, i * 340) for i in range(4)]
    bl, br = left[0], right[0]
    for i in (1, 2, 3):
        bl = g.add("ImageBatch", 640, i * 100, size=(200, 50), image1=(bl, 0), image2=(left[i], 0))
        br = g.add("ImageBatch", 640, 400 + i * 100, size=(200, 50), image1=(br, 0), image2=(right[i], 0))
    st = g.add(
        "FastforksStereo",
        880,
        500,
        size=(330, 330),
        left=(left[0], 0),
        right=(right[0], 0),
        calibration="rig_stereo.yaml",
        output="depth",
    )
    preview(g, st, 1240, 500)
    cal = g.add("FastforksCalibrateBoard", 880, 0, size=(330, 330), images=(bl, 0), images2=(br, 0), save_as="opencv")
    preview(g, cal, 1240, 0)
    g.add("PreviewAny", 1570, 0, size=(300, 300), source=(cal, 1), title="rig calibration")
    clips = [load(g, f"sfm_photos/{i:05d}.png", 0, 1500 + i * 360) for i in range(3)]
    cp = g.add("FastforksCalibrate", 380, 1500, size=(330, 230), image=(clips[0], 0), title="camera profile of photo 0")
    g.add("PreviewAny", 740, 1500, size=(400, 300), source=(cp, 0), title="intrinsics")
    pairs = [(a, b) for a in range(3) for b in range(3) if a != b]
    for k, (a, b) in enumerate(pairs):
        y = 1900 + k * 420
        d = g.add(
            "FastforksTwoPhotoDepth",
            380,
            y,
            size=(330, 360),
            title=f"depth of photo {a} (from photo {b})",
            first=(clips[a], 0),
            second=(clips[b], 0),
            max_size=640,
        )
        preview(g, d, 740, y)
        g.add("PreviewAny", 1070, y, size=(300, 160), source=(d, 1), title="cameras")
    return g


@wf
def w39_video_depth() -> WF:
    """Example 39: temporally consistent video depth."""
    g = WF()
    note(
        g,
        "Video depth: Video Depth Anything on a clip (clip0.png .. clip3.png as frames; use Load Video + Get Video "
        "Components for a real video). The depth is consistent from frame to frame, so a depth video does not "
        "flicker. Pick the metric model for depth in metres. Measured on this machine: about 6x faster than the "
        "Video-Depth-Anything pack and 12 GB vs 1.7 GB peak memory. The pack's own node did not load for "
        "this example, so there is no branch of it here.",
    )
    clip = clip_batch(g)
    for k, m in enumerate(["video-depth-anything-s", "video-depth-anything-metric-s"]):
        y = k * 420
        n = g.add(
            "FastforksVideoDepth",
            600,
            y,
            size=(330, 230),
            title=role("FastforksVideoDepth", k),
            model=m,
            frames=(clip, 0),
        )
        preview(g, n, 960, y)
    return g


@wf
def w40_video_segment_click() -> WF:
    """Example 40: click once, follow the object through a clip."""
    g = WF()
    note(
        g,
        "Click to track: one click on the bear in the first frame (positive_points = 280,290) and SAM 2.1 "
        "follows that object through the clip (clip0.png .. clip3.png). Edit the point in pixels of the first frame. "
        "Bottom: the same with the segment-anything-2 pack by kijai (video segmentor, add points on frame 0, then "
        "propagate). Measured: about 1.6x faster than that pack.",
    )
    clip = clip_batch(g)
    n = g.add(
        "FastforksVideoSegment",
        600,
        0,
        size=(330, 300),
        title=role("FastforksVideoSegment"),
        model="sam2.1-hiera-small",
        frames=(clip, 0),
        positive_points="280,290",
    )
    preview(g, n, 960, 0, mask=True)
    sam = g.add(
        "DownloadAndLoadSAM2Model",
        600,
        520,
        size=(300, 160),
        third_party=True,
        model="sam2.1_hiera_small.safetensors",
        segmentor="video",
        device="cuda",
        precision="fp16",
    )
    pt = g.add(
        "PrimitiveString",
        960,
        760,
        size=(300, 80),
        third_party=True,
        title="click point (JSON)",
        value='[{"x": 280, "y": 290}]',
    )
    add = g.add(
        "Sam2VideoSegmentationAddPoints",
        960,
        520,
        size=(300, 200),
        third_party=True,
        title="segment-anything-2: add click",
        sam2_model=(sam, 0),
        image=(clip, 0),
        coordinates_positive=(pt, 0),
        frame_index=0,
        object_index=0,
    )
    seg = g.add(
        "Sam2VideoSegmentation",
        1320,
        520,
        size=(300, 120),
        third_party=True,
        title="segment-anything-2: propagate",
        sam2_model=(add, 0),
        inference_state=(add, 1),
        keep_model_loaded=False,
    )
    preview(g, seg, 1680, 520, mask=True)
    return g


@wf
def w41_normals(*, commercial: bool = False) -> WF:
    """Example 41: surface normals (`commercial`: only the commercial models, no Metric3D branches)."""
    g = WF()
    text = (
        "Surface normals (colour-coded: the colour is the direction the surface faces), "
        "the hint of a normal-map ControlNet. "
    )
    text += (
        "Lotus and Marigold."
        if commercial
        else "Metric3D, Lotus and Marigold in fastforks against the Metric3D normal preprocessor of "
        "comfyui_controlnet_aux (the same model: about 29x faster here)."
    )
    note(g, text)
    img = load(g, "example.png", 0, 0)
    models = ["lotus-normal-d-v1-1", "marigold-normals-lcm-v0-1"]
    if not commercial:
        models.insert(0, "metric3d-vit-large [non-commercial]")
    shootout(g, "FastforksNormals", "image", [{"model": m} for m in models], img=img)
    if not commercial:
        other(
            g,
            "Metric3D-NormalMapPreprocessor",
            1160,
            0,
            "controlnet_aux: Metric3D normals",
            (img, 0),
            backbone="vit-large",
        )
    return g


@wf
def w42_point_tracking(*, commercial: bool = False) -> WF:
    """Example 42: track points through a clip (`commercial`: only the commercial models, no CoTracker)."""
    g = WF()
    text = (
        "Point tracking: a grid of points on the first frame (grid_size 10 = 10 x 10, or type points 'x,y; x,y') "
        "is followed through the clip (clip0.png .. clip3.png). The preview draws the trails, tracks is the "
        "text of all positions. AllTracker and TAPIR in fastforks"
    )
    text += "." if commercial else ", CoTracker3 (non-commercial; measured about 1.5x faster than the CoTracker pack)."
    note(g, text)
    clip = clip_batch(g)
    models = ["alltracker-tiny", "bootstapir"]
    if not commercial:
        models.append("cotracker3-offline [non-commercial]")
    for k, m in enumerate(models):
        y = k * 420
        n = g.add(
            "FastforksPointTrack",
            600,
            y,
            size=(330, 300),
            title=role("FastforksPointTrack", k),
            model=m,
            frames=(clip, 0),
            grid_size=10,
        )
        preview(g, n, 960, y)
    return g


@wf
def w43_parse_to_inpaint() -> WF:
    """Example 43: parse clothes into a mask and fill it."""
    g = WF()
    note(
        g,
        "Clothes parsing to an edit mask: Parse labels every pixel (face parts or clothes), `classes` picks the "
        "ones that become the mask (edit: 'Upper-clothes, Pants'), the mask is grown a little and LaMa removes "
        "what it covers. `classes_found` lists what the model saw in the image.",
    )
    img = load(g, "example.png", 0, 0)
    par = g.add(
        "FastforksParse",
        380,
        0,
        size=(330, 230),
        title=role("FastforksParse"),
        model="segformer-b2-clothes [non-commercial]",
        image=(img, 0),
        classes="Upper-clothes, Dress",
    )
    preview(g, par, 740, 0)
    g.add("PreviewAny", 740, 340, size=(300, 120), source=(par, 2), title="classes found")
    grow = g.add("GrowMask", 740, 520, size=(240, 80), mask=(par, 1), expand=8)
    preview(g, grow, 1010, 520, mask=True)
    n = g.add("FastforksInpaint", 1370, 0, size=(330, 230), title="fill the mask", image=(img, 0), mask=(grow, 0))
    preview(g, n, 1730, 0)
    return g


@wf
def w44_tag_and_gate() -> WF:
    """Example 44: tags and an NSFW gate."""
    g = WF()
    note(
        g,
        "Tags and a safety label for one image: the WD tagger (against the WD14 Tagger of the pysssss pack, the "
        "same model: about 43x faster here) and an NSFW check that returns a label and a score "
        "(nsfw_score above your threshold: do not pass the image on).",
    )
    img = load(g, "example.png", 0, 0)
    tag = g.add(
        "FastforksTag",
        380,
        0,
        size=(330, 220),
        title=role("FastforksTag"),
        image=(img, 0),
        model="wd-eva02-large-tagger-v3",
    )
    g.add("PreviewAny", 740, 0, size=(420, 200), source=(tag, 0), title="tags (fastforks)")
    nsfw = g.add(
        "FastforksNsfwCheck",
        380,
        340,
        size=(330, 200),
        title=role("FastforksNsfwCheck"),
        image=(img, 0),
        model="falconsai-nsfw-vit",
    )
    g.add("PreviewAny", 740, 340, size=(300, 100), source=(nsfw, 0), title="label")
    g.add("PreviewAny", 740, 500, size=(300, 100), source=(nsfw, 1), title="nsfw score")
    t = g.add(
        "WD14Tagger|pysssss",
        380,
        700,
        size=(330, 260),
        third_party=True,
        title="pysssss: WD14 Tagger",
        image=(img, 0),
        model="wd-eva02-large-tagger-v3",
        threshold=0.35,
        character_threshold=0.85,
        replace_underscore=False,
        trailing_comma=False,
        exclude_tags="",
    )
    g.add("PreviewAny", 740, 700, size=(420, 200), source=(t, 0), title="tags (pysssss)")
    return g


@wf
def w45_prepare_gaussian_splatting() -> WF:
    """Example 45: photos to a Gaussian-splat training dataset."""
    g = WF()
    note(
        g,
        "Photos to a Gaussian-splat training set: the blur filter keeps the sharpest 80 % of the photos of "
        "input/sfm_photos, structure from motion finds the cameras and a sparse cloud, and the dataset node writes "
        "undistorted images (images/, images_2, images_4, images_8), a COLMAP model (sparse/0) and a nerfstudio "
        "transforms.json under output/fastforks/splat_data_00001. Train with `ns-train splatfacto --data <folder>` "
        "(nerfstudio) or gsplat's `simple_trainer.py default --data_dir <folder> --data_factor 2` (a free Colab "
        "GPU is enough), or open the folder in any 3DGS trainer. A batch job of minutes; 30 to 200 photos of one "
        "scene work best.",
    )
    sharp = g.add("FastforksSharpFilter", 0, 0, size=(330, 230), images_folder="sfm_photos")
    sfm = g.add("FastforksSfM", 380, 0, size=(400, 420), images_folder=(sharp, 0), filename_prefix="fastforks/sfm")
    ds = g.add("FastforksGaussianSplatDataset", 840, 0, size=(330, 230), model_path=(sfm, 0), images_folder=(sharp, 0))
    g.add("PreviewAny", 1230, 0, size=(300, 120), source=(ds, 0), title="dataset folder")
    g.add("PreviewAny", 1230, 160, size=(300, 160), source=(ds, 1), title="dataset statistics")
    g.add("PreviewAny", 840, 300, size=(300, 200), source=(sharp, 1), title="blur scores")
    return g


@wf
def w46_clean_plate() -> WF:
    """Example 46: a clean plate of a clip (the object matted, then filled)."""
    g = WF()
    note(
        g,
        "Clean plate from a clip (clip0.png .. clip3.png): Segment turns a click on the first frame (move it to "
        "pick another object) into a mask, Video matte (MatAnyone, non-commercial weights) follows it through every "
        "frame, and the alpha is thresholded and grown a little (no outline is left) before Inpaint (LaMa) fills "
        "each frame's hole from its surroundings. Top: the matte; bottom: the frames without the object. "
        "No speed claim is made here.",
    )
    clip = clip_batch(g)
    first = g.add(
        "FastforksSegment",
        600,
        0,
        size=(330, 230),
        title="first-frame mask (click)",
        image=(clip, 0),
        positive_points="250,290",
    )
    vm = g.add("FastforksVideoMatte", 960, 0, size=(330, 230), frames=(clip, 0), mask=(first, 0))
    preview(g, vm, 1320, 0, slot=1, mask=True)
    th = g.add("ThresholdMask", 960, 360, size=(240, 80), mask=(vm, 1), value=0.5)
    grow = g.add("GrowMask", 1250, 360, size=(240, 80), mask=(th, 0), expand=12)
    n = g.add("FastforksInpaint", 1540, 360, size=(330, 230), title="fill the hole", image=(clip, 0), mask=(grow, 0))
    preview(g, n, 1900, 360)
    return g


@wf
def w47_relight_portrait() -> WF:
    """Example 47: normals, then a photo lit from two new directions."""
    g = WF()
    note(
        g,
        "Relight a photo (example.png; use a portrait): the surface normals decide how a new light falls on it, "
        "no diffusion step. Top: Normals shows the colour-coded directions the surfaces face. Relight photo "
        "estimates the same kind of normals itself (its third output) and shades them with Lambert's law: one "
        "light from the left, one from the right (light_x). Strength, ambient and soft change how hard the new "
        "light is; cast shadows and the old light's shadows are not handled. No speed claim is made here.",
    )
    img = load(g, "example.png", 0, 0)
    nm = g.add(
        "FastforksNormals",
        380,
        0,
        size=(330, 230),
        image=(img, 0),
        title=role("FastforksNormals"),
        model="lotus-normal-d-v1-1",
    )
    preview(g, nm, 740, 0)
    for k, lx in enumerate((-1.0, 1.0)):
        y = 400 + k * 420
        rl = g.add(
            "FastforksRelight",
            380,
            y,
            size=(330, 380),
            title=f"relight, light_x {lx:g}",
            image=(img, 0),
            model="lotus-normal-d-v1-1",
            light_x=lx,
        )
        preview(g, rl, 740, y)
        if k == 0:
            preview(g, rl, 1070, y, slot=2)
    return g


@wf
def w48_parallax_clip() -> WF:
    """Example 48: a depth map, then a short camera move through the photo."""
    g = WF()
    note(
        g,
        "A 2.5D clip from one photo (example.png): Depth shows what the clip is built from (nearer is brighter). "
        "Parallax clip estimates its own depth, renders a short camera move from it (path orbit, dolly or "
        "dolly_zoom) and fills the holes behind near objects (stretch, or inpaint with LaMa). The preview "
        "shows the frames, holes the pixels no view had, cameras the poses as text. Save the frames with "
        "ComfyUI's video nodes. No speed claim is made here.",
    )
    img = load(g, "example.png", 0, 0)
    d = g.add("FastforksDepth", 380, 0, size=(330, 230), image=(img, 0), title=role("FastforksDepth"))
    preview(g, d, 740, 0)
    px = g.add("FastforksParallax", 380, 400, size=(330, 340), image=(img, 0), model="da3metric-large")
    preview(g, px, 740, 400)
    preview(g, px, 1070, 400, slot=1, mask=True)
    g.add("PreviewAny", 1070, 760, size=(300, 160), source=(px, 2), title="cameras")
    return g


@wf
def w49_volume_features() -> WF:
    """Example 49: 3D encoder feature maps of a CT / MR volume."""
    g = WF()
    note(
        g,
        "nnFoundation CNN features of a CT / MR volume: put a .nii / .nii.gz file (here ct.nii.gz) or a DICOM series "
        "folder into ComfyUI's input folder and type its name. The centre cube (crop_size) is encoded without "
        "resampling, so give it the spacing it was trained on (about 1 mm). Every feature level is written to one "
        ".safetensors file under output/fastforks (keys features.0 = finest ..). The preview shows axial slices of "
        "one level as a PCA colour map (similar tissue, similar colour), the JSON the shape and stride of each level.",
    )
    n = g.add("FastforksVolumeFeatures", 0, 0, size=(400, 400), volume_path="ct.nii.gz", crop_size=96)
    preview(g, n, 460, 0, slot=2)
    g.add("PreviewAny", 460, 520, size=(400, 200), source=(n, 1), title="levels")
    g.add("PreviewAny", 900, 0, size=(400, 120), source=(n, 0), title="features file")
    return g


def main() -> None:
    """Read the object info, write every workflow to each output folder."""
    args = [a for a in sys.argv[1:] if not a.startswith("--only=")]
    only = [x for a in sys.argv[1:] if a.startswith("--only=") for x in a.removeprefix("--only=").split(",") if x]
    OI.update(json.loads(Path(args[0]).read_text(encoding="utf-8")))
    outs = [Path(p) for p in args[1:]] or [Path(__file__).parent]
    if not args[1:]:  # the commercial pack's versions of the workflows whose models are not all commercial
        out = Path(__file__).parent.parent / "example_workflows_commercial"
        out.mkdir(exist_ok=True)
        for fn in (w11_edges, w41_normals, w42_point_tracking):
            fn(commercial=True).save(out / f"{NAMES[fn.__name__[:3]]}.json")
    for name, fn in WORKFLOWS.items():
        if only and fn.__name__[:3] not in only:
            continue
        for o in outs:
            o.mkdir(parents=True, exist_ok=True)
            fn().save(o / f"{name}.json")
    print(len(WORKFLOWS), "workflows ->", *outs)


if __name__ == "__main__":
    main()
