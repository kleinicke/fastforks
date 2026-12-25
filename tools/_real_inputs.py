"""Real inputs of every task with their ground truth, for `mode_parity_device.py --images`.

`items(model, n)` gives up to `n` inputs from the data sets of the eval tools (`$FASTFORKS_DATA`), each from another
photo, video or scene as far as the data has them, at 480 x 640 (DTU views 512 x 640, faces to restore 512 x 512).
Twice as many contain the same ones:

| task | inputs |
|---|---|
| stereo | ETH3D two-view and Middlebury 2014 training pairs |
| depth | iBims-1 (with normals), NYUv2, KITTI 2015 (depth from its disparity) |
| flow, interpolation, tracking | KITTI 2015; DAVIS 2017, one clip per video; TAP-Vid DAVIS |
| matching | MegaDepth-1500 pairs without a common image (two scenes) |
| multiview | DTU, one reference view with its neighbours per scan (22 scans) |
| detection, promptable segmentation, pose, edges, features, retrieval, captions | COCO val2017 |
| promptable segmentation of videos | DAVIS 2017, 16 frames |
| classification, segmentation, calibration, matting | ImageNet val, ADE20K val, LaMAR 2k, AIM-500 |
| restoration | GoPro (11 videos), SIDD, Rain100, DIV2K (low resolution), LaPa faces, COCO with a hole |
| ocr, volume, faces | IIIT5K words on a page, TotalSegmentator CTs (8), LaPa and WIDER FACE |

`own_error(model, item, result)` is the model's own error on one input, per output and in the output's own unit: the
distance of its float32 result to the ground truth. Probabilities have none; theirs is `stated`, the error they
themselves announce. An output without either is left out.
"""

from __future__ import annotations

import csv
import functools
import gzip
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

import cv2
import numpy as np
import torch
from PIL import Image

import _dtu
from _data import DATA

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

H, W = 480, 640
FRAMES, QUERIES = 24, 64  # of a tracking clip
KEYPOINTS = Path(__file__).parents[1] / "src/fastforks/_core/labels/coco-keypoints-17.txt"
FACE_FAMILIES = {"bisenet", "lvface", "mediapipe_face"}
PAGE_FAMILIES = {"document_figure", "pplcnet", "table_transformer", "uvdoc"}
PEOPLE_FAMILIES = {"sapiens", "sapiens2", "mediapipe_hand"}


@dataclass
class Item:
    """One call: positional and keyword arguments, and what is known about the right answer."""

    args: tuple[Any, ...]
    kw: dict[str, Any] = field(default_factory=dict)
    gt: dict[str, Any] = field(default_factory=dict)


def spread(xs: Sequence[Any], n: int) -> list[Any]:
    """`n` elements at equal steps, all if there are fewer."""
    n = min(n, len(xs))
    return [xs[i * len(xs) // n] for i in range(n)]


def rgb(path: str | Path) -> np.ndarray:
    image = cv2.imread(str(path))
    if image is None:
        raise FileNotFoundError(path)
    return np.ascontiguousarray(image[..., ::-1])


def fit(image: np.ndarray, *maps: np.ndarray, size: tuple[int, int] = (H, W)) -> tuple[list[np.ndarray], np.ndarray]:
    """`image` and the maps on its pixels, scaled to cover `size` and cut around the centre; the pixel transform."""
    (h, w), (th, tw) = image.shape[:2], size
    s = max(th / h, tw / w)
    rh, rw = max(th, round(h * s)), max(tw, round(w * s))
    y, x = (rh - th) // 2, (rw - tw) // 2
    big = [cv2.resize(image, (rw, rh), interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR)]
    big += [cv2.resize(m, (rw, rh), interpolation=cv2.INTER_NEAREST) for m in maps]
    cut = [np.ascontiguousarray(a[y : y + th, x : x + tw]) for a in big]
    return cut, np.array([[rw / w, 0, -x], [0, rh / h, -y], [0, 0, 1.0]])


def photo(path: str | Path, size: tuple[int, int] = (H, W)) -> np.ndarray:
    return fit(rgb(path), size=size)[0][0]


# ---------------------------------------------------------------- COCO


@functools.cache
def coco(kind: str = "instances") -> dict[str, list[dict[str, Any]]]:
    """File -> annotations (with the category's `name`) of the val2017 images of exactly 480 x 640."""
    d = json.loads((DATA / f"coco/annotations/{kind}_val2017.json").read_text())
    names = {c["id"]: c["name"] for c in d["categories"]}
    files = {i["id"]: i["file_name"] for i in d["images"] if (i["height"], i["width"]) == (H, W)}
    out: dict[str, list[dict[str, Any]]] = {files[i]: [] for i in sorted(files)}
    for a in d["annotations"]:
        if a["image_id"] in files and not a["iscrowd"]:
            out[files[a["image_id"]]].append(a | {"name": names[a["category_id"]]})
    return out


def coco_rgb(file: str) -> np.ndarray:
    return rgb(DATA / "coco/val2017" / file)


def xyxy(anns: list[dict[str, Any]]) -> np.ndarray:
    b = np.array([a["bbox"] for a in anns], np.float32).reshape(-1, 4)
    return np.concatenate([b[:, :2], b[:, :2] + b[:, 2:]], 1)


def mask_of(ann: dict[str, Any]) -> np.ndarray:
    m = np.zeros((H, W), np.uint8)
    for poly in ann["segmentation"]:
        cv2.fillPoly(m, [np.round(np.array(poly).reshape(-1, 2)).astype(np.int32)], 1)
    return m > 0


def objects() -> list[tuple[str, dict[str, Any]]]:
    """(file, its largest object) where that covers 1 to 40 % of the image."""
    best = ((f, max(a, key=lambda x: x["area"])) for f, a in coco().items() if a)
    return [(f, a) for f, a in best if 0.01 < a["area"] / (H * W) < 0.4]  # noqa: PLR2004


def people(n: int) -> list[Item]:
    """The largest person of an image: the box to pass, all people's boxes and keypoints as ground truth."""
    out = []
    ok = lambda a: a["num_keypoints"] >= 10 and a["area"] > 8000  # noqa: E731, PLR2004 - large and mostly visible
    for f, anns in spread([(f, a) for f, a in coco("person_keypoints").items() if any(map(ok, a))], n):
        given = [a for a in anns if a["num_keypoints"]]
        kp = np.array([a["keypoints"] for a in given], np.float32).reshape(-1, 17, 3)
        box = xyxy([max(filter(ok, anns), key=lambda x: x["area"])])
        out.append(Item((coco_rgb(f),), {"boxes": box}, {"boxes": xyxy(given), "keypoints": kp}))
    return out


# ---------------------------------------------------------------- photos for whole-image tasks


def page(words: list[tuple[str, np.ndarray]]) -> np.ndarray:
    """Up to 12 word crops on a white page, three per row."""
    out = np.full((H, W, 3), 255, np.uint8)
    for i, (_, crop) in enumerate(words):
        h, w = crop.shape[:2]
        s = min(190 / w, 80 / h)
        c = cv2.resize(crop, (max(1, round(w * s)), max(1, round(h * s))), interpolation=cv2.INTER_AREA)
        y, x = 20 + 115 * (i // 3), 12 + 210 * (i % 3)
        out[y : y + c.shape[0], x : x + c.shape[1]] = c
    return out


def words(n: int, per: int) -> list[list[tuple[str, np.ndarray]]]:
    """`n` groups of `per` IIIT5K test words: (text, crop)."""
    from scipy.io import loadmat  # noqa: PLC0415

    root = DATA / "ocr/iiit5k/IIIT5K"
    table = loadmat(str(root / "testdata.mat"))["testdata"][0]
    rows = [(str(r[1][0]), rgb(root / str(r[0][0]))) for r in spread(table, n * per)]
    return [rows[i * per : (i + 1) * per] for i in range(n)]


def portrait(path: str | Path) -> np.ndarray:
    """The whole face crop, padded to 480 x 640."""
    image = rgb(path)
    s = H / image.shape[0]
    c = cv2.resize(image, (min(W, round(image.shape[1] * s)), H), interpolation=cv2.INTER_AREA)
    left = (W - c.shape[1]) // 2
    return cv2.copyMakeBorder(c, 0, 0, left, W - c.shape[1] - left, cv2.BORDER_CONSTANT)


def faces(n: int) -> list[Path]:
    return spread(sorted((DATA / "pose/lapa/LaPa/test/images").glob("*.jpg")), n)


def photos(model: Any, n: int) -> list[Item]:  # noqa: ANN401, PLR0911 - any task's model
    """Plain images of the kind the family was made for."""
    family, task = model.card.family, model.card.task
    if family in FACE_FAMILIES:
        return [Item((portrait(p),)) for p in faces(n)]
    if family in PAGE_FAMILIES:
        return [Item((page(g),)) for g in words(n, 12)]
    if family in PEOPLE_FAMILIES:
        return [Item(i.args) for i in people(n)]
    if task == "segmentation":
        root = DATA / "segmentation/ADE20K/ADEChallengeData2016/images/validation"
        return [Item((photo(p),)) for p in spread(sorted(root.glob("*.jpg")), n)]
    if task == "classification":
        folders = spread(sorted((DATA / "classification/imagenet1k_val").glob("n*")), n)
        return [Item((photo(min(d.iterdir())),)) for d in folders]
    files = spread(list(coco()), n)
    if task == "retrieval" and model._runner.text:  # noqa: SLF001 - the task's own runner contract
        d = json.loads((DATA / "coco/annotations/captions_val2017.json").read_text())
        captions = {a["image_id"]: a["caption"] for a in d["annotations"]}
        return [Item((coco_rgb(f),), {}, {"caption": captions[int(Path(f).stem)]}) for f in files]
    return [Item((coco_rgb(f),)) for f in files]


# ---------------------------------------------------------------- one loader per task


def detection(model: Any, n: int) -> list[Item]:  # noqa: ANN401
    if model.card.family == "cellpose_sam":
        return [Item((photo(p),)) for p in spread(sorted((DATA / "cellpose_sam/dsb2018/images").glob("*.png")), n)]
    if model.card.family in PAGE_FAMILIES:
        return photos(model, n)
    files = spread([(f, a) for f, a in coco().items() if a], n)
    return [Item((coco_rgb(f),), {}, {"boxes": xyxy(a), "names": [x["name"] for x in a]}) for f, a in files]


def promptable_segmentation(model: Any, n: int) -> list[Item]:  # noqa: ANN401
    out = []
    pool = objects()
    for i, (f, a) in enumerate(spread(pool, n)):
        same = [x for x in coco()[f] if x["name"] == a["name"]]
        if "text" in model.prompts:
            kw, gt = {"text": a["name"]}, {"boxes": xyxy(same), "names": [a["name"]] * len(same)}
        elif "reference" in model.prompts:
            others = [(g, b) for g, b in pool if b["name"] == a["name"] and g != f]
            if not others:
                continue
            g, b = others[i % len(others)]
            kw = {"reference_images": coco_rgb(g), "reference_masks": mask_of(b)}
            gt = {"mask": np.any([mask_of(x) for x in same], 0)}
        else:  # the point farthest from the object's border, as tools/eval_coco.py
            gt = {"mask": mask_of(a)}
            inside = cv2.distanceTransform(np.pad(gt["mask"], 1).astype(np.uint8), cv2.DIST_L2, 5)[1:-1, 1:-1]
            y, x = np.unravel_index(int(inside.argmax()), inside.shape)
            kw = {"input_points": [[float(x), float(y)]], "input_labels": [1]}
            gt["box"] = xyxy([a])[0].tolist()
        out.append(Item((coco_rgb(f),), kw, gt))
    if model._runner.video and "text" not in model.prompts:  # noqa: SLF001 - the task's own runner contract
        for item, video in zip(out, clips(n), strict=False):
            item.gt["clip"] = video
    return out


def clips(n: int) -> list[tuple[list[np.ndarray], list[float], np.ndarray]]:
    """16 frames of DAVIS 2017 videos, the box of the first object in frame 0 and its masks `[T, H, W]`."""
    out, root = [], DATA / "davis2017/DAVIS"
    for video in spread(sorted((root / "JPEGImages/480p").iterdir()), n):
        files = sorted(video.glob("*.jpg"))[:16]
        masks = [np.array(Image.open(root / "Annotations/480p" / video.name / f"{p.stem}.png")) == 1 for p in files]
        cut = [fit(rgb(p), m.astype(np.uint8))[0] for p, m in zip(files, masks, strict=True)]
        y, x = np.nonzero(cut[0][1])
        if len(x) > 100:  # noqa: PLR2004 - enough of the object is inside the crop
            box = [float(v) for v in (x.min(), y.min(), x.max() + 1, y.max() + 1)]
            out.append(([c[0] for c in cut], box, np.stack([c[1] for c in cut]) > 0))
    return out


def pose(model: Any, n: int) -> list[Item]:  # noqa: ANN401
    if model.card.family in {"retinaface", "yunet"}:
        events = sorted((DATA / "widerface/WIDER_val/images").iterdir())
        return [Item((photo(min(e.iterdir())),)) for e in spread(events, n)]
    if model.card.family in FACE_FAMILIES:
        return photos(model, n)
    items = people(n)
    return items if model.needs_boxes else [Item(i.args, {}, i.gt) for i in items]


def stereo(_model: Any, n: int) -> list[Item]:  # noqa: ANN401
    from eval_stereo_depth import stereo_items  # noqa: PLC0415

    # MotorcycleE and PianoL have the left image of Motorcycle and Piano
    middlebury = spread([x for x in stereo_items("middH") if x[0] not in {"MotorcycleE", "PianoL"}], n // 2)
    out = []
    for _, load in [*spread(stereo_items("eth3d"), n - len(middlebury)), *middlebury]:
        left, right, disp = load()
        (a, d), t = fit(left, np.where(np.isfinite(disp) & (disp < 1000), disp, np.nan))  # noqa: PLR2004
        out.append(Item((a, fit(right)[0][0]), {}, {"disparity": d * t[0, 0]}))
    return out


def depth(model: Any, n: int) -> list[Item]:  # noqa: ANN401
    from eval_prompt_depth import make_prompt  # noqa: PLC0415
    from eval_stereo_depth import depth_items, normals_items  # noqa: PLC0415

    sets = {"ibims": n - 2 * (n // 4), "nyu": n // 4}
    normals = dict(normals_items("ibims-normals"))
    found = []  # image, depth, 3 x 3 intrinsics in pixels, normals
    for ds, count in sets.items():
        folder = DATA / "mono/moge_eval" / {"ibims": "iBims-1", "nyu": "NYUv2"}[ds]
        for key, load in spread(depth_items(ds), count):
            image, gt = load()
            k = np.array(json.loads((folder / key / "meta.json").read_text())["intrinsics"])
            k = np.diag([image.shape[1], image.shape[0], 1.0]) @ k
            found.append((image, gt, k, normals[key]()[1] if key in normals else None))
    root = DATA / "stereo/KITTI/training"
    for p in spread(sorted((root / "disp_occ_0").glob("*_10.png")), n // 4):
        disp = cv2.imread(str(p), cv2.IMREAD_UNCHANGED).astype(np.float32) / 256
        gt = np.where(disp > 0, 0.54 * 721.5 / np.maximum(disp, 1e-3), np.nan)  # baseline x the usual focal length
        found.append((rgb(root / "image_2" / p.name), gt, None, None))
    out = []
    for image, gt, k, normal in found:
        blank = np.zeros((*gt.shape, 3), np.float32)
        (x, g, nrm), t = fit(image, gt.astype(np.float32), blank if normal is None else normal)
        want = {"depth": g, "normals": nrm} | ({} if k is None else {"intrinsics": t @ k})
        kw: dict[str, Any] = {}
        if model._runner.intrinsics == "required":  # noqa: SLF001 - the task's own runner contract
            kitti = np.array([[924.0, 0, W / 2], [0, 924.0, H / 2], [0, 0, 1]])
            kw["intrinsics"] = want.get("intrinsics", kitti)
        if model._runner.prompt_depth == "required":  # noqa: SLF001
            kw["prompt_depth"] = make_prompt(g)
        out.append(Item((x,), kw, want))
    return out


def flow(_model: Any, n: int) -> list[Item]:  # noqa: ANN401
    from eval_flow import _pair_ids, _read_pair  # noqa: PLC0415

    root, out = DATA / "stereo/KITTI/training", []
    for i in spread(_pair_ids(root, None, 0), n):
        _, first, second, uv, valid = _read_pair(root, i)
        (a, f), t = fit(first, np.where(valid[..., None], uv, np.nan).astype(np.float32))
        out.append(Item((a, fit(second)[0][0]), {}, {"flow": (f * [t[0, 0], t[1, 1]]).transpose(2, 0, 1)}))
    return out


def interpolation(_model: Any, n: int) -> list[Item]:  # noqa: ANN401
    out = []
    for video in spread(sorted((DATA / "davis2017/DAVIS/JPEGImages/480p").iterdir()), n):
        a, middle, b = (photo(p) for p in sorted(video.glob("*.jpg"))[10:13])
        out.append(Item((a, b), {}, {"frame": middle.transpose(2, 0, 1) / 255}))
    return out


def matching(_model: Any, n: int) -> list[Item]:  # noqa: ANN401
    from eval_matching import load_pairs  # noqa: PLC0415

    root = DATA / "matching/megadepth1500"
    used: set[str] = set()
    out: list[Item] = []
    pool = [p for p in load_pairs(root) if all(k[0, 2] > k[1, 2] for k in p[2:4])]  # landscape photos
    for name1, name2, k1, k2, r, t in spread(pool, len(pool) // 7 * 6):  # any order that mixes the two scenes
        if len(out) < n and not {name1, name2} & used:
            used |= {name1, name2}
            (a,), t1 = fit(rgb(root / "images" / name1))
            (b,), t2 = fit(rgb(root / "images" / name2))
            cross = np.cross(np.eye(3), t)
            fundamental = np.linalg.inv(t2 @ k2).T @ -cross @ r @ np.linalg.inv(t1 @ k1)
            out.append(Item((a, b), {}, {"fundamental": fundamental}))
    return out


def multiview(model: Any, n: int) -> list[Item]:  # noqa: ANN401
    r, out = model._runner, []  # noqa: SLF001
    views = max(r.min_views, 5 if r.max_views is None else min(5, r.max_views))
    cache = DATA / "multiview/dtu/cache"
    for scan in spread(sorted(int(p.name[4:]) for p in cache.iterdir()), n):
        images, given, _ = _dtu.sample(cache, scan, sources=views - 1)
        with np.load(cache / f"scan{scan}" / "cache_640x512.npz") as z:
            ids = [24, *z["pairs"][24][: views - 1].tolist()]
            gt = {"depth": z["depth_gt"][ids], "intrinsics": z["K"][ids], "cam_to_world": z["c2w"][ids]}
        out.append(Item((images,), {k: v for k, v in given.items() if getattr(r, k) == "required"}, gt))
    return out


def tracking(_model: Any, n: int) -> list[Item]:  # noqa: ANN401
    out = []
    for p in spread(sorted((DATA / "tapvid/tapvid_davis/npz").glob("*.npz")), n):
        with np.load(p) as z:
            video, points, hidden = z["video"][:FRAMES], z["points"][:, :FRAMES], z["occluded"][:, :FRAMES]
        cut = [fit(f) for f in video]
        size = np.array(video.shape[2:0:-1])
        xy = (points * size) @ cut[0][1][:2, :2].T + cut[0][1][:2, 2] - 0.5  # pixel centres at integers
        seen = np.flatnonzero(~hidden[:, 0] & (xy[:, 0] > 0).all(-1) & (xy[:, 0] < [W - 1, H - 1]).all(-1))
        if not len(seen):
            continue
        q = seen[np.arange(QUERIES) % len(seen)]  # always the same count: one shape for the model
        queries = np.concatenate([np.zeros((QUERIES, 1)), xy[q, 0]], 1).astype(np.float32)
        target = np.where(hidden[q, :, None], np.nan, xy[q]).transpose(1, 0, 2)
        out.append(
            Item((np.stack([c[0][0] for c in cut]), queries), {}, {"tracks": target, "visibility": ~hidden[q].T})
        )
    return out


def matting(model: Any, n: int) -> list[Item]:  # noqa: ANN401
    root, out = DATA / "matting/AIM-500", []
    for p in spread(sorted((root / "im").glob("*.jpg")), n):
        (x, alpha), _ = fit(rgb(p), cv2.imread(str(root / "alpha" / f"{p.stem}.png"), cv2.IMREAD_GRAYSCALE))
        kw: dict[str, Any] = {}
        if model._runner.trimap == "required":  # noqa: SLF001
            near = cv2.dilate(((alpha > 0) & (alpha < 255)).astype(np.uint8), np.ones((15, 15), np.uint8)) > 0  # noqa: PLR2004
            kw["trimap"] = np.where(near, 128, np.where(alpha > 127, 255, 0)).astype(np.uint8)  # noqa: PLR2004
        elif model._runner.mask == "required":  # noqa: SLF001
            kw["mask"] = (alpha > 127).astype(np.uint8) * 255  # noqa: PLR2004
        out.append(Item((x,), kw, {"alpha": alpha / 255}))
    return out


def ocr(model: Any, n: int) -> list[Item]:  # noqa: ANN401
    per = 1 if model.card.family == "parseq" else 12
    return [Item((g[0][1] if per == 1 else page(g),), {}, {"texts": [t for t, _ in g]}) for g in words(n, per)]


def calibration(_model: Any, n: int) -> list[Item]:  # noqa: ANN401
    root, out = DATA / "calibration/lamar2k", []
    with (root / "images.csv").open(encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if float(r["height"]) < float(r["width"])]
    for r in spread(rows, n):
        gt = {k: float(r[k]) for k in ("roll", "pitch", "vfov")}
        fy = H / 2 / np.tan(gt["vfov"] / 2)
        gt["intrinsics"] = np.array([[fy, 0, W / 2], [0, fy, H / 2], [0, 0, 1]])
        out.append(Item((photo(root / "images" / r["fname"]),), {}, gt))
    return out


def restoration(model: Any, n: int) -> list[Item]:  # noqa: ANN401
    from eval_restoration import SETS, pairs, set_pairs  # noqa: PLC0415

    family, name = model.card.family, model.variant.ref.split("@")[0]
    chw = lambda x: x.transpose(2, 0, 1) / 255  # noqa: E731
    if family in PAGE_FAMILIES:
        return photos(model, n)
    if model._runner.mask == "required":  # noqa: SLF001 - inpainting: a hole at the largest object
        out = []
        for f, a in spread(objects(), n):
            hole = cv2.dilate(mask_of(a).astype(np.uint8), np.ones((9, 9), np.uint8)) * 255
            out.append(Item((coco_rgb(f),), {"mask": hole}, {"image": chw(coco_rgb(f))}))
        return out
    if family in {"codeformer", "gfpgan"}:  # a face at a quarter of its resolution
        out = []
        for p in faces(n):
            x = photo(p, (512, 512))
            low = cv2.resize(cv2.resize(x, (128, 128), interpolation=cv2.INTER_AREA), (512, 512))
            out.append(Item((low,), {}, {"image": chw(x)}))
        return out
    if name in SETS:
        both = [(rgb(a), rgb(b)) for a, b in spread(set_pairs(SETS[name][0][1]), n)]
        return [Item((x,), {}, {"image": chw(y)}) for x, y in (fit(a, b)[0] for a, b in both)]
    scale, out = int({**model.card.params, **model.variant.params}["scale"]), []
    for low, high in spread(pairs(scale), n):
        x, y = rgb(low), rgb(high)
        top, left, h, w = x.shape[0] // 2 - 120, x.shape[1] // 2 - 160, 240, 320
        big = tuple(slice(s * scale, (s + d) * scale) for s, d in ((top, h), (left, w)))
        out.append(Item((np.ascontiguousarray(x[top : top + h, left : left + w]),), {}, {"image": chw(y[big])}))
    return out


def read_nifti(path: Path) -> tuple[np.ndarray, tuple[float, float, float]]:
    """`[D, H, W]` float32 in the order of `fastforks.volume.read_nifti`, and its spacing (no nibabel needed)."""
    raw = gzip.decompress(path.read_bytes())
    at = lambda dtype, n, offset: np.frombuffer(raw, dtype, n, offset)  # noqa: E731
    nx, ny, nz = at("<i2", 3, 42).tolist()
    code, (slope, inter) = int(at("<i2", 1, 70)[0]), at("<f4", 2, 112)
    dtype = {2: "u1", 4: "<i2", 8: "<i4", 16: "<f4", 64: "<f8", 512: "<u2"}[code]
    v = at(dtype, nx * ny * nz, int(at("<f4", 1, 108)[0])).reshape(nz, ny, nx).astype(np.float32)
    v = v * slope + inter if slope else v
    axes = at("<f4", 12, 280).reshape(3, 4)
    flip = tuple(slice(None, None, -1 if axes[i, i] < 0 else 1) for i in (2, 1, 0))
    x, y, z = at("<f4", 3, 80).tolist()
    return np.ascontiguousarray(v[flip]), (z, y, x)


def volume(model: Any, n: int) -> list[Item]:  # noqa: ANN401
    out = []
    for p in spread(sorted((DATA / "totalsegmentator_subset").glob("s*/ct.nii.gz")), n):
        v, spacing = read_nifti(p)
        cut = tuple(slice(max(0, s // 2 - c), s // 2 + c) for s, c in zip(v.shape, (64, 96, 96), strict=True))
        v = np.ascontiguousarray(v[cut])
        outputs = model.variant.outputs
        kw = {} if "features" in outputs else {"spacing": spacing}
        out.append(Item((v,), {"point": tuple(s // 2 for s in v.shape)} if "mask" in outputs else kw))
    return out


def items(model: Any, n: int) -> list[Item]:  # noqa: ANN401
    """Up to `n` inputs for `model`; raises if two of them are the same (they would count twice)."""
    load: Callable[[Any, int], list[Item]] = globals().get(model.card.task, photos)
    out = load(model, n)
    if len({hash(i.args[0].tobytes()) for i in out}) < len(out):
        msg = f"{model.variant.ref}: some of the {len(out)} inputs are the same"
        raise ValueError(msg)
    return out


# ---------------------------------------------------------------- the model's own error


def stated(p: torch.Tensor) -> float:
    """The mean distance of probabilities to their outcomes (0 or 1) if they are right: `2 p (1 - p)`."""
    p = p.float().clamp(0, 1)
    return float((2 * p * (1 - p)).mean())


def iou(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """`[N, M]` overlaps of `(x0, y0, x1, y1)` boxes."""
    size = np.minimum(a[:, None, 2:], b[None, :, 2:]) - np.maximum(a[:, None, :2], b[None, :, :2])
    both = size.clip(0).prod(-1)
    area = [(x[:, 2:] - x[:, :2]).clip(0).prod(-1) for x in (a, b)]
    return both / np.maximum(area[0][:, None] + area[1][None] - both, 1e-9)


def pair(a: np.ndarray, b: np.ndarray, same: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Indices of the boxes of `a` and `b` that belong together: overlap above 0.5 (and `same`), best pairs first."""
    if not len(a) or not len(b):
        return np.zeros(0, int), np.zeros(0, int)
    over = iou(a, b) * (1 if same is None else same)
    left, right = [], []
    for k in np.argsort(-over, axis=None, kind="stable"):
        i, j = divmod(int(k), len(b))
        if over[i, j] <= 0.5:  # noqa: PLR2004
            break
        if i not in left and j not in right:
            left.append(i)
            right.append(j)
    return np.array(left, int), np.array(right, int)


def _mean_gap(p: torch.Tensor, want: Any) -> float | None:  # noqa: ANN401
    """Mean |p - want| where both are finite."""
    d = (p.float() - torch.as_tensor(np.asarray(want, np.float32), device=p.device)).abs()
    d = d[torch.isfinite(d)]
    return float(d.mean()) if d.numel() else None


def _line(p: torch.Tensor, t: torch.Tensor) -> float | None:
    """Mean distance of `p` to its best line `a t + b` (the depth of a model is right up to scale and shift)."""
    ok = torch.isfinite(p) & torch.isfinite(t)
    if ok.sum() < 100:  # noqa: PLR2004
        return None
    x, y = t[ok].double(), p[ok].double()
    a = ((x - x.mean()) * (y - y.mean())).mean() / x.var(correction=0).clamp_min(1e-12)
    return float((y - y.mean() - a * (x - x.mean())).abs().mean())


def _unproject(z: torch.Tensor, k: torch.Tensor) -> torch.Tensor:
    v, u = torch.meshgrid(*(torch.arange(s, device=z.device, dtype=torch.float32) for s in z.shape[-2:]), indexing="ij")
    return torch.stack([(u - k[0, 2]) / k[0, 0] * z, (v - k[1, 2]) / k[1, 1] * z, z], -1)


def _own_depth(r: Any, gt: dict[str, Any]) -> dict[str, float | None]:  # noqa: ANN401
    first = next(x for x in (r.depth, r.inverse_depth, r.points, r.normals) if x is not None)
    g = torch.from_numpy(gt["depth"]).to(first.device)
    g = torch.where(g > 0, g, torch.nan)
    out: dict[str, float | None] = {}
    if r.depth is not None:
        out["depth"] = _line(r.depth.float(), g.log() if r.kind == "affine_invariant_log" else g)
    if r.inverse_depth is not None:
        out["inverse_depth"] = _line(r.inverse_depth.float(), 1 / g)
    if r.normals is not None and np.abs(gt["normals"]).any():
        want = np.where(np.abs(gt["normals"]).sum(-1, keepdims=True) > 0, gt["normals"], np.nan)
        out["normals"] = _mean_gap(r.normals, want)
    if "intrinsics" in gt:
        k = torch.from_numpy(gt["intrinsics"]).float().to(first.device)
        if r.intrinsics is not None:
            out["intrinsics"] = _mean_gap(r.intrinsics, gt["intrinsics"])
        if r.points is not None:
            scale = torch.nanmedian(torch.where(torch.isfinite(r.points[..., 2]), r.points[..., 2], torch.nan) / g)
            d = (r.points - scale * _unproject(g, k)).abs()
            out["points"] = float(d[torch.isfinite(d)].mean())
    return out


def _own_multiview(r: Any, gt: dict[str, Any]) -> dict[str, float | None]:  # noqa: ANN401
    if r.depth is None:
        return {}
    dev, ids = r.depth.device, list(r.views)
    g = torch.from_numpy(gt["depth"][ids]).float().to(dev)
    g = torch.where(g > 0, g, torch.nan)
    z = r.depth.float()
    scale = torch.nanmedian(torch.where(torch.isfinite(z), z, torch.nan) / g)
    out = {"depth": _mean_gap(z, (scale * g).cpu().numpy())}
    c2w = np.linalg.inv(gt["cam_to_world"][ids[0]]) @ gt["cam_to_world"][ids]
    c2w[:, :3, 3] *= float(scale)
    if r.intrinsics is not None:
        out["intrinsics"] = _mean_gap(r.intrinsics, gt["intrinsics"][ids])
    if r.cam_to_world is not None:
        first = torch.linalg.inv(r.cam_to_world[0].double())
        out["cam_to_world"] = _mean_gap(first @ r.cam_to_world.double(), c2w)
    if r.world_points is not None and r.cam_to_world is not None:
        k = torch.from_numpy(gt["intrinsics"][ids]).float().to(dev)
        to = (r.cam_to_world[0].double().cpu().numpy() @ c2w).astype(np.float32)
        cams = [_unproject(scale * d, kk) for d, kk in zip(g, k, strict=True)]
        world = [
            c @ torch.from_numpy(t[:3, :3]).to(dev).T + torch.from_numpy(t[:3, 3]).to(dev)
            for c, t in zip(cams, to, strict=True)
        ]
        out["world_points"] = _mean_gap(r.world_points, torch.stack(world).cpu().numpy())
    return out


def epipolar(f: np.ndarray, x1: torch.Tensor, x2: torch.Tensor) -> torch.Tensor:
    """Distance in px of the points `x2` to the epipolar lines of `x1` (`[N, 2]` each)."""
    one = torch.ones_like(x1[:, :1])
    line = torch.cat([x1, one], 1).double() @ torch.from_numpy(f).to(x1.device).T
    return ((torch.cat([x2, one], 1).double() * line).sum(1) / line[:, :2].norm(dim=1).clamp_min(1e-12)).abs()


def _own_matches(r: Any, f: np.ndarray) -> dict[str, float | None]:  # noqa: ANN401
    if hasattr(r, "pairs"):
        if not len(r.pairs):
            return {}
        d = epipolar(f, r.keypoints1[r.pairs[:, 0]], r.keypoints2[r.pairs[:, 1]])
        return {"matches": float((d > 3).double().mean()), "scores": stated(r.scores)}  # noqa: PLR2004
    h, w = r.warp.shape[-2:]
    y, x = torch.meshgrid(*(torch.arange(s, device=r.warp.device, dtype=torch.float32) for s in (h, w)), indexing="ij")
    sure = (r.certainty > 0.5).flatten()  # noqa: PLR2004
    out: dict[str, float | None] = {"certainty": stated(r.certainty)}
    if sure.any():
        d = epipolar(f, torch.stack([x.flatten(), y.flatten()], 1)[sure], r.warp.flatten(1).T[sure])
        out |= dict.fromkeys(("warp.x", "warp.y"), float(d.mean()))
    return out


def _own_instances(r: Any, gt: dict[str, Any]) -> dict[str, float | None]:  # noqa: ANN401
    out: dict[str, float | None] = {} if r.scores is None else {"scores": stated(r.scores)}
    if "boxes" not in gt or r.boxes is None:
        return out
    mine = r.boxes.float().cpu().numpy()
    same = None
    if "names" in gt and r.labels is not None and len(r.class_names):
        names = np.array(r.class_names)[r.labels.cpu().numpy()]
        same = names[:, None] == np.array(gt["names"])[None]
    i, j = pair(mine, gt["boxes"], same)
    if len(i) and "keypoints" not in gt:
        out["boxes"] = float(np.abs(mine[i] - gt["boxes"][j]).mean())
    if len(i) and "keypoints" in gt and hasattr(r, "keypoint_names"):
        coco17 = KEYPOINTS.read_text(encoding="utf-8").split()
        at = [(list(r.keypoint_names).index(k), m) for m, k in enumerate(coco17) if k in r.keypoint_names]
        if len(at) >= 10:  # noqa: PLR2004 - a body model
            a, b = np.array(at).T
            want = gt["keypoints"][j][:, b]
            d = np.abs(r.keypoints.float().cpu().numpy()[i][:, a] - want[..., :2])[want[..., 2] > 0]
            out["keypoints"] = float(d.mean()) if d.size else None
            out |= {"boxes": float(np.abs(mine[i] - gt["boxes"][j]).mean())} if "boxes" not in out else {}
    return out


def own_error(model: Any, item: Item, r: Any) -> dict[str, float | None]:  # noqa: ANN401, C901, PLR0911, PLR0912
    """The error of the float32 result `r` on `item`, per output (names as `mode_parity_device.maps`)."""
    task, gt = model.card.task, item.gt
    if task == "depth":
        return _own_depth(r, gt)
    if task == "multiview":
        return _own_multiview(r, gt)
    if task == "matching":
        return _own_matches(r, gt["fundamental"])
    if task == "classification":
        return {"probs": stated(r.logits.sigmoid() if r.multi_label else r.logits.float().softmax(-1))}
    if task == "segmentation":
        return {"labels": float(1 - r.logits.float().softmax(-3).amax(-3).mean())}
    if task == "edges":
        return {"edges": stated(r.edges)} if model.card.family in {"hed", "pidinet", "teed"} else {}
    if task == "tracking":
        out = {"tracks": _mean_gap(r.tracks, gt["tracks"])}
        return out | ({} if r.visibility is None else {"visibility": _mean_gap(r.visibility, gt["visibility"])})
    if task == "ocr":
        got = {w for t in r.texts for w in (t.lower(), *t.lower().split())}  # words of a row may come as one line
        return {"texts": float(np.mean([t.lower() not in got for t in gt["texts"]])), "scores": stated(r.scores)}
    if "caption" in gt:
        return {}
    if isinstance(r, dict):  # SAM: one result per prompt; a clip has masks of its own
        parts = {k: Item((), {}, {"mask": gt["clip"][2]} if k == "video_" else {"mask": gt["mask"]}) for k in r}
        return {p + k: v for p, part in parts.items() for k, v in own_error(model, part, r[p]).items()}
    if "mask" in gt:  # a mask per prompt
        want = torch.from_numpy(gt["mask"]).to(r.masks.device)
        if not hasattr(r, "iou_scores"):
            low = getattr(r, "pred_masks", None)
            wrong = float((r.masks != want).float().mean())
            return {"masks": wrong} | ({} if low is None else {"mask_probs": stated(low.sigmoid())})
        m = r.masks.reshape(-1, H, W)
        true = (m & want).sum((1, 2)) / (m | want).sum((1, 2)).clamp_min(1)
        scores = r.iou_scores.flatten().float()
        wrong = (m[scores.argmax()] != want).float().mean()
        gap = float((scores - true).abs().mean())
        return {"masks": float(wrong), "iou_scores": gap, "mask_probs": stated(r.pred_masks.sigmoid())}
    if task in {"detection", "pose", "promptable_segmentation"}:
        return _own_instances(r, gt)
    return {k: _mean_gap(getattr(r, k), v) for k, v in gt.items() if getattr(r, k, None) is not None}
