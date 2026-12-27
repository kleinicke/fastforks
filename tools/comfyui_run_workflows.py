"""Run the pack's example workflows in a real ComfyUI server and record what each one did.

`comfyui_validate.py` runs the nodes one by one; this runs whole workflows the way a user does: start ComfyUI with the
pack, convert each saved workflow (UI format) to the API format with the server's `/object_info`, submit it to
`/prompt`, wait for `/history` and record the outcome (executed, error with the failing node, seconds, the outputs).

    stage --input DIR       copy or make the input images the workflows name into DIR (a ComfyUI `input` folder)
    objinfo --comfy DIR     write the server's /object_info (for make_workflows.py)
    run --comfy DIR         start ComfyUI (a portable install's folder), run the workflows, write one jsonl row each

Nodes whose type the server does not have (another pack's branch of a comparison workflow) are dropped, together with
every output node that then lacks a required input. Run it under the GPU lock of the machine.
"""

from __future__ import annotations

import argparse
import io
import json
import math
import os
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
PACK = ROOT / "integrations" / "comfyui"
DEFAULT_DATA = Path(os.environ.get("COMFYRUN_DATA", str(Path.home() / "projects/data")))
SKIP_TYPES = {"Note", "MarkdownNote", "PrimitiveNode"}
Json = dict[str, Any]


def _get(url: str) -> Any:  # noqa: ANN401 - decoded JSON
    with urllib.request.urlopen(url, timeout=60) as r:  # noqa: S310 - http to the local server
        return json.load(r)


def _post(url: str, body: Json) -> Any:  # noqa: ANN401 - decoded JSON
    req = urllib.request.Request(url, json.dumps(body).encode(), {"Content-Type": "application/json"})  # noqa: S310
    try:
        with urllib.request.urlopen(req, timeout=60) as r:  # noqa: S310 - http to the local server
            return json.load(r)
    except urllib.error.HTTPError as e:
        return {"http_error": e.code, "body": e.read().decode(errors="replace")}


# --------------------------------------------------------------------------------------------- UI -> API format


def _is_widget(t: list[Any]) -> bool:
    kind = t[0]
    opts = t[1] if len(t) > 1 and isinstance(t[1], dict) else {}
    if opts.get("forceInput"):
        return False
    return isinstance(kind, list) or kind in {"INT", "FLOAT", "STRING", "BOOLEAN", "COMBO", "COLORCODE", "LOAD_3D"}


def to_api(wf: Json, oi: Json) -> tuple[Json, list[str]]:  # noqa: C901, PLR0912
    """The API-format prompt of a UI-format workflow, and the notes on what was dropped."""
    notes: list[str] = []
    nodes = {n["id"]: n for n in wf["nodes"]}
    links = {link[0]: link for link in wf["links"]}
    dropped = {i for i, n in nodes.items() if n["type"] in SKIP_TYPES or n.get("mode") in (2, 4)}
    for i, n in nodes.items():
        if n["type"] not in oi and n["type"] not in SKIP_TYPES:
            notes.append(f"{n['type']} (node {i}) is not installed")
            dropped.add(i)
    prompt: Json = {}
    for i, n in nodes.items():
        if i in dropped:
            continue
        spec = oi[n["type"]]
        ins = {**spec["input"].get("required", {}), **spec["input"].get("optional", {})}
        linked = {x["name"]: x["link"] for x in n.get("inputs", []) if x.get("link") is not None}
        values = list(n.get("widgets_values") or [])
        inputs: Json = {}
        for name, t in ins.items():
            opts = t[1] if len(t) > 1 and isinstance(t[1], dict) else {}
            if _is_widget(t):
                value = values.pop(0) if values else opts.get("default")
                if opts.get("control_after_generate") and values:
                    values.pop(0)
                if opts.get("image_upload") and values:
                    values.pop(0)
                inputs[name] = value
            if name in linked:
                src = links[linked[name]]
                inputs[name] = [str(src[1]), src[2]]
        prompt[str(i)] = {"class_type": n["type"], "inputs": inputs}
    # a link into a dropped node is gone: drop what needs it, until nothing changes
    changed = True
    while changed:
        changed = False
        for key in list(prompt):
            for name, v in prompt[key]["inputs"].items():
                if isinstance(v, list) and len(v) == 2 and isinstance(v[0], str) and v[0] not in prompt:  # noqa: PLR2004
                    required = name in oi[prompt[key]["class_type"]]["input"].get("required", {})
                    if required:
                        notes.append(f"{prompt[key]['class_type']} (node {key}) needs the dropped node {v[0]}")
                        del prompt[key]
                        changed = True
                        break
            else:
                for name in [k for k, v in prompt[key]["inputs"].items() if isinstance(v, list) and v[0] not in prompt]:
                    del prompt[key]["inputs"][name]
    return prompt, notes


# --------------------------------------------------------------------------------------------------- input images


def _save(arr: np.ndarray, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8)).save(path)


def _img(path: Path) -> np.ndarray:
    return np.asarray(Image.open(path).convert("RGB"))


def stage_files(inp: Path, data: Path) -> list[str]:
    """The non-image inputs: a CT volume and a synthetic hand-eye problem; return what could not be made."""
    missing: list[str] = []
    ct = data / "totalsegmentator_subset/s0291/ct.nii.gz"
    if ct.exists():
        shutil.copyfile(ct, inp / "ct.nii.gz")
    else:
        missing.append("ct.nii.gz (TotalSegmentator subset)")
    from scipy.spatial.transform import Rotation  # noqa: PLC0415 - only `stage` needs scipy

    rng = np.random.default_rng(0)

    def pose(rot: np.ndarray, t: np.ndarray) -> np.ndarray:
        m = np.eye(4)
        m[:3, :3] = Rotation.from_rotvec(rot).as_matrix()
        m[:3, 3] = t
        return m

    x = pose(np.array([0.1, -0.2, 0.3]), np.array([0.03, 0.01, 0.08]))  # camera in the gripper
    board = pose(np.array([0.2, 0.1, -0.4]), np.array([0.5, 0.1, 0.0]))  # board in the robot base
    robot, seen = [], []
    for _ in range(12):
        g = pose(rng.normal(0, 0.5, 3), rng.normal(0, 0.2, 3) + np.array([0.4, 0, 0.5]))
        robot.append(g.tolist())
        seen.append((np.linalg.inv(x) @ np.linalg.inv(g) @ board).tolist())
    (inp / "hand_eye.json").write_text(json.dumps({"robot_poses": robot, "board_poses": seen}), encoding="utf-8")
    (inp / "problem.txt").write_text(_bal_problem(rng), encoding="utf-8")
    return missing


def _bal_problem(rng: np.random.Generator, cams: int = 6, pts: int = 80) -> str:
    """A synthetic bundle-adjustment problem in the BAL text format (noisy start, exact observations)."""
    from scipy.spatial.transform import Rotation  # noqa: PLC0415 - only `stage` needs scipy

    points = rng.uniform(-1, 1, (pts, 3)) + np.array([0, 0, -6.0])  # BAL cameras look along -z
    rotvec = rng.normal(0, 0.05, (cams, 3))
    trans = rng.normal(0, 0.3, (cams, 3))
    focal = 500.0
    obs = []
    for c in range(cams):
        cam = Rotation.from_rotvec(rotvec[c]).apply(points) + trans[c]
        xy = -cam[:, :2] / cam[:, 2:3]
        obs += [(c, p, *(focal * xy[p])) for p in range(pts)]
    lines = [f"{cams} {pts} {len(obs)}"]
    lines += [f"{c} {p} {x:.6f} {y:.6f}" for c, p, x, y in obs]
    for c in range(cams):  # the start: perturbed cameras (rotation, translation, focal, k1, k2) and points
        noisy = np.concatenate([rotvec[c] + rng.normal(0, 0.01, 3), trans[c] + rng.normal(0, 0.05, 3), [focal, 0, 0]])
        lines += [f"{v:.9f}" for v in noisy]
    lines += [f"{v:.9f}" for v in (points + rng.normal(0, 0.05, points.shape)).ravel()]
    return "\n".join(lines) + "\n"


def _stage_depth(inp: Path, frames: int = 4) -> None:
    """`depth/`: one metric depth map per clip frame (a tilted plane), for the camera-tracking workflow."""
    clip = inp / "clip0.png"
    if not clip.exists():
        return
    h, w = _img(clip).shape[:2]
    (inp / "depth").mkdir(exist_ok=True)
    plane = (3.0 + 0.002 * np.arange(w)[None, :] + 0.001 * np.arange(h)[:, None]).astype(np.float32)
    for i in range(frames):
        np.save(inp / "depth" / f"{i:05d}.npy", plane)


_EAN_L = ["0001101", "0011001", "0010011", "0111101", "0100011", "0110001", "0101111", "0111011", "0110111", "0001011"]
_EAN_PARITY = ["LLLLLL", "LLGLGG", "LLGGLG", "LLGGGL", "LGLLGG", "LGGLLG", "LGGGLL", "LGLGLG", "LGLGGL", "LGGLGL"]


def _ean13(digits: str, module: int = 3, height: int = 90) -> np.ndarray:
    """An EAN-13 symbol (12 digits + check digit) with quiet zones, `[H, W, 3]` uint8."""
    g_code = [c.translate(str.maketrans("01", "10"))[::-1] for c in _EAN_L]
    r_code = [c.translate(str.maketrans("01", "10")) for c in _EAN_L]
    d = [int(c) for c in digits]
    d.append((10 - sum(v * (3 if i % 2 else 1) for i, v in enumerate(d)) % 10) % 10)
    left = "".join((_EAN_L if p == "L" else g_code)[v] for p, v in zip(_EAN_PARITY[d[0]], d[1:7], strict=True))
    bits = "101" + left + "01010" + "".join(r_code[v] for v in d[7:]) + "101"
    row = np.repeat(np.array([0 if b == "1" else 255 for b in "0" * 11 + bits + "0" * 11], np.uint8), module)
    return np.repeat(np.tile(row, (height, 1))[..., None], 3, 2)


def _qr(text: str, module: int = 5) -> np.ndarray | None:
    """A QR code of `text` (OpenCV's encoder); None without OpenCV."""
    try:
        import cv2  # noqa: PLC0415 - optional, only to make the example inputs
    except ImportError:
        return None
    code = cv2.QRCodeEncoder.create().encode(text)
    img = cv2.resize(code, None, fx=module, fy=module, interpolation=cv2.INTER_NEAREST)
    return np.repeat(np.pad(img, 4 * module, constant_values=255)[..., None], 3, 2)


_PAGE_TEXT = [
    "Delivery note and packing list",
    "Order 2026-1187 shipped to the warehouse in Hamburg.",
    "Each pallet carries a label with a QR code and an EAN-13",
    "barcode. Scan the code before the pallet is moved, then",
    "check the count against this list and sign below.",
    "Damaged goods are reported to the carrier within 24 hours.",
]


def _text_page(lines: list[str], size: tuple[int, int], *, scale: int = 1) -> Image.Image:
    """A white page with `lines` of text from the top (DejaVu Sans when installed)."""
    from PIL import ImageDraw, ImageFont  # noqa: PLC0415

    page = Image.new("RGB", size, "white")
    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 26 * scale)
    except OSError:
        font = ImageFont.load_default()
    draw = ImageDraw.Draw(page)
    for k, line in enumerate(lines):
        draw.text((60 * scale, (60 + 48 * k) * scale), line, fill="black", font=font)
    return page


def _paste(page: Image.Image, code: np.ndarray, xy: tuple[int, int]) -> None:
    page.paste(Image.fromarray(code), xy)


def _stage_codes(inp: Path) -> list[str]:
    """`codes_single.png` (a parcel label with a QR and an EAN-13 code) and `codes_long.png` (a tall page)."""
    qr = [_qr(f"https://fastforks.dev/scan?id={k}") for k in (42, 43, 44)]
    if any(q is None for q in qr):
        return ["codes_single, codes_long (need OpenCV for the QR encoder)"]
    label = _text_page(_PAGE_TEXT[:3], (900, 520))
    _paste(label, qr[0], (60, 230))  # type: ignore[arg-type]
    _paste(label, _ean13("400638133393", module=3, height=110), (400, 280))
    _save(np.asarray(label), inp / "codes_single.png")
    long = _text_page(_PAGE_TEXT * 8, (1400, 3600))  # a long page: text blocks, codes at the top, middle and bottom
    _paste(long, qr[1], (1000, 40))  # type: ignore[arg-type]
    _paste(long, _ean13("590123412345", module=3, height=100), (700, 1800))
    _paste(long, qr[2], (100, 3300))  # type: ignore[arg-type]
    _save(np.asarray(long), inp / "codes_long.png")
    return []


def _stage_pages(inp: Path, n: int = 3) -> list[str]:
    """`page0.png` ..: photos of text pages on a dark table, each turned and in perspective (OpenCV)."""
    try:
        import cv2  # noqa: PLC0415 - optional, only to make the example inputs
    except ImportError:
        return ["page0..2 (need OpenCV for the perspective)"]
    for k in range(n):
        text = [f"Page {k + 1} of {n}", "", *_PAGE_TEXT[1:], "", f"Reference number {1187 + k}.", *_PAGE_TEXT[1:3]]
        page = np.asarray(_text_page(text, (700, 900)))
        table = np.full((1100, 900, 3), (60, 45, 35), np.uint8)
        src = np.float32([[0, 0], [700, 0], [700, 900], [0, 900]])
        dst = np.float32([[110, 90], [800, 60 + 40 * k], [780, 1010], [90 + 30 * k, 980]])
        warped = cv2.warpPerspective(
            page, cv2.getPerspectiveTransform(src, dst), (900, 1100), table, cv2.INTER_LINEAR, cv2.BORDER_TRANSPARENT
        )
        _save(warped, inp / f"page{k}.png")
    return []


def _stage_rig(inp: Path, data: Path) -> list[str]:
    """`rig_left0..3.png`, `rig_right0..3.png` (OpenCV sample rig), `rig_stereo.yaml`."""
    base = data / "calibration/opencv_samples_stereo"
    pairs = [(f, base / f.name.replace("left", "right")) for f in sorted(base.glob("left*.jpg"))]
    if not pairs or not all(r.exists() for _, r in pairs):
        return ["rig_left / rig_right (opencv samples)"]
    for k, (left, right) in enumerate(pairs[:4]):
        _save(_img(left), inp / f"rig_left{k}.png")
        _save(_img(right), inp / f"rig_right{k}.png")
    try:
        import cv2  # noqa: PLC0415 - optional, only to make the example inputs
    except ImportError:
        return ["rig_stereo.yaml (need OpenCV for the calibration)"]
    size, board = (640, 480), (9, 6)
    grid = np.zeros((board[0] * board[1], 3), np.float32)
    grid[:, :2] = np.mgrid[0 : board[0], 0 : board[1]].T.reshape(-1, 2) * 0.025  # 25 mm squares
    obj, pl, pr = [], [], []
    for left, right in pairs:
        gl, gr = (cv2.imread(str(f), cv2.IMREAD_GRAYSCALE) for f in (left, right))
        (okl, cl), (okr, cr) = (cv2.findChessboardCorners(g, board) for g in (gl, gr))
        if okl and okr:
            obj.append(grid)
            pl.append(cl)
            pr.append(cr)
    _, k1, d1, _, _ = cv2.calibrateCamera(obj, pl, size, None, None)[:5]
    _, k2, d2, _, _ = cv2.calibrateCamera(obj, pr, size, None, None)[:5]
    _, k1, d1, k2, d2, rot, trans, _, _ = cv2.stereoCalibrate(
        obj, pl, pr, k1, d1, k2, d2, size, flags=cv2.CALIB_FIX_INTRINSIC
    )

    def mat(name: str, a: np.ndarray) -> str:
        a = np.asarray(a, np.float64)
        rows, cols = a.shape if a.ndim > 1 else (1, a.size)
        data_ = ", ".join(repr(float(v)) for v in a.ravel())
        return f"{name}: !!opencv-matrix\n   rows: {rows}\n   cols: {cols}\n   dt: d\n   data: [ {data_} ]\n"

    text = f"%YAML:1.0\n---\nimage_width: {size[0]}\nimage_height: {size[1]}\n"
    text += (
        mat("K1", k1) + mat("D1", d1) + mat("K2", k2) + mat("D2", d2) + mat("R", rot) + mat("T", trans.reshape(3, 1))
    )
    (inp / "rig_stereo.yaml").write_text(text, encoding="utf-8")
    return []


def stage(inp: Path, data: Path) -> list[str]:  # noqa: C901, PLR0912, PLR0915
    """Make the input images of the example workflows from the test data; return what could not be made."""
    missing: list[str] = []
    inp.mkdir(parents=True, exist_ok=True)
    if links := [p.name for p in inp.rglob("*") if p.is_symlink()]:  # writing to a link changes the linked file
        msg = f"{inp} contains links ({', '.join(sorted(links)[:3])}): stage into a folder without links"
        raise SystemExit(msg)

    def first(pattern: str, base: Path) -> Path | None:
        hits = sorted(base.glob(pattern))
        return hits[0] if hits else None

    example = inp / "example.png"
    big = None
    garden = first("mipnerf360/*/images_4/*.JPG", data) or first("mipnerf360/*/images_4/*.jpg", data)
    if garden:
        big = _img(garden)
    davis = data / "davis2017/DAVIS/JPEGImages/480p"
    clips = sorted((davis / "bear").glob("*.jpg"))[:8:2] if (davis / "bear").is_dir() else []
    for k, p in enumerate(clips):
        _save(_img(p), inp / f"clip{k}.png")
    if len(clips) < 4:  # noqa: PLR2004
        missing.append("clip0..3 (DAVIS bear)")
    for k, p in enumerate(sorted((davis / "bear").glob("*.jpg"))[:48:4] if clips else []):
        _save(_img(p), inp / "video_frames" / f"{k:05d}.png")
    if big is not None:
        for k, p in enumerate(sorted(garden.parent.glob("*"))[:12]):  # type: ignore[union-attr]
            _save(_img(p), inp / "sfm_photos" / f"{k:05d}.png")
    swan = sorted((davis / "blackswan").glob("*.jpg")) if (davis / "blackswan").is_dir() else []
    if len(swan) > 30:  # noqa: PLR2004
        _save(_img(swan[0]), inp / "before.png")
        _save(_img(swan[12]), inp / "after.png")
    else:
        missing.append("before / after")
    if big is not None:
        _save(big, inp / "sfm_query.png")
        h, w = big.shape[:2]
        step = int(w * 0.35)
        for k in range(3):  # overlapping windows of one wide photo
            x = k * step
            _save(big[:, x : x + int(w * 0.5)], inp / f"pano{k}.png")
        for k, g in enumerate((0.45, 1.0, 2.2)):  # an exposure bracket
            _save((big.astype(np.float32) / 255) ** (1 / g) * 255, inp / f"bracket{k}.png")
        for k in range(3):  # overlapping crops of a (nearly) flat scene
            y, x = 12 * k, 20 * k
            _save(big[y : y + h - 40, x : x + w - 60], inp / f"flat{k}.png")
        if not example.exists():
            _save(big, example)
        _save(np.asarray(Image.fromarray(big).resize((w // 6, h // 6))), inp / "small.png")
    else:
        missing.append("sfm_query, pano, bracket, flat, small (mipnerf360)")
    people = first("coco/val2017/000000000785.jpg", data) or first("coco/val2017/*.jpg", data)
    if people:
        _save(_img(people), inp / "scene.png")
    else:
        missing.append("scene.png (COCO val2017)")
    pair = data / "stereo/Middlebury/2014/Adirondack-perfect"
    if (pair / "im0.png").exists():
        _save(_img(pair / "im0.png"), inp / "stereo_left.png")
        _save(_img(pair / "im1.png"), inp / "stereo_right.png")
    else:
        missing.append("stereo pair (Middlebury 2014)")
    boards = sorted((data / "calibration/opencv_samples_stereo").glob("left0[1-4].jpg"))
    for k, p in enumerate(boards):
        _save(_img(p), inp / f"board{k}.png")
    if len(boards) < 4:  # noqa: PLR2004
        missing.append("board0..3 (opencv samples)")
    _stage_depth(inp)
    missing += _stage_codes(inp) + _stage_pages(inp) + _stage_rig(inp, data)
    return [*missing, *stage_files(inp, data)]


# --------------------------------------------------------------------------------------------------- the server


def start_server(comfy: Path, base: Path, port: int, log: Path, extra: list[str]) -> subprocess.Popen[bytes]:
    """Start ComfyUI (portable layout) on `base` with the pack linked into its `custom_nodes`."""
    (base / "custom_nodes").mkdir(parents=True, exist_ok=True)
    link = base / "custom_nodes" / "comfyui-fastforks"
    if not link.exists():
        if os.name == "nt":
            subprocess.run(["cmd", "/c", "mklink", "/J", str(link), str(PACK)], check=True, capture_output=True)
        else:
            link.symlink_to(PACK, target_is_directory=True)
    pypath = [
        x for x in os.environ.get("COMFYRUN_EXTRA_PYTHONPATH", "").split(os.pathsep) if x
    ]  # e.g. other packs' deps
    env = {
        **os.environ,
        "PYTHONPATH": os.pathsep.join([str(ROOT / "src"), *pypath]),
        "PYTHONUTF8": "1",
        "FASTFORKS_NONCOMMERCIAL": "1",
    }
    windows = os.name == "nt"
    python = (
        comfy / "python_embeded" / "python.exe" if windows else Path(os.environ.get("COMFYRUN_PYTHON", sys.executable))
    )
    cmd = [
        str(python),
        "-s",
        str(comfy / "ComfyUI" / "main.py"),
        *(["--windows-standalone-build"] if windows else []),
        "--base-directory",
        str(base),
        "--port",
        str(port),
        "--disable-auto-launch",
        *extra,
    ]
    return subprocess.Popen(cmd, cwd=comfy, env=env, stdout=log.open("wb"), stderr=subprocess.STDOUT)


def wait_ready(port: int, proc: subprocess.Popen[bytes], timeout: float = 300) -> None:
    """Wait until the server answers; raise if it exits or never does."""
    t0 = time.time()
    while time.time() - t0 < timeout:
        if proc.poll() is not None:
            msg = f"ComfyUI exited with {proc.returncode} before it was ready"
            raise RuntimeError(msg)
        try:
            _get(f"http://127.0.0.1:{port}/system_stats")
        except (urllib.error.URLError, ConnectionError, TimeoutError):
            time.sleep(2)
        else:
            return
    msg = f"ComfyUI not ready after {timeout:.0f} s"
    raise RuntimeError(msg)


def rejected_nodes(sub: Json) -> list[str]:
    """The invalid nodes of an accepted prompt: ComfyUI drops the outputs that need them and runs the rest."""
    return [
        f"{v.get('class_type')} ({k}): {e.get('message')}: {e.get('details')}"
        for k, v in (sub.get("node_errors") or {}).items()
        for e in v.get("errors", [])
    ]


def run_one(port: int, prompt: Json, timeout: float) -> Json:
    """Submit one API-format prompt and wait for its history entry; `partial` = some outputs were refused as invalid."""
    t0 = time.time()
    sub = _post(f"http://127.0.0.1:{port}/prompt", {"prompt": prompt, "client_id": "ffrun"})
    if "prompt_id" not in sub:
        return {"status": "rejected", "error": json.dumps(sub)[:1500], "seconds": round(time.time() - t0, 1)}
    pid, refused = sub["prompt_id"], rejected_nodes(sub)
    while time.time() - t0 < timeout:
        hist = _get(f"http://127.0.0.1:{port}/history/{pid}")
        if pid in hist:
            h = hist[pid]
            st = h.get("status", {})
            shots = [  # the image outputs (files in ComfyUI's output / temp folder), in node order
                im for v in h.get("outputs", {}).values() for im in v.get("images", []) if isinstance(im, dict)
            ]
            out = {
                "seconds": round(time.time() - t0, 1),
                "images": shots,
                "node_images": {  # the first image of each output node, for the sheet thumbnail
                    k: ims[0]
                    for k, v in h.get("outputs", {}).items()
                    if (ims := [im for im in v.get("images", []) if isinstance(im, dict)])
                },
                "outputs": {
                    k: {kk: len(vv) if isinstance(vv, list) else vv for kk, vv in v.items()}
                    for k, v in h.get("outputs", {}).items()
                },
            }
            if st.get("status_str") == "success":
                return (
                    {"status": "partial", "error": "; ".join(refused)[:1500], **out}
                    if refused
                    else {"status": "ok", **out}
                )
            err = next((m[1] for m in st.get("messages", []) if m[0] == "execution_error"), {})
            return {
                "status": "error",
                "node": f"{err.get('node_type')} ({err.get('node_id')})",
                "error": str(err.get("exception_message", ""))[:1500],
                **out,
            }
        time.sleep(1)
    _post(f"http://127.0.0.1:{port}/interrupt", {})
    return {"status": "timeout", "seconds": round(time.time() - t0, 1)}


def save_thumb(port: int, shot: Json, path: Path, *, width: int = 512, max_bytes: int = 60_000) -> None:
    """Fetch one output image from the server and save it as a JPEG of `width` px under `max_bytes`."""
    im = _view(port, shot)
    im = im.resize((width, max(1, round(im.height * width / im.width))), Image.Resampling.LANCZOS)
    save_jpeg(im, path, max_bytes)


def _view(port: int, shot: Json) -> Image.Image:
    q = urllib.parse.urlencode({k: shot.get(k, "") for k in ("filename", "subfolder", "type")})
    with urllib.request.urlopen(f"http://127.0.0.1:{port}/view?{q}", timeout=60) as r:
        im = Image.open(io.BytesIO(r.read()))
    if im.mode not in {"RGBA", "LA", "PA"} and "transparency" not in im.info:
        return im.convert("RGB")
    im = im.convert("RGBA")  # a cut-out: show the transparent part as a checkerboard
    cells = (np.indices((im.height, im.width)) // 16).sum(0) % 2
    board = Image.fromarray(np.where(cells[..., None] == 1, 205, 245).astype(np.uint8).repeat(3, 2))
    board.paste(im, mask=im.getchannel("A"))
    return board


SHEET_TILES = 8
CELL = (320, 213)  # 3:2
LABEL_H = 22


def sheet_tiles(wf: Json, prompt: Json, node_images: dict[str, Json]) -> list[tuple[str, Json]]:
    """What a workflow's thumbnail shows: its first loaded image, then the first image of each output node.

    In the canvas order of the nodes (top to bottom, then left to right), each labelled with the node's title, so
    the thumbnail reads like the workflow: input, then what each branch made.
    """
    nodes = {str(n["id"]): n for n in wf["nodes"]}

    def order(key: str) -> tuple[float, float]:
        pos = nodes.get(key, {}).get("pos", [0, 0])
        if isinstance(pos, dict):
            pos = [pos.get("0", 0), pos.get("1", 0)]
        return (float(pos[1]), float(pos[0]))

    def label(key: str) -> str:
        # an output node's own title, else walk up its first linked input (through MaskToImage and the like) to the
        # first node with a model, which names the branch best; else the first titled node, else the feeding type
        if title := nodes.get(key, {}).get("title"):
            return str(title)
        titled, feed_type, cur = "", "", key
        for _ in range(5):
            links = [v for v in prompt.get(cur, {}).get("inputs", {}).values() if isinstance(v, list) and v]
            if not links or links[0][0] not in prompt:
                break
            cur = links[0][0]
            node = prompt[cur]
            feed_type = feed_type or node["class_type"]
            if isinstance(model := node["inputs"].get("model"), str):
                return model
            titled = titled or str(nodes.get(cur, {}).get("title") or "")
        return titled or feed_type or str(prompt.get(key, {}).get("class_type", key))

    tiles: list[tuple[str, Json]] = []
    loads = sorted((k for k, v in prompt.items() if v["class_type"] == "LoadImage"), key=order)
    if loads and isinstance(name := prompt[loads[0]]["inputs"].get("image"), str):
        tiles.append(("Input", {"filename": name, "subfolder": "", "type": "input"}))
    tiles += [(label(k), node_images[k]) for k in sorted(node_images, key=order)]
    return tiles[:SHEET_TILES]


def compose_sheet(tiles: list[tuple[str, Image.Image]], *, gap: int = 4) -> Image.Image:
    """The tiles in a grid of 3:2 cells, each image letterboxed on black with its label in a bar below."""
    n = len(tiles)
    w, h = CELL

    def off(c: int) -> float:  # how far a sheet of c columns is from the cards' 3:2
        r = -(-n // c)
        return abs(math.log((c * w) / (r * (h + LABEL_H)) / 1.5))

    cols = min(range(1, n + 1), key=off)
    rows = -(-n // cols)
    sheet = Image.new("RGB", (cols * w + (cols - 1) * gap, rows * (h + LABEL_H) + (rows - 1) * gap), "white")
    draw = ImageDraw.Draw(sheet)
    try:
        font: ImageFont.ImageFont | ImageFont.FreeTypeFont = ImageFont.load_default(size=14)
    except TypeError:  # Pillow < 10.1
        font = ImageFont.load_default()
    for i, (name, im) in enumerate(tiles):
        text = name
        x, y = (i % cols) * (w + gap), (i // cols) * (h + LABEL_H + gap)
        cell = Image.new("RGB", (w, h), "black")
        fit = im.copy()
        fit.thumbnail((w, h), Image.Resampling.LANCZOS)
        cell.paste(fit, ((w - fit.width) // 2, (h - fit.height) // 2))
        sheet.paste(cell, (x, y))
        draw.rectangle((x, y + h, x + w - 1, y + h + LABEL_H - 1), fill=(32, 32, 32))
        while text and draw.textlength(text, font=font) > w - 10:
            text = text[:-2] + "…"
        draw.text((x + 5, y + h + 3), text, fill="white", font=font)
    return sheet


def save_jpeg(im: Image.Image, path: Path, max_bytes: int) -> None:
    """Save `im` as the best JPEG quality that stays under `max_bytes`."""
    for quality in (85, 75, 65, 55, 45, 35):
        buf = io.BytesIO()
        im.save(buf, "JPEG", quality=quality, optimize=True)
        if buf.tell() <= max_bytes:
            break
    path.write_bytes(buf.getvalue())


def save_sheet(
    port: int, tiles: list[tuple[str, Json]], path: Path, *, width: int = 512, max_bytes: int = 60_000
) -> None:
    """Fetch the tiles' images from the server and save them as one labelled sheet, `width` px wide."""
    shown: list[tuple[str, Image.Image]] = []
    for text, shot in tiles:
        try:
            shown.append((text, _view(port, shot)))
        except (urllib.error.URLError, OSError) as e:
            print(f"  sheet: {text} not fetched ({e})", flush=True)
    if any(text != "Input" for text, _ in shown):  # an input alone says nothing (the workflow's result is text)
        sheet = compose_sheet(shown)
        size = (width, round(sheet.height * width / sheet.width))
        save_jpeg(sheet.resize(size, Image.Resampling.LANCZOS), path, max_bytes)


def main() -> int:  # noqa: PLR0915
    """Entry point."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("stage")
    s.add_argument("--input", type=Path, required=True)
    s.add_argument("--data", type=Path, default=DEFAULT_DATA)
    o = sub.add_parser("objinfo", help="write the server's /object_info (the server runs with --cpu: no GPU, no lock)")
    o.add_argument("--comfy", type=Path, required=True)
    o.add_argument("--base", type=Path, required=True)
    o.add_argument("--out", type=Path, required=True)
    o.add_argument("--port", type=int, default=8198)
    r = sub.add_parser("run")
    r.add_argument(
        "--comfy",
        type=Path,
        required=True,
        help="a portable install's folder (python_embeded, ComfyUI); elsewhere the folder holding ComfyUI/, run with"
        " $COMFYRUN_PYTHON (default: this Python)",
    )
    r.add_argument("--base", type=Path, required=True, help="the server's base directory (input, output, models)")
    r.add_argument("--results", type=Path, required=True)
    r.add_argument("--workflows", type=Path, nargs="+", default=[PACK / "example_workflows"])
    r.add_argument("--only", nargs="*", default=[], help="substrings of workflow file names")
    r.add_argument("--timeout", type=float, default=1500)
    r.add_argument("--port", type=int, default=8199)
    r.add_argument("--thumbs", type=Path, help="save a 512 px JPEG of each workflow's last image output here")
    r.add_argument(
        "--sheets",
        type=Path,
        help="save each workflow's input and the first image of every output node, labelled, as one JPEG here",
    )
    r.add_argument("--extra", nargs="*", default=[], help="more ComfyUI arguments, e.g. --lowvram")
    a = ap.parse_args()
    if a.cmd == "stage":
        miss = stage(a.input, a.data)
        print("missing:", miss or "nothing")
        return 0
    if a.cmd == "objinfo":
        proc = start_server(a.comfy, a.base, a.port, a.out.with_suffix(".server.log"), ["--cpu"])
        try:
            wait_ready(a.port, proc)
            a.out.write_text(json.dumps(_get(f"http://127.0.0.1:{a.port}/object_info")), encoding="utf-8")
        finally:
            proc.terminate()
        return 0
    files = [f for p in a.workflows for f in (sorted(p.glob("*.json")) if p.is_dir() else [p])]
    if a.only:
        files = [f for f in files if any(o in f.name for o in a.only)]
    a.base.mkdir(parents=True, exist_ok=True)
    log = a.results.with_suffix(".server.log")
    proc = start_server(a.comfy, a.base, a.port, log, a.extra)
    try:
        wait_ready(a.port, proc)
        oi = _get(f"http://127.0.0.1:{a.port}/object_info")
        print(f"server up, {len(oi)} node types, {len(files)} workflows", flush=True)
        for f in files:
            wf = json.loads(f.read_text(encoding="utf-8"))
            prompt, notes = to_api(wf, oi)
            row: Json = {"workflow": f.stem, "notes": notes, "nodes": len(prompt)}
            row.update(run_one(a.port, prompt, a.timeout) if prompt else {"status": "empty"})
            print(
                row["workflow"],
                row["status"],
                row.get("seconds"),
                row.get("node", ""),
                row.get("error", "")[:200],
                flush=True,
            )
            if a.thumbs and row.get("images"):
                a.thumbs.mkdir(parents=True, exist_ok=True)
                save_thumb(a.port, row["images"][-1], a.thumbs / f"{f.stem}.jpg")
            if a.sheets and row.get("node_images"):
                a.sheets.mkdir(parents=True, exist_ok=True)
                save_sheet(a.port, sheet_tiles(wf, prompt, row["node_images"]), a.sheets / f"{f.stem}.jpg")
            with a.results.open("a", encoding="utf-8", newline="") as fh:
                fh.write(json.dumps(row) + "\n")
    finally:
        proc.terminate()
        try:
            proc.wait(30)
        except subprocess.TimeoutExpired:
            proc.kill()
    return 0


if __name__ == "__main__":
    sys.exit(main())
