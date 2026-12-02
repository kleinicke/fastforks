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
import json
import os
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation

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


def stage(inp: Path, data: Path) -> list[str]:  # noqa: C901, PLR0912, PLR0915
    """Make the input images of the example workflows from the test data; return what could not be made."""
    missing: list[str] = []
    inp.mkdir(parents=True, exist_ok=True)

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
    env = {**os.environ, "PYTHONPATH": str(ROOT / "src"), "PYTHONUTF8": "1", "FASTFORKS_NONCOMMERCIAL": "1"}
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


def run_one(port: int, prompt: Json, timeout: float) -> Json:
    """Submit one API-format prompt and wait for its history entry."""
    t0 = time.time()
    sub = _post(f"http://127.0.0.1:{port}/prompt", {"prompt": prompt, "client_id": "ffrun"})
    if "prompt_id" not in sub:
        return {"status": "rejected", "error": json.dumps(sub)[:1500], "seconds": round(time.time() - t0, 1)}
    pid = sub["prompt_id"]
    while time.time() - t0 < timeout:
        hist = _get(f"http://127.0.0.1:{port}/history/{pid}")
        if pid in hist:
            h = hist[pid]
            st = h.get("status", {})
            out = {
                "seconds": round(time.time() - t0, 1),
                "outputs": {
                    k: {kk: len(vv) if isinstance(vv, list) else vv for kk, vv in v.items()}
                    for k, v in h.get("outputs", {}).items()
                },
            }
            if st.get("status_str") == "success":
                return {"status": "ok", **out}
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
    files = [f for p in a.workflows for f in (sorted(p.glob("fastforks-*.json")) if p.is_dir() else [p])]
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
            prompt, notes = to_api(json.loads(f.read_text(encoding="utf-8")), oi)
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
