"""Drive a real ComfyUI web UI (headless Chromium via Playwright) through one pack node: add, run, read the result.

Built for the Volume features node, but `--node` / the widget settings below fit any node of the pack. Needs a ComfyUI
install (`--comfy`, with its venv's Python: playwright, nibabel, safetensors, the fastforks pack deps) and the
Chromium that Playwright installed (`--chrome`). Server and browser are started and stopped per phase.

    cpu       server on --cpu (no GPU, no lock): the node in the search dialog and on the canvas, its inputs / outputs /
              tooltips, the other volume nodes, the console of the page, and the error messages of bad inputs
              (missing file, 2-D / 4-D / non-NIfTI file, path outside `input`, backend=kernels without CUDA,
              weights not installed)
    gpu       server on the GPU (run it under your GPU queue and a memory cap): the node, a Preview Image and a Preview
              Any wired in the UI, queued twice with the Run button (the second run changes only the preview level:
              the model must come from the pack's cache), then `/free`; GPU memory of the server after each step
    compare   the same input through `fastforks.load(...)` directly against the safetensors file of the gpu phase

Each phase writes `<out>/<phase>.json` and screenshots into `<out>/shots/`. Run every phase in a capped systemd unit
(AGENTS.md): the server is a child of the script and counts against the same cap.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
PACK = ROOT / "integrations" / "comfyui"
DATA = Path(os.environ.get("COMFYUI_UI_DATA", str(Path.home() / "projects/data")))
CT = DATA / "totalsegmentator_subset" / "s0013" / "ct.nii.gz"
VOLUME_NODES = ("Volume segmentation", "Volume click segmentation", "Volume features", "Volume post-processing")
Json = dict[str, Any]


def get(port: int, path: str) -> Any:  # noqa: ANN401 - decoded JSON
    """GET a JSON endpoint of the server."""
    with urllib.request.urlopen(f"http://127.0.0.1:{port}{path}", timeout=60) as r:
        return json.load(r)


def post(port: int, path: str, body: Json) -> int:
    """POST JSON, the HTTP status."""
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}{path}", json.dumps(body).encode(), {"Content-Type": "application/json"}
    )
    try:
        with urllib.request.urlopen(req, timeout=60) as r:  # noqa: S310
            return r.status
    except urllib.error.HTTPError as e:
        return e.code


class Server:
    """A ComfyUI server of `--comfy` on its own base folder, with the pack of this checkout linked in."""

    def __init__(self, args: argparse.Namespace, *, cpu: bool, env: dict[str, str] | None = None) -> None:  # noqa: D107
        self.args, self.cpu, self.port = args, cpu, args.port
        self.base = args.work / "base"
        self.log = args.out / f"server_{'cpu' if cpu else 'gpu'}.log"
        self.env = env or {}
        self.proc: subprocess.Popen[bytes] | None = None

    def start(self) -> None:
        """Start the server and wait until it answers (`--attach`: one that already runs)."""
        if self.args.attach:
            return
        for d in ("custom_nodes", "input", "output"):
            (self.base / d).mkdir(parents=True, exist_ok=True)
        link = self.base / "custom_nodes" / "comfyui-fastforks"
        if link.is_symlink() and link.resolve() != PACK:
            link.unlink()
        if not link.exists():
            link.symlink_to(PACK, target_is_directory=True)
        ct = self.base / "input" / "ct.nii.gz"
        if not ct.exists():
            ct.symlink_to(CT)
        env = {
            **os.environ,
            "PYTHONPATH": str(ROOT / "src"),
            "FASTFORKS_OFFLINE": "1",
            "FASTFORKS_NONCOMMERCIAL": "1",
            "FASTFORKS_WEIGHTS_PATH": f"{DATA / 'ff-weights'}:{DATA / 'gated_models'}",
            **({"CUDA_VISIBLE_DEVICES": ""} if self.cpu else {}),
            **self.env,
        }
        cmd = [sys.executable, "-s", str(self.args.comfy / "main.py"), "--base-directory", str(self.base)]
        cmd += ["--port", str(self.port), "--disable-auto-launch", *(["--cpu"] if self.cpu else [])]
        self.proc = subprocess.Popen(
            cmd, cwd=self.args.comfy, env=env, stdout=self.log.open("wb"), stderr=subprocess.STDOUT
        )
        t0 = time.time()
        while time.time() - t0 < 300:  # noqa: PLR2004
            if self.proc.poll() is not None:
                msg = f"ComfyUI exited with {self.proc.returncode}; see {self.log}"
                raise RuntimeError(msg)
            try:
                get(self.port, "/system_stats")
            except (urllib.error.URLError, ConnectionError, TimeoutError):
                time.sleep(1)
            else:
                return
        msg = "ComfyUI not ready after 300 s"
        raise RuntimeError(msg)

    def stop(self) -> None:
        """Stop the server (its GPU memory goes with it)."""
        if self.args.attach:
            return
        if self.proc and self.proc.poll() is None:
            self.proc.send_signal(signal.SIGINT)
            try:
                self.proc.wait(30)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait()

    def gpu_mib(self) -> float | None:
        """GPU memory (MiB) of this server's process per nvidia-smi."""
        out = subprocess.run(
            ["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            check=False,
        ).stdout
        for line in out.splitlines():
            pid, mib = (x.strip() for x in line.split(","))
            if self.proc and int(pid) == self.proc.pid:
                return float(mib)
        return None


class UI:
    """One headless Chromium page on the server."""

    def __init__(self, play: Any, srv: Server, shots: Path) -> None:  # noqa: ANN401, D107 - playwright's handle
        self.srv, self.shots = srv, shots
        self.browser = play.chromium.launch(executable_path=str(srv.args.chrome), args=["--no-sandbox"], headless=True)
        ctx = self.browser.new_context(viewport={"width": 1600, "height": 1000}, device_scale_factor=1)
        self.page = ctx.new_page()
        self.console: list[str] = []
        self.page.on("console", lambda m: self.console.append(f"{m.type}: {m.text}") if m.type == "error" else None)
        self.page.on("pageerror", lambda e: self.console.append(f"pageerror: {e}"))
        self.page.on(
            "response",
            lambda r: self.console.append(f"http {r.status}: {r.url}") if r.status >= 400 else None,  # noqa: PLR2004
        )
        self.page.goto(f"http://127.0.0.1:{srv.port}")
        self.page.wait_for_function("window.app && window.app.graph && window.LiteGraph", timeout=120_000)
        self.page.wait_for_timeout(5000)  # the default template loads late; clear after it
        self.page.evaluate("app.graph.clear()")
        self.page.wait_for_timeout(500)

    def shot(self, name: str, *, reset_view: bool = False) -> str:
        """Screenshot (device scale 1) to shots/NAME.png; `reset_view` puts the canvas back to 100 % at the origin."""
        if reset_view:
            self.page.evaluate(
                "app.canvas.ds.scale = 1; app.canvas.ds.offset = [0, 0]; app.canvas.setDirty(true, true)"
            )
            self.page.wait_for_timeout(500)
        self.shots.mkdir(parents=True, exist_ok=True)
        self.page.screenshot(path=str(self.shots / f"{name}.png"))
        return f"{name}.png"

    def add_node(self, query: str, x: int, y: int, shot: str | None = None) -> int:
        """Add a node as a user does: double-click the empty canvas (bottom), type into the search, Enter.

        The new node lands wherever the click was; it is then moved to canvas (x, y) so the layout is fixed.
        Returns the new node's id.
        """
        before = set(self.page.evaluate("app.graph._nodes.map(n => n.id)"))
        self.page.evaluate("app.canvas.ds.scale = 1; app.canvas.ds.offset = [0, 0]; app.canvas.setDirty(true, true)")
        self.page.wait_for_timeout(300)
        for px, py in [(1100, 930), (900, 880), (400, 800), (1200, 700)]:  # a double-click can be eaten after a tooltip
            self.page.mouse.move(px, py)
            self.page.wait_for_timeout(500)
            self.page.mouse.dblclick(px, py)
            try:
                self.page.wait_for_selector("input[placeholder^='Add a node']", timeout=4_000)
                break
            except Exception:  # noqa: BLE001, S112 - try the next spot
                continue
        else:
            self.shot(f"debug_no_search_{query.replace(' ', '_')}")
            msg = f"the node search did not open for {query!r}"
            raise RuntimeError(msg)
        self.page.keyboard.type(query, delay=25)
        self.page.wait_for_timeout(1200)
        if shot:
            self.shot(shot)
        self.page.keyboard.press("Enter")
        self.page.wait_for_timeout(800)
        new = [i for i in self.page.evaluate("app.graph._nodes.map(n => n.id)") if i not in before]
        if len(new) != 1:
            msg = f"adding {query!r} gave {len(new)} new nodes"
            raise RuntimeError(msg)
        self.page.evaluate(
            "([id, x, y]) => { const n = app.graph.getNodeById(id); n.pos = [x, y]; app.canvas.setDirty(true, true); }",
            [new[0], x, y],
        )
        self.page.wait_for_timeout(300)
        return new[0]

    def describe(self, nid: int) -> Json:
        """Title, category, description, inputs (with tooltips), outputs of a node on the canvas."""
        return self.page.evaluate(
            """(id) => { const n = app.graph.getNodeById(id), d = n.constructor.nodeData || {};
            const spec = {...(d.input?.required || {}), ...(d.input?.optional || {})};
            return {type: n.type, title: n.title, category: d.category ?? n.constructor.category,
              description: d.description, display_name: d.display_name,
              widgets: (n.widgets || []).map(w => ({name: w.name, type: w.type, value: w.value,
                tooltip: spec[w.name]?.[1]?.tooltip ?? null})),
              outputs: n.outputs.map((o, i) => ({name: o.name, type: o.type,
                tooltip: (d.output_tooltips || [])[i] ?? null}))}; }""",
            nid,
        )

    def set_widgets(self, nid: int, **vals: Any) -> None:  # noqa: ANN401 - widget values
        """Set widget values (the same as typing them into the node)."""
        self.page.evaluate(
            """([id, vals]) => { const n = app.graph.getNodeById(id);
            for (const [k, v] of Object.entries(vals)) { const w = n.widgets.find(w => w.name === k);
              if (!w) throw new Error('no widget ' + k); w.value = v; w.callback?.(v); }
            n.graph.setDirtyCanvas(true, true); }""",
            [nid, vals],
        )

    def connect(self, src: int, slot: int, dst: int, name: str) -> None:
        """Wire an output slot to a named input (what dragging the link does)."""
        ok = self.page.evaluate(
            """([s, slot, d, name]) => { const a = app.graph.getNodeById(s), b = app.graph.getNodeById(d);
            const i = b.inputs.findIndex(x => x.name === name); if (i < 0) return false;
            return !!a.connect(slot, b, i); }""",
            [src, slot, dst, name],
        )
        if not ok:
            msg = f"could not connect node {src}.{slot} -> {dst}.{name}"
            raise RuntimeError(msg)

    def run(self, timeout: float = 240) -> Json:
        """Press the Run button and wait for the outcome: the history entry, or the validation error shown in the UI."""
        hist0 = set(get(self.srv.port, "/history"))
        self.page.evaluate("app.lastNodeErrors = null; app.lastExecutionError = null")
        self.page.click("button:has-text('Run')")
        t0 = time.time()
        while time.time() - t0 < timeout:
            hist = get(self.srv.port, "/history")
            new = [k for k in hist if k not in hist0]
            if new:
                h = hist[new[0]]
                msgs = h["status"]["messages"]
                err = next((m[1] for m in msgs if m[0] == "execution_error"), None)
                ts = {m[0]: m[1].get("timestamp") for m in msgs if isinstance(m[1], dict)}
                secs = (ts["execution_success"] - ts["execution_start"]) / 1000 if "execution_success" in ts else None
                cached = next((m[1].get("nodes", []) for m in msgs if m[0] == "execution_cached"), [])
                return {
                    "status": h["status"]["status_str"],
                    "seconds": secs,
                    "cached_nodes": cached,
                    "error": None
                    if err is None
                    else {k: err.get(k) for k in ("node_type", "exception_type", "exception_message")},
                    "outputs": h.get("outputs"),
                    "prompt_id": new[0],
                }
            ne = self.page.evaluate("app.lastNodeErrors")
            if ne:
                return {"status": "validation_error", "node_errors": ne}
            self.page.wait_for_timeout(300)
        return {"status": "timeout"}


def _sleep_ui(ui: UI, ms: int) -> None:
    ui.page.wait_for_timeout(ms)


def hover_tooltip(ui: UI, nid: int, widget: str, shot: str) -> None:
    """Hover a widget of a node and screenshot (LiteGraph shows the input's tooltip after a moment)."""
    pos = ui.page.evaluate(
        """([id, name]) => { const n = app.graph.getNodeById(id), w = n.widgets.find(w => w.name === name);
        const c = app.canvas, r = c.canvas.getBoundingClientRect(), s = c.ds.scale;
        return [r.left + (n.pos[0] + n.size[0] / 2 + c.ds.offset[0]) * s,
                r.top + (n.pos[1] + w.y + 10 + c.ds.offset[1]) * s]; }""",
        [nid, widget],
    )
    ui.page.mouse.move(pos[0], pos[1])
    ui.page.mouse.move(pos[0] + 3, pos[1] + 1)
    ui.page.wait_for_timeout(1800)
    ui.shot(shot)


def make_bad_inputs(base: Path) -> None:
    """Small invalid volumes in the server's input folder: 2-D and 4-D NIfTI, a text file named .nii.gz."""
    import nibabel as nib  # noqa: PLC0415

    inp = base / "input"
    for name, shape in (("bad2d.nii.gz", (64, 64)), ("bad4d.nii.gz", (16, 16, 16, 3))):
        nib.save(nib.Nifti1Image(np.zeros(shape, np.float32), np.eye(4)), inp / name)
    (inp / "notes.nii.gz").write_text("this is not a nifti file\n")


def error_text(res: Json) -> str:
    """The message a user sees for a failed run."""
    if res.get("error"):
        e = res["error"]
        return f"{e['exception_type']}: {e['exception_message']}"
    return json.dumps(res.get("node_errors", res.get("status")))[:1500]


def phase_cpu(args: argparse.Namespace) -> Json:  # noqa: PLR0915
    """The UI side without a GPU: the node, its tooltips, the other volume nodes, the error messages."""
    from playwright.sync_api import sync_playwright  # noqa: PLC0415

    result: Json = {"phase": "cpu"}
    srv = Server(args, cpu=True)
    srv.start()
    make_bad_inputs(srv.base)
    try:
        with sync_playwright() as play:
            ui = UI(play, srv, args.out / "shots")
            ui.shot("00_empty_canvas")
            nid = ui.add_node("Volume features", 500, 300, shot="01_search")
            ui.page.wait_for_timeout(1500)
            ui.shot("02_node_on_canvas")
            result["node"] = ui.describe(nid)
            hover_tooltip(ui, nid, "crop_size", "03_tooltip_crop_size")
            hover_tooltip(ui, nid, "model", "04_tooltip_model")
            # the other volume nodes through the same search
            ui.page.evaluate("app.graph.clear()")
            ids = {}
            for i, name in enumerate(VOLUME_NODES):
                ids[name] = ui.add_node(name, 150 + (i % 2) * 700, 150 + (i // 2) * 450)
            ui.page.wait_for_timeout(1000)
            ui.shot("05_all_volume_nodes")
            result["volume_nodes"] = {n: ui.describe(i)["title"] for n, i in ids.items()}
            oi = get(srv.port, "/object_info")
            result["fastforks_nodes_in_object_info"] = sum(k.startswith("Fastforks") for k in oi)
            # error cases through the Run button
            ui.page.evaluate("app.graph.clear()")
            nid = ui.add_node("Volume features", 500, 300)
            cases = {
                "missing_file": {"volume_path": "nope.nii.gz"},
                "outside_input": {"volume_path": "../../../../etc/passwd"},
                "not_a_nifti": {"volume_path": "notes.nii.gz"},
                "volume_2d": {"volume_path": "bad2d.nii.gz"},
                "volume_4d": {"volume_path": "bad4d.nii.gz"},
                "kernels_without_cuda": {"volume_path": "ct.nii.gz", "backend": "kernels", "crop_size": 64},
                "empty_path": {"volume_path": ""},
            }
            result["errors"] = {}
            for k, vals in cases.items():
                ui.set_widgets(nid, **{"volume_path": "ct.nii.gz", "backend": "auto", "crop_size": 64, **vals})
                res = ui.run()
                ui.page.wait_for_timeout(800)
                result["errors"][k] = {
                    "status": res["status"],
                    "message": error_text(res),
                    "shot": ui.shot(f"10_error_{k}"),
                }
            result["console"] = ui.console
            ui.browser.close()
    finally:
        srv.stop()
    # weights not installed: a server that finds no cache
    empty = args.work / "empty_home"
    empty.mkdir(exist_ok=True)
    srv = Server(
        args, cpu=True, env={"HOME": str(empty), "FASTFORKS_WEIGHTS_PATH": str(empty), "HF_HOME": str(empty / "hf")}
    )
    srv.port = args.port + 1
    srv.start()
    try:
        with sync_playwright() as play:
            ui = UI(play, srv, args.out / "shots")
            nid = ui.add_node("Volume features", 500, 300)
            ui.set_widgets(nid, volume_path="ct.nii.gz", crop_size=64)
            res = ui.run()
            ui.page.wait_for_timeout(800)
            result["errors"]["weights_not_installed"] = {
                "status": res["status"],
                "message": error_text(res),
                "shot": ui.shot("10_error_weights_not_installed"),
            }
            ui.browser.close()
    finally:
        srv.stop()
    return result


def phase_gpu(args: argparse.Namespace) -> Json:
    """The GPU run: node + previews wired in the UI, two runs, cache and memory."""
    from playwright.sync_api import sync_playwright  # noqa: PLC0415

    result: Json = {"phase": "gpu", "crop_size": args.crop}
    srv = Server(args, cpu=False)
    srv.start()
    try:
        with sync_playwright() as play:
            ui = UI(play, srv, args.out / "shots")
            nid = ui.add_node("Volume features", 200, 250)
            img = ui.add_node("Preview Image", 700, 150)
            txt = ui.add_node("Preview Any", 700, 550)
            ui.connect(nid, 2, img, "images")
            ui.connect(nid, 1, txt, "source")
            ui.set_widgets(nid, volume_path="ct.nii.gz", crop_size=args.crop, filename_prefix="fastforks/ui_features")
            result["gpu_mib_idle_server"] = srv.gpu_mib()
            r1 = ui.run()
            ui.page.wait_for_timeout(1500)
            result["run1"] = r1 | {"gpu_mib_after": srv.gpu_mib(), "shot": ui.shot("20_run1_result", reset_view=True)}
            ui.set_widgets(nid, preview_level=0, filename_prefix="fastforks/ui_features_l0")
            r2 = ui.run()
            ui.page.wait_for_timeout(1500)
            result["run2"] = r2 | {"gpu_mib_after": srv.gpu_mib(), "shot": ui.shot("21_run2_result", reset_view=True)}
            result["free_status"] = post(srv.port, "/free", {"unload_models": True, "free_memory": True})
            time.sleep(4)
            result["gpu_mib_after_free"] = srv.gpu_mib()
            result["console"] = ui.console
            ui.browser.close()
    finally:
        srv.stop()
    log = srv.log.read_text(errors="replace")
    result["log_loaded"] = [ln for ln in log.splitlines() if "fastforks: loaded" in ln or "unloading" in ln]
    result["log_errors"] = [ln for ln in log.splitlines() if "Traceback" in ln or "ERROR" in ln][:10]
    result["outputs"] = sorted(
        str(p.relative_to(srv.base)) for p in (srv.base / "output" / "fastforks").glob("ui_features*")
    )
    return result


def phase_compare(args: argparse.Namespace) -> Json:
    """Direct `fastforks.load` on the cropped volume against the safetensors file the node wrote."""
    import torch  # noqa: PLC0415
    from safetensors.torch import load_file  # noqa: PLC0415

    import fastforks  # noqa: PLC0415
    from fastforks import volume  # noqa: PLC0415

    out = args.work / "base" / "output" / "fastforks"
    first = min(out.glob("ui_features_0*.safetensors"))  # run 1 (preview level 2); run 2 is ui_features_l0
    theirs = load_file(str(first))
    vol, _ = volume.read_nifti(CT)
    lo = [max((n - args.crop) // 2, 0) for n in vol.shape]  # the node's centre_crop
    vol = vol[tuple(slice(a, a + args.crop) for a in lo)]
    m = fastforks.load("nnfoundation-cnn", mode="auto", device="cuda")
    res = m(vol)
    levels = []
    for i, f in enumerate(res.features):
        a, b = f.detach().cpu().float(), theirs[f"features.{i}"].float()
        levels.append(
            {
                "level": i,
                "shape": list(a.shape),
                "same_shape": a.shape == b.shape,
                "max_abs_diff": float((a - b).abs().max()),
                "ref_absmax": float(a.abs().max()),
                "finite": bool(torch.isfinite(b).all()),
                "std": float(b.std()),
            }
        )
    return {
        "phase": "compare",
        "file": str(first),
        "strides": list(res.strides),
        "levels": levels,
        "n_file_maps": len(theirs),
    }


def main() -> None:
    """CLI."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("phase", choices=["cpu", "gpu", "compare"])
    ap.add_argument("--comfy", type=Path, default=ROOT.parent / "comfyui-real", help="the ComfyUI folder (main.py)")
    ap.add_argument(
        "--chrome", type=Path, default=Path.home() / ".cache/ms-playwright/chromium-1234/chrome-linux64/chrome"
    )
    ap.add_argument("--work", type=Path, default=Path.home() / ".cache/ff_r5_tmp/comfyui_vol", help="base folder, logs")
    ap.add_argument("--out", type=Path, default=ROOT / "results" / "2026-12-07_comfyui_volume_features_ui")
    ap.add_argument("--port", type=int, default=8199)
    ap.add_argument("--attach", action="store_true", help="use a server that already runs on --port (development)")
    ap.add_argument("--crop", type=int, default=96, help="crop_size of the gpu / compare phases")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    args.work.mkdir(parents=True, exist_ok=True)
    res = {"cpu": phase_cpu, "gpu": phase_gpu, "compare": phase_compare}[args.phase](args)
    res["date"] = time.strftime("%Y-%m-%d %H:%M")
    res["commit"] = subprocess.run(
        ["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"],
        capture_output=True,
        text=True,
        check=False,
    ).stdout.strip()
    (args.out / f"{args.phase}.json").write_text(json.dumps(res, indent=1))
    print(json.dumps({k: v for k, v in res.items() if k != "console"}, indent=1)[:6000])
    with contextlib.suppress(Exception):
        print("console:", len(res.get("console", [])))


if __name__ == "__main__":
    main()
