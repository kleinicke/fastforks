"""Speed + peak memory of NVIDIA's original GEM-X body code (NVlabs/GEM-X 4aef1452e) on CUDA.

    VENV/python results/2026-12-02_gemx_original_speed.py --tier fp32|fp16 --out ROWS.jsonl   (run from the repo root)

Model, geometry (py-soma-x 0.3.3 on the GPU) and `PosePredictor.predict(image, boxes)` as tools/golden/gemx.py builds them,
on CUDA instead of MPS; `predict` (host crop with upstream's OpenCV-exact `prepare_pose_batch`, network, SOMA, camera) is
the timed call. Inputs = the library's bench inputs (synthetic image, one person box per 128 px of width), same as the
portable/kernels rows. `fp32` = upstream's own dtype; `fp16` = torch.autocast(float16) around the call (upstream has no flag:
its predictor says the network is called "under autocast by an inference service"). Protocol as tools/speed_check.py.
"""

import argparse, json, statistics, subprocess, sys, time, types
from pathlib import Path

import numpy as np
import torch

UP = Path("/home/florian/.cache/ff_r5_tmp/gemx_up")
W = Path("/home/florian/.cache/ff_r5_tmp/gemx_w")
COMMIT = "4aef1452e5df171deff4f293c08e643eb450981e"
SIZES = ((1080, 1920), (360, 640))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--tier", required=True); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    sys.path.insert(0, str(UP))
    from gem.common.detectors.tracks import square_crops
    from gem.pose.api import body_config, build_pose_model, convert_pose_state_dict
    from gem.pose.geometry.body import BodyGeometry
    from gem.pose.predictor import PoseInferenceConfig, PosePredictor
    from fastforks._core.bench import BenchSize
    import importlib

    t0 = time.perf_counter()
    release = body_config()
    state = torch.load(W / "gem-x" / "body_s240000.ckpt", map_location="cpu", weights_only=True, mmap=True)
    state = convert_pose_state_dict(state.get("state_dict", state), task="body")
    with torch.device("meta"):
        model = build_pose_model(release)
    if any(".encoder.model.layer." in n for n in model.state_dict()):
        state = {n.replace("backbone.encoder.layer.", "backbone.encoder.model.layer."): v for n, v in state.items()}
    model.load_state_dict(state, strict=True, assign=True)
    del state
    model = model.cuda().eval()
    geometry = BodyGeometry(W / "soma-x", device="cuda", scale_parameterization=release.head.get("scale_parameterization", "packed"))
    cond = release.conditioning or {}
    camera = {k: v for k, v in cond.items() if k in ("camera_mode", "focal_length", "focal_length_mode")}
    predictor = PosePredictor(model, geometry, PoseInferenceConfig(**(camera | release.inference)))
    torch.cuda.synchronize(); load_s = time.perf_counter() - t0

    api = importlib.import_module("fastforks.pose._api")
    like = types.SimpleNamespace(device=torch.device("cuda"), _device=torch.device("cuda"), needs_boxes=True, prompts=(),
        _runner=types.SimpleNamespace(intrinsics="unused", prompt_depth="unused", cam_to_world="unused", depth_range="unused", trimap="unused", mask="unused"))
    commit = subprocess.run(["git", "log", "-1", "--format=%h", "--", "src"], capture_output=True, text=True).stdout.strip()
    for h, w in SIZES:
        args, kw = api.bench_inputs(like, BenchSize(h, w))
        image = (args[0].squeeze(0) * 255).round().byte().permute(1, 2, 0).cpu().numpy()
        boxes = square_crops(np.asarray(next(iter(kw.values())).cpu(), dtype=np.float32))

        def call():
            if a.tier == "fp16":
                with torch.autocast("cuda", dtype=torch.float16):
                    return predictor.predict(image, boxes)
            return predictor.predict(image, boxes)

        torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
        t = time.perf_counter(); call(); torch.cuda.synchronize(); first = time.perf_counter() - t
        pf = (torch.cuda.max_memory_allocated() >> 20, torch.cuda.max_memory_reserved() >> 20)
        for _ in range(3): call()
        torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
        rounds = []
        for _ in range(3):
            ts = []
            for _ in range(5):
                t = time.perf_counter(); call(); torch.cuda.synchronize(); ts.append((time.perf_counter() - t) * 1000)
            rounds.append(statistics.median(ts))
        row = {"ref": "gem-x-body@1", "task": "pose", "mode": "upstream" if a.tier == "fp16" else "upstream-default",
               "tier": "upstream16" if a.tier == "fp16" else "upstream", "dtype": "float16" if a.tier == "fp16" else "float32",
               "how": "autocast" if a.tier == "fp16" else "fp32", "input": f"{h}x{w}", "scene": "synthetic", "people": len(boxes),
               "note": f"NVlabs/GEM-X@{COMMIT[:12]} PosePredictor.predict (host crop, network, SOMA py-soma-x 0.3.3 on the GPU, camera); "
                       + ("torch.autocast float16 around the call (no authors' flag)" if a.tier == "fp16" else "fp32"),
               "ms": statistics.median(rounds), "rounds": rounds, "runs": 15, "load_s": round(load_s, 2), "first_call_s": round(first, 3),
               "peak_alloc_mb": torch.cuda.max_memory_allocated() >> 20, "peak_reserved_mb": torch.cuda.max_memory_reserved() >> 20,
               "peak_first_alloc_mb": pf[0], "peak_first_reserved_mb": pf[1],
               "protocol": "first call, 3 warm-up, peak reset, median of 3 rounds x median of 5",
               "gpu": torch.cuda.get_device_name(), "torch": torch.__version__, "date": "2026-12-02",
               "commit": COMMIT, "ff_commit": commit, "command": f"results/2026-12-02_gemx_original_speed.py --tier {a.tier}"}
        print(json.dumps(row), flush=True)
        with open(a.out, "a") as f: f.write(json.dumps(row) + "\n")


if __name__ == "__main__":
    main()
