"""Accuracy of the gem-x-body / sam-3d-body `module()` change and of its compile / TensorRT paths (CUDA).

    python results/2026-12-02_mesh_export_check.py dump OUT.npz      # outputs of the code on PYTHONPATH
    python results/2026-12-02_mesh_export_check.py compare A.npz B.npz
    python results/2026-12-02_mesh_export_check.py backends REF.npz OUT.jsonl {gemx|sam3d}

dump: portable fp32 / fp16 and kernels outputs (gem-x: speed_check's synthetic 360x640 and 1080x1920 inputs; sam3d:
camera.png + golden box), run on the baseline commit and on the new one; compare: bit-identical or not.
backends: the task outputs of compile and of the TensorRT engine of `module()` (substituted for the network inside
the portable runner) vs portable fp32 eager (REF from dump), next to portable fp16 eager vs fp32.
"""

import dataclasses
import json
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import torch

import fastforks.pose as pose
from fastforks._core.bench import BenchSize, bench_inputs

CAMERA = Path("/home/florian/.cache/ff_r5_tmp/sam3d/camera.png")
BOX = [0.0, 62.0, 335.0, 510.0]
GEMX, SAM3D = "gem-x-body", "sam-3d-body-dinov3-h"


def inputs(m, ref, label):
    if ref == SAM3D:
        from PIL import Image

        grey = np.asarray(Image.open(CAMERA).convert("L"))
        image = torch.from_numpy(np.repeat(grey[..., None], 3, -1)).permute(2, 0, 1).float().div(255).cuda()
        return (image,), {"boxes": torch.tensor([BOX], dtype=torch.float32, device="cuda")}
    torch.manual_seed(0)
    h, w = (int(v) for v in label.split("x"))
    return bench_inputs(m, BenchSize(h, w, 8))


CASES = [(GEMX, "portable", "float32", ["360x640", "1080x1920"]), (GEMX, "kernels", None, ["360x640", "1080x1920"]),
         (SAM3D, "portable", "float32", ["512x512"]), (SAM3D, "portable", "float16", ["512x512"]),
         (SAM3D, "kernels", None, ["512x512"])]


def run(m, ref, label):
    a, k = inputs(m, ref, label)
    with torch.inference_mode():
        out = m(*a, **k)
    out = {f.name: getattr(out, f.name) for f in dataclasses.fields(out)}
    return {n: v.float().cpu().numpy() for n, v in out.items() if torch.is_tensor(v) and v.is_floating_point()}


def dump(path):
    print("fastforks from", pose.__file__, flush=True)
    got = {}
    for ref, mode, dtype, labels in CASES:
        m = pose.load(ref, mode=mode, device="cuda", **({"dtype": dtype} if dtype else {}))
        for label in labels:
            for n, v in run(m, ref, label).items():
                got[f"{ref}|{mode}|{dtype}|{label}|{n}"] = v
        del m
        torch.cuda.empty_cache()
    np.savez(path, **got)


def compare(a, b):
    a, b = np.load(a), np.load(b)
    assert set(a.files) == set(b.files), set(a.files) ^ set(b.files)
    bad = [k for k in a.files if not np.array_equal(a[k], b[k])]
    print(json.dumps({"arrays": len(a.files), "bit_identical": len(a.files) - len(bad), "differ": bad}))


def diff(ref, got):
    rows = {}
    for n in ("keypoints", "keypoints_3d", "vertices"):
        if n not in ref:
            continue
        d = np.abs(ref[n] - got[n])
        rows[n] = {"mean": float(d.mean()), "max": float(d.max())}
    return rows


def backends(ref_path, out, family):
    ref_all = np.load(ref_path)
    ref_id = GEMX if family == "gemx" else SAM3D
    label = "360x640" if family == "gemx" else "512x512"
    ref = {k.split("|")[-1]: ref_all[k] for k in ref_all.files if k.startswith(f"{ref_id}|portable|float32|{label}|")}
    rows = []
    for dtype in ("float16", "float32"):
        m = pose.load(ref_id, mode="portable", device="cuda", dtype=dtype)
        runner = m._runner
        rows.append({"how": f"portable {dtype} eager", **diff(ref, run(m, ref_id, label))})
        # TensorRT: the engine of module() inside the portable runner (same crops, same host code)
        a, k = inputs(m, ref_id, label)
        n = len(k["boxes"])
        with tempfile.TemporaryDirectory(prefix="ff-trt-") as tmp:
            size = (256, 256) if family == "gemx" else (512, 512)
            from fastforks._core.export import TensorRTEngine, build_tensorrt

            onnx = m.export_onnx(Path(tmp) / "m.onnx", *size, batch=n if family == "gemx" else 1)
            engine = TensorRTEngine(build_tensorrt(onnx, Path(tmp) / "m.engine"))
            if family == "gemx":
                from fastforks.pose.models.gemx import host, net

                mean, std = (torch.from_numpy(v).cuda().view(1, 3, 1, 1) for v in (host.MEAN, host.STD))

                def network(crops, cliff, e=engine, mean=mean, std=std):
                    o = e.run((crops * std + mean).contiguous(), cliff.float().contiguous())
                    b = crops.shape[0]
                    return net.GemBody(o["rotations"], o["identity"], o["scales"], o["camera"], crops.new_zeros(b, 1))

                runner._network = network
            else:
                est = runner.estimator

                def embed(x, e=engine, est=est):
                    return torch.cat([e((xi[None].float() * est.std + est.mean).contiguous()) for xi in x])

                est.embed = embed
            rows.append({"how": f"tensorrt {dtype} (module engine in the portable runner)", **diff(ref, run(m, ref_id, label))})
            del engine
        del m, runner
        torch.cuda.empty_cache()
    m = pose.load(ref_id, mode="portable", device="cuda", dtype="float16")
    m.compile()
    t = time.perf_counter()
    got = run(m, ref_id, label)
    rows.append({"how": "compile float16", "first_call_s": round(time.perf_counter() - t, 1), **diff(ref, got)})
    with Path(out).open("a") as f:
        for r in rows:
            r |= {"ref": ref_id, "input": label, "vs": "portable fp32 eager", "gpu": torch.cuda.get_device_name(),
                  "torch": torch.__version__, "date": time.strftime("%F")}
            print(json.dumps(r))
            f.write(json.dumps(r) + "\n")


if __name__ == "__main__":
    cmd, *rest = sys.argv[1:]
    {"dump": dump, "compare": compare, "backends": backends}[cmd](*rest)
