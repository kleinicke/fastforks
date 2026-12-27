"""Camera poses that the multiview models estimate, against COLMAP's on the Mip-NeRF 360 scenes.

  python tools/eval_cameras.py REF[,REF...] MODE[,MODE...] [--views 8] [--draws 3] [--data DIR] [--out x.jsonl]

Per scene and draw: `--views` photos spread evenly over the scene (draw d starts d / draws of a step later), from the
folder `images_4`. Error of a pair of photos: the larger of the angles of its relative rotation and of its direction of
translation. AUC@t: the area under the share of pairs below an error, up to t degrees; mean over scenes and draws.
The reference cameras come from all photos of a scene.
"""

import argparse
import json
import struct
import subprocess
import sys
import time
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from _data import DATA
from fastforks import multiview

SCENES = ("bicycle", "bonsai", "counter", "flowers", "garden", "kitchen", "room", "stump", "treehill")


def colmap_cameras(path: Path) -> dict[str, np.ndarray]:
    """Camera to world `[4, 4]` by file name, from COLMAP's `images.bin`."""
    out = {}
    with path.open("rb") as f:
        for _ in range(struct.unpack("<Q", f.read(8))[0]):
            _, w, x, y, z, *t, _ = struct.unpack("<idddddddi", f.read(64))
            name = b"".join(iter(lambda: f.read(1), b"\0")).decode()
            f.seek(24 * struct.unpack("<Q", f.read(8))[0], 1)
            r = np.array([
                [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
            ])  # fmt: skip
            out[name] = np.eye(4)
            out[name][:3, :3], out[name][:3, 3] = r.T, -r.T @ np.array(t)
    return out


def pose_errors(pred: np.ndarray, true: np.ndarray) -> np.ndarray:
    """Per pair of `[N, 4, 4]` cameras to world: the larger angle of relative rotation and translation, degrees."""
    i, j = np.triu_indices(len(pred), 1)
    a, b = (np.linalg.inv(m[i]) @ m[j] for m in (pred, true))
    cosines = [(np.einsum("nij,nij->n", a[:, :3, :3], b[:, :3, :3]) - 1) / 2]
    length = np.linalg.norm(a[:, :3, 3], axis=1) * np.linalg.norm(b[:, :3, 3], axis=1)
    cosines.append((a[:, :3, 3] * b[:, :3, 3]).sum(1) / np.maximum(length, 1e-12))
    return np.degrees(np.arccos(np.clip(cosines, -1, 1))).max(0)


def auc(errors: np.ndarray, limit: float) -> float:
    """Area under the share of pairs with an error below 0 to `limit` degrees, in percent."""
    return 100 * float(np.maximum(1 - errors / limit, 0).mean())


def samples(data: Path, views: int, draws: int) -> Iterator[tuple[list[np.ndarray], np.ndarray]]:
    """Photos and cameras of every scene and draw."""
    for scene in SCENES:
        cameras = colmap_cameras(data / scene / "sparse/0/images.bin")
        names = sorted(cameras)
        for d in range(draws):
            pick = [names[int((k + d / draws) * len(names) / views)] for k in range(views)]
            photos = [np.asarray(Image.open(data / scene / "images_4" / n).convert("RGB")) for n in pick]
            yield photos, np.stack([cameras[n] for n in pick])


def main() -> None:
    """One row per model and mode."""
    p = argparse.ArgumentParser()
    p.add_argument("refs")
    p.add_argument("modes")
    p.add_argument("--views", type=int, default=8)
    p.add_argument("--draws", type=int, default=3)
    p.add_argument("--data", type=Path, default=DATA / "mipnerf360")
    p.add_argument("--out", type=Path)
    a = p.parse_args()
    inputs = list(samples(a.data, a.views, a.draws))
    repo = Path(multiview.__file__).resolve().parents[2]
    commit = subprocess.check_output(["git", "-C", str(repo), "log", "-1", "--format=%h"], text=True).strip()
    for ref in a.refs.split(","):
        for mode in a.modes.split(","):
            torch.manual_seed(0)
            m = multiview.load(ref, mode=mode, device="cuda")
            errors, times = [], []
            m(inputs[0][0])
            torch.cuda.reset_peak_memory_stats()
            for photos, true in inputs:
                t = time.perf_counter()
                r = m(photos)
                torch.cuda.synchronize()
                times.append((time.perf_counter() - t) * 1e3)
                errors.append(pose_errors(r.cam_to_world.double().cpu().numpy(), true[list(r.views)]))
            row = {
                "ref": ref, "task": "multiview", "tier": mode, "mode": mode, "dtype": str(r.backend.dtype),
                "dataset": f"mipnerf360-cameras-{a.views}v", "n": len(inputs), "commit": commit,
                "metrics": {f"auc{t}": round(float(np.mean([auc(e, t) for e in errors])), 2) for t in (5, 15, 30)},
                "ms_per_img": round(float(np.median(times)), 1),
                "peak_alloc_mb": round(torch.cuda.max_memory_allocated() / 2**20),
                "peak_reserved_mb": round(torch.cuda.max_memory_reserved() / 2**20),
                "gpu": torch.cuda.get_device_name(), "torch": torch.__version__,
                "date": time.strftime("%Y-%m-%d %H:%M"),
                "command": f"python tools/eval_cameras.py {ref} {mode} --views {a.views} --draws {a.draws}",
            }  # fmt: skip
            print(json.dumps(row), flush=True)
            if a.out:
                with a.out.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(row) + "\n")
            del m, r
            torch.cuda.empty_cache()


if __name__ == "__main__":
    sys.exit(main())
