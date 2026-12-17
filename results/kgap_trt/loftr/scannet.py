"""LoFTR Indoor on the official 1500 ScanNet test pairs at 640 x 480 (as results/raw/2026-11-18_matching_fp32/scannet/
eval.py, its pairs and images; upstream LoFTR's `estimate_pose` / `relative_pose_error` inlined, no kornia).

    scannet.py infer OUT MODE START STOP   # GPU: matches of pairs START..STOP -> OUT/<START>.npz (the src on PYTHONPATH)
    scannet.py score OUT                   # CPU: RANSAC (0.5 px, conf 0.99999, cv2 seed = pair index), AUC@5/10/20
"""

import json
import sys
from pathlib import Path

import cv2
import numpy as np

DATA = Path("/home/florian/projects/experiments/017-fastforks-lib/results/raw/2026-11-18_matching_fp32/scannet")


def estimate_pose(k0, k1, kk, thresh=0.5, conf=0.99999):
    if len(k0) < 5:
        return None
    k0 = (k0 - kk[[0, 1], [2, 2]][None]) / kk[[0, 1], [0, 1]][None]
    k1 = (k1 - kk[[0, 1], [2, 2]][None]) / kk[[0, 1], [0, 1]][None]
    e, mask = cv2.findEssentialMat(k0, k1, np.eye(3), threshold=thresh / np.mean([kk[0, 0], kk[1, 1]] * 2), prob=conf,
                                   method=cv2.RANSAC)
    if e is None:
        return None
    best, ret = 0, None
    for e_ in np.split(e, len(e) / 3):
        n, r, t, _ = cv2.recoverPose(e_, k0, k1, np.eye(3), 1e9, mask=mask)
        if n > best:
            ret, best = (r, t[:, 0]), n
    return ret


def pose_error(t01, r, t):
    t_gt = t01[:3, 3]
    t_err = np.rad2deg(np.arccos(np.clip(np.dot(t, t_gt) / (np.linalg.norm(t) * np.linalg.norm(t_gt)), -1.0, 1.0)))
    t_err = min(t_err, 180 - t_err)
    r_err = np.rad2deg(np.abs(np.arccos(np.clip((np.trace(r.T @ t01[:3, :3]) - 1) / 2, -1.0, 1.0))))
    return max(t_err, r_err)


def main():
    stage, out = sys.argv[1], Path(sys.argv[2])
    pairs = json.loads((DATA / "pairs.json").read_text())
    if stage == "score":
        from eval_matching import pose_auc

        cv2.setNumThreads(2)
        errs, counts = [], []
        for f in sorted(out.glob("[0-9]*.npz")):
            z = np.load(f)
            for i in range(int(z["start"]), int(z["stop"])):
                p, q = z[f"p{i}"].astype(np.float64), z[f"q{i}"].astype(np.float64)
                cv2.setRNGSeed(i)
                res = estimate_pose(p, q, np.array(pairs[i]["intrinsics"]))
                errs.append(180.0 if res is None else pose_error(np.array(pairs[i]["pose"]), *res))
                counts.append(len(p))
        assert len(errs) == len(pairs), len(errs)
        auc = [round(100 * x, 2) for x in pose_auc(np.array(errs), (5, 10, 20))]
        print(json.dumps({"dataset": "scannet-1500-indoor", "out": str(out), "n": len(errs), "auc5": auc[0],
                          "auc10": auc[1], "auc20": auc[2], "mean_matches": round(float(np.mean(counts)), 1)}))
        return
    import torch

    from fastforks import matching

    mode, start, stop = sys.argv[3], int(sys.argv[4]), int(sys.argv[5])
    model = matching.load("loftr-indoor", mode=mode, device="cuda", long_side=640)
    module = model.module().eval()

    def read(name):
        im = cv2.resize(cv2.imread(str(DATA / name), cv2.IMREAD_GRAYSCALE), (640, 480))
        return torch.from_numpy(im).to(device="cuda", dtype=torch.float32).div_(255)[None, None].expand(1, 3, -1, -1)

    res = {"start": start, "stop": stop}
    with torch.inference_mode():
        for i in range(start, stop):
            o = module(*(read(n) for n in pairs[i]["images"]))
            pr = o["pairs"]
            res[f"p{i}"] = o["keypoints1"][pr[:, 0]].float().cpu().numpy()
            res[f"q{i}"] = o["keypoints2"][pr[:, 1]].float().cpu().numpy()
    out.mkdir(parents=True, exist_ok=True)
    np.savez(out / f"{start:04d}.npz", **res)
    print(mode, start, stop, torch.__version__, torch.cuda.get_device_name(), flush=True)


if __name__ == "__main__":
    main()
