"""det_cl: which rf-detr refs stay bit-identical with `channels_last_projector` (in-process, eager, kernels + portable).

    python ab3.py H W REF...

Per ref and mode: helper off (no-op) vs on; projector outputs (hook) and final outputs on the bench input + 8 COCO
val images; prints identical flags and the max |diff| of the projector outputs.
"""

import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

import fastforks.detection.models.rfdetr.model as dm
import fastforks.pose.models.rfdetr_keypoint.model as pm
from fastforks._core import linux_graph_defaults as lgd
from fastforks._core.bench import BenchSize, bench_inputs
from fastforks.shared.rfdetr.net.models.backbone.projector import MultiScaleProjector

lgd.allows = lambda m, c=None: False
helper = dm.channels_last_projector


def run(ref, mode, on, h, w):
    dm.channels_last_projector = pm.channels_last_projector = helper if on else (lambda net: None)
    task = "pose" if "keypoint" in ref else "detection"
    model = __import__(f"fastforks.{task}", fromlist=["load"]).load(ref, mode=mode, device="cuda")
    feats = []
    for m in model._runner.net.modules():
        if isinstance(m, MultiScaleProjector):
            m.register_forward_hook(lambda mod, i, o: feats.append([t.detach().float().cpu() for t in o]))
    args, kw = bench_inputs(model, BenchSize(h, w))
    ims = [args[0]]
    for f in sorted(Path("/home/florian/projects/data/coco/val2017").glob("*.jpg"))[:8]:
        im = Image.open(f).convert("RGB").resize((w, h), Image.BILINEAR)
        ims.append(torch.from_numpy(np.asarray(im).copy()).permute(2, 0, 1).contiguous().cuda())
    outs = []
    for im in ims:
        r = model(im, *args[1:], **kw)
        outs.append({k: v.detach().cpu() for k, v in vars(r).items() if isinstance(v, torch.Tensor)} if hasattr(r, "__dict__")
                    else {k: torch.as_tensor(getattr(r, k)).cpu() for k in ("boxes", "scores", "labels", "masks", "keypoints") if getattr(r, k, None) is not None})
    del model
    torch.cuda.empty_cache()
    return feats, outs


def main():
    h, w = int(sys.argv[1]), int(sys.argv[2])
    for ref in sys.argv[3:]:
        for mode in ("kernels", "portable"):
            fa, oa = run(ref, mode, False, h, w)
            fb, ob = run(ref, mode, True, h, w)
            fd = max(float((x - y).abs().amax()) for a, b in zip(fa, fb) for x, y in zip(a, b))
            same = all(a.keys() == b.keys() and all(torch.equal(a[k], b[k]) for k in a) for a, b in zip(oa, ob))
            print(json.dumps({"ref": ref, "mode": mode, "size": f"{h}x{w}", "projector_maxdiff": fd, "outputs_identical": same}), flush=True)


if __name__ == "__main__":
    main()
