"""omni-dc RGB-D backbone (float32): max |output| per module over real inputs, to see which parts fit float16.
Inputs: the bench input (994x1482), Middlebury trainingH and NYUv2 images with the GT depth at 1/8 as the prompt."""
import sys
import warnings
from collections import defaultdict

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, "tools")
import fastforks  # noqa: E402
from eval_stereo_depth import depth_items  # noqa: E402
from fastforks._core.bench import bench_inputs  # noqa: E402

warnings.filterwarnings("ignore")
m = fastforks.load("omni-dc", mode="kernels", device="cuda")
bb = m._runner.net.backbone if hasattr(m, "_runner") else None
if bb is None:
    bb = next(v for v in vars(m).values() if hasattr(v, "net")).net.backbone
mx: dict[str, float] = defaultdict(float)
mn: dict[str, float] = defaultdict(lambda: float("inf"))  # smallest nonzero |value| quantile 1e-3 (subnormal risk)
watch = ("conv1_rgb", "conv1_dep", "conv1", "former.embed_layer1", "former.embed_layer2", "former.patch_embed1",
         "former.block1", "former.block2", "former.block3", "former.block4", "dec6", "dec5", "dec4", "dec3", "dec2",
         "gd_dec1", "gd_dec0", "cf_dec1", "cf_dec0", "ctx_dec1", "ctx_dec0", "cfi_dec1", "cfi_dec0")


def hook(name):
    def f(_m, _i, out):
        t = out[0] if isinstance(out, tuple) else out
        if isinstance(t, torch.Tensor) and t.is_floating_point():
            mx[name] = max(mx[name], t.abs().max().item())
    return f


for name, mod in bb.named_modules():
    if name.startswith(watch) and name.count(".") <= 3:
        mod.register_forward_hook(hook(name))


class S:
    height, width = 994, 1482


calls = [bench_inputs(m, S)]
for ds, n in (("middlebury", 4), ("nyu", 4)):
    for _k, ld in depth_items(ds)[:: 3][:n]:
        img, gt = ld()
        g = torch.from_numpy(np.nan_to_num(gt, nan=0.0))[None, None]
        p = F.interpolate(g, (gt.shape[0] // 8, gt.shape[1] // 8), mode="nearest")[0, 0]
        calls.append(((img,), {"prompt_depth": p.numpy()}))
with torch.inference_mode():
    for a, kw in calls:
        m(*a, **kw)
for k in sorted(mx, key=lambda k: -mx[k]):
    print(f"{mx[k]:12.4g}  {k}")
