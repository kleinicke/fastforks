"""las2_alt.py H W VARIANT: las2-h TensorRT build with an exportable-module-only change of BasicMotionEncoder.
VARIANT pad: replace the final torch.cat([out, disp]) (odd channel count) by two zero-padded tensors added (bit-exact);
VARIANT pad2: also the corr/disp_feat cat by padded add. Prints BUILD OK / FAIL."""

import sys, os, time, torch, torch.nn.functional as F
from pathlib import Path
import fastforks.stereo as t
from fastforks.stereo.models.las2.net import liteanystereov2_H as H

var = sys.argv[3]


def fwd(self, disp, corr):
    corr = F.relu(self.convc1(corr))
    corr = F.relu(self.convc2(corr))
    d = F.relu(self.convd1(disp))
    d = F.relu(self.convd2(d))
    if var == "pad2":
        a, b = corr.shape[1], d.shape[1]
        x = F.pad(corr, (0, 0, 0, 0, 0, b)) + F.pad(d, (0, 0, 0, 0, a, 0))
    else:
        x = torch.cat([corr, d], dim=1)
    out = F.relu(self.conv(x))
    n = out.shape[1]
    return F.pad(out, (0, 0, 0, 0, 0, 1)) + F.pad(disp, (0, 0, 0, 0, n, 0))


H.BasicMotionEncoder.forward = fwd
m = t.load("las2-h", mode="portable", device="cuda")
H_, W_ = int(sys.argv[1]), int(sys.argv[2])
onnx = Path(os.environ["TMPDIR"]) / f"las2h_{var}_{H_}x{W_}.onnx"
m.export_onnx(onnx, H_, W_, batch=1)
from fastforks._core.export import build_tensorrt

t0 = time.time()
try:
    ep = build_tensorrt(onnx, onnx.with_suffix(".engine"))
    print("BUILD OK", var, round(time.time() - t0), "s", ep.stat().st_size >> 20, "MB", flush=True)
except Exception as e:
    print("BUILD FAIL", var, str(e)[:300], flush=True)
