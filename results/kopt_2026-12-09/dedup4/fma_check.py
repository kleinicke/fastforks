"""Old (double-rounding `_fma`) vs new (`torch_cpu_np.fma32`) host weights of shared/mlx_resize against torch CPU."""

import importlib.util
import sys
import types
from unittest import mock

import numpy as np
import torch
import torch.nn.functional as F

stub = types.ModuleType("fastforks._core.mlx")  # the host-side weights need no MLX (Linux check)
stub.metal_kernel = stub.mx = stub.tuning = mock.MagicMock()
sys.modules["fastforks._core.mlx"] = stub
from fastforks.shared import mlx_resize as new  # noqa: E402

spec = importlib.util.spec_from_file_location("old", sys.argv[1])
old = importlib.util.module_from_spec(spec)
spec.loader.exec_module(old)
ns = (2, 5, 17, 37, 64, 97, 224, 518, 1080)
for mode in ("bilinear", "bicubic"):
    wrong = {"old": 0, "new": 0}
    changed = 0
    for a in ns:
        for b in ns:
            eye = torch.eye(a).view(a, 1, a, 1)
            want = F.interpolate(eye, size=(b, 1), mode=mode, align_corners=False, antialias=True).view(a, b).T.numpy()
            ws = {k: m.antialias_weights(a, b, mode) for k, m in (("old", old), ("new", new))}
            for k, w in ws.items():
                wrong[k] += not np.array_equal(w, want)
            changed += not np.array_equal(ws["old"], ws["new"])
    print(
        f"antialias_weights {mode}: {len(ns) ** 2} size pairs, != torch old {wrong['old']} new {wrong['new']}, changed {changed}"
    )
changed = 0
for a in ns:
    for b in ns:
        changed += any(
            not np.array_equal(p, q) for p, q in zip(old.cubic_taps(a, b), new.cubic_taps(a, b), strict=True)
        )
print(f"cubic_taps: {len(ns) ** 2} size pairs, changed {changed}")
