"""export_try.py REF H W [device]: export_onnx only (no TRT), print the full error and the underlying cause chain."""

import sys, os, importlib, traceback
from pathlib import Path
import torch

ref, H, W = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
dev = sys.argv[4] if len(sys.argv) > 4 else "cpu"
from fastforks._core import registry

m = None
for t in registry.TASKS:
    try:
        m = importlib.import_module(f"fastforks.{t}").load(ref, mode="portable", device=dev)
        break
    except Exception:
        pass
out = Path(os.environ["TMPDIR"]) / f"{ref}_{H}x{W}.onnx"
try:
    m.export_onnx(out, H, W, batch=1)
    print("EXPORT OK", out.stat().st_size >> 20, "MB")
except Exception as e:
    print("EXPORT FAIL", type(e).__name__)
    print(str(e)[:6000])
    c = e.__cause__
    while c is not None:
        print("CAUSE", type(c).__name__, str(c)[:3000])
        c = c.__cause__
