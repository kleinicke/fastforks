"""One synthetic VDA clip with the speed_check protocol (from the archived 2026-11-20 standard_clip.py, any ref/size)."""

import hashlib
import json
import os
import sys
from pathlib import Path

import torch

import speed_check
from fastforks import depth


def measure(ref, mode, frames, size, scope="cuda"):
    """scope cuda: uint8 clip and depth on the GPU; cpu: decoded uint8 clip in CPU memory to float32 depth in CPU memory."""
    h, w = map(int, size.split("x"))
    torch.manual_seed(0)
    model = depth.load(ref, mode=mode, dtype="float16", device="cuda")
    assert (model.backend.mode, model.backend.dtype) == (mode, "float16")
    clip = torch.randint(0, 256, (int(frames), 3, h, w), dtype=torch.uint8, device=scope)
    field = "depth" if "metric" in ref else "inverse_depth"
    run = lambda: getattr(model.video(clip), field).to(scope)
    values = speed_check.measure(run)
    signature = hashlib.sha256(run().cpu().contiguous().numpy().tobytes()).hexdigest()
    row = {"ref": ref, "task": "depth", "mode": mode, "dtype": "float16", "input": f"{frames}x{size}",
           "scene": "synthetic" if scope == "cuda" else "synthetic, decoded CPU RGB to CPU depth", "protocol": "first call, 3 warm-up, peak reset, median of 3 rounds x median of 5",
           "gpu": torch.cuda.get_device_name(), "torch": str(torch.__version__), "date": "2026-12-09",
           "commit": speed_check._commit(), "sha256": signature, **values}
    (Path(os.environ["OUT_DIR"]) / f"clip-{ref}-{mode}-{frames}x{size}{'' if scope == 'cuda' else '-cpu'}.json").write_text(json.dumps(row, indent=2) + "\n")
    print(ref, mode, frames, size, scope, values.get("ms"), values.get("peak_reserved_mb"), flush=True)


if __name__ == "__main__":
    measure(*sys.argv[1:])
