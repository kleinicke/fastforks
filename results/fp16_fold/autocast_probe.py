"""Probe: a float16 copy that rounds only the convolution / linear weights, for runners that hold float32 weights.

    python autocast_probe.py list    REF SRC NAMES.json   (GPU: one portable load from SRC, lists the runner net's
                                                           Conv / ConvTranspose / Linear weights as file keys)
    python autocast_probe.py convert SRC OUT NAMES.json   -> OUT: every float32 key of SRC kept except those weights

`tools/fp16_autokeep.py` compares every tensor the runner holds; a runner that holds float32 weights and computes under
autocast (portable mode of memfof, sea-raft, ...) then has to keep them all. Autocast casts a convolution / linear
weight to float16 before the op, and rounding twice is rounding once, so such an op sees the same bits from the copy
as from the original. The copy is then checked on outputs: `verify.py OUT_DIR REF` (every mode of the card, max
|copy - original| of the primary output; 0 = bit-identical on the golden input).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
import convert_fp16  # noqa: E402

CAST = (nn.Conv1d, nn.Conv2d, nn.Conv3d, nn.ConvTranspose1d, nn.ConvTranspose2d, nn.ConvTranspose3d, nn.Linear)


def main() -> None:
    cmd, a, b, names = sys.argv[1:5]
    if cmd == "list":
        import fastforks  # noqa: PLC0415

        model = fastforks.load(a, mode="portable", device="cuda", weights=b)
        net = model._runner.net  # noqa: SLF001 - the module whose paths are the file keys
        keys = set(convert_fp16.read(Path(b))[0])
        w = sorted(f"{n}.weight" for n, m in net.named_modules() if isinstance(m, CAST) and f"{n}.weight" in keys)
        held = {str(p.dtype) for p in net.parameters()}
        Path(names).write_text(json.dumps({"ref": a, "weights": w, "param_dtypes": sorted(held)}))
        print(a, len(w), "conv / linear weights; net parameter dtypes", sorted(held))
        return
    w = set(json.loads(Path(names).read_text())["weights"])
    header, _ = convert_fp16.read(Path(a))
    keep = tuple(sorted(k for k, v in header.items() if k != "__metadata__" and v["dtype"] == "F32" and k not in w))
    r = convert_fp16.convert(Path(a), Path(b), keep)
    print(json.dumps({k: v for k, v in r.items() if k != "decisions"} | {"kept_keys": len(keep)}))


if __name__ == "__main__":
    torch.set_grad_enabled(False)
    main()
