"""Load every newly published kernel library through the normal path from an empty cache (downloads from the hub).

python load_check.py RECEIPT.json OUT.json   (FASTFORKS_CACHE = an empty dir, FASTFORKS_KERNEL_PATH unset)
"""
import json, os, sys, time
from pathlib import Path

import torch
import fastforks
from fastforks._core import kernels as K

assert "FASTFORKS_KERNEL_PATH" not in os.environ and not any(Path(os.environ["FASTFORKS_CACHE"]).iterdir())
libs = json.load(open(sys.argv[1]))["libs"]
root = Path(K.__file__).resolve().parents[1] / "kernels"
dev = torch.device("cuda:0")
rows = []
for lib in libs:
    man = root / lib / "manifest.toml"
    m = K.read_manifest(man)
    t = time.perf_counter()
    try:
        if m.kind == "shared":
            _, tag = K.shared_library(man, dev)
        else:
            tag = K.cubin_library(man, {})(dev).tag
        path, _ = K.binary(K.for_driver(K.read_manifest(K.platform_manifest(man))), dev)
        rows.append({"lib": lib, "kind": m.kind, "tag": tag, "ok": True, "from": str(path),
                     "s": round(time.perf_counter() - t, 3)})
    except Exception as e:  # noqa: BLE001
        rows.append({"lib": lib, "kind": m.kind, "ok": False, "error": repr(e)[:300]})
    print(rows[-1], flush=True)
json.dump({"fastforks": fastforks.__file__, "gpu": torch.cuda.get_device_name(0), "torch": torch.__version__,
           "rows": rows}, open(sys.argv[2], "w"), indent=1)
print("ok", sum(r["ok"] for r in rows), "/", len(rows))
