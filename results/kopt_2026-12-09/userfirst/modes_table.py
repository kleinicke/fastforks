"""modes.jsonl -> modes_table.txt: auto_portable refs, default user env, portable vs kernels per size."""

import json
from pathlib import Path

here = Path(__file__).parent
rows = {}
for line in (here / "modes.jsonl").read_text().splitlines():
    r = json.loads(line)
    rows[r["ref"], r["mode"]] = r
out = ["ref | size | portable ms (first) | kernels ms (first) | p/k | reserved MB p/k | alloc MB p/k"]
for ref in dict.fromkeys(k[0] for k in rows):
    p, k = rows.get((ref, "portable")), rows.get((ref, "kernels"))
    if not p or not k or "error" in p or "error" in k:
        out.append(f"{ref} | error | {(p or {}).get('error', '')} | {(k or {}).get('error', '')}")
        continue
    for a, b in zip(p["sizes"], k["sizes"], strict=True):
        out.append(
            f"{ref} | {a['size']} | {a['ms']} ({a['first_ms']}) | {b['ms']} ({b['first_ms']}) | {a['ms'] / b['ms']:.2f} | "
            f"{a['peak_reserved_mb']}/{b['peak_reserved_mb']} | {a['peak_alloc_mb']}/{b['peak_alloc_mb']}"
        )
(here / "modes_table.txt").write_text("\n".join(out) + "\n")
print("\n".join(out))
