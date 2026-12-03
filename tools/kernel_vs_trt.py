"""Kernels vs TensorRT runtime at the site's default size, ranked by gap (runtime only; TRT memory is not compared).

    python tools/site_data.py --out DIR && python tools/kernel_vs_trt.py DIR [--min-ratio 1.0]

One TSV row per variant whose kernels row is slower than its ok TensorRT row: ref, input, kernels ms, TRT ms, ratio,
absolute gap. Sorted by ratio x log(gap) so large relative and absolute gaps rank first.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path


def rows(directory: Path) -> list[dict]:
    out = []
    for f in sorted(directory.glob("*.json")):
        if f.name == "index.json":
            continue
        d = json.loads(f.read_text(encoding="utf-8"))
        for v in d["variants"]:
            s = v["speed"]
            row = next((i for i in s["inputs"] if i["input"] == s.get("preferred")), None)
            if row is None:
                continue
            k = row["modes"].get("kernels", {}).get("ms")
            t = row.get("tensorrt") or {}
            if not k or not t.get("ms") or "fails" in t:
                continue
            out.append(
                {"family": d["family"], "ref": v["id"], "input": row["input"], "kernels": k, "trt": t["ms"],
                 "ratio": k / t["ms"], "gap": k - t["ms"]}
            )
    return out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("dir", type=Path)
    p.add_argument("--min-ratio", type=float, default=1.0)
    a = p.parse_args()
    sel = [r for r in rows(a.dir) if r["ratio"] > a.min_ratio]
    sel.sort(key=lambda r: -(r["ratio"] - 1) * math.log1p(r["gap"]))
    print("family\tref\tinput\tkernels_ms\ttrt_ms\tratio\tgap_ms")
    for r in sel:
        print(f"{r['family']}\t{r['ref']}\t{r['input']}\t{r['kernels']:.3f}\t{r['trt']:.3f}\t{r['ratio']:.2f}\t{r['gap']:.3f}")


if __name__ == "__main__":
    main()
