"""Replace the cells of the re-measured rows (sizes.jsonl) in the size block of docs/benchmarks.md.

Only the cells measured here change; the other columns of a row keep their older values.
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "tools"))
import bench_sizes as bs  # noqa: E402

recs = {(r["ref"].split("@")[0], r["mode"], r["size"]): r for r in bs._read(Path(__file__).with_name("sizes.jsonl"))
        if r["status"] != "started"}
col = {"640x480": 0, "1280x720": 1, "1920x1080": 2, "12mp": 3}
text = bs.DOCS.read_text(encoding="utf-8")
head, rest = text.split(bs.BEGIN)
block, tail = rest.split(bs.END)
lines, changed = block.split("\n"), 0
for i, line in enumerate(lines):
    cells = [c.strip() for c in line.strip().strip("|").split("|")] if line.startswith("| ") else []
    if len(cells) != 6:  # noqa: PLR2004 - model, mode, 4 sizes
        continue
    for size, j in col.items():
        r = recs.get((cells[0], cells[1], size))
        if r is not None:
            cells[2 + j] = bs._cell(r)
            changed += 1
    lines[i] = "| " + " | ".join(cells) + " |"
bs.DOCS.write_text(f"{head}{bs.BEGIN}{chr(10).join(lines)}{bs.END}{tail}", encoding="utf-8")
print(f"{changed} cells replaced from {len(recs)} records")
