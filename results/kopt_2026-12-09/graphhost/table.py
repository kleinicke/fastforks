"""rows.jsonl -> table.txt: per ref and config, eager vs graph steady ms, request-1..15 sum, peaks, parity."""

import json
from pathlib import Path

here = Path(__file__).parent
rows = [json.loads(line) for line in (here / "rows.jsonl").read_text().splitlines() if line.strip()]
by = {(r["ref"], r["config"], r["mode"]): r for r in rows}
configs = list(dict.fromkeys(r["config"] for r in rows))
lines = [
    "ref | config | threads | eager ms | graph ms | x | sum req1-15 eager/graph ms | alloc MB eager/graph | "
    "reserved MB eager/graph | replays | max|diff|"
]
for ref in dict.fromkeys(r["ref"] for r in rows):
    for c in configs:
        off, on = by.get((ref, c, "off")), by.get((ref, c, "on"))
        if not off or not on:
            continue
        lines.append(
            f"{ref} {on['input']} | {c} | OMP={on['host'][6]} t={on['host'][7]} alloc={on['host'][2]},{on['host'][4]} | "
            f"{off['ms']:.2f} | {on['ms']:.2f} | {off['ms'] / on['ms']:.2f} | {off['cum15_ms']:.0f}/{on['cum15_ms']:.0f} | "
            f"{off['peak_alloc_mb']}/{on['peak_alloc_mb']} | {off['peak_reserved_mb']}/{on['peak_reserved_mb']} | "
            f"{on['replays']} | {on['max_abs_diff_vs_off']}"
        )
(here / "table.txt").write_text("\n".join(lines) + "\n")
print("\n".join(lines))
