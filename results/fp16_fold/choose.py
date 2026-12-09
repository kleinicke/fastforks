"""Per ref, the smallest bit-identical float16 file of the manifest's proposed file and later `--fold` runs.

    python choose.py plan  NEW_DIR RUN_DIR...   -> copies each ref's new file that is smaller than the manifest's into
                                                   NEW_DIR (to run verify.py on), prints the plan
    python choose.py apply NEW_DIR RUN_DIR...   -> after verify.py NEW_DIR: copies the verified files to the manifest's
                                                   HDD dir, updates manifest.jsonl, appends the runs' rows to
                                                   autokeep.jsonl

A RUN_DIR holds a run's `autokeep.jsonl` and its chosen files (`fp16_autokeep.smaller`: the smaller of the folded and
the unfolded copy, `choice`, the other's size under `other`). The manifest keeps the run's unfolded size as
`unfolded_fp16_bytes` and the action follows the 15 % bar of results/fp16_batch3.
"""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
BAR = 0.15


def rows(p: Path) -> list[dict]:
    return [json.loads(x) for x in p.open()] if p.exists() else []


def main() -> None:
    cmd, new_dir, runs = sys.argv[1], Path(sys.argv[2]), [Path(p) for p in sys.argv[3:]]
    man = rows(HERE / "manifest.jsonl")
    ver = {(r["ref"].split("@")[0], r.get("sha256"), r["mode"]) for r in rows(HERE / "verify.jsonl") if r["pass"]}
    new = [r | {"_dir": d} for d in runs for r in rows(d / "autokeep.jsonl") if r.get("identical") and "choice" in r]
    new_dir.mkdir(parents=True, exist_ok=True)
    for m in man:
        cand = [r for r in new if r["ref"] == m["ref"]]
        if not cand:
            print(f"{m['ref']}: no new run, kept")
            continue
        r = min(cand, key=lambda r: r["out_bytes"])
        unfolded = r["out_bytes"] if r["choice"] == "unfolded" else r["other"]["out_bytes"]
        use = r["out_bytes"] < m["bytes"]
        print(
            f"{m['ref']}: manifest {m['bytes']} new {r['out_bytes']} ({r['choice']}) unfolded {unfolded} -> "
            f"{'new' if use else 'manifest'}"
        )
        src = r["_dir"] / f"{m['ref']}-fp16.safetensors"
        if cmd == "plan":
            if use:
                shutil.copyfile(src, new_dir / src.name)
            continue
        m["unfolded_fp16_bytes"] = unfolded
        m.setdefault("choice", "folded")
        if use:
            assert all((m["ref"], r["out_sha256"], mode) in ver for mode in r["modes"]), (m["ref"], "verify first")
            if m.get("path"):  # a skipped ref has no proposed file
                shutil.copyfile(new_dir / src.name, m["path"])
            m |= {
                "sha256": r["out_sha256"],
                "bytes": r["out_bytes"],
                "keep": r["keep"],
                "choice": r["choice"],
                "folds": r["fold"]["folded"] if r["choice"] == "folded" else 0,
            }
        m["saving_vs_fp32"] = round(1 - m["bytes"] / m["fp32_bytes"], 4)
        if m["action"].startswith("skip: saving") or m["action"] == "new fp16 repo":
            ok = m["saving_vs_fp32"] >= BAR
            m["action"] = "new fp16 repo" if ok else f"skip: saving {100 * m['saving_vs_fp32']:.1f}% < 15%"
    if cmd == "apply":
        (HERE / "manifest.jsonl").write_text("".join(json.dumps(m) + "\n" for m in man))
        with (HERE / "autokeep.jsonl").open("a") as f:
            f.writelines(json.dumps({k: v for k, v in r.items() if k != "_dir"}) + "\n" for r in new)


if __name__ == "__main__":
    main()
