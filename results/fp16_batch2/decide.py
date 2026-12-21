"""decide.py REF: after autokeep and verify of REF, print OK or the reason to skip (and append it to skips.tsv)."""
import json, sys
from pathlib import Path
H = Path(__file__).resolve().parent
ref = sys.argv[1]
ak = [r for r in map(json.loads, (H / "autokeep.jsonl").open()) if r["ref"] == ref]
ver = [r for r in map(json.loads, (H / "verify.jsonl").open()) if r["ref"].split("@")[0] == ref] if (H / "verify.jsonl").exists() else []
why = None
if not ak: why = "autokeep did not finish within the 3 min lock (or crashed)"
elif not ak[-1]["identical"]: why = "no bit-identical float16 file found (autokeep: %s)" % (ak[-1]["rounds"][-1].get("unmapped", ak[-1]["rounds"][-1].get("differing")))
elif ak[-1]["saving"] < 0.15: why = "saving %.1f%% < 15%% with the bit-identical keep list" % (100 * ak[-1]["saving"])
elif sys.argv[2:3] == ["post"] and ver and not all(r["pass"] for r in ver): why = "golden FAIL"
if why:
    with (H / "skips.tsv").open("a") as f: f.write(f"{ref}\t{why}\n")
    print("SKIP", why)
else: print("OK")
