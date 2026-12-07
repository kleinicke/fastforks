"""Candidate list for the fp16 copies: ok-licence (licence_audit.tsv), one torch pickle checkpoint (not safetensors), benefit high/ok.

python3 -I candidates.py SURVEY_DIR > candidates.tsv  (SURVEY_DIR: wt-hf-weights/results/weights_16bit_survey)
"""
import csv, sys, tomllib
from pathlib import Path

S = Path(sys.argv[1])
ROOT = Path(__file__).resolve().parents[2]
audit = {r["model"]: r for r in csv.DictReader((S / "licence_audit.tsv").open(), delimiter="\t")}
wt = {(r["model"], r["variant"], r["file"]): r for r in csv.DictReader((S / "weights.tsv").open(), delimiter="\t")}
out = {}
for card in sorted((ROOT / "src/fastforks").glob("*/models/*/card.toml")):
    t = tomllib.loads(card.read_text())
    model = card.parent.name
    for v in t.get("variants", []):
        ws = v.get("weights", [])
        if len(ws) != 1:
            continue
        w = ws[0]
        r = wt.get((model, v["id"], w["name"])) or next((x for k, x in wt.items() if k[1] == v["id"] and k[2] == w["name"]), None)
        if r is None or audit.get(r["model"], {}).get("verdict") != "ok":
            continue
        if w["name"].endswith(".safetensors") or r["kind"] not in ("torch",) or "member" in w or "fp16" in w or r["benefit"] not in ("high", "ok"):
            continue
        out.setdefault(w["sha256"], []).append((r["saved_MB"], v["id"], r["family"], r["model"], w["size"], w["url"], w["name"], r["stored_dtypes"]))
print("ref\tfamily\tmodel\tsaved_MB\tsize\tsha256\tname\tdtypes\turl\tsharing")
for sha, vs in sorted(out.items(), key=lambda kv: -float(kv[1][0][0])):
    s, ref, fam, model, size, url, name, dt = vs[0]
    print("\t".join([ref, fam, model, s, str(size), sha, name, dt, url, ",".join(v[1] for v in vs[1:])]))
