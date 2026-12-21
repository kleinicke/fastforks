"""List single-file candidates for local FP16 trials from the December 2026 survey.

Run python -I tools/fp16_candidates.py results/weights_16bit_survey [--pickle].
The audit is per variant and did not store hashes. Recover them from the survey's pinned base revision.
A row is a lead for fresh license and parity checks, never authorization to distribute a checkpoint.
"""

from __future__ import annotations

import argparse
import csv
import io
import subprocess
import sys
import tarfile
from collections import defaultdict
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING or sys.version_info >= (3, 11):
    import tomllib
else:
    import tomli as tomllib

ROOT = Path(__file__).resolve().parents[1]
BASE = "361c27240e312f45731c3ccc5f5ab040518c2c45"
OPEN = {"Apache-2.0", "MIT", "BSD-2-Clause", "BSD-3-Clause"}
WEIGHT_LICENCES = OPEN | {"CC-BY-4.0"}  # attribution, original terms and change notice required


def audited(survey: Path) -> dict[tuple[str, str], str]:
    """Accept only a single unambiguous grant per family and variant, regardless of row order."""
    groups = defaultdict(list)
    with (survey / "licence_audit.tsv").open(encoding="utf-8") as f:
        for row in csv.DictReader(f, delimiter="\t"):
            for name in row["variants"].split():
                groups[row["model"], name].append(row)
    return {
        key: rows[0]["weights_licence"]
        for key, rows in groups.items()
        if len(rows) == 1 and rows[0]["verdict"] == "ok" and rows[0]["weights_licence"] in WEIGHT_LICENCES
    }


def survey_files() -> dict[tuple[str, str, str], dict]:
    """Recover the exact files the original survey covered. Fail if that history is missing."""
    data = subprocess.check_output(["git", "archive", BASE, "src/fastforks/*/models/*/card.toml"], cwd=ROOT)
    files = {}
    with tarfile.open(fileobj=io.BytesIO(data)) as archive:
        for member in archive:
            if not member.isfile() or not member.name.endswith("/card.toml"):
                continue
            stream = archive.extractfile(member)
            if stream is None:
                raise ValueError(member.name)
            card = tomllib.load(stream)
            for variant in card.get("variants", []):
                for w in variant.get("weights", []):
                    files[Path(member.name).parent.name, variant["id"], w["name"]] = w
    return files


def same_file(current: dict, original: dict) -> bool:
    """An updated source or changed contents require another review."""
    return bool(current.get("sha256") and current.get("url")) and all(
        current.get(k) == original.get(k) for k in ("sha256", "size", "url", "member")
    )


def main(*, pickle: bool = False) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("survey", type=Path)
    parser.add_argument("--pickle", action="store_true", default=pickle)
    args = parser.parse_args()
    grants, original = audited(args.survey), survey_files()
    with (args.survey / "weights.tsv").open(encoding="utf-8") as f:
        survey = {(r["model"], r["variant"], r["file"]): r for r in csv.DictReader(f, delimiter="\t")}
    groups = defaultdict(list)
    for path in sorted((ROOT / "src/fastforks").glob("*/models/*/card.toml")):
        card = tomllib.loads(path.read_text(encoding="utf-8"))
        model = path.parent.name
        for variant in card.get("variants", []):
            name = variant["id"]
            licence = card["licence"] | variant.get("licence", {})
            if licence["code"] not in OPEN or licence["weights"] != grants.get((model, name)):
                continue
            weights = variant.get("weights", [])
            if len(weights) != 1 or "member" in weights[0] or "fp16" in weights[0]:
                continue
            w = weights[0]
            key = model, name, w["name"]
            r = survey.get(key)
            if not r or not same_file(w, original.get(key, {})) or r["benefit"] not in ("high", "ok"):
                continue
            if r["kind"] != ("torch" if args.pickle else "safetensors"):
                continue
            groups[w["sha256"]].append((r, w))
    print(
        "ref",
        "family",
        "model",
        "saved_MB",
        "size",
        "sha256",
        "name",
        "dtypes",
        "url",
        "sharing",
        sep="\t",
    )
    for rows in sorted(groups.values(), key=lambda rows: -float(rows[0][0]["saved_MB"])):
        r, w = rows[0]
        sharing = ",".join(row["variant"] for row, _ in rows[1:])
        print(
            r["variant"],
            r["family"],
            r["model"],
            r["saved_MB"],
            w["size"],
            w["sha256"],
            w["name"],
            r["stored_dtypes"],
            w["url"],
            sharing,
            sep="\t",
        )


if __name__ == "__main__":
    main()
