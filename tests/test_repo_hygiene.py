"""Nothing machine-specific ships in the repository: no maintainer home paths, GPU-queue wrappers or run scripts."""

from __future__ import annotations

import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PATTERN = re.compile(r"/home/florian|/mnt/hdd|gpulock|cpuslot|\bexp(?:eriment)? 0\d\d\b|\bresults/20\d\d-")
SKIP = {"uv.lock", "tests/test_repo_hygiene.py"}
ROW_SUFFIXES = (
    ".cu",
    ".jsonl",
)  # .cu comments are hashed into the kernel manifests; rows name their results file
HOME = re.compile(r"/home/florian|/mnt/hdd")  # these also not in the rows and kernel sources


def _tracked() -> list[str]:
    out = subprocess.run(["git", "ls-files"], cwd=ROOT, capture_output=True, text=True, check=False)  # noqa: S607
    return out.stdout.split() if out.returncode == 0 else []


def test_no_machine_specific_strings():
    hits = []
    for name in _tracked():
        path = ROOT / name
        if name in SKIP or not path.is_file():
            continue
        try:
            text = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue
        found = (HOME if name.endswith(ROW_SUFFIXES) else PATTERN).search(text)
        hits += [f"{name}: {found[0]}"] if found else []
    assert not hits, hits


def test_no_run_scripts_or_raw_results_tracked():
    """`results/` is the maintainers' measurement log: gitignored, kept outside the repository."""
    assert not [n for n in _tracked() if n.startswith(("runs/", "results/", "review/"))]
