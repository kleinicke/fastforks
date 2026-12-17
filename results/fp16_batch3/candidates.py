# ruff: noqa: INP001 - archived command-line entry point, outside the package
"""Compatibility entry point for the original batch command. See tools/fp16_candidates.py."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))

from fp16_candidates import main

if __name__ == "__main__":
    main(pickle=False)
