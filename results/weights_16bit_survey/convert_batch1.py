"""Convert upload batch 1: check each original against its card's pinned SHA-256, then tools/convert_fp16.py.

python -I convert_batch1.py OUT_DIR [ref ...]   -> OUT_DIR/<file>-fp16.safetensors, appends convert_batch1.jsonl
"""

from __future__ import annotations

import json
import sys
import tomllib
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(HERE), str(ROOT / "tools")]
from batch1_meta import BATCH  # noqa: E402

from convert_fp16 import convert, sha256  # noqa: E402


def card_file(b: dict) -> dict:
    card = tomllib.loads((ROOT / "src" / "fastforks" / b["family"] / "card.toml").read_text())
    (v,) = [v for v in card["variants"] if v["id"] == b["ref"]]
    (w,) = v["weights"]
    assert w["name"] == b["name"], (w["name"], b["name"])
    assert f"/{b['hf']}/resolve/{b['rev']}/" in w["url"], w["url"]
    return w


def main() -> None:
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    refs = set(sys.argv[2:])
    with (HERE / "convert_batch1.jsonl").open("a") as log:
        for b in BATCH:
            if refs and b["ref"] not in refs:
                continue
            w = card_file(b)
            src = Path(b["path"])
            got = sha256(src)
            assert got == w["sha256"] and src.stat().st_size == w["size"], (b["ref"], got, w["sha256"])
            r = {"ref": b["ref"], "card_sha256": w["sha256"], "url": w["url"]} | convert(
                src, out / b["out"], b.get("keep", ())
            )
            log.write(json.dumps(r) + "\n")
            log.flush()
            print(b["ref"], r["in_bytes"], "->", r["out_bytes"], r["counts"], r["kept_fp32_by_check"][:5], flush=True)


if __name__ == "__main__":
    main()
