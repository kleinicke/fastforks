"""Stage, upload and wire the pre-folded float16 copies: `results/fp16_batch3/publish.py` plus the fold step.

    python publish.py stage  OUT_DIR STAGE_DIR REF...  -> STAGE_DIR/<repo>/ (README, LICENSE, NOTICE, config.json,
                                                          scripts, the file)
    python publish.py upload OUT_DIR STAGE_DIR REF...  -> batch3 `upload`: one commit to fastforks/<repo> (new, or
                                                          replacing an existing repo's files), re-download + sha256 check
    python publish.py wire   REF...                    -> card `fp16 = {...}` + tools/fp16_repos.toml block from
                                                          upload.jsonl, replacing an existing entry / block in place
    python publish.py patch  REF...                    -> the same edits with the revision `REVISION` (to show the diff)
    python publish.py notes  REF...                    -> licence_notes.tsv: card licence + the licence audit row per ref

The file of a ref is the one `manifest.jsonl` names (sha256); its rows in `autokeep.jsonl` and `verify.jsonl` are the
ones with that sha256. A `choice = "unfolded"` file (manifest) is a plain float16 copy and is staged as in batch 3.
"""

from __future__ import annotations

import csv
import importlib.util
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("b3", HERE.parent / "fp16_batch3" / "publish.py")
b3 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(b3)
b3.HERE = HERE  # verify.jsonl, prepare.jsonl, upload.jsonl of this directory
survey_audit_row = b3.audit_row


def audit_row(model: str, ref: str) -> dict:
    """The audit row of `ref` in `licence_audit_extra.tsv` (variants below the survey's size cut), else the survey's."""
    with (HERE / "licence_audit_extra.tsv").open() as f:
        for r in csv.DictReader(f, delimiter="\t"):
            if r["model"] == model and ref in r["variants"].split():
                return r
    return survey_audit_row(model, ref)


b3.audit_row = audit_row
ROOT = b3.ROOT
from convert_fp16 import read  # noqa: E402


def info(ref: str) -> dict:
    m = b3.jl("manifest.jsonl")[ref]
    assert m["action"].startswith(("replace", "new fp16 repo")), (ref, m["action"])
    i = b3.info(ref)
    (ak,) = {
        r["out_sha256"]: r
        for r in map(json.loads, (HERE / "autokeep.jsonl").open())
        if r["ref"] == ref and r.get("out_sha256") == m["sha256"]
    }.values()
    i["ver"] = [r for r in i["ver"] if r.get("sha256") == m["sha256"]]
    assert {r["mode"] for r in i["ver"]} == set(ak["modes"]), (ref, "no verify rows for this file")
    meta = read(Path(m["path"]))[0].get("__metadata__") or {}
    i["folded"] = json.loads(meta.get("fastforks_folded_bn", "{}"))
    assert bool(i["folded"]) == (m["choice"] == "folded"), ref
    # a pickle ref's fold source is its flat float32 copy (autokeep's flat_sha256 is the folded file then)
    if i["folded"] and i["pickle"]:
        ak = ak | {"flat_sha256": meta["fastforks_folded_from"]}
    i["ak"], i["manifest"], i["replace"] = ak, m, m["action"].startswith("replace")
    return i


def sub(text: str, old: str, new: str) -> str:
    assert text.count(old) == 1, old
    return text.replace(old, new)


def stage(i: dict, stage_dir: Path) -> Path:
    m = i["manifest"]
    d = b3.stage(i, Path(m["path"]).parent, stage_dir)
    if not i["folded"]:
        return d
    n, ref, pk = len(i["folded"]), i["ref"], i["pickle"]
    commit = b3.sh("git", "-C", str(ROOT), "rev-parse", "HEAD").strip()
    tool = f"{b3.GITHUB}/blob/{commit}/tools/fp16_autokeep.py"
    src = f"{ref}-flat.safetensors" if pk else i["src"]
    fold = (
        f"- BatchNorm fold (before the float16 step): {n} BatchNorm layers are folded into the convolution or linear layer "
        f"before them, in float32, with the formula fastforks' runner uses when it loads the original "
        f"(`fastforks.shared.bn_fold.fold_conv_bn`): w' = w * gamma / sqrt(var + eps), b' = (b - mean) * gamma / "
        f"sqrt(var + eps) + beta. Their BatchNorm tensors are left out of the file. The safetensors metadata "
        f"`fastforks_folded_bn` lists them (prefix: channels); `fastforks_folded_from` is the SHA-256 of the float32 "
        f"source (`{src}`). Tool: [`tools/fp16_autokeep.py`]({tool}) (`python tools/fp16_autokeep.py OUT {ref} --fold"
        f"{' --src ' + src if pk else ''}`, CUDA, {i['ak']['date'][:10]}). It loads the model in "
        f"{' and '.join(i['ak']['modes'])} mode from the original and from the folded file and keeps only folds that "
        f"leave every tensor the runner computes with bit-identical; it also makes the unfolded float16 copy and keeps "
        f"the smaller one (the unfolded copy would be {b3.mb(m['unfolded_fp16_bytes'])}).\n"
    )
    r = d / "README.md"
    t = r.read_text()
    t = sub(
        t,
        ") converted to float16 by [fastforks]",
        ") with its BatchNorm layers folded into the preceding layers and converted to float16 by [fastforks]",
    )
    t = sub(
        t,
        "- Each float16 value is the rounding of the original float32 value.",
        fold + "- Each float16 value is the rounding of the float32 value after the fold.",
    )
    t = sub(t, f"`python convert_fp16.py {src} ", f"`python convert_fp16.py {ref}-folded.safetensors ")
    t = sub(
        t, "is byte-identical in ", "is byte-identical (the folded layers hold the folded weights in both cases) in "
    )
    t = t.rstrip("\n") + (
        "\n\nWithout fastforks, replace each BatchNorm listed in `fastforks_folded_bn` by `torch.nn.Identity()` before "
        "`load_state_dict` (a default-initialised BatchNorm is not the identity: it divides by sqrt(1 + eps)). fastforks reads the "
        "metadata, puts neutral stand-ins in place of the missing tensors and never folds a layer twice.\n"
    )
    r.write_text(t)
    no = d / "NOTICE"
    if no.exists():  # Apache-2.0 only (batch3 `stage`)
        no.write_text(
            sub(
                no.read_text(),
                "): float32 tensors rounded to float16,",
                "): the BatchNorm layers listed in the file metadata `fastforks_folded_bn` folded into the layer\n"
                "before them (float32), then float32 tensors rounded to float16,",
            )
        )
    c = d / "config.json"
    cfg = json.loads(c.read_text())
    cfg |= {
        "folded_batchnorms": n,
        "fold_tool": tool,
        "fold_source_sha256": i["ak"]["flat_sha256"] if pk else i["ak"]["in_sha256"],
    }
    c.write_text(json.dumps(cfg, indent=2) + "\n")
    return d


def wire(i: dict, rev: str) -> None:
    """Card `fp16` entry and fp16_repos.toml block of `i` at revision `rev`, replacing an existing one in place."""
    ak, spec, out, repo = i["ak"], i["spec"], i["out"], i["repo"]
    url = f"https://huggingface.co/{b3.ORG}/{repo}/resolve/{rev}/{out}"
    entry = f'fp16 = {{ name = "{out}", size = {ak["out_bytes"]}, sha256 = "{ak["out_sha256"]}", url = "{url}" }}'
    n = 0
    for p in (ROOT / "src/fastforks").glob("*/models/*/card.toml"):
        t = p.read_text()
        if f'id = "{i["ref"]}"' not in t:
            continue
        # only this variant's weights entry: another variant may run the file differently
        a = t.index(f'id = "{i["ref"]}"')
        nxt = re.search(r"^\[\[variants\]\]", t[a:], re.M)
        b = a + nxt.start() if nxt else len(t)
        seg, k = re.subn(
            rf'(sha256 = "{spec.sha256}", url = "[^"]*")(, fp16 = \{{[^}}]*\}})?( \}})',
            lambda mt: f"{mt.group(1)}, {entry}{mt.group(3)}",
            t[a:b],
        )
        if k:
            p.write_text(t[:a] + seg + t[b:])
            n += k
    assert n, f"{i['ref']}: weights entry not found in a card"
    keep = ", ".join(f'"{k}"' for k in ak["keep"])
    block = (
        f'[{repo}]\nrevision = "{rev}"\nlicence = "{i["spdx"]}"\nsource = "{spec.sha256}"\n'
        + (f"keep = [{keep}]\n" if ak["keep"] else "")
        + (f"folded = {len(i['folded'])}\n" if i["folded"] else "")
        + f'file = {{ "{out}" = "{ak["out_sha256"]}" }}\n'
    )
    p = ROOT / "tools/fp16_repos.toml"
    t = p.read_text()
    t, k = re.subn(rf"^\[{re.escape(repo)}\]\n(?:[^\[\n].*\n)*", block, t, flags=re.M)
    assert k == int(i["replace"]), (repo, k)
    p.write_text(t if k else t.rstrip("\n") + "\n\n" + block)
    print("wired", i["ref"], n, "card entries", "(replaced)" if k else "(new)")


def main() -> None:
    cmd = sys.argv[1]
    if cmd == "notes":
        cols = ("ref", "repo", "action", "card_weights_licence", "audit_source", "audit_verdict", "quote", "evidence")
        lines = ["\t".join(cols)]
        for r in sys.argv[2:]:
            i = info(r)
            a = i["audit"]
            row = (
                r,
                i["repo"],
                i["manifest"]["action"],
                i["spdx"],
                a["source"],
                a["verdict"],
                a["quote"],
                a["evidence"],
            )
            lines.append("\t".join(row))
        (HERE / "licence_notes.tsv").write_text("\n".join(lines) + "\n")
        return
    if cmd in ("wire", "patch"):
        up = b3.jl("upload.jsonl") if cmd == "wire" else {}
        for r in sys.argv[2:]:
            i = info(r)
            if cmd == "wire":
                assert up[r]["redownload_sha256_match"] and up[r]["files"][i["out"]][1] == i["ak"]["out_sha256"], r
            wire(i, up[r]["revision"] if cmd == "wire" else "REVISION")
        return
    out_dir, stage_dir = Path(sys.argv[2]), Path(sys.argv[3])
    for r in sys.argv[4:]:
        i = info(r)
        assert Path(i["manifest"]["path"]).parent == out_dir, (r, i["manifest"]["path"])
        if cmd == "stage":
            print("staged", stage(i, stage_dir), flush=True)
        elif cmd == "upload":
            assert (stage_dir / i["repo"]).is_dir(), "stage first"
            b3.upload(i, out_dir, stage_dir)
        else:
            raise SystemExit(f"unknown command {cmd}")


if __name__ == "__main__":
    main()
