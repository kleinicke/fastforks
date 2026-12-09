"""Stage, upload and wire fp16 copies (batch 2). Per ref, after `tools/fp16_autokeep.py` and `verify.py` ran:

    python publish.py stage  OUT_DIR STAGE_DIR REF...   -> STAGE_DIR/<ref>-fp16/{README.md,LICENSE,NOTICE,config.json,convert_fp16.py}
    python publish.py upload OUT_DIR STAGE_DIR REF...   -> new public repo fastforks/<ref>-fp16, one commit, re-download + sha256
                                                           check, append upload.jsonl, delete the local file
    python publish.py wire   REF...                     -> card.toml `fp16 = {...}` + tools/fp16_repos.toml entry (from upload.jsonl)

OUT_DIR holds `<ref>-fp16.safetensors` from autokeep. HF_TOKEN comes
from the environment (never printed). Facts come from: the card (url, sha256), results/fp16_batch3/{autokeep,verify}.jsonl,
the licence audit of the survey (publisher's statement, evidence url), the repo's own LICENSE file (HF or GitHub).
"""

from __future__ import annotations

import base64
import csv
import json
import os
import re
import shutil
import subprocess
import sys
import time
import tomllib
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(ROOT / "tools"), str(ROOT / "src")]
from convert_fp16 import sha256  # noqa: E402

ORG = "fastforks"
GITHUB = "https://github.com/kleinicke/fastforks"
AUDIT = Path("/home/florian/projects/experiments/017-fastforks-lib/wt-hf-weights/results/weights_16bit_survey/licence_audit.tsv")
SPDX = {"Apache-2.0": "apache-2.0", "MIT": "mit", "BSD-3-Clause": "bsd-3-clause", "BSD-2-Clause": "bsd-2-clause"}
TODAY = time.strftime("%Y-%m-%d")


def jl(name: str, key: str = "ref") -> dict[str, dict]:
    p = HERE / name
    return {(r := json.loads(line))[key]: r for line in p.open()} if p.exists() else {}


def mb(n: int) -> str:
    return f"{n / 1e6:.1f} MB"


def find(ref: str):  # noqa: ANN201
    """(card dir, card, variant, weight spec) of the model `ref` (bare id)."""
    from fastforks._core import registry

    for t in registry.TASKS:
        for card, v in registry.cards(t).values():
            if v.ref.split("@")[0] == ref:
                (spec,) = v.weights
                d = next(c for c in (ROOT / "src/fastforks").glob("*/models/*/card.toml") if f'id = "{ref}"' in c.read_text()).parent
                return d, card, v, spec
    raise SystemExit(f"no model {ref}")


def audit_row(model: str, ref: str) -> dict:
    """The audit row of `ref` (a model can have one row per variant group, e.g. dfine)."""
    with AUDIT.open() as f:
        for r in csv.DictReader(f, delimiter="\t"):
            if r["model"] == model and ref in r["variants"].split():
                return r
    raise SystemExit(f"{model}: no licence audit row for {ref}")


def sh(*a: str) -> str:
    return subprocess.run(a, capture_output=True, text=True, check=True).stdout


def licence_text(hf: str | None, rev: str | None, source: str, spdx: str, card_evidence: str) -> tuple[str, str]:
    """(text, where) of the upstream licence file; HF repo file first, then the GitHub repos (source, card evidence, official)."""
    if hf:
        from huggingface_hub import hf_hub_download

        for n in ("LICENSE", "LICENSE.md", "LICENSE.txt", "license.txt", "LICENCE"):
            try:
                p = hf_hub_download(hf, n, revision=rev)
                return Path(p).read_text(), f"https://huggingface.co/{hf}/blob/{rev}/{n}"
            except Exception:  # noqa: BLE001, S112
                continue
    for slug in re.findall(r"github\.com/([^/\s]+/[^/\s#]+)", source + " " + card_evidence):
        try:
            d = json.loads(sh("gh", "api", f"repos/{slug.removesuffix('.git')}/license"))
        except subprocess.CalledProcessError:
            continue
        text = base64.b64decode(d["content"]).decode()
        # GitHub says NOASSERTION when third-party notices follow the licence (SHViT): accept a file headed by it
        head = text.lstrip().split("\n", 1)[0].lower()
        if d["license"]["spdx_id"] == spdx or (d["license"]["spdx_id"] == "NOASSERTION" and head.startswith(spdx.split("-")[0].lower())):
            return text, f"https://github.com/{slug.removesuffix('.git')}/blob/HEAD/{d['path']}"
    if spdx == "Apache-2.0":  # the repository carries no licence file (a timm repo: the licence is in its model card)
        body = json.loads(sh("gh", "api", "licenses/apache-2.0"))["body"]
        return body, "the standard Apache-2.0 text; the source repository has no licence file, its model card states the licence"
    raise SystemExit(f"no licence file with a copyright notice found for {source}")


def slug(ref: str) -> str:
    """HF repo stem: the card parser accepts lowercase letters, digits and hyphens only."""
    return re.sub(r"[^a-z0-9]+", "-", ref.lower()).strip("-")


def i_pickle(spec) -> bool:  # noqa: ANN001
    return not spec.name.endswith(".safetensors")


def info(ref: str) -> dict:
    d, card, v, spec = find(ref)
    model = d.name
    a = audit_row(model, ref)
    ak = jl("autokeep.jsonl")[ref]
    ver = [r for r in map(json.loads, (HERE / "verify.jsonl").open()) if r["ref"] == v.ref]
    m = re.fullmatch(r"https://huggingface\.co/([^/]+/[^/]+)/resolve/([0-9a-f]{40})/(.+)", spec.url)
    ct = tomllib.loads((d / "card.toml").read_text())
    spdx = card.variant_licence(v).weights_licence
    prep = jl("prepare.jsonl").get(ref) if i_pickle(spec) else None
    return dict(pickle=prep, ref=ref, gref=v.ref, dir=d, card=card, v=v, spec=spec, audit=a, ak=ak, ver=ver, hf=m.group(1) if m else None,
                rev=m.group(2) if m else None, src=m.group(3) if m else spec.url, spdx=spdx,
                code_ev=" ".join([ct.get("licence", {}).get("evidence", "")] + [o["repo"] for o in ct.get("upstream", {}).get("official", [])]), repo=slug(ref) + "-fp16", out=slug(ref) + "-fp16.safetensors", local=f"{ref}-fp16.safetensors")


def stage(i: dict, out_dir: Path, stage_dir: Path) -> Path:
    a, ak, ver, spdx = i["audit"], i["ak"], i["ver"], i["spdx"]
    assert ak["identical"] and all(r["pass"] for r in ver), i["ref"]
    assert spdx in SPDX, spdx
    weights = out_dir / i["local"]
    assert sha256(weights) == ak["out_sha256"], i["ref"]
    final = stage_dir / i["repo"]
    shutil.rmtree(final, ignore_errors=True)
    text, where = licence_text(i["hf"], i["rev"], a["source"], spdx, i["code_ev"])  # may refuse: before anything is written
    d = stage_dir / (i["repo"] + ".tmp")
    shutil.rmtree(d, ignore_errors=True)
    d.mkdir(parents=True)
    shutil.copy(weights, d / i["out"])  # staged only to hash/upload from one dir; removed after upload
    (d / "LICENSE").write_text(text)
    cr = next((ln.strip() for ln in text.splitlines() if re.match(r"\s*copyright\s*(\(c\)|©|\d{4})", ln, re.I)), None)
    cr = cr or f"by the authors of {i['hf'] or i['spec'].url}"
    up = f"https://huggingface.co/{i['hf']}" if i["hf"] else i["spec"].url
    up_rev = f"{up}/tree/{i['rev']}" if i["hf"] else up
    keep = ak["keep"]
    c = ak["counts"]
    task = i["dir"].parents[1].name
    if spdx == "Apache-2.0":
        (d / "NOTICE").write_text(
            f"{i['out']} in this repository is a modified version of {i['src']} from {up}{' (revision ' + i['rev'] + ')' if i['rev'] else ''},\n"
            f"{cr}, licensed under the Apache License 2.0 (LICENSE).\n\n"
            f"Modification by the fastforks maintainers ({TODAY}): float32 tensors rounded to float16, except\n"
            "normalisation statistics, position / token embeddings, 0-d / 1-d tensors and the tensors named in README.md,\n"
            "which stay float32. No retraining. The original repository has no NOTICE file unless it is part of LICENSE.\n"
        )
    shutil.copy(ROOT / "tools" / "convert_fp16.py", d / "convert_fp16.py")
    pk = i["pickle"]
    if pk:
        shutil.copy(ROOT / "tools" / "flatten_checkpoint.py", d / "flatten_checkpoint.py")
    flat = f"{i['ref']}-flat.safetensors"
    flat_args = "".join(f" --key {k}" for k in (pk or {}).get("key", [])) + (f" --strip {pk['strip']}" if pk and pk["strip"] else "")
    commit = sh("git", "-C", str(ROOT), "rev-parse", "HEAD").strip()
    (d / "config.json").write_text(json.dumps({
        "library_name": "fastforks", "fastforks_model": i["ref"], "task": task, "dtype": "float16", "weights": i["out"],
        "base_model": i["hf"] or i["spec"].url, "base_model_revision": i["rev"], "base_model_file": i["src"], "base_model_format": "torch pickle" if pk else "safetensors",
        "base_model_sha256": ak["in_sha256"], **({"flat_float32_sha256": ak["flat_sha256"], "flatten_args": flat_args.strip()} if pk else {}), "converter": f"{GITHUB}/blob/{commit}/tools/convert_fp16.py",
        "kept_float32_prefixes": keep}, indent=2) + "\n")
    def cell(rows: dict) -> str:
        return "; ".join(f"{k}: {a:.4g} / {b:.4g} (bound {c:.4g} / {d:.4g})" for k, (a, b, c, d) in rows.items())

    rows = "\n".join(
        f"| {r['mode']} | {cell(r['fp16']['rows'])} | {cell(r['original']['rows'])} | "
        f"{'identical' if not r['fp16_vs_original'].get('max') else r['fp16_vs_original']} | {'PASS' if r['pass'] else 'FAIL'} |"
        for r in ver)
    if not ver:
        rows = "| (no stored golden output for this variant: the identity above is the check) | | | | |"
    n_float = sum(v for k, v in c.items() if not k.startswith("copy_"))
    readme = f"""---
license: {SPDX[spdx]}
library_name: fastforks
{f"base_model: {i['hf']}" if i["hf"] else ""}
base_model_relation: quantized
tags: [fastforks, fastforks-weights, float16, {task}]
---
# {i["repo"]}

[{i["hf"] or i["spec"].url}]({up_rev}) (`{i["src"]}`) converted to float16 by [fastforks]({GITHUB}), no retraining.
fastforks is not affiliated with the authors.

## Files

| file | size | SHA-256 |
|---|---|---|
| `{i["out"]}` | {mb(ak["out_bytes"])} ({ak["out_bytes"]} bytes) | `{ak["out_sha256"]}` |

The original is {mb(ak["in_bytes"])} ({ak["in_bytes"]} bytes), SHA-256 `{ak["in_sha256"]}`.

## Source and conversion

- Base model: {up_rev}, file `{i["src"]}` (float32{", torch pickle" if pk else ""}). Licence: {spdx}.
- Each float16 value is the rounding of the original float32 value. {c.get("fp16", 0)} of {n_float} floating-point tensors are
  float16. These stay float32: normalisation statistics, position / token embeddings, 0-d / 1-d tensors, any matrix that
  float16 would change noticeably (|x| > 65504 or relative error > 1e-3){"," if keep else "."}
{("  and the tensors under " + ", ".join(f"`{k}`" for k in keep) + ", which fastforks' runner computes with in float32 (folds into a convolution, repacks for a kernel): float16 there would change the loaded weights.") if keep else ""}
- Key names, shapes and the integer tensors are unchanged.
{"- The original is a torch pickle checkpoint. It is first read with `torch.load(weights_only=True)` (tensors and plain containers only, nothing is executed) and written as a flat float32 safetensors file with `flatten_checkpoint.py` (`python flatten_checkpoint.py " + i["src"] + " " + flat + flat_args + "`; SHA-256 of the flat file `" + str(ak.get("flat_sha256")) + "`; same tensors, same names, entry and `module.` prefix as fastforks' loader removes them)." if pk else ""}
- Script: `convert_fp16.py` in this repo (`tools/convert_fp16.py` of [fastforks]({GITHUB}), commit `{commit[:9]}`):
  `python convert_fp16.py {flat if pk else i["src"]} {i["out"]}{"".join(f" --keep {k}" for k in keep)}`. It is deterministic.

## Verification

fastforks loads this file in float16 on CUDA exactly as it would cast the float32 original: every tensor the runner holds
(parameters, buffers, folded and repacked kernel copies) is byte-identical in {" and ".join(ak["modes"])} mode
(`tools/fp16_autokeep.py`, {ak["date"][:10]}, {ak["gpu"]}, torch {ak["torch"]}). The golden of the model (`tests/test_golden.py`
bounds) passes with this file; cells are the mean / max error against the stored reference output:

| mode | this file: mean / max error | original: mean / max error | output this file vs original | result |
|---|---|---|---|---|
{rows}

## Licence

{spdx}: the publisher's statement: {a["quote"]} (evidence: {a["evidence"]}). `LICENSE` in this repo is the upstream licence
text ({where})""" + ("; `NOTICE` describes the change" if spdx == "Apache-2.0" else "") + """.
Copyright stays with the authors. The float16 conversion is by the fastforks maintainers.

## Use

fastforks uses this file by itself when the model runs in float16 on CUDA (the card's `fp16` entry). Without fastforks it
is a plain safetensors file with the authors' key names; `load_state_dict` casts the float16 tensors to the model's dtype.
"""
    (d / "README.md").write_text(re.sub(r"\n\n\n+", "\n\n", readme))
    d.rename(final)  # a complete directory or none
    return final


def retry(what: str, fn):  # noqa: ANN001, ANN201
    from huggingface_hub.errors import HfHubHTTPError

    for k in range(6):
        try:
            return fn()
        except (HfHubHTTPError, OSError) as e:
            code = getattr(getattr(e, "response", None), "status_code", None)
            if k == 5 or (code is not None and code != 429 and code < 500):
                raise
            print(f"{what}: {type(e).__name__} {code}, retry", flush=True)
            time.sleep(30 * 2**k)


def upload(i: dict, out_dir: Path, stage_dir: Path) -> None:
    from huggingface_hub import CommitOperationAdd, CommitOperationDelete, HfApi, hf_hub_download

    api = HfApi(token=os.environ["HF_TOKEN"])
    repo = f"{ORG}/{i['repo']}"
    d = stage_dir / i["repo"]
    files = {p.name: p for p in sorted(d.iterdir())}
    need = {"README.md", "LICENSE", "config.json", "convert_fp16.py", i["out"]} | ({"flatten_checkpoint.py"} if i["pickle"] else set()) | ({"NOTICE"} if i["spdx"] == "Apache-2.0" else set())
    assert need <= set(files), f"{i['ref']}: incomplete staging {sorted(need - set(files))}"
    local = {n: sha256(p) for n, p in files.items()}
    ops = [CommitOperationAdd(path_in_repo=n, path_or_fileobj=str(p)) for n, p in files.items()]
    if retry("exists", lambda: api.repo_exists(repo)):
        # a batch-1 repo (uploaded, never wired): replace its files by the bit-identical conversion
        ops += [CommitOperationDelete(path_in_repo=n) for n in api.list_repo_files(repo) if n not in files]
        print(f"{repo} exists: replacing {[o.path_in_repo for o in ops if isinstance(o, CommitOperationDelete)]}", flush=True)
    else:
        retry("create", lambda: api.create_repo(repo, private=False))
    commit = sh("git", "-C", str(ROOT), "rev-parse", "HEAD").strip()
    rev = retry("commit", lambda: api.create_commit(
        repo, operations=ops, commit_message=f"float16 conversion of {i['hf'] or i['src']}@{(i['rev'] or '')[:8]} (fastforks {commit[:9]})")).oid
    dl = Path(os.environ["TMPDIR"]) / "dl" / i["repo"]
    got = {n: sha256(Path(retry("download", lambda n=n: hf_hub_download(repo, n, revision=rev, cache_dir=dl, token=api.token)))) for n in files}
    shutil.rmtree(dl, ignore_errors=True)
    ok = got == local
    rec = {"ref": i["ref"], "repo": repo, "revision": rev, "files": {n: [files[n].stat().st_size, local[n]] for n in files},
           "bytes_before": i["ak"]["in_bytes"], "bytes_after": i["ak"]["out_bytes"], "licence": i["spdx"],
           "redownload_sha256_match": ok, "date": time.strftime("%Y-%m-%d %H:%M")}
    with (HERE / "upload.jsonl").open("a") as f:
        f.write(json.dumps(rec) + "\n")
    print(i["ref"], repo, rev, "re-download sha256", "OK" if ok else "MISMATCH", flush=True)
    if ok:
        shutil.rmtree(d, ignore_errors=True)
        (out_dir / i["local"]).unlink(missing_ok=True)


def wire(i: dict) -> None:
    up = jl("upload.jsonl")[i["ref"]]
    assert up["redownload_sha256_match"]
    ak, spec = i["ak"], i["spec"]
    url = f"https://huggingface.co/{up['repo']}/resolve/{up['revision']}/{i['out']}"
    entry = f'fp16 = {{ name = "{i["out"]}", size = {ak["out_bytes"]}, sha256 = "{ak["out_sha256"]}", url = "{url}" }}'
    # only the weights entry of this variant: another variant that shares the file may run it differently (folds, repacks)
    cards = [p for p in (ROOT / "src/fastforks").glob("*/models/*/card.toml") if f'id = "{i["ref"]}"' in p.read_text()]
    n = 0
    for p in cards:
        t = p.read_text()
        a = t.index(f'id = "{i["ref"]}"')
        nxt = re.search(r"^\[\[variants\]\]", t[a:], re.M)
        b = a + nxt.start() if nxt else len(t)
        seg, k = re.subn(rf'(sha256 = "{spec.sha256}", url = "[^"]*")( \}})', lambda m: f"{m.group(1)}, {entry}{m.group(2)}", t[a:b])
        if k:
            p.write_text(t[:a] + seg + t[b:])
            n += k
    assert n, f"{i['ref']}: weights entry not found in a card"
    keep = ", ".join(f'"{k}"' for k in ak["keep"])
    block = (f'\n[{i["repo"]}]\nrevision = "{up["revision"]}"\nlicence = "{i["spdx"]}"\nsource = "{spec.sha256}"\n'
             + (f"keep = [{keep}]\n" if ak["keep"] else "") + f'file = {{ "{i["out"]}" = "{ak["out_sha256"]}" }}\n')
    p = ROOT / "tools/fp16_repos.toml"
    t = p.read_text()
    if f"[{i['repo']}]" not in t:
        p.write_text(t.rstrip("\n") + "\n" + block)
    print("wired", i["ref"], n, "entries")


def main() -> None:
    cmd = sys.argv[1]
    if cmd == "wire":
        for r in sys.argv[2:]:
            wire(info(r))
        return
    out_dir, stage_dir = Path(sys.argv[2]), Path(sys.argv[3])
    for r in sys.argv[4:]:
        i = info(r)
        if cmd == "stage":
            print("staged", stage(i, out_dir, stage_dir), flush=True)
        else:
            assert shutil.disk_usage("/").free > 10e9, "disk"
            upload(i, out_dir, stage_dir)


if __name__ == "__main__":
    main()
