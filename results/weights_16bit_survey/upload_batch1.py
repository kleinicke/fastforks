"""Stage and upload batch 1 to new Hugging Face repos `fastforks/<ref>-fp16`, one repo at a time.

    python upload_batch1.py stage OUT_DIR STAGE_DIR [ref ...]   -> STAGE_DIR/<repo>/{README.md,LICENSE,...} (no network)
    python upload_batch1.py upload OUT_DIR STAGE_DIR [ref ...]  -> create repo, one commit, re-download + SHA-256 check,
                                                                 append upload_batch1.jsonl, delete the local file
    python upload_batch1.py table                               -> UPLOADED.tsv from upload_batch1.jsonl

HF_TOKEN comes from the environment (systemd-run -p EnvironmentFile=...); it is never printed. The repos are not
wired into any card: see UPLOADED.md.
"""

from __future__ import annotations

import csv
import json
import os
import shutil
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(HERE), str(ROOT / "tools")]
from batch1_meta import BATCH, LIC  # noqa: E402
from convert_fp16 import sha256  # noqa: E402

ORG = "fastforks"
GITHUB = "https://github.com/kleinicke/fastforks"
COMMIT = "f1afffdf1c2590a1c9bab0541e8f1ee54c69dda4"  # tools/convert_fp16.py + the batch-1 scripts and logs
CARDS = Path.home() / ".cache/ff_r5_tmp/tmp_hfw/cards"
OUTPUTS = {
    "boxes": "box coordinates (px)",
    "flow": "optical flow (px)",
    "alpha": "alpha matte",
    "descriptor": "descriptor",
}


def jsonl(name: str) -> dict[str, dict]:
    return {(r := json.loads(line))["ref"]: r for line in (HERE / name).open()}


def tsv(name: str) -> list[dict]:
    with (HERE / name).open() as f:
        return list(csv.DictReader(f, delimiter="\t"))


def mb(n: int) -> str:
    return f"{n / 1e6:.1f} MB"


def licence_text(b: dict) -> str:
    import base64

    slug = b["gh"].split("github.com/")[1].split("/blob/")[0].replace("/", "_")
    d = json.loads((CARDS / f"gh_{slug}.lic.json").read_text())
    assert d["license"]["spdx_id"] == b["licence"], (b["ref"], d["license"]["spdx_id"])
    return base64.b64decode(d["content"]).decode()


def stage(b: dict, out_dir: Path, stage_dir: Path) -> Path:
    conv = jsonl("convert_batch1.jsonl")[b["ref"]]
    ver = [r for r in tsv("VERIFY_BATCH1.tsv") if r["ref"] == f"{b['ref']}@1"]
    weights = out_dir / b["out"]
    assert sha256(weights) == conv["out_sha256"], b["ref"]
    src = conv["url"].rsplit("/", 1)[1]  # the upstream file name (fastforks caches it as b["name"])
    task = b["family"].split("/")[0]
    repo = f"{ORG}/{b['repo']}"
    up = f"https://huggingface.co/{b['hf']}"
    up_rev = f"{up}/tree/{b['rev']}"
    lic = b["licence"]
    counts = conv["counts"]
    n_float = sum(v for k, v in counts.items() if not k.startswith("copy_"))
    keep = b.get("keep", ())
    d = stage_dir / b["repo"]
    shutil.rmtree(d, ignore_errors=True)
    d.mkdir(parents=True)
    (d / "LICENSE").write_text(licence_text(b))
    if lic == "Apache-2.0":
        (d / "NOTICE").write_text(
            f"{b['out']} in this repository is a modified version of {src} from {up} (revision {b['rev']}),\n"
            f"by {b['copyright']}, licensed under the Apache License 2.0 (LICENSE).\n\n"
            "Modification by the fastforks maintainers (2026-12-07): float32 tensors rounded to float16, except\n"
            "normalisation statistics, position / token embeddings and 0-d / 1-d tensors, which stay float32.\n"
            "No retraining. The original repository has no NOTICE file.\n"
        )
    shutil.copy(ROOT / "tools" / "convert_fp16.py", d / "convert_fp16.py")
    (d / "config.json").write_text(
        json.dumps(
            {
                "library_name": "fastforks",
                "fastforks_model": b["ref"],
                "task": task,
                "dtype": "float16",
                "weights": b["out"],
                "base_model": b["hf"],
                "base_model_revision": b["rev"],
                "base_model_file": src,
                "base_model_sha256": conv["in_sha256"],
                "converter": f"{GITHUB}/blob/{COMMIT}/tools/convert_fp16.py",
                "kept_float32_prefixes": list(keep),
            },
            indent=2,
        )
        + "\n"
    )
    kept = [f"{counts.get('name', 0)} by name (normalisation statistics, position / token embeddings)"]
    kept.append(f"{counts.get('vector', 0)} 0-d / 1-d tensors (biases, norm affines, scales)")
    if keep:
        kept.append(
            f"{counts.get('keep', 0)} tensors of the {' / '.join(f'`{k[:-1]}`' for k in keep)} encoders: fastforks' "
            "kernels path runs them on float32 weights, and with float16 copies the kernels-mode output "
            "missed the test bound (flow mean error 0.00101 > 0.00099); kept in float32, it equals the original's"
        )
    mode_rows = [
        f"| {r['mode']} | {float(r['fp16_err_mean']):.3g} / {float(r['fp16_err_max']):.3g} | "
        f"{float(r['orig_err_mean']):.3g} / {float(r['orig_err_max']):.3g} | "
        f"{float(r['bound_mean']):.3g} / {float(r['bound_max']):.3g} | "
        + ("identical" if float(r["fp16_vs_orig_max"]) == 0 else f"{r['fp16_vs_orig_mean']} / {r['fp16_vs_orig_max']}")
        + f" | {r['pass']} |"
        for r in ver
    ]
    assert ver and all(r["pass"] == "PASS" for r in ver), b["ref"]
    out_name = OUTPUTS[ver[0]["output"]]
    front = [
        "---",
        f"license: {LIC[lic]}",
        "library_name: fastforks",
        f"base_model: {b['hf']}",
        "base_model_relation: quantized",
        f"tags: [fastforks, fastforks-weights, float16, {task}]",
        "---",
    ]
    readme = [
        *front,
        f"# {b['repo']}",
        "",
        f"[{b['hf']}]({up_rev}) (`{src}`) converted to float16 by "
        f"[fastforks]({GITHUB}), no retraining. Weights by {b['by']}. fastforks is not affiliated with the authors.",
        "",
        "## Files",
        "",
        "| file | size | SHA-256 |",
        "|---|---|---|",
        f"| `{b['out']}` | {mb(conv['out_bytes'])} ({conv['out_bytes']} bytes) | `{conv['out_sha256']}` |",
        "",
        f"The original is {mb(conv['in_bytes'])} ({conv['in_bytes']} bytes), SHA-256 `{conv['in_sha256']}`.",
        "",
        "## Source and conversion",
        "",
        f"- Base model: {up_rev}, file `{src}` (float32). Licence: {lic}.",
        "- Converted to float16 by fastforks, no retraining. Each float16 value is the rounding of the original",
        f"  float32 value. {counts.get('fp16', 0)} of {n_float} floating-point tensors are float16. These stay float32:",
        *(f"  - {k};" for k in kept),
        "  - any matrix that float16 would change noticeably (|x| > 65504, or relative error > 1e-3). None in this file.",
        "- Key names, shapes and the integer tensors are unchanged.",
        f"- Script: `convert_fp16.py` in this repo, which is `tools/convert_fp16.py` at fastforks commit "
        f"[`{COMMIT[:9]}`]({GITHUB}/blob/{COMMIT}/tools/convert_fp16.py):",
        f"  `python convert_fp16.py {src} {b['out']}" + "".join(f" --keep {k}" for k in keep) + "`.",
        "  It is deterministic: the same input gives the same bytes.",
        "",
        "## Verification",
        "",
        f'The file was checked through fastforks\' normal loading path, `fastforks.{task}.load("{b["ref"]}", mode=...,',
        "weights=<this file>)`. Inputs: the stored test input of that model. Tolerance: the GPU tolerance of the fastforks",
        "test suite (`tests/test_golden.py`). The original float32 file was run alongside for reference. Each cell is the",
        f"mean / max |error| of the {out_name} against the stored reference output. Run on an RTX 5060 Ti with torch",
        f"2.14.1+cu130 on {ver[0]['date'][:10]}, with "
        f"[`results/weights_16bit_survey/verify_batch1.py`]({GITHUB}/blob/{COMMIT}/results/weights_16bit_survey/verify_batch1.py).",
        "",
        "| mode | this file | original | bound | this file vs original | result |",
        "|---|---|---|---|---|---|",
        *mode_rows,
        "",
        "## Licence",
        "",
        f"{lic}: the licence the publisher of these weights states (`license: {LIC[lic]}` on {up}, revision",
        f"`{b['rev'][:8]}`, checked 2026-12-07) and for their code ({b['gh']}).",
        "`LICENSE` in this repo is the upstream licence text"
        + (
            "; `NOTICE` describes the change."
            if lic == "Apache-2.0"
            else f", with their copyright notice: {b['copyright']}."
        ),
        "Copyright stays with the authors. The float16 conversion is by the fastforks maintainers.",
        "",
        f"Training data (for information; not a licence term of the weights): {b['data']}.",
        "",
        "## Use",
        "",
        f"fastforks does not use this repo by default yet: the `{b['ref']}` model card still points to the original "
        "float32 file. To use this file:",
        "",
        "```python",
        "from huggingface_hub import hf_hub_download",
        f"import fastforks.{task}",
        "",
        f'path = hf_hub_download("{repo}", "{b["out"]}")',
        f'model = fastforks.{task}.load("{b["ref"]}", weights=path)  # logs a warning: user-supplied weights',
        "```",
        "",
        "Without fastforks, this is a plain safetensors file with the authors' key names. `load_state_dict` casts the",
        "float16 tensors to the dtype of the authors' model.",
        "",
    ]
    (d / "README.md").write_text("\n".join(readme))
    return d


def retry(what: str, fn, tries: int = 6):  # noqa: ANN001, ANN201
    from huggingface_hub.errors import HfHubHTTPError

    for i in range(tries):
        try:
            return fn()
        except (HfHubHTTPError, OSError) as e:
            code = getattr(getattr(e, "response", None), "status_code", None)
            if i == tries - 1 or (code is not None and code != 429 and code < 500):
                raise
            wait = 30 * 2**i
            print(f"{what}: {type(e).__name__} {code}, retry in {wait} s", flush=True)
            time.sleep(wait)
    return None


def upload(b: dict, out_dir: Path, stage_dir: Path) -> None:
    from huggingface_hub import CommitOperationAdd, HfApi, hf_hub_download

    api = HfApi(token=os.environ["HF_TOKEN"])
    repo = f"{ORG}/{b['repo']}"
    d = stage_dir / b["repo"]
    files = {p.name: p for p in sorted(d.iterdir())} | {b["out"]: out_dir / b["out"]}
    local = {n: sha256(p) for n, p in files.items()}
    if retry("exists", lambda: api.repo_exists(repo)):
        print(f"{repo} already exists: skipped, check by hand", flush=True)
        return
    retry("create", lambda: api.create_repo(repo, private=False))
    ops = [CommitOperationAdd(path_in_repo=n, path_or_fileobj=str(p)) for n, p in files.items()]
    msg = f"float16 conversion of {b['hf']}@{b['rev'][:8]} (fastforks {COMMIT[:9]})"
    info = retry("commit", lambda: api.create_commit(repo, operations=ops, commit_message=msg))
    rev = info.oid
    dl = Path(os.environ["TMPDIR"]) / "dl" / b["repo"]
    got = {}
    for n in files:
        p = retry("download", lambda n=n: hf_hub_download(repo, n, revision=rev, cache_dir=dl, token=api.token))
        got[n] = sha256(Path(p))
        time.sleep(1)
    shutil.rmtree(dl, ignore_errors=True)
    ok = got == local
    conv = jsonl("convert_batch1.jsonl")[b["ref"]]
    rec = {
        "ref": b["ref"],
        "repo": repo,
        "revision": rev,
        "files": {n: [files[n].stat().st_size, local[n]] for n in files},
        "bytes_before": conv["in_bytes"],
        "bytes_after": conv["out_bytes"],
        "licence": b["licence"],
        "redownload_sha256_match": ok,
        "date": time.strftime("%Y-%m-%d %H:%M"),
    }
    with (HERE / "upload_batch1.jsonl").open("a") as f:
        f.write(json.dumps(rec) + "\n")
    print(b["ref"], repo, rev, "re-download sha256", "OK" if ok else f"MISMATCH {got} {local}", flush=True)
    if ok:
        (out_dir / b["out"]).unlink()


def table() -> None:
    sel = {r["ref"]: r for r in tsv("UPLOAD_BATCH1.tsv")}
    ver = tsv("VERIFY_BATCH1.tsv")
    cols = "model repo revision files bytes_before bytes_after licence evidence_url code_licence_url verification"
    with (HERE / "UPLOADED.tsv").open("w") as f:
        f.write(cols.replace(" ", "\t") + "\n")
        for r in jsonl("upload_batch1.jsonl").values():
            v = [x for x in ver if x["ref"] == f"{r['ref']}@1"]
            vs = "; ".join(
                f"{x['mode']} {x['pass']} ({x['output']} mean err {x['fp16_err_mean']}, bound {x['bound_mean']})"
                for x in v
            )
            vs += "; re-download sha256 " + ("match" if r["redownload_sha256_match"] else "MISMATCH")
            row = [
                r["ref"],
                r["repo"],
                r["revision"],
                ",".join(r["files"]),
                r["bytes_before"],
                r["bytes_after"],
                r["licence"],
                sel[r["ref"]]["source_url"],
                sel[r["ref"]]["code_licence_url"],
                vs,
            ]
            f.write("\t".join(map(str, row)) + "\n")


def main() -> None:
    cmd = sys.argv[1]
    if cmd == "table":
        table()
        return
    out_dir, stage_dir, refs = Path(sys.argv[2]), Path(sys.argv[3]), set(sys.argv[4:])
    for b in BATCH:
        if refs and b["ref"] not in refs:
            continue
        if cmd == "stage":
            print("staged", stage(b, out_dir, stage_dir), flush=True)
        else:
            free = shutil.disk_usage("/").free
            assert free > 10e9, f"/ has only {free / 1e9:.1f} GB free"
            upload(b, out_dir, stage_dir)
            time.sleep(10)


if __name__ == "__main__":
    main()
