"""Build weights.tsv, models.tsv and the tables for SURVEY.md from rows.json (written by survey.py). Stdlib only."""
import collections
import json
from pathlib import Path

D = Path(__file__).parent
rows = json.loads((D / "rows.json").read_text())
MB = 1e6
ORDER = {"NO": 0, "UNCLEAR": 1, "YES-custom": 2, "YES-openrail": 3, "YES-nc": 4, "YES-sa": 5, "YES": 6}


def enrich(r):
    conv = r["kind"] in ("torch", "safetensors")
    db = r["dtype_bytes"]
    f32 = db.get("F32", 0) + db.get("F64", 0)
    r["size"] = int(r["size"])
    if r["kind"] == "notcached":
        before, after, plan, benefit = r["size"], r["size"] // 2, "fp16 if fp32 (dtype unknown: not in cache)", "unknown"
    elif not conv:
        before, after, plan, benefit = r["size"], r["size"], "none (not a torch/safetensors tensor file)", "n/a"
    elif f32 == 0:
        before, after, plan, benefit = r["size"], r["size"], "none (already 16-bit / int8 / quantized)", "none"
    elif r["runtime"] == "float32":
        before, after, plan, benefit = r["size"], r["est_after"], "NOT recommended: portable runs fp32", "none"
    else:
        keep = sorted(k for k in r["f32_by_class"] if k in ("bn_stats", "pos_embed_etc"))
        dt = "bf16" if r["runtime"] == "bfloat16" else "fp16"
        plan = f"{dt}; keep fp32: {','.join(keep) or 'none'}"
        before, after = r["size"], r["est_after"]
        saved = before - after
        benefit = "high" if saved >= 200 * MB else "ok" if saved >= 20 * MB else "negligible"
    r.update(before=before, after=after, plan=plan, benefit=benefit, saved=before - after)
    return r


rows = [enrich(r) for r in rows]
cols = ["family", "model", "variant", "file", "kind", "before_MB", "after_MB", "saved_MB", "stored_dtypes", "runtime",
        "plan", "benefit", "code_licence", "weights_licence", "verdict", "assumed", "planned_variant", "source", "reason"]
with (D / "weights.tsv").open("w") as f:
    f.write("\t".join(cols) + "\n")
    for r in rows:
        f.write("\t".join(str(x) for x in [
            r["family"], r["model"], r["variant"], r["file"], r["kind"], round(r["before"] / MB, 1), round(r["after"] / MB, 1),
            round(r["saved"] / MB, 1), "+".join(f"{k}:{v // 1000000}M" for k, v in r["dtype_bytes"].items()) or "-", r["runtime"],
            r["plan"], r["benefit"], r["code"], r["wlic"], r["verdict"], r["assumed"], r["planned"], r["host"],
            r["reason"].replace("\t", " ").replace("\n", " ")]) + "\n")

# unique files (the same upstream file is used by several models)
uniq = {}
for r in rows:
    uniq.setdefault((r["url"], r["file"], r["member"] if r.get("member") else ""), r)
bymodel = collections.defaultdict(list)
for r in rows:
    bymodel[(r["family"], r["model"])].append(r)


def worst(vs):
    return min(vs, key=lambda v: ORDER[v])


mrows = []
for (fam, mod), rs in sorted(bymodel.items()):
    vs = {r["verdict"] for r in rs}
    cand = [r for r in rs if r["benefit"] in ("high", "ok")]
    mrows.append(dict(
        family=fam, model=mod, n=len(rs), verdict=worst(vs) if len(vs) == 1 else "mixed(" + "/".join(sorted(vs, key=ORDER.get)) + ")",
        wlic="/".join(sorted({r["wlic"] for r in rs}))[:60], code="/".join(sorted({r["code"] for r in rs}))[:40],
        before=sum(r["before"] for r in rs), cand_before=sum(r["before"] for r in cand), cand_after=sum(r["after"] for r in cand),
        runtime="/".join(sorted({r["runtime"] for r in rs})), plan="/".join(sorted({r["plan"].split(";")[0] for r in cand})) or "-",
        assumed=any(r["assumed"] for r in rs)))
with (D / "models.tsv").open("w") as f:
    keys = list(mrows[0])
    f.write("\t".join(keys) + "\n")
    for m in mrows:
        f.write("\t".join(str(round(m[k] / MB, 1)) if k in ("before", "cand_before", "cand_after") else str(m[k]) for k in keys) + "\n")

print("files", len(rows), "unique", len(uniq), "models", len(mrows))
print("per-file verdict", collections.Counter(r["verdict"] for r in rows))
print("per-model verdict", collections.Counter(m["verdict"] for m in mrows))
print("benefit", collections.Counter(r["benefit"] for r in rows))
for v in ("YES", "YES-nc", "YES-sa", "YES-openrail", "YES-custom", "UNCLEAR", "NO"):
    u = [r for r in uniq.values() if r["verdict"] == v and r["benefit"] in ("high", "ok")]
    print(v, "unique convertible files", len(u), "before GB", round(sum(r["before"] for r in u) / 1e9, 2), "saved GB", round(sum(r["saved"] for r in u) / 1e9, 2))


# ---------------------------------------------------------------- SURVEY.md
import subprocess  # noqa: E402

models_meta = {(m["family"], m["model"]): m for m in json.loads((D / "models.json").read_text())}
BASE = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, cwd=D).stdout.strip()


def commercial(r):
    t = (r["wlic"] + " " + r["code"]).lower()
    if any(k in t for k in ("nc", "noncomm", "research", "s-lab", "nscl", "amlr")):
        return "no"
    if r["verdict"] in ("YES", "YES-sa"):
        return "yes"
    return "check"


def u(rs):
    d = {}
    for r in rs:
        d.setdefault((r["url"], r["file"], r["member"] if r.get("member") else ""), r)
    return list(d.values())


def gb(x):
    return f"{x / 1e9:.2f}"


def mb(x):
    return f"{x / MB:.0f}"


def risk(rs, meta):
    out = []
    cl = {c for r in rs for c in r["f32_by_class"]}
    if "bn_stats" in cl:
        out.append("BN stats stay fp32 (fp16 running_var can overflow)")
    if any(r["runtime"] == "float32" for r in rs):
        out.append("portable runs fp32: 16-bit file changes numerics")
    if rs[0]["family"] == "ocr":
        out.append("PP-OCR neck needs scaling in fp16 (kgap_trt/ocr_fp16_overflow)")
    if any(r["kind"] == "notcached" for r in rs):
        out.append("not cached: dtype unverified")
    if meta and meta.get("risk"):
        out.append("card: " + meta["risk"][0][:70].rstrip(". "))
    return "; ".join(out) or "-"


lines = []
A = lines.append
A("# 16-bit re-hosting survey of fastforks weights")
A("")
A(f"- Commit: `{BASE}` (base of this worktree, `dev/v0.4.1` after merging origin/dev/v0.4.1); date 2026-12-06.")
A("- Command: `ulimit -v 6000000; python3 -I results/weights_16bit_survey/survey.py && python3 -I results/weights_16bit_survey/build_report.py`")
A("- Method: all `card.toml` weight entries (792 files, 223 models). Checkpoint headers only: safetensors JSON headers and a stub unpickler over the")
A("  torch `data.pkl` (storage type and shape; tensor data never read, no torch import). Files not in `~/.cache/fastforks` (44, 27.8 GB) have no dtype:")
A("  their after-size is assumed size/2. Sizes `after` count matrices and 1-D vectors at 2 bytes, BN stats and position embeddings/RoPE/cls tokens at 4.")
A("- Files: `weights.tsv` (one row per weight file, 792), `models.tsv` (per model), `rows.json`/`models.json` (raw), `survey.py`, `build_report.py`.")
A("- Read-only: nothing converted, nothing uploaded; licence texts were read by HTTPS GET only.")
A("")
A("## Verdict rules")
A("")
A("YES: Apache-2.0, MIT, BSD, CC-BY. YES-sa: CC-BY-SA (label, share-alike). YES-nc: NC licences (CC-BY-NC, S-Lab, NSCL, Apple research-only; label, non-commercial).")
A("YES-openrail: OpenRAIL++ (label, use restrictions travel). YES-custom: NVIDIA Open Model License, Meta Sapiens2/VGGT (licence text allows redistribution of")
A("derivatives with conditions). NO: gated on HF (DINOv3, SAM-licence, VGGT-Omega), MonSter(++) (redistribution restricted), GPL/AGPL code. UNCLEAR: owner decision.")
A("Weights without their own licence inherit the code licence and are flagged `assumed` in `weights.tsv` (owner approval 2026-11-11; but `_core/files.py` says")
A("assumed-licence weights are not hosted: see the owner decisions).")
A("")
A("## Summary")
A("")
pf = collections.Counter(r["verdict"] for r in rows)
pm = collections.Counter(m["verdict"] for m in mrows)
A("| verdict | files | models (all files same verdict) |")
A("|---|---|---|")
for v in ORDER:
    A(f"| {v} | {pf.get(v, 0)} | {pm.get(v, 0)} |")
A(f"| mixed (variants differ) | - | {sum(c for k, c in pm.items() if k.startswith('mixed'))} |")
A("")
A("Benefit per file: " + ", ".join(f"{k} {v}" for k, v in collections.Counter(r["benefit"] for r in rows).items()) +
  " (high >= 200 MB saved, ok >= 20 MB, negligible < 20 MB, n/a = not a tensor file, none = already 16-bit or portable runs fp32).")
A("")
A("Unique convertible files (benefit high or ok; the same upstream file used by several models counted once):")
A("")
A("| verdict | files | before GB | after GB | saved GB |")
A("|---|---|---|---|---|")
for v in ORDER:
    us = [r for r in u(rows) if r["verdict"] == v and r["benefit"] in ("high", "ok")]
    A(f"| {v} | {len(us)} | {gb(sum(r['before'] for r in us))} | {gb(sum(r['after'] for r in us))} | {gb(sum(r['saved'] for r in us))} |")
A("")

# first batch
yes = [r for r in rows if r["verdict"] == "YES" and r["benefit"] in ("high", "ok") and r["kind"] != "notcached"]
b1 = u([r for r in yes if not r["assumed"] and r["benefit"] == "high" and r["runtime"] != "float32"])
b1m = collections.defaultdict(list)
for r in b1:
    b1m[r["model"]].append(r)
A("## (a) Recommended first batch")
A("")
A("Rule: verdict YES, own (not assumed) licence evidence, cached and header-verified, portable runtime fp16/bf16, saving >= 200 MB per file.")
A(f"{len(b1)} unique files of {len(b1m)} models: {gb(sum(r['before'] for r in b1))} GB -> {gb(sum(r['after'] for r in b1))} GB, "
  f"download saving {gb(sum(r['saved'] for r in b1))} GB. Largest 30 files:")
A("")
A("| model | file | before MB | after MB | weights licence | plan |")
A("|---|---|---|---|---|---|")
for r in sorted(b1, key=lambda r: -r["saved"])[:30]:
    A(f"| {r['model']} | {r['file'][:50]} | {mb(r['before'])} | {mb(r['after'])} | {r['wlic'][:30]} | {r['plan']} |")
A("")
A("Models in the batch: " + ", ".join(f"{m} ({gb(sum(r['saved'] for r in rs))})" for m, rs in sorted(b1m.items(), key=lambda kv: -sum(r['saved'] for r in kv[1]))) + " (saved GB).")
A("")
A("Within the batch, upstream repos that already ship an fp16 variant are not listed separately: check the upstream repo for `*.fp16.safetensors` before converting (no point in re-hosting).")
A("")

# decisions
dec_unclear = collections.defaultdict(list)
for r in rows:
    if r["verdict"] == "UNCLEAR":
        dec_unclear[r["model"]].append(r)
A("## (b) Owner decisions")
A("")
A("1. UNCLEAR weights (model: files, reason):")
A("")
for m, rs in sorted(dec_unclear.items()):
    A(f"   - {m}: {len(rs)} file(s), {rs[0]['wlic'][:40]}: {rs[0]['reason'][:150]}")
A("")
asm = u([r for r in rows if r["assumed"] and r["verdict"].startswith("YES") and r["benefit"] in ("high", "ok")])
A(f"2. Assumed-from-code weights: {len(asm)} convertible unique files, saving {gb(sum(r['saved'] for r in asm))} GB, models: "
  + ", ".join(sorted({r["model"] for r in asm})) + ". Approved 2026-11-11 as licensed, but `src/fastforks/_core/files.py` says assumed-licence weights are not hosted: pick one.")
lab = {}
for v in ("YES-nc", "YES-sa", "YES-openrail", "YES-custom"):
    us = [r for r in u(rows) if r["verdict"] == v and r["benefit"] in ("high", "ok")]
    lab[v] = us
    A(f"3. {v}: {len(us)} convertible files, saving {gb(sum(r['saved'] for r in us))} GB; models: " + ", ".join(sorted({r["model"] for r in us})) +
      ". Needs the label on the repo, README and card; yes/no to host at all.")
nc = u([r for r in rows if r["kind"] == "notcached" and r["verdict"].startswith("YES")])
A(f"4. {len(nc)} YES-class files are not in the local cache ({gb(sum(r['size'] for r in nc))} GB): dtype and saving unverified; a header GET (HTTP range) or a download is needed: approve downloading them.")
r32 = u([r for r in rows if r["runtime"] == "float32" and r["verdict"].startswith("YES") and r["kind"] in ("torch", "safetensors")])
A(f"5. Models whose portable mode runs float32 ({len({r['model'] for r in r32})} models, {len(r32)} files, {gb(sum(r['before'] for r in r32))} GB): a 16-bit file halves the download but the runtime upcasts; only worth it if the loader upcasts exactly (no parity loss for fp16-representable values, but not bit-identical to the original fp32 file).")
A("6. Re-hosting changes every card's weight entry (url, sha256, size) and drops the 'unchanged upstream weights are linked' rule of 2026-11-15; confirm that converted copies are the intended exception (the existing precedent is `-bf16`/`-nf4` repos).")
A("")
A("## (c) Hard no (not re-hosted)")
A("")
for m in sorted({r["model"] for r in rows if r["verdict"] == "NO"}):
    rs = [r for r in rows if r["model"] == m and r["verdict"] == "NO"]
    A(f"- {m} ({len(rs)} files, {gb(sum(r['size'] for r in rs))} GB): {rs[0]['reason'][:170]}")
A("")
A("## (d) Proposed procedure (plan only, nothing run)")
A("")
A("1. Conversion script `tools/convert_weights_16bit.py <card-id> <file>` (outline; modelled on `tools/convert_seedvr2.py`): load header-first, then the state dict on CPU")
A("   in a capped unit (`systemd-run --user --wait -p MemoryMax=8G`, TMPDIR on the SSD); cast F32 matrices and 1-D weights to the runtime dtype of the card (fp16, or bf16 for the bf16 cards);")
A("   keep fp32: BN `running_mean/var/num_batches_tracked`, position embeddings, RoPE `freqs`, cls/reg tokens, logit scales and any tensor whose fp16 cast overflows (>65504) or underflows to zero")
A("   (script aborts and lists it, as `tools/fp16_audit.py` does); keep non-float tensors unchanged; write safetensors with the same key names (torch pickles are re-saved as safetensors only")
A("   if the loader handles it, else as `.pth` with the same structure); record the script, source sha256 and cast list in the repo README.")
A("2. Parity: per model, run the family golden test (`tests/test_golden.py`, GPU) with the 16-bit file against the fp32-file golden and require the card's existing tolerance (no new tolerance);")
A("   additionally `tools/fp16_stress.py` on the portable path; a model is published only if both pass; a failing tensor goes into the keep-fp32 list, not into a looser tolerance.")
A("3. Naming/layout as the existing repos: `fastforks/<upstream-stem>-<dtype>` (`-fp16`, `-bf16`), one weights file at `resolve/main/<name>`, plus README.md, LICENSE (or the upstream licence file), NOTICE, the conversion script; staged by `tools/stage_hf.py weights` from a new entry in `tools/weights_repos.toml` (needs title, by, upstream rev, licence + evidence, files sha256, converted, precision, script, notice). No upload until the owner releases (`hf upload` is not part of this plan).")
A("4. Card change: `[[variants.weights]]` url -> `https://huggingface.co/fastforks/<name>/resolve/main/<file>`, new sha256 and size; load code unchanged where it uses `load_state_dict` (it casts to the module dtype); families with a custom loader (ctypes, TorchScript, quantized) are checked by the golden test first.")
A("5. Model-card text (README of each repo), attribution kept verbatim:")
A("   - Permissive: \"`<file>` is a modified version of `<upstream file>` from `<upstream repo>` (Copyright <holder>, <licence>), converted by the fastforks maintainers: tensors cast to <dtype> (list of fp32 tensors), saved as safetensors, no retraining. Licence: <SPDX>, text in LICENSE.\" Apache-2.0: NOTICE file with the same statement of changes (Section 4b); MIT/BSD: keep the copyright and licence text; CC-BY: credit, link, licence link, indicate changes.")
A("   - YES-sa: same plus \"This derivative is licensed under CC-BY-SA-<v>\" (share-alike). YES-nc: \"Non-commercial use only\" at the top, original NC licence copied. YES-openrail: copy the use restrictions (Attachment A) and pass them on to users. YES-custom: copy the NVIDIA/Meta licence and include the required \"Built with ...\"/notice text.")
A("")
A("## Per-model table")
A("")
A("Columns: before -> after MB are the sums over the model's convertible files (benefit high/ok); `n` = weight files; commercial = weights+code allow commercial use (check = depends on licence conditions); loader = change needed in load code (`card` = only the weight entry url/sha256/size; `none` = no conversion).")
A("")
A("| family | model | n | upstream dtype (bytes) | source | weights licence | code | comm. | verdict | proposed conversion | MB before -> after | benefit | risk | loader |")
A("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
for (fam, mod), rs in sorted(bymodel.items()):
    meta = models_meta.get((fam, mod))
    cand = [r for r in rs if r["benefit"] in ("high", "ok")]
    dts = collections.Counter()
    for r in rs:
        for k, v in r["dtype_bytes"].items():
            dts[k] += v
    dt = "+".join(f"{k} {v / 1e6:.0f}M" for k, v in dts.most_common(3)) or "-"
    vs = {r["verdict"] for r in rs}
    ver = worst(vs) if len(vs) == 1 else "mixed " + "/".join(sorted(vs, key=ORDER.get))
    plans = sorted({r["plan"] for r in cand}) or sorted({r["plan"] for r in rs})[:1]
    plan = plans[0] if len(plans) == 1 else plans[0] + " (+variants)"
    bens = collections.Counter(r["benefit"] for r in rs)
    ben = "high" if bens["high"] else "ok" if bens["ok"] else next(iter(bens.most_common(1)))[0]
    hosts = sorted({r["host"][:30] for r in rs})
    comm = "/".join(sorted({commercial(r) for r in rs}))
    wl = "/".join(sorted({r["wlic"] for r in rs}))[:40] + (" (assumed)" if any(r["assumed"] for r in rs) else "")
    loader = "card" if cand and not ver.startswith("NO") else "none"
    A(f"| {fam} | {mod} | {len(rs)} | {dt} | {', '.join(hosts[:2])} | {wl} | {'/'.join(sorted({r['code'] for r in rs}))[:30]} | {comm} | {ver} | {plan[:60]} | "
      f"{mb(sum(r['before'] for r in cand))} -> {mb(sum(r['after'] for r in cand))} | {ben} | {risk(rs, meta)[:150]} | {loader} |")
A("")
(D / "SURVEY.md").write_text("\n".join(lines) + "\n")
print("SURVEY.md", len(lines), "lines")
