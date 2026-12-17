# 16-bit weights on Hugging Face: batch 1 (2026-12-07)

The 15 float16 files from `UPLOAD_BATCH1.md` are uploaded to new public repos `fastforks/<ref>-fp16`. The
upload used `upload_batch1.py` (`stage`, then `upload`), one repo and one commit at a time, with backoff.

Each repo holds:

- `README.md`: base model at its pinned revision, original SHA-256, "converted to float16 by fastforks, no
  retraining", the tensors kept in float32, the script commit, the verification table, the licence with copyright,
  and the training-data note;
- `LICENSE`: the upstream text, fetched from GitHub's `/license` API on 2026-12-07;
- `NOTICE`: D-FINE only (Apache-2.0); it states our change;
- `config.json`: `library_name: fastforks`, plus the model ref, task, base model, revision and SHA-256;
- `convert_fp16.py`;
- the safetensors file.

After each commit, every file was downloaded again at the commit revision and its SHA-256 compared with the local
file; all matched. The local conversions were then deleted. Per-repo revision, files, bytes and licence:
`UPLOADED.tsv` (raw: `upload_batch1.jsonl`).

## Not wired (as instructed)

No card, `tools/weights_repos.toml` or loader change was made. fastforks still downloads the float32 originals. Each
README says so and shows `fastforks.<task>.load(ref, weights=hf_hub_download(...))`.

## How to wire a repo later

1. In the variant's `card.toml`, replace the `weights` entry:
   - `name`: the `-fp16` file name;
   - `size` and `sha256`: from `UPLOADED.tsv` / the README;
   - `url`: `https://huggingface.co/fastforks/<ref>-fp16/resolve/<revision>/<file>`.

   The loader already casts float16 checkpoints to the network dtype (`_core/checkpoint.py`). MEMFOF's kernels path
   needs the float32 `cnet.` / `fnet.` tensors these files keep.
2. Add a `[<ref>-fp16]` entry to `tools/weights_repos.toml`, so that `stage_hf.py weights` knows the repo:
   - `title`, `by`, `upstream`, `source`, `licence`, `licence_url`, `licence_evidence`;
   - `licence_files`: the family's LICENSE;
   - `files`;
   - `converted`, with the command from the README;
   - `precision`;
   - `script = "tools/convert_fp16.py"`;
   - `notice`: D-FINE only.

   `stage_hf.py` then re-renders the README in its own format. Keep the verification table from these READMEs.
3. Re-run the family's golden tests (`tests/test_golden.py -k <ref>`, portable + kernels) with the new pinned file.
   Update the speed / memory rows only if the load time or download size is reported.
