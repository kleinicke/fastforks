# Release 0.4.1 log (2026-12-10)

Base: origin/dev/v0.4.1 9f507184c, branch `release/v0.4.1` (worktree `wt-rel041`). Machine RTX 5060 Ti 16 GB, Linux.
Template: "Release Fastforks 0.4.0" (6b6dff639 on main).

## 1. Preparation

- Version 0.4.1: `pyproject.toml`, `integrations/comfyui{,-commercial}/pyproject.toml` (version + `>=0.4.1` minimums),
  both `requirements.txt`, `CITATION.cff`, `tools/site_data.py` (`UNRELEASED`). `uv.lock` self-entry left as at 0.4.0
  (CI syncs with `--frozen`).
- `CHANGELOG.md`: `## Unreleased` -> `## 0.4.1 (2026-12-10)` with entries for fp16 weight copies (sam2.1 serves float32
  for now), kernels speedups (numbers from `results/kgap_trt/final/official_remeasure_2026-12-07.md`) and auto mode,
  cellpose-sam deterministic scores, Windows validation, gem-x-body CPU self-reference golden, gpu_suite lock flag.
- `docs/usage.md`: the fp16 paragraph named three models; now "models whose card lists a float16 copy".

## 2. Gate

| check | command | result |
|---|---|---|
| format | `uv run --frozen ruff format --check` | ok |
| lint | `uv run --frozen ruff check` | All checks passed |
| types | `uv run --frozen ty check` | All checks passed |
| rule tests | `review/cpu_tests.sh --light <wt> rel041-rules tests/test_policy.py test_contract.py test_docs.py test_testuser_fixes_{1..5}.py test_review_r1c.py test_review_r2{,b,c}.py test_release.py test_repo_hygiene.py` | 3045 passed, 113 skipped, 37.9 s |

## 3. Publish checks (publish.yml steps, anonymous requests, no token)

| check | command | result |
|---|---|---|
| kernel binaries on HF | `uv run --frozen python tools/check_urls.py --kernels` (capped unit) | exit 0, 945/945 ok |
| dists | `uv run --frozen python tools/build_dists.py` | fastforks 0.4.1 (11.5 kB), fastforks_core 0.4.1 (8.1 MB, 3383 files), fastforks_nc 0.4.1 (0.73 MB, 278 files); no machine paths or token patterns in the wheels |

## Release tree content (open decision)

`git diff origin/main release/v0.4.1` adds 2203 files under `results/` (1931 under `results/kgap_trt`: driver scripts,
raw jsonl, logs) and 11 under `review/` (maintainer run scripts); 0.4.0 shipped 63 results files and no `review/`.
38 of the new results files are referenced by shipped files (src, tests, docs, tools, README, CHANGELOG).
