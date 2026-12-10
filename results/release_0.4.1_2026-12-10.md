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
| GPU goldens (families changed since the GPU suite) | `gpulock timeout 290 uv run --group vision pytest tests/test_golden.py -k "test_gpu and (cellpose or sam2)"` (light capped unit, 6 GB) | 10 passed (cellpose-sam, sam2.1 tiny/small/base-plus/large; portable + kernels), 35.9 s |
| full CPU suite | `review/cpu_tests.sh <wt> rel041-full` (20 GB, --slow) | stopped by the maintainer after 181 passed, 45 skipped, 0 failed: the full suite ran on dev/v0.4.1 earlier; the final commits since are lint, Windows data and hygiene only |

## 3. Publish checks (publish.yml steps, anonymous requests, no token)

| check | command | result |
|---|---|---|
| kernel binaries on HF | `uv run --frozen python tools/check_urls.py --kernels` (capped unit) | exit 0, 945/945 ok |
| dists | `uv run --frozen python tools/build_dists.py` | fastforks 0.4.1 (11.5 kB), fastforks_core 0.4.1 (8.1 MB, 3383 files), fastforks_nc 0.4.1 (0.73 MB, 278 files); no machine paths or token patterns in the wheels |
| all weight + kernel URLs | `uv run --frozen python tools/check_urls.py` | 1717 ok, 21 broken: all HTTP 401 of gated third-party repos (DINOv3, SAM 3, SAM 3D Body, VGGT-Omega, RMBG-2.0), expected for anonymous requests (the reason `--kernels` leaves weights out) |
| fp16 copies (not covered by check_urls) | one-off script: `remote_size(hub_url(spec.fp16.url))` for every card weight with `fp16` | 83/83 ok, sizes as recorded |

## Release tree content

As in 0.4.0: no `review/` (maintainer run scripts with machine paths) and only these `results/` files: the 63 already
on main, the release log, and 5 files that shipped files reference (`2026-12-02_gemx_cuda/speed_rows.jsonl`,
`kgap2/speed_loco_final.jsonl`, `kgap3/speed_export{,_kp2}.jsonl`, `xfeat_kspeed/alts.jsonl`). Dropped from the release
tree (they stay on the dev branches): 2198 results files incl. all of `kgap_trt`, and referenced files that carry
machine-specific strings. No test reads `results/` or `review/`; main already left 849 of 870 results references
dangling, so the dropped references follow that pattern. Rule tests on the trimmed tree: 3045 passed, 113 skipped;
ruff format / ruff check / ty check pass.

## check_urls covers the float16 copies

`tools/check_urls.py` yields every card's `fp16` copy in both runs, `--kernels` included (they are our own files on
Hugging Face, like the kernel binaries; missing ones would make float16 runs download the float32 file). Rerun of
`check_urls.py --kernels`: exit 0, 1028 ok (945 kernel binaries + 83 float16 copies), 0 broken.

## ComfyUI (not published)

`tools/comfyui_validate.py plan` (CPU, no weights): 540 cases (68 heavy). The validation `run` itself (GPU, hours) was
not repeated. Registry metadata `integrations/comfyui/pyproject.toml` is at 0.4.1 (`fastforks>=0.4.1`).

## GitHub release notes (to use with the tag)

The `## 0.4.1 (2026-12-10)` section of CHANGELOG.md, plus: "The full CPU suite was not rerun on the final commit (its
last commits since the full run are lint, Windows validation data and repository hygiene only); the rule tests, lint,
the GPU goldens of the changed families and the URL checks passed on it."

## CI fix after main 2928f0be2 (run 48433854586)
- py3.14 `test_docs.py::test_model_pages_current`: docs/models/{pose,features}.md were stale since golden.toml
  re-records (e.g. 3d4a5bc92, GEM-X CPU self-reference) were committed without `tools/gen_docs.py`; regenerated.
  Not caused by the results/ trim (gen_docs reads src golden.toml).
- py3.11 + torch 2.8 `test_torch_cpu_np.py::test_bilinear_resize_equals_torch`: a torch-version difference, not a
  regression. Same x86 AVX2 machine: torch 2.8.0 and 2.9.1 fail (max abs 3.4e-4 on values 0..255, 0.03-0.5 % of
  elements), 2.10.0 / 2.11.0 / 2.13.0 / 2.14.1 pass; the NumPy twin follows torch >= 2.10. Test: atol 1e-3 for
  torch < 2.10.
- `test_volume_host.py::test_fma`: `math.fma` is Python >= 3.13; skipped below.
- Checks: torch 2.8 / py3.11 venv and torch 2.9.1: both files 45 passed, 1 skipped; project venv `cpu_tests.sh --light
  --slow` test_docs + test_torch_cpu_np + test_volume_host + test_policy + test_contract: 3016 passed; ruff format /
  ruff check / ty / `gen_docs.py --check` clean.
