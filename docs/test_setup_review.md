# Test setup review (2026-12-08)

Scope: `tests/` (411 files, 15 240 CPU-collected tests), `tests/conftest.py`, markers (`pyproject.toml`),
`review/cpu_tests.sh` (lives outside this repo, in `017-fastforks-lib/review/`), `tools/gpu_suite.py` +
`tools/gpu_suite_classes.toml`, `.github/workflows/{ci,nightly}.yml`, `tools/select_tests.py`, goldens.
Built only from existing logs; no suite, model load or GPU job was run for this review.

Sources: `~/.cache/ff_r5_tmp/ffcpu_par1208.log` (CPU, 4 xdist workers, 30 min 26 s: 8 711 passed, 6 516 skipped,
2 failed), `runs/release_1130/gpu_full.log` (serial chunked GPU suite, 25 400 s summed pytest time),
`runs/release_1208/gpu_par*.log` + `~/.cache/ff_gpu_suite/run_*/` (parallel GPU suite, partial, still running),
the maintainers' full-suite notes of 2026-11-30 (v0.3.1, results archive).

## 0. Data limits

The `-v` CPU log has **no per-test times** (only `[gwN] [pct%]`). Time per file / per xdist worker cannot be derived
from it, so for the CPU suite below the evidence is test counts, model-load counts and structure. The GPU logs do have
times (chunk summaries, `unit ... wall=`). Fix: `FF_TEST_TIMINGS=<file>` (implemented, section 6) writes one JSON line
per test phase; the next run gives exact numbers.

## 1. Where the time goes

GPU suite, v0.3.1 serial chunked run (`release_1130/gpu_full.log`, pytest time summed per command):

| file / block | seconds | share of 25 400 s |
|---|---|---|
| `test_fp16_batchnorm.py` (GPU kernels, 1 model load per ref, 622 refs) | 9 054 | 36 % |
| `test_family_smoke.py` (121 families x 3 modes) | 5 982 | 24 % |
| `test_size_stream.py` | 1 953 | 8 % |
| `test_no_duplicate_weights.py` | 1 812 | 7 % |
| golden chunks of 5 refs (`test_golden.py -m gpu`, ~125 chunks) | ~5 500 | 22 % |
| everything else | rest | ~3 % |

Four files = ~75 % of the GPU suite and all four load, per ref, a model that `test_golden.py::test_gpu` loads again.
1208 parallel run so far (partial): `fp16_batchnorm` 83 units / 5 988 s summed wall, `family_smoke` 46 units / 3 596 s,
`fp16_identity` 6 units / 2 021 s (timeouts, see 5).

CPU suite (15 240 tests, 6 516 skipped = 43 %): by count, the 20 largest files / blocks
(P = passed, S = skipped): `test_golden` 3 461 (P 867, S 2 593; `cpu_portable` 233 P = 233 real model loads +
forward), `test_policy` 2 913 P (pure static, cheap), `test_fp16_batchnorm` 840 (P 135 = 135 model builds, S 705),
`test_weights_arg` 703 (P 575), `test_kernels` 687 P, `test_torch_free` 567 (S 563: one subprocess per ref, needs mlx),
`test_mlx` 369 (S 317), `test_mps_conv_cpu` 362 P, `test_optional_deps` 314 P, `test_usage_errors` 290 P,
`test_no_duplicate_weights` 239 S, `test_kernels_structure` 227 S, `test_size_stream` 212 S, `test_kernel_fuzz` 203 S,
`test_fp16_identity` 174 S, `test_tasks` 118 P, `test_mlx_hand_shapes` 99 S, `test_geometry_rectify` 75 P,
`test_input_fuzz` 71 P, `test_volume` 67. The real CPU cost is the ~370 model builds (`cpu_portable` 233 +
`fp16_batchnorm` 135) plus the slow-marked tests; the rest is thousands of cheap tests.

## 2. Redundancy (evidence)

| # | what | evidence | proposal |
|---|---|---|---|
| R1 | `family_smoke` (default model of each family x auto / kernels / portable) repeats `test_golden::test_gpu[ref-portable/-kernels]` for the same model | all 121 smoke models have a golden (checked against `golden/*@1.npz`); 361 smoke tests, 5 982 s | smoke in `auto` + `kernels` only, or `auto` only (the golden covers portable and kernels at the golden size). Smoke differs only by input size (~256 px) and the `auto` routing |
| R2 | `fp16_batchnorm` builds the whole model (CPU forced fp16, and kernels on GPU) only to read BatchNorm tensors; `test_gpu` / `test_cpu_portable` already load the same ref in fp16 (portable CUDA dtype) | 622 refs x 2 tests; 9 054 s serial GPU, 135 CPU builds | call `_bad_batchnorms(model)` inside `test_gpu` after its load (GPU portable = float16 for those cards, kernels likewise) and drop the separate file; keep a tiny CPU test on one ref per family for the forced-fp16 loader path |
| R3 | `no_duplicate_weights`, `size_stream`, `kernels_structure`, `fp16_identity` each load the same SMALLEST refs in portable and kernels | 119 refs each (units `tests=119`) | one ref-blocked GPU module (xdist group / `LOAD_ONCE` style) loads a ref once and runs all four checks; or a session-scoped model cache keyed `(ref, mode)` |
| R4 | each golden npz is read and SHA-256-hashed by every test that uses it (cpu, gpu x 2, module, mps, mlx) | `golden()` did `read_bytes` + `np.load`; 1.6 GB, 634 files | fixed: verified once per process (commit "verify each golden's SHA once") |
| R5 | `test_kernels_validated` 625 tests that are pure TOML checks, one test per ref | 625 P, each ~ms | could be one test over all refs with a failure list (fewer test items, less fixture overhead: `_isolated_cache` creates tmp dirs per test) |
| R6 | `test_torch_free::test_model_module_without_torch` 567 subprocesses on a Mac | 563 S on Linux | batch refs per task into one subprocess (needs a Mac run to verify) |

Checked and not redundant: `cpu_portable` vs `gpu portable` (different device), registry card build per test
(`registry.cards.cache_clear()` per test costs ~6 ms for all tasks, measured).

## 3. Marker semantics

Markers: `model`, `gpu`, `mps`, `mlx`, `slow` (+ `--slow`, `--record`). Findings:

* `gpu` is enforced centrally (skip without CUDA); **`mlx` and `mps` were not** (only per-test guards). Of 95 `mlx` and
  23 `mps` tests none ever passes on Linux (0 passed, 1 107 + 281 skipped in the 1208 log). 132 tests skipped
  without mlx / MPS / CUDA in their body but carried no marker, so `-m "not mlx"` did not select them and (for CUDA) the
  GPU suite, which selects `-m gpu`, **never ran them**: `test_group_norm::test_autocast_output_is_float32_like_group_norm`
  (CUDA autocast) and one `test_ocr_ppocrv6` test. Implemented: central skip for `mlx` / `mps` in `conftest.py`, 140
  tests marked by script (all 619 parametrized runs were already SKIPPED on Linux), a static policy test.
* `model` means "needs weights" but nothing skips on missing weights centrally; each test does it itself
  (`golden()` skips without `FASTFORKS_GOLDEN_PATH` unless `FASTFORKS_REQUIRE_GOLDENS`). 391 `cpu_portable` skips in the
  1208 log are silent: the skip reason is not in `-rfE`. Use `-rs` grouped (see 8) and `FASTFORKS_REQUIRE_GOLDENS=1` for releases.
* Missing classification for the parallel GPU suite: timed / measured vs parallel-safe is decided by a **regex over file
  text** (`TIMED` in `tools/gpu_suite.py`) plus two lists in `tools/gpu_suite_classes.toml`; VRAM size from `docs/data/*.jsonl`.
  Three places, none visible in the test. Proposal: marker `gpu_serial` (timed / memory-measuring: must be alone on the
  GPU) registered in `pyproject.toml`, put on the test or module, and `gpu_suite.py` reads it from `--collect-only`;
  VRAM stays data (`peak_reserved_mb`), not a marker (it is per ref). Not implemented: it touches the runner owned by the
  `wt-gpusuite` agent. The static test `test_gpu_suite_classes_name_existing_gpu_files` already guards the toml
  (stale files, a file in both lists).
* `slow` (> 1 s) is clear and consistent; nothing checks that a slow test is actually slow (a `--durations` pass with the new
  timings file can find unmarked slow tests: `jq 'select(.sec>1)'`).

## 4. Weight / model loading

* `LOAD_ONCE` + `sweep_model` (one load per ref block) is used by 5 modules only: `test_golden`, `test_batch`,
  `test_export`, `test_input_fuzz` (+ conftest). The GPU-side heavy files (R2, R3) do not use it; every one reloads from SSD
  (HF cache -> torch, fp32 -> fp16 cast each time).
* `_isolated_cache` gives each `model` test an empty cache and copies only SHA stamps (good: no re-hash of 125 GB). Weights
  resolve through `FASTFORKS_WEIGHTS_PATH`, i.e. real files; page cache holds the hot ones when RAM allows, which is why the
  ref-block ordering matters more than a disk cache.
* A persistent post-load cache (state_dict after fp16 conversion) would save the fp32->fp16 convert and checkpoint parse per
  load but changes what is tested (the loader). Not recommended for correctness tests; fine for R3 inside one process.
* Lazy imports: collection imports `test_golden` (torch + all families) from several files (`from test_golden import ...`
  in `fp16_batchnorm`, `no_duplicate_weights`, ...); each xdist worker pays it once, ~seconds; low value.

## 5. Parallelism

* xdist `loadgroup`: whole **modules** are grouped (`mod:<file>`) for every non-`LOAD_ONCE` module, so independent
  per-ref files cannot spread: in the 1208 log `test_fp16_batchnorm` is 708 of 840 items on gw0 (and 34 / 54 / 44 elsewhere,
  the ref-less items), `test_fp16_identity` 174 on gw0, `test_geometry_*` 75 + 51 + 43 on gw0. Passed tests per
  worker: gw0 2 045, gw1 2 171, gw2 2 105, gw3 2 390 (+17 % max/min); finish times cannot be read from the log (no times).
  Proposal: group a module only if an item uses a module / class scoped fixture or the module sets `LOAD_ONCE`; the rest
  stay free (`--dist loadgroup` still balances them). Needs a measured run (module-level caches / ordering assumptions).
* CI (`ci.yml`) runs plain `pytest -m "not gpu"` without xdist: 3-4 vCPU runners could use `-n 3 --dist loadgroup`.
  Needs a measured run on a runner.
* Parallel GPU suite: units are chunked by **test count** (8 for smoke, 4 for fp16_batchnorm, 60 default) with a flat
  `UNIT_TIMEOUT = 420 s`. In the 1208 runs **51 of 54 and 28 of 36 "bad" tests were timeouts** (`rc=124`: `fp16_identity` 51
  tests in one unit, `family_smoke#20/#22`), not failures: false failures from sizing. Proposal: size chunks by summed
  estimated seconds (VRAM table x per-ref time from the timings file), per-test timeout instead of per-unit, and re-queue
  timed-out ids alone before they count as failed.
* tmp / cache collisions: `_isolated_cache` uses `tmp_path` (safe under xdist); `FASTFORKS_CACHE` set by the runner
  scripts is overridden per test, fine. The shared `torchinductor` / `uv` locks in `~/.cache/ff_gpu_suite` are
  per-run; no collision seen in the logs.

## 6. Implemented on `dev/tests-v2` (all static; nothing run)

| commit | change | verify when the machine is free |
|---|---|---|
| central skips | `conftest.py`: `mlx` / `mps` marked tests skip with a reason when mlx is not installed / no MPS | `pytest tests/test_mlx.py -v` on Linux: only skips, reason `mlx: ...`, counts as before |
| marks + policy test | 140 tests marked (`gpu` x ~3, `mps`, `mlx`); `tests/test_test_setup.py`: marker consistency (ast), guard-scan self-test, `gpu_suite_classes.toml` consistency, slow golden-file SHA check | `pytest tests/test_test_setup.py -v` (light, no torch needed except collection of conftest); `pytest -m gpu --collect-only -q` count rises by the newly marked gpu tests (group_norm autocast, ppocrv6) |
| golden SHA once | `golden()` hashes each npz once per process | `pytest tests/test_golden.py -k "cpu_portable and alexnet"`; a corrupted copy of one npz must still fail |
| timings | `FF_TEST_TIMINGS=<file>`: one JSON line per test phase, workers only | `FF_TEST_TIMINGS=$PWD/t.jsonl pytest tests/test_cards.py -n 2`: no duplicate ids |

To use the timings in the runners (outside this repo): add `-E FF_TEST_TIMINGS=$C/$U.timings.jsonl` to
`review/cpu_tests.sh` and `env["FF_TEST_TIMINGS"]` per unit in `tools/gpu_suite.py` (the other agent's file).

## 7. False failures seen recently

| failure | cause | guard |
|---|---|---|
| `test_mlx_model_in_forked_child` ran without mlx | per-test guard missing then; at this base it has `importorskip`, now also covered by the marker + central skip | `test_tests_that_need_hardware_or_mlx_carry_the_marker` |
| `golden/gem-x-body@1.npz does not match golden.toml` (`test_cpu_portable`, 1208 log) | golden file newer / older than the toml (sha) | slow `test_every_golden_file_matches_its_sha`: one clear failure naming all stale refs instead of 3-5 per ref |
| `test_grid_sample::test_cudnn_reachable_calls_use_the_shared_sampler` (`pose/models/nlf/model.py:67`) | a real policy violation in new code (F.grid_sample not via `_core.sampling`) | none needed; found by the CPU suite |
| GPU parallel suite: 79 of 90 "bad" tests are unit timeouts | count-based chunking, 420 s flat timeout | section 5 proposal |
| CUDA-only tests never run (group_norm autocast, ppocrv6) | no `gpu` mark | marker policy test |

## 8. Contributor / test-user view

Today: `review/cpu_tests.sh --light <worktree> <unit> tests/test_x.py` (outside the repo), `tools/select_tests.py main HEAD`
(select by changed code), `--slow`, `FASTFORKS_GOLDEN_PATH`, `FASTFORKS_WEIGHTS_PATH`, `FASTFORKS_REQUIRE_GOLDENS`, GPU
suite via `tools/gpu_suite.py` with a systemd unit. Missing: one documented entry point. Proposal (`tools/test.py`, needs
only argparse): `test.py fast` = `select_tests.py` + policy / contract / docs files, no weights (seconds to a minute);
`test.py release-cpu` = full CPU `--slow -n 4 --dist loadgroup` with timings and a grouped skip summary
(`-rs` condensed by reason, plus a count of expected skips per environment); `test.py release-gpu` = `gpu_suite.py` with
the right unit settings. `docs/contributing.md` gets the three commands and the marker table of section 3.

## 9. Findings table and ranked improvements

| rank | improvement | evidence | est. saving | risk | effort | status |
|---|---|---|---|---|---|---|
| 1 | GPU suite chunks by estimated seconds, per-test timeout, re-queue timeouts alone | 79 of 90 bad = timeouts | removes false failures; reruns | low | S | done 2027-01-01, by seconds measured per test |
| 2 | Fold fp16-BatchNorm check into `test_gpu` / `test_cpu_portable` loads (R2) | 9 054 s of 25 400 s (36 %) serial GPU; 135 CPU builds | ~ 8 000 s GPU suite, ~ 5-10 min CPU | low-medium (the CPU forced-fp16 path needs a small replacement test) | M | done 2026-12-25: `tests/loaded_checks.py`, called by `test_gpu` on the model it has loaded |
| 3 | `family_smoke`: drop `portable` (or keep `auto` only) where golden covers it (R1) | 5 982 s, 121 of 121 covered | 2 000 - 4 000 s | low-medium (keeps `auto` + 256 px) | S | done 2026-12-25: the same two calls in `test_gpu` (portable and kernels); `auto` is covered by `test_auto_mode` |
| 4 | One ref-blocked GPU module sharing a load for `no_duplicate_weights` / `size_stream` / `kernels_structure` / `fp16_identity` (R3) | 3 764 s + 119-ref loads x 4 | ~ 2 500 s | medium | M | partly done 2026-12-25: `no_duplicate_weights` is part of `test_gpu`; `fp16_identity` shares the load of `test_gpu` since 2027-01-01; `size_stream` needs a load of its own (graphs from the second call) |
| 5 | Timings file in all runners (`FF_TEST_TIMINGS`) and a weekly top-20 report | CPU log has no times | enables everything else | none | S | implemented in tests; runners to wire |
| 6 | Marker consistency: central mlx / mps skip, marker policy test, 140 marks | 0 of 118 mlx/mps tests pass on Linux; CUDA holes found | clearer `-m`, 2 tests rescued for the GPU suite | none | S | implemented |
| 7 | Group xdist modules only when they need a module-scoped fixture / `LOAD_ONCE` | `fp16_batchnorm` 708 of 840 items on gw0, `fp16_identity` 174 on gw0 | up to ~ 20 % CPU wall (4 workers) | medium (hidden module state) | S | needs a measured run |
| 8 | `gpu_serial` marker (declarative timed class), read by `gpu_suite.py` instead of regex + toml | 3 places hold the classification | fewer wrong parallel runs | low | M | proposed (gpu_suite owner) |
| 9 | `tools/test.py fast / release-cpu / release-gpu` + contributor docs | section 8 | contributor time | none | S | proposed |
| 10 | Golden checks: SHA once per process (done), slow all-files SHA test (done), merge 625 `kernels_validated` items | gem-x-body | minutes, clearer failures | none | S | done / R5 proposed |

Recommended order: 5 (wire timings, one CPU + one GPU run with it) -> 1 -> 6 (done) -> 3 -> 2 -> 7 -> 4 -> 8 -> 9.
Items 2, 3, 4, 7 change what runs: do each with an A/B measured run (same refs, same seed) and count tests before / after.

## 10. Needs a measured run (not claimed to work)

Items 2, 3, 4, 7 above; CI `-n 3`; R5 / R6; the `FF_TEST_TIMINGS` writer under xdist (no duplicate ids); the central
`mlx` skip on a Mac with mlx (marked tests must still run there); `pytest -m gpu --collect-only` counts before / after.
