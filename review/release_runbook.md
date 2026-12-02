# Release runbook (0.3.1) — only on the user's explicit go

Dry run done 2026-12-02: `review/release_prep.sh <scratch worktree> 0.3.1` + `tools/build_dists.py` build the 3 wheels
(fastforks, fastforks_core, fastforks_nc) at 0.3.1.

1. On `dev/v0.3.1-clean` (pushed, clean): `review/release_prep.sh $PWD 0.3.1 <date>`; commit "Release 0.3.1".
2. Final suites on that commit (user's go): `review/cpu_tests.sh <wt> <unit>` (full CPU), then GPU suite under gpulock; fix + rerun only failing tests.
3. Squash-merge into `main` (only when the user asked): CI (`ci.yml`) must be green on `main`.
4. HF uploads of new kernel binaries/weights (`tools/check_urls.py --kernels` must be ok; it was on 2026-12-02).
5. Trigger `publish.yml` (workflow_dispatch) -> trusted publishing of the 3 wheels.
6. `git tag v0.3.1 && git push origin v0.3.1`; GitHub release with the CHANGELOG 0.3.1 section.
