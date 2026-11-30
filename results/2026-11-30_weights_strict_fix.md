# weights=PATH strictness test: 6 failing refs (2026-11-30)

Cause: test-side, not a loader bug. edgetam and vjepa2 do load strictly (`load_strict`), but the test perturbed the
largest tensor, which belongs to the unused video predictor / vjepa2 predictor (dropped by the loader), so nothing
changed. mediapipe `.task` (tflite graphs), pplcnet-doc-ori and ppocrv6 (Paddle program; `paddle_params.read` checks
every shape and trailing bytes) have no state dict to perturb (like ppocrv5). vjepa2 `add`: `_fuse` reads by name
(converter, like vitpose).
Fix: `tests/test_weights_arg.py` (`_USED`, `_NOT_FLAGGED`, `_UNPERTURBABLE`).
Command: `review/cpu_tests.sh --light $PWD wsf1 tests/test_weights_arg.py --slow -k 'test_every_family_loads_user_weights_strictly and (edgetam or mediapipe or pplcnet or ppocrv6 or vjepa2 or ppocrv5 or vitpose or sam2)'`
Result: 10 passed, 17 skipped (CPU, no GPU), 2026-11-30.
