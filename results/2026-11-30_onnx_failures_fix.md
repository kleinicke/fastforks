# ONNX/export test failures (cpu1130onnx.log), fix status

Date: 2026-12-01. Branch dev/v0.3.1-clean. Edits pushed by the coordinator as a WIP commit (tests/test_export.py, src/fastforks/shared/tflite.py).
Rerun command: `FASTFORKS_ONNX_TESTS=1 review/cpu_tests.sh --light $PWD onnxfix tests/test_export.py -k 'flowformer-small or mediapipe or onnx_multiview or triposr'` (CPU).
Rerun was still running when stopped (progress `..ss.sssss`, no failures so far); NOT verified to completion.

| Test | Cause | Change | Verified |
|---|---|---|---|
| flowformer-small-chairs compile | deliberate `@torch.compiler.disable` (chunked patch embed, OOM at 1080p), 8 graph breaks: test-spec gap | added to `_GRAPH_BREAKS` with reason | no (rerun incomplete) |
| mediapipe face/hand compile | library: `struct.unpack_from` in `_Table.scalar` called at forward time, dynamo cannot trace | `_Table.prefetch()` reads all scalar fields at `TfliteNet.__init__`; `scalar` is a dict lookup | no |
| mediapipe-face eager RuntimeError (kernel 2x2 > input) | test-spec gap: module() takes crops [B,3,256,256], test fed 96x128 | `_inputs` uses `runner.landmark_size` for one-stage landmarkers | no |
| onnx_multiview pi3, resplat | cards mark `[planned] onnx` (documented, deliberate) | `_ONNX_PLANNED` built from the registry; test skips them, `_onnx_checks_the_export` excludes them | no |
| triposr compile KeyError 'depth' | test-spec gap: module() returns {"triplane"} | depth equality only when "depth" in output | no |

Regression check (git log): none of these is a regression; flowformer disable is from c753fb6a3, TripoSR/mediapipe tests never covered these paths.
Open: all five rows need the rerun above confirmed; hand-landmarker eager input size unchanged (landmark_size applies to both).
