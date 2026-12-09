"""Golden error rows (mean, p99 per output, every call) of Grounding DINO refs in both modes, for the current model.py.

usage: errs.py <variant label> <ref>...  (GPU: run under gpulock)"""

import json
import sys

sys.path[:0] = ["tests", "tools"]
import test_golden as T  # noqa: E402

for ref in sys.argv[2:]:
    want = T.golden(ref)
    for mode in ("kernels", "portable"):
        calls, _ = T.run_or_skip(
            ref, mode=mode, device="cuda", opts=T.options(ref, want), want=want, built=T.gpu_built(ref, mode)
        )
        w = T.outputs(ref, want)
        rows = [T.gpu_errors(ref, mode, w, g)["rows"] for g in calls]
        print(json.dumps({"variant": sys.argv[1], "ref": ref, "mode": mode, "rows": rows}), flush=True)
