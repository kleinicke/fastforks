"""sam3 kernels golden errors (mean / p99 per output against the GPU bounds) of the src on PYTHONPATH, as
tests/test_golden.py::test_gpu computes them.  usage: golden_err.py TAG [REF ...]  (FASTFORKS_GOLDEN_PATH set)
`FLASH32=1` (env): the card as if it listed the unpublished `flash32` (as ab.py)."""
import json
import os
import sys
import warnings

sys.path[:0] = ["tests", "tools"]
warnings.filterwarnings("ignore")
import test_golden as tg  # noqa: E402

from fastforks._core import kernels  # noqa: E402

if os.environ.get("FLASH32") == "1":
    from fastforks._core.cards import ModelCard  # noqa: E402
    _libs = ModelCard.kernel_libs_on
    ModelCard.kernel_libs_on = lambda self, device: (*_libs(self, device), "flash32")

for ref in sys.argv[2:] or ["sam3@1"]:
    want = tg.golden(ref)
    kernels.reset_fallbacks()
    calls, backend = tg.run_or_skip(ref, mode="kernels", device="cuda", opts=tg.options(ref, want), want=want,
                                    built=tg.gpu_built(ref, "kernels"))
    w = tg.outputs(ref, want)
    for i, got in enumerate(calls):
        q = tg.gpu_errors(ref, "kernels", w, got)
        rows = {k: [round(float(x), 4) for x in v] for k, v in q["rows"].items()}
        print(json.dumps({"tag": sys.argv[1], "ref": ref, "call": i + 1, "rows": rows}), flush=True)
