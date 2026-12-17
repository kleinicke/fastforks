"""Run the rtmw GPU goldens (kernels) with `FUSED_PRECISE` set: golden_var.py 0|1 REF..."""
import sys
import pytest
from fastforks.pose.models.rtmpose import model as rm

rm.FUSED_PRECISE = sys.argv[1] == "1"
ids = [f"tests/test_golden.py::test_gpu[{r}@1-kernels]" for r in sys.argv[2:]]
sys.exit(pytest.main([*ids, "-m", "gpu", "--slow", "-p", "no:cacheprovider", "-v"]))
