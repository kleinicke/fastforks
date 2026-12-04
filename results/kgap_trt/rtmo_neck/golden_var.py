"""Run the rtmo GPU goldens (kernels) with the neck/head switches set: golden_var.py NECK HEAD REF..."""
import sys
import pytest
from fastforks.pose.models.rtmo import model as rtmo

rtmo.NECK_KERNELS, rtmo.HEAD_KERNELS = sys.argv[1] == "1", sys.argv[2] == "1"
ids = [f"tests/test_golden.py::test_gpu[{r}@1-kernels]" for r in sys.argv[3:]]
sys.exit(pytest.main([*ids, "-m", "gpu", "--slow", "-p", "no:cacheprovider", "-v"]))
