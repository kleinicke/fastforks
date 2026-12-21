"""rtmpose-family GPU goldens (kernels) with PAD_HEAD / FUSED_PRECISE set: golden_var.py PAD(0|1) FUSED(0|1) -k EXPR"""
import sys
import pytest
from fastforks.pose.models.rtmpose import model as rm

rm.PAD_HEAD, rm.FUSED_PRECISE = sys.argv[1] == "1", sys.argv[2] == "1"
sys.exit(pytest.main(["tests/test_golden.py::test_gpu", "-k", sys.argv[3], "-m", "gpu", "--slow", "-p", "no:cacheprovider", "-v"]))
