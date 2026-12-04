"""rtmo GPU goldens (kernels) with HEAD_LAYOUT set: golden_var.py LAYOUT -k EXPR"""
import sys
import pytest
from fastforks.pose.models.rtmo import model as rm

rm.HEAD_LAYOUT = int(sys.argv[1])
sys.exit(pytest.main(["tests/test_golden.py::test_gpu", "-k", sys.argv[2], "-m", "gpu", "--slow", "-p", "no:cacheprovider", "-v"]))
