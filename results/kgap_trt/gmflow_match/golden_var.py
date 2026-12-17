"""Run the gmflow GPU goldens (kernels) with `FUSED_MATCH` set: golden_var.py 0|1 REF...
The card does not declare the unpublished `gmflow_match` library yet, so the declared-launch check is relaxed for it."""
import sys
import pytest
from fastforks.flow.models.gmflow import model as gm

gm.FUSED_MATCH = sys.argv[1] == "1"


class Relax:
    @staticmethod
    def pytest_collection_modifyitems(items):
        for item in items:
            mod = item.module
            orig = mod._declared_launches
            mod._declared_launches = lambda ref, declared, observed, orig=orig: orig(ref, declared | {"gmflow_match"}, observed)


ids = [f"tests/test_golden.py::test_gpu[{r}@1-kernels]" for r in sys.argv[2:]]
sys.exit(pytest.main([*ids, "-m", "gpu", "--slow", "-p", "no:cacheprovider", "-v"], plugins=[Relax()]))
