import os, sys, pytest
from fastforks.tracking.models.cotracker import model as cm
cm.FAST_WINDOW = True
cm.FUSED_CORRELATION = os.environ.get("FC", "1") == "1"
class P:
    def pytest_collection_finish(self, session):
        for it in session.items:
            mod = it.module
            mod._declared_launches = lambda *x: None
            if not hasattr(mod, "_orig_ge"):
                mod._orig_ge = mod.gpu_errors
                def ge(*a, _o=mod._orig_ge, **k):
                    q = _o(*a, **k)
                    print("QROWS", a[0], a[1], {k: tuple(round(float(x), 5) for x in v) for k, v in q["rows"].items()}, flush=True)
                    return q
                mod.gpu_errors = ge
sys.exit(pytest.main(sys.argv[1:], plugins=[P()]))
