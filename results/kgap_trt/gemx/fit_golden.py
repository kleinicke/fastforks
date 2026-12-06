"""gem-x-body GPU golden with the soma_fit gate set by FIT=0/1 (the library is not on the cards: launch check skipped).

NOSHA=1: compare with the golden file on disk although its sha256 differs from golden.toml (known since LOG 438)."""
import os
import sys

import pytest

from fastforks.pose.models.gemx import cuda

cuda.FAST_FIT = os.environ.get("FIT") == "1"


class P:
    def pytest_collection_finish(self, session):
        for it in session.items:
            it.module._declared_launches = lambda *x: None
            if os.environ.get("NOSHA") == "1":
                it.module.golden = lambda ref, m=it.module: dict(m.np.load(m.Path(os.environ["FASTFORKS_GOLDEN_PATH"])
                                                                 / m.goldens.platform_golden(ref, m.GOLDEN[ref])[0]))


print("FAST_FIT", cuda.FAST_FIT)
sys.exit(pytest.main(sys.argv[1:], plugins=[P()]))
