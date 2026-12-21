"""`arrays.preload_torch`: the background `import torch` of an MLX load whose results default to torch tensors.

Each case runs in a fresh process (the thing under test is whether torch is in `sys.modules`).
"""

from __future__ import annotations

import importlib.util
import subprocess
import sys
import textwrap

import pytest

HAS_TORCH = importlib.util.find_spec("torch") is not None
HEAD = "import sys, threading\nfrom fastforks._core import arrays\n"


def run(code: str, **env: str) -> str:
    import os  # noqa: PLC0415

    r = subprocess.run(
        [sys.executable, "-c", HEAD + textwrap.dedent(code)],
        capture_output=True,
        text=True,
        check=False,
        env={**os.environ, "FASTFORKS_OUTPUTS": "", **env},
    )
    assert r.returncode == 0, r.stderr
    return r.stdout.strip()


def test_import_fastforks_does_not_import_torch():
    assert run("import fastforks\nprint('torch' in sys.modules)") == "False"


def test_numpy_outputs_start_no_thread():
    out = run(
        """
        arrays.preload_torch()
        print([t.name for t in threading.enumerate()], 'torch' in sys.modules)
        """,
        FASTFORKS_OUTPUTS="numpy",
    )
    assert out == "['MainThread'] False"
    assert run("arrays.set_outputs('numpy')\narrays.preload_torch()\nprint(threading.active_count())") == "1"


def test_bad_outputs_env_is_left_to_the_call():
    assert run("arrays.preload_torch()\nprint(threading.active_count())", FASTFORKS_OUTPUTS="bogus") == "1"


def test_not_installed_starts_nothing():
    out = run(
        """
        import importlib.util
        real = importlib.util.find_spec
        importlib.util.find_spec = lambda name, *a: None if name == "torch" else real(name, *a)
        arrays.preload_torch()
        print(threading.active_count(), 'torch' in sys.modules)
        """
    )
    assert out == "1 False"


def test_failing_import_is_swallowed_and_reported_by_the_real_import():
    pytest.importorskip("torch")
    out = run(
        """
        import importlib.abc
        class Block(importlib.abc.MetaPathFinder):
            def find_spec(self, name, path=None, target=None):
                if name == "torch" and sys._getframe(2).f_code.co_filename != "<frozen importlib.util>":
                    raise ImportError("blocked")
        sys.meta_path.insert(0, Block())
        arrays.preload_torch()
        t = [t for t in threading.enumerate() if t.name == "fastforks-torch-import"]
        for x in t:
            x.join()
        try:
            import numpy as np
            arrays.to_torch(np.zeros(2))
        except ImportError as e:
            print("raised", e)
        """
    )
    assert out == "raised blocked"


@pytest.mark.skipif(not HAS_TORCH, reason="torch is not installed")
def test_daemon_thread_and_racing_main_import():
    out = run(
        """
        import numpy as np
        arrays.preload_torch()
        (t,) = [t for t in threading.enumerate() if t.name == "fastforks-torch-import"]
        print(t.daemon)
        x = arrays.to_torch(np.arange(3.0))  # the main thread imports torch while the thread may still be at it
        t.join()
        print(type(x).__name__, x.tolist(), 'torch' in sys.modules)
        arrays.preload_torch()  # loaded now: no second thread
        print(threading.active_count())
        """
    )
    assert out.splitlines() == ["True", "Tensor [0.0, 1.0, 2.0] True", "1"]
