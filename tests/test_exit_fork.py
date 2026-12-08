"""Process edges: a first load / file work inside an `atexit` handler, and MLX in a `fork()`ed child."""

from __future__ import annotations

import os
import subprocess
import sys
import textwrap

import pytest


def _run(source: str, *args: str) -> str:
    done = subprocess.run(
        [sys.executable, "-c", textwrap.dedent(source), *args], capture_output=True, text=True, timeout=120, check=False
    )
    assert done.returncode == 0, done.stderr
    assert "Traceback" not in done.stderr, done.stderr
    return done.stdout


def test_atexit_files_and_load(tmp_path):
    out = _run(
        """
        import atexit, sys
        from pathlib import Path
        import numpy as np
        from PIL import Image
        import fastforks

        d = Path(sys.argv[1])
        img = np.arange(120 * 160 * 3, dtype=np.uint32).reshape(120, 160, 3).astype(np.uint8)
        Image.fromarray(img).save(d / "a.png")

        def late():
            from fastforks._core.image import _decoded
            from fastforks._core.io import write_tiff

            got = list(fastforks.read_images([d / "a.png"] * 3))  # the first use of the decode threads
            assert len(got) == 3 and all(np.array_equal(g, img) for g in got)
            assert len(_decoded([d / "a.png", d / "a.png"])) == 2
            a = np.arange(600 * 40, dtype=np.float32).reshape(600, 40)
            write_tiff(d / "a.tif", a)
            assert np.array_equal(np.asarray(Image.open(d / "a.tif")), a)
            try:
                fastforks.load("no-such-model")
            except fastforks.FastforksError as e:
                print(type(e).__name__)
            print("done")

        atexit.register(late)
        """,
        str(tmp_path),
    )
    assert out.split()[-1] == "done"
    assert len(out.split()) == 2, out  # the load reached the registry's own error


@pytest.mark.skipif(not hasattr(os, "fork"), reason="no fork()")
@pytest.mark.parametrize("had_mlx", [True, False])
def test_fork_refuses_mlx(had_mlx):
    out = _run(
        """
        import os, sys, types
        import fastforks
        from fastforks._core import forked

        sys.modules.pop("mlx.core", None)
        if sys.argv[1] == "True":
            sys.modules["mlx.core"] = types.ModuleType("mlx.core")  # the hook only looks for the import
        pid = os.fork()
        if pid == 0:
            try:
                forked.check_mlx("some-model@1")
                print("runs", flush=True)
            except fastforks.BackendUnavailableError as e:
                print("refused" if "spawn" in str(e) else str(e), flush=True)
            os._exit(0)
        assert os.waitpid(pid, 0)[1] == 0
        forked.check_mlx("some-model@1")  # the parent is never affected
        """,
        str(had_mlx),
    )
    assert out.split() == ["refused" if had_mlx else "runs"]


@pytest.mark.model
@pytest.mark.mlx
@pytest.mark.slow
def test_mlx_model_in_forked_child():
    pytest.importorskip("mlx.core")  # a real Apple GPU run: skipped where the mlx extra is not installed
    out = _run(
        """
        import os
        import numpy as np
        import fastforks

        fastforks.set_outputs("numpy")
        img = np.zeros((224, 224, 3), np.uint8)
        m = fastforks.load("yolox-tiny", device="mlx")
        m(img)
        pid = os.fork()
        if pid == 0:
            for call in (lambda: m(img), lambda: fastforks.load("yolox-tiny", device="mlx")):
                try:
                    call()
                    print("ran", flush=True)
                except fastforks.BackendUnavailableError:
                    print("refused", flush=True)
            os._exit(0)
        assert os.waitpid(pid, 0)[1] == 0
        m(img)
        print("parent")
        """
    )
    assert out.split() == ["refused", "refused", "parent"]
