"""Process edges: a first load / file work inside an `atexit` handler."""

from __future__ import annotations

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
