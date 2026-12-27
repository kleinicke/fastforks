"""Rules for the test suite itself (static, no torch): a test that needs special hardware or an optional stack is
*marked* for it, so `-m`, the central skips in `conftest.py` and the GPU suite (`tools/gpu_suite.py`, `-m gpu`) all see
it. A guard that exists only inside the test body hides the test from every selection (a CUDA-only test without
`@pytest.mark.gpu` is never run by the GPU suite, and counted as a CPU skip forever)."""

from __future__ import annotations

import ast
import re
import tomllib
from pathlib import Path

import pytest

TESTS = Path(__file__).resolve().parent
ROOT = TESTS.parent

# what a skip guard looks like in source (ast.unparse text of the condition)
_GUARDS = {"gpu": re.compile(r"not \S*cuda\.is_available\(\)"), "mps": re.compile(r"not \S*mps\.is_available\(\)")}

# (file, test) -> reason: guarded in the body on purpose, the marker would hide a CPU check.
ALLOWED: dict[tuple[str, str], str] = {}


def _marks(nodes: list[ast.expr]) -> set[str]:
    return {
        n.attr
        for node in nodes
        for n in ast.walk(node)
        if isinstance(n, ast.Attribute) and isinstance(n.value, ast.Attribute) and n.value.attr == "mark"
    }


def _module_marks(tree: ast.Module) -> set[str]:
    out: set[str] = set()
    for n in tree.body:
        if isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "pytestmark" for t in n.targets):
            out |= _marks([n.value])
    return out


def _tests(tree: ast.Module):
    """`(function, inherited marks)` of every test function / method."""
    base = _module_marks(tree)

    def walk(body, inherited):
        for n in body:
            if isinstance(n, ast.ClassDef):
                yield from walk(n.body, inherited | _marks(n.decorator_list))
            elif isinstance(n, ast.FunctionDef) and n.name.startswith("test"):
                yield n, inherited | _marks(n.decorator_list)

    yield from walk(tree.body, base)


def _needs(fn: ast.FunctionDef, module: ast.Module) -> set[str]:
    """Markers a test needs, read from its skip guards: `skipif(not <probe>)` (on the test, a `pytest.param` or the
    module), `if not <probe>: pytest.skip(...)`, `pytest.importorskip("mlx...")`."""
    need: set[str] = set()

    def probe(cond: ast.expr) -> None:
        text = ast.unparse(cond)
        need.update(mark for mark, guard in _GUARDS.items() if guard.search(text))

    marks = [n.value for n in module.body if isinstance(n, ast.Assign) and ast.unparse(n.targets[0]) == "pytestmark"]
    for n in (n for d in (*marks, *fn.decorator_list) for n in ast.walk(d)):
        if isinstance(n, ast.Call) and ast.unparse(n.func) == "pytest.mark.skipif" and n.args:
            probe(n.args[0])
    for n in ast.walk(fn):
        if isinstance(n, ast.If) and n.body and ast.unparse(n.body[0]).startswith("pytest.skip("):
            probe(n.test)
        if isinstance(n, ast.Call) and ast.unparse(n.func) == "pytest.importorskip" and n.args:
            arg = n.args[0]
            if isinstance(arg, ast.Constant) and str(arg.value).split(".")[0] == "mlx":
                need.add("mlx")
    return need


def _violations() -> list[str]:
    bad = []
    for path in sorted(TESTS.glob("test_*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for fn, marks in _tests(tree):
            if (path.name, fn.name) in ALLOWED:
                continue
            bad += [
                f"{path.name}::{fn.name} skips without {m} in its body but is not marked `{m}`"
                for m in sorted(_needs(fn, tree) - marks)
            ]
    return bad


def test_tests_that_need_hardware_or_mlx_carry_the_marker():
    """`@pytest.mark.gpu` / `mps` / `mlx` on every test that skips without CUDA / MPS / the mlx package. The marks drive
    `-m` selection, the GPU suite and the central skips in `conftest.py`."""
    bad = _violations()
    assert not bad, "mark these tests (or list them in ALLOWED with the reason):\n" + "\n".join(bad)


def test_the_guard_scan_finds_a_missing_marker():
    src = (
        "import pytest, torch\n"
        "def test_a():\n    if not torch.cuda.is_available():\n        pytest.skip('x')\n"
        "@pytest.mark.gpu\ndef test_b():\n    if not torch.cuda.is_available():\n        pytest.skip('x')\n"
        "def test_c():\n    pytest.importorskip('mlx.core')\n"
    )
    tree = ast.parse(src)
    found = {fn.name: _needs(fn, tree) - marks for fn, marks in _tests(tree)}
    assert found == {"test_a": {"gpu"}, "test_b": set(), "test_c": {"mlx"}}
    tree = ast.parse("pytestmark = pytest.mark.skipif(not torch.cuda.is_available())\ndef test_d(): pass\n")
    assert _needs(tree.body[1], tree) == {"gpu"}


def test_gpu_suite_classes_name_existing_gpu_files():
    """`tools/gpu_suite_classes.toml`: every file exists, none is in both lists, parallel-ok files have a gpu test."""
    cfg = tomllib.loads((ROOT / "tools" / "gpu_suite_classes.toml").read_text(encoding="utf-8"))
    serial, parallel = cfg.get("serial_files", []), cfg.get("parallel_ok_files", [])
    named = [*serial, *parallel, *cfg.get("correctness_files", [])]
    missing = [f for f in named if not (ROOT / f).is_file()]
    assert not missing, f"stale entries in gpu_suite_classes.toml: {missing}"
    assert not set(serial) & set(parallel), f"both serial and parallel-ok: {sorted(set(serial) & set(parallel))}"
    for f in parallel:
        tree = ast.parse((ROOT / f).read_text(encoding="utf-8"))
        assert any("gpu" in marks for _fn, marks in _tests(tree)), f"{f}: parallel-ok but has no gpu-marked test"
    assert len(serial) == len(set(serial)), "duplicate serial_files entries"


@pytest.mark.slow
def test_every_golden_file_matches_its_sha(monkeypatch):
    """The golden files of `FASTFORKS_GOLDEN_PATH` against `golden.toml`, in one test (a stale file otherwise fails
    every test of its ref one by one, three to five times). Skipped where the goldens are not available."""
    import hashlib  # noqa: PLC0415
    import os  # noqa: PLC0415

    root = os.environ.get("FASTFORKS_GOLDEN_PATH")
    if not root:
        pytest.skip("FASTFORKS_GOLDEN_PATH not set")
    import test_golden  # noqa: PLC0415

    bad, absent = [], 0
    for ref, entry in sorted(test_golden.GOLDEN.items()):
        name, _, sha = test_golden.goldens.platform_golden(ref, entry)
        path = Path(root) / name
        if not path.is_file():
            absent += 1
            continue
        h = hashlib.sha256()
        with path.open("rb") as f:
            for chunk in iter(lambda: f.read(1 << 22), b""):
                h.update(chunk)
        if h.hexdigest() != sha:
            bad.append(f"{ref}: {name} is not the golden.toml version")
    assert not bad, "\n".join(bad)
    if absent == len(test_golden.GOLDEN):
        pytest.skip("no golden file found under FASTFORKS_GOLDEN_PATH")
