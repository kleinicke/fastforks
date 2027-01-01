"""`tools/gpu_suite.py` and `tools/test_results.py`: when an earlier pass counts, and which tests share a process."""

from __future__ import annotations

import json
import os
from types import SimpleNamespace

import pytest

import gpu_suite
from test_results import Store, Tree

GOLDEN, IDENTITY, OTHER = "tests/test_golden.py", "tests/test_fp16_identity.py", "tests/test_other.py"
CORE = ["src/fastforks/__init__.py", "src/fastforks/_core/__init__.py", "src/fastforks/depth/__init__.py"]
A, B = "src/fastforks/depth/models/a", "src/fastforks/depth/models/b"
LIB = "src/fastforks/kernels/lib"
TEST_A, TEST_B = f"{GOLDEN}::test_gpu[a-s@1-kernels]", f"{GOLDEN}::test_gpu[b-s@1-kernels]"


@pytest.fixture
def repo(tmp_path):
    """Two model families, `a` with a kernel library, and two test files."""
    files = {
        **dict.fromkeys(CORE, ""),
        "src/fastforks/depth/models/__init__.py": "",
        "src/fastforks/kernels/__init__.py": "",
        "src/fastforks/_core/sizes.json": json.dumps({"max": {"a-s@1": 1, "b-s@1": 1}}),
        "src/fastforks/shared/__init__.py": "",
        "src/fastforks/shared/block.py": "",
        f"{LIB}/__init__.py": "",
        f"{LIB}/manifest.toml": "sha = 1",
        GOLDEN: 'TABLE = "validated.json"',
        OTHER: "",
        "tools/golden/validated.json": json.dumps({"builds": {"x": 1}, "records": {"a-s@1": 1, "b-s@1": 1}}),
        "tools/unused.toml": "",
    }
    for folder, name, kernels in ((A, "a", '["lib"]'), (B, "b", "[]")):
        files[f"{folder}/__init__.py"] = ""
        files[f"{folder}/model.py"] = "from fastforks.shared import block\n"
        files[f"{folder}/card.toml"] = f"[modes.kernels]\nkernels = {kernels}\n"
        files[f"{folder}/golden.toml"] = f'[refs."{name}-s@1"]\nsha256 = "0"\n'
    for name, text in files.items():
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).write_text(text)
    return tmp_path


def _modules(*folders: str) -> list[str]:
    own = [f"{d}/{n}.py" for d in folders for n in (("__init__",) if d == LIB else ("__init__", "model"))]
    return [*CORE, GOLDEN, *own]


def _holds_after(repo, test: str, file: str, text: str, *, loaded: list[str] | None = None) -> bool:
    """Whether a pass of `test` still counts once `file` holds `text`; `a` ran before `b` in one process."""
    store, tree = Store(repo / "passed.jsonl", "env"), Tree(repo)
    before = [] if test == TEST_A else _modules(A, LIB)
    store.add(tree, test, tree.used(test, before, loaded or _modules(A, LIB, B)), 1.0)
    assert Store(repo / "passed.jsonl", "env").holds(Tree(repo), test)
    (repo / file).write_text(text)
    return Store(repo / "passed.jsonl", "env").holds(Tree(repo), test)


@pytest.mark.parametrize(
    "file",
    [
        f"{B}/model.py",
        f"{B}/card.toml",
        f"{B}/golden.toml",
        f"{B}/new_table.json",
        "src/fastforks/_core/__init__.py",
        "src/fastforks/shared/block.py",  # not loaded at the time, but imported by the model
        GOLDEN,
    ],
)
def test_a_change_of_what_a_test_uses_ends_its_pass(repo, file):
    assert not _holds_after(repo, TEST_B, file, "x = 2")


@pytest.mark.parametrize(
    "file", [f"{A}/model.py", f"{A}/card.toml", f"{LIB}/manifest.toml", "tools/unused.toml", OTHER]
)
def test_a_change_of_another_model_or_its_kernels_keeps_the_pass(repo, file):
    assert _holds_after(repo, TEST_B, file, "x = 2")


def test_the_kernel_binaries_of_a_model_count(repo):
    assert not _holds_after(repo, TEST_A, f"{LIB}/manifest.toml", "sha = 2")


@pytest.mark.parametrize(("ref", "holds"), [("a-s@1", True), ("b-s@1", False)])
@pytest.mark.parametrize(
    ("file", "table"),
    [("src/fastforks/_core/sizes.json", "max"), ("tools/golden/validated.json", "records")],
)
def test_a_table_counts_with_the_entry_of_the_model(repo, file, table, ref, holds):
    data = json.loads((repo / file).read_text())
    data[table][ref] = 2
    assert _holds_after(repo, TEST_B, file, json.dumps(data)) is holds


def test_a_test_that_starts_processes_uses_all_of_src(repo):
    test = f"{OTHER}::test_x"
    (repo / OTHER).write_text("import subprocess\n")
    assert not _holds_after(repo, test, f"{B}/model.py", "x = 2", loaded=[*CORE, OTHER])


def test_a_failure_or_another_environment_ends_the_pass(repo):
    store, tree = Store(repo / "passed.jsonl", "env"), Tree(repo)
    store.add(tree, TEST_B, set(_modules(B)), 3.0)
    assert not Store(store.path, "other driver").holds(tree, TEST_B)
    store.drop(TEST_B)
    again = Store(store.path, "env")
    assert not again.holds(tree, TEST_B)
    assert again.seconds(TEST_B) == 3.0


def test_only_passes_are_kept_and_none_after_an_edit(repo):
    log = repo / "unit.txt"
    rows = [{"id": t, "before": [], "after": _modules(A, B, LIB)} for t in (TEST_A, TEST_B)]
    log.with_suffix(".files").write_text("".join(json.dumps(r) + "\n" for r in rows))
    log.with_suffix(".sec").write_text("".join(json.dumps({"id": TEST_A, "sec": s}) + "\n" for s in (1.0, 2.0)))
    result = {"log": str(log), "res": {TEST_A: "PASSED", TEST_B: "SKIPPED"}}
    tree, store = Tree(repo), Store(repo / "passed.jsonl", "env")
    state = tree.state()
    os.utime(repo / GOLDEN, ns=(1, 1))
    gpu_suite.keep_passes(result, tree, state, store)
    assert not store.rows
    gpu_suite.keep_passes(result, tree, tree.state(), store)
    assert list(store.rows) == [TEST_A]
    assert store.seconds(TEST_A) == 3.0


def test_the_tests_of_a_model_share_a_process(repo):
    cls = SimpleNamespace(by_model=[GOLDEN, IDENTITY], seconds={GOLDEN: 10, IDENTITY: 20}, est=lambda _: 1.0)
    identity = [t.replace(GOLDEN, IDENTITY).replace("-kernels]", "-depth-kernels]") for t in (TEST_A, TEST_B)]
    other = [f"{OTHER}::test_{i}" for i in range(3)]
    store = Store(repo / "passed.jsonl", "env")
    units = gpu_suite.make_units([*identity, TEST_B, TEST_A, *other], cls, Tree(repo), store, chunk_sec=30)
    assert [u["ids"] for u in units] == [[TEST_A, identity[0]], [TEST_B, identity[1]], other]
    units = gpu_suite.make_units([*identity, TEST_B, TEST_A], cls, Tree(repo), store, chunk_sec=60)
    assert [u["ids"] for u in units] == [[TEST_A, identity[0], TEST_B, identity[1]]]


def test_a_failing_sample_makes_all_kept_passes_run(tmp_path, monkeypatch):
    runs = []

    def run(_a, ids, *_):
        runs.append(ids)
        return {i: "FAILED" if i == "s" and len(runs) == 1 else "PASSED" for i in ids}

    monkeypatch.setattr(gpu_suite, "run_tests", run)
    monkeypatch.setenv("FF_SUITE_TMP", str(tmp_path))
    a = SimpleNamespace(log=tmp_path / "log", commit="c", env="e")
    tree = SimpleNamespace(root=tmp_path)
    assert not gpu_suite.run_suite(a, None, tree, ["new"], ["k", "s"], ["s"])
    assert runs == [["new", "s"], ["k"]]
    assert gpu_suite.run_suite(a, None, tree, ["new"], ["k", "s"], ["k"])
    assert runs[2:] == [["new", "k"]]
    assert "KEPT s" in a.log.read_text()
