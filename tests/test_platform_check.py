"""`tools/platform_check.py`: what a release has to test on a platform, from a small repository with one result each."""

from __future__ import annotations

import itertools
import json
import os
import subprocess

import pytest

import platform_check
from platform_check import History, Plan

A, B = "src/fastforks/depth/models/a", "src/fastforks/depth/models/b"
LIB, SHARED = "src/fastforks/kernels/lib", "src/fastforks/shared/block.py"
CLOCK = itertools.count()
CARD = """
[modes.kernels]
kernels = ["lib"]
[[variants]]
id = "{0}"
revision = 1
weights = [{{ size = 1000 }}]
"""


def _write(repo, file: str, text: str) -> None:
    (repo / file).parent.mkdir(parents=True, exist_ok=True)
    (repo / file).write_text(text)


def _git(repo, *args: str) -> str:
    who = ["-c", "user.name=t", "-c", "user.email=t@example.com", "-c", "commit.gpgsign=false"]
    git = ["git", *who, *args]
    env = os.environ | {"GIT_COMMITTER_DATE": f"{1_800_000_000 + next(CLOCK)} +0000"}  # no two commits at one time
    return subprocess.run(git, cwd=repo, env=env, check=True, capture_output=True, text=True).stdout.strip()


def _manifest(repo, build: str) -> None:
    _write(repo, f"{LIB}/manifest.hip.toml", f'build_id = "{build}"\nsources_sha256 = "{_sources(repo)}"\n')


def _sources(repo) -> str:
    return platform_check.sources(repo / LIB)


@pytest.fixture
def repo(tmp_path):
    """Families `a` and `b` with one kernel library; both passed on AMD at the first commit."""
    for name in ("fastforks", "fastforks/_core", "fastforks/depth", "fastforks/depth/models", "fastforks/kernels"):
        _write(tmp_path, f"src/{name}/__init__.py", "")
    _write(tmp_path, "src/fastforks/shared/__init__.py", "")
    _write(tmp_path, SHARED, "x = 1\n")
    _write(tmp_path, f"{LIB}/__init__.py", "x = 1\n")
    _write(tmp_path, f"{LIB}/lib.cu", "1")
    _write(tmp_path, f"{LIB}/build.toml", 'sources = ["lib.cu"]\n')
    _manifest(tmp_path, "one")
    for folder, ref in ((A, "a-s"), (B, "b-s")):
        _write(tmp_path, f"{folder}/__init__.py", "")
        _write(tmp_path, f"{folder}/model.py", "from fastforks.shared import block\n")
        _write(tmp_path, f"{folder}/card.toml", CARD.format(ref))
        _write(tmp_path, f"{folder}/golden.toml", f'[refs."{ref}@1"]\n')
    _git(tmp_path, "init", "-q")
    _git(tmp_path, "add", ".")
    _git(tmp_path, "commit", "-qm", "1")
    _results(tmp_path, {"a-s@1": {}, "b-s@1": {}})
    return tmp_path


def _results(repo, rows: dict[str, dict]) -> None:
    base = {"commit": _git(repo, "rev-parse", "HEAD"), "kernels": ["lib@one:gfx1201"]}
    text = "".join(json.dumps({"ref": ref, **base, **row}) + "\n" for ref, row in rows.items())
    _write(repo, "docs/data/checks/amd.jsonl", text)


def _plan(repo) -> Plan:
    return Plan(History(repo), "amd")


def test_nothing_changed_nothing_to_test(repo):
    plan = _plan(repo)
    assert (plan.must, plan.should, plan.known, plan.older, plan.models) == ({}, {}, {}, [], [])


@pytest.mark.parametrize("file", [SHARED, f"{A}/model.py", f"{LIB}/__init__.py"])
@pytest.mark.parametrize(("line", "must"), [("y = 2\n", False), ("y = is_amd(device)\n", True)])
def test_a_change_is_a_duty_only_in_lines_for_the_platform(repo, file, line, must):
    with (repo / file).open("a") as f:
        f.write(line)
    plan = _plan(repo)
    assert plan.models == (["a-s@1"] if must else [])
    assert plan.more == ([] if must else ["a-s@1"])


def test_a_new_build_has_to_be_tested_once(repo):
    _write(repo, f"{LIB}/lib.cu", "2")
    _manifest(repo, "two")
    plan = _plan(repo)
    assert list(plan.must) == ["kernel build lib@two never passed"]
    assert plan.models == ["a-s@1"]  # one model is enough
    _results(repo, {"a-s@1": {"kernels": ["lib@two:gfx1201"]}, "b-s@1": {}})
    assert not _plan(repo).models


def test_an_older_build_ships_untested_until_its_python_side_changes(repo):
    _write(repo, f"{LIB}/lib.cu", "2")
    plan = _plan(repo)
    assert plan.models == []
    assert plan.older == ["lib@one"]
    _write(repo, f"{LIB}/__init__.py", "x = 2\n")
    assert _plan(repo).models == ["a-s@1"]


def test_a_family_without_a_pass(repo):
    _results(repo, {"a-s@1": {}})
    plan = _plan(repo)
    assert list(plan.must) == ["b never passed"]
    assert plan.models == ["b-s@1"]
    _results(repo, {"a-s@1": {}, "b-s@1": {"miss": "too large"}})
    plan = _plan(repo)
    assert list(plan.known) == ["b never passed"]
    assert plan.models == []


def test_add_keeps_the_passes_of_a_log(repo):
    rows = [
        {"ref": r, "mode": "kernels", "ok": r == "a-s@1", "commit": "c", "kernels": ["lib@one:x"]}
        for r in ("a-s@1", "b-s@1")
    ]
    _write(repo, "rows.jsonl", "".join(json.dumps(r) + "\n" for r in rows))
    platform_check.add(History(repo), "amd", repo / "rows.jsonl")
    last = (repo / "docs/data/checks/amd.jsonl").read_text().splitlines()
    assert len(last) == 3
    assert json.loads(last[-1]) == {"ref": "a-s@1", "commit": "c", "kernels": ["lib@one:x"]}
    _write(
        repo,
        "pytest.log",
        "tests/test_golden.py::test_mps[b-s@1-float16] PASSED [ 50%]\n"
        "tests/test_golden.py::test_mps[a-s@1] FAILED [100%]\n",
    )
    platform_check.add(History(repo), "mac", repo / "pytest.log")
    assert [json.loads(x)["ref"] for x in (repo / "docs/data/checks/mac.jsonl").read_text().splitlines()] == ["b-s@1"]


def test_a_mac_runs_code_of_its_own(repo):
    _write(repo, f"{A}/mlx_net.py", "x = 1\n")
    _write(repo, f"{A}/card.toml", CARD.format("a-s") + '[modes.portable]\nmlx_dtypes = ["float32"]\n')
    _git(repo, "add", ".")
    _git(repo, "commit", "-qm", "2")
    _write(repo, "docs/data/checks/mac.jsonl", json.dumps({"ref": "a-s@1", "commit": "HEAD", "kernels": []}) + "\n")
    assert Plan(History(repo), "mac").models == []  # `b` declares nothing for a Mac
    _write(repo, f"{A}/mlx_net.py", "x = 2\n")
    assert Plan(History(repo), "mac").models == ["a-s@1"]
    assert _plan(repo).models == []


def test_a_shared_file_goes_to_the_family_it_is_named_after_or_that_imports_it(repo):
    _write(repo, "src/fastforks/shared/net.py", "def b_s():\n    from fastforks.shared import mlx_b, deep\n")
    for name in ("mlx_b", "deep"):
        _write(repo, f"src/fastforks/shared/{name}.py", "x = 1\n")
    _write(repo, f"{A}/model.py", "from fastforks.shared import net\n")
    _write(repo, f"{B}/model.py", "from fastforks.shared import net, deep\n")
    history = History(repo)
    assert history.nearest("src/fastforks/shared/net.py", {"a", "b"}) == {"a", "b"}
    assert history.nearest("src/fastforks/shared/deep.py", {"a", "b"}) == {"b"}
    (repo / B).rename(repo / "src/fastforks/depth/models/bnet")
    assert History(repo).nearest("src/fastforks/shared/mlx_bnet.py", {"a", "bnet"}) == {"bnet"}


def test_functions_beside_the_models_need_their_unit_tests(repo):
    pose, test = "src/fastforks/depth/pose.py", "tests/test_pose.py"
    _write(repo, pose, "x = 1\n")
    _write(repo, "src/fastforks/depth/__init__.py", "from fastforks.depth import pose\n")
    _write(repo, test, "from fastforks.depth import pose\n")
    _git(repo, "add", ".")
    _git(repo, "commit", "-qm", "2")
    _git(repo, "tag", "v1")
    _results(repo, {"a-s@1": {}, "b-s@1": {}})
    _write(repo, pose, "x = is_amd(device)\n")
    _git(repo, "commit", "-qam", "3")
    plan = _plan(repo)
    assert (plan.models, plan.tests) == ([], {pose: [test]})
    _write(repo, "pytest.log", f"{test}::test_x PASSED [ 50%]\n{test}::test_y[a 1] PASSED [100%]\n")
    platform_check.add(History(repo), "amd", repo / "pytest.log")
    assert not _plan(repo).tests


def test_a_miss_after_the_change_is_known(repo):
    with (repo / A / "model.py").open("a") as f:
        f.write("y = is_amd(device)\n")
    _git(repo, "commit", "-qam", "2")
    assert _plan(repo).models == ["a-s@1"]
    row = {"ref": "a-s@1", "commit": "HEAD", "kernels": [], "miss": "too slow"}
    with (repo / "docs/data/checks/amd.jsonl").open("a") as f:
        f.write(json.dumps(row) + "\n")
    plan = _plan(repo)
    assert (plan.models, list(plan.known)) == ([], ["a-s@1 missed on its last run"])
