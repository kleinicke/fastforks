"""tools/rocm_check.py without a GPU: which models it takes, its room on the disk, its worker and its summary."""

from __future__ import annotations

import argparse
import sys
import threading

import pytest

import rocm_check
from rocm_check import Job, Room


def test_jobs_take_every_model_with_kernels_but_no_gated_weights():
    got = rocm_check.jobs([])
    names = [j.name for j in got]
    assert len(names) > 600
    assert len(names) == len(set(names))
    assert {"resnet18.tv_in1k", "raft-small"} <= set(names)
    assert not {"dinov3-vits16", "sam3", "rmbg-2.0"} & set(names)  # their licence has to be accepted first
    assert [j.gb for j in got] == sorted(j.gb for j in got)


def test_jobs_take_a_gated_model_by_name():
    assert [j.name for j in rocm_check.jobs(["dinov3-vits16"])] == ["dinov3-vits16"]


def test_cover_loads_every_library_with_few_models():
    from fastforks._core import registry  # noqa: PLC0415

    def libs(jobs):
        return {lib for j in jobs for lib in registry.resolve_any(j.ref)[0].cuda_kernel_libs((11, 0))}

    every = rocm_check.jobs([])
    few = rocm_check.cover(every)
    assert libs(few) == libs(every)
    assert len(few) < 80
    assert [j.gb for j in few] == sorted(j.gb for j in few)
    assert all(libs(few) != libs([j for j in few if j is not job]) for job in few)  # none too many


def test_jobs_of_an_unknown_model():
    with pytest.raises(SystemExit, match="no golden of nonsense"):
        rocm_check.jobs(["nonsense"])


def test_room_lets_a_model_above_the_limit_run_alone():
    room, taken = Room(10.0), threading.Event()
    room.take(25.0)

    def second():
        room.take(4.0)
        taken.set()

    threading.Thread(target=second, daemon=True).start()
    assert not taken.wait(0.05)
    room.give(25.0)
    assert taken.wait(5)
    assert room.held == pytest.approx(4.0)


def test_summary_says_what_portable_did():
    rows = [
        {"ref": "a@1", "mode": "kernels", "ok": False, "error": "not downloaded: timeout"},
        {"ref": "a@1", "mode": "kernels", "ok": True},  # the second run replaces the first
        {"ref": "b@1", "mode": "kernels", "ok": False, "error": "mean 0.4"},
        {"ref": "b@1", "mode": "portable", "ok": True},
        {"ref": "c@1", "mode": "kernels", "ok": False, "error": "mean 0.5"},
        {"ref": "c@1", "mode": "portable", "ok": False, "error": "mean 0.5"},
    ]
    lines = rocm_check.summary(rows).splitlines()
    assert lines[0] == "1 of 3 models match their golden with kernels"
    assert lines[1:] == ["  b@1: mean 0.4 (portable: right)", "  c@1: mean 0.5 (portable: misses too)"]


FAKE = """
import json, os, sys
for line in sys.stdin:
    ref, mode = line.split()
    if ref == "crash@1":
        os._exit(7)
    ok = ref != "bad@1" or mode == "portable"
    print(json.dumps({"ref": ref, "mode": mode, "ok": ok, "error": "x", "lost": False}), flush=True)
"""


def test_run_repeats_a_miss_in_portable_and_stops_after_crashes(monkeypatch, tmp_path, capsys):
    fake = tmp_path / "worker.py"
    fake.write_text(FAKE, encoding="utf-8")
    monkeypatch.setattr(rocm_check, "__file__", str(fake))
    monkeypatch.setattr(rocm_check, "fetch", lambda job, *_: "not downloaded: gone" if job.name == "gone" else "")
    monkeypatch.setattr(rocm_check, "LOADERS", 1)  # keeps the order
    todo = [Job(n, f"{n}@1", {f"{i:064x}": 0.1}) for i, n in enumerate(["good", "bad", "gone", "crash", "later"])]
    blob = tmp_path / "work" / "cache" / "fastforks" / "blobs" / "sha256" / "00" / f"{0:064x}"
    blob.parent.mkdir(parents=True)
    blob.write_bytes(b"weights")
    a = argparse.Namespace(work=tmp_path / "work", disk=1.0, crashes=1)
    assert rocm_check.run(todo, a) == 1
    text = capsys.readouterr().out
    assert "stopped after 1 hangs or crashes" in text
    assert "1 of 4 models match" in text  # `later` never ran
    assert "bad@1: x (portable: right)" in text
    assert "ended with 7" in text
    assert not blob.exists()  # no other model needs it
    a.crashes = 2
    rocm_check.run(todo, a)  # goes on: `gone` and `later`; `crash` is not tried again
    assert "[2/2] ok   later@1 kernels" in capsys.readouterr().out


def test_the_list_needs_no_gpu(monkeypatch, capsys, tmp_path):
    monkeypatch.setattr(sys, "argv", ["rocm_check.py", "raft-small", "--list", "--work", str(tmp_path)])
    assert rocm_check.main() == 0
    assert capsys.readouterr().out.startswith("1 models, ")
