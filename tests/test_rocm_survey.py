"""tools/rocm_survey.py without an AMD GPU: what it installs, the device entry it writes and its summary."""

from __future__ import annotations

import subprocess
import tomllib
from pathlib import Path

import pytest

import _devices
import rocm_survey

ROOT = Path(__file__).resolve().parents[1]
DETECTED = """[rx-9070-xt-16gb]
name = "AMD Radeon RX 9070 XT"
backend = "rocm"
match = "AMD Radeon RX 9070 XT"
memory = "16 GB"
details = ""
software = "torch 2.12.0+rocm7.2, hip 7.2"
"""


def test_requirements_leave_the_images_torch_alone():
    got = rocm_survey.requirements(tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8")))
    names = {r.replace(">", "=").replace("[", "=").split("=")[0].strip() for r in got}
    assert not names & {"torch", "torchvision"}
    assert {"numpy", "timm", "transformers", "pytest", "safetensors"} <= names


def test_wsl_gets_a_hidden_entry_of_its_own(monkeypatch, tmp_path):
    slug, table = rocm_survey.device_entry(DETECTED, wsl=True)
    assert slug == "rx-9070-xt-16gb-wsl2"
    registry = tmp_path / "devices.toml"
    registry.write_text(_devices.REGISTRY.read_text(encoding="utf-8") + "\n" + table, encoding="utf-8")
    monkeypatch.setattr(_devices, "REGISTRY", registry)
    dev = next(d for d in _devices.devices() if d.slug == slug)  # passes the registry's own checks
    assert (dev.name, dev.backend, dev.hidden) == ("AMD Radeon RX 9070 XT (WSL2)", "rocm", True)
    assert dev.match == "AMD Radeon RX 9070 XT"


def test_native_linux_keeps_the_detected_entry():
    assert rocm_survey.device_entry(DETECTED, wsl=False) == ("rx-9070-xt-16gb", DETECTED)


def test_wsl_is_read_from_the_kernel_name():
    assert rocm_survey.is_wsl("6.6.87.2-microsoft-standard-WSL2")


def test_summary_counts_only_golden_passes():
    rows = {
        "a": {"status": "ok", "golden": "pass"},
        "b": {"status": "ok", "golden": "fail", "golden_error": "mean 0.4"},
        "c": {"status": "oom", "error": "out of memory"},
        "e": {"status": "ok", "golden": "pass"},  # an older row of a model whose new run failed
    }
    text = rocm_survey.summary(rows, ["a", "b", "c", "d", "e"], ["e"])
    assert text.splitlines()[0] == "1 of 5 models match their golden"
    assert "b: golden fail: mean 0.4" in text
    assert "c: oom: out of memory" in text
    assert "d: not measured" in text
    assert "e: not measured" in text


def test_wsl_turns_expandable_segments_off(monkeypatch):
    monkeypatch.setattr(rocm_survey, "is_wsl", lambda: True)
    assert rocm_survey.wsl_env() == {
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:False",
        "ROCR_DISABLE_WAIT_TIMEOUT": "1",
    }
    monkeypatch.setattr(rocm_survey, "is_wsl", lambda: False)
    assert rocm_survey.wsl_env() == {}


def test_a_crash_under_wsl_names_the_bridge_library(monkeypatch):
    crash = subprocess.CompletedProcess([], -11, stdout="", stderr="")
    monkeypatch.setattr(rocm_survey.subprocess, "run", lambda *_a, **_k: crash)
    monkeypatch.setattr(rocm_survey, "is_wsl", lambda: True)
    with pytest.raises(SystemExit, match=r"librocdxg\.so"):
        rocm_survey._probe()
