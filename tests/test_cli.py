import argparse
import importlib.metadata
import importlib.util
import io
import os
import subprocess
import sys
import types
from pathlib import Path

import pytest
import torch

from fastforks import BackendUnavailableError
from fastforks._core import cli, registry
from fastforks._core.cli import _tree_size
from fastforks._core.errors import FastforksError


def test_list_filters(capsys):
    assert cli.main(["list"]) == 0
    assert "s2m2-s@1" in capsys.readouterr().out
    assert cli.main(["list", "--commercial", "yes"]) == 0
    assert "s2m2" not in capsys.readouterr().out


def test_list_task_and_exclude(capsys):
    excl = ["--exclude", "*-l", "--exclude", "*-b", "--exclude", "*-metric-*"]
    assert cli.main(["list", "--task", "depth", *excl, "DEPTH-anything-v2-*"]) == 0
    lines = capsys.readouterr().out.splitlines()
    assert [line.split()[:2] for line in lines] == [["depth-anything-v2-s@1", "depth"]]
    assert cli.main(["list", "s2m2-s"]) == 0
    assert capsys.readouterr().out.split()[:2] == ["s2m2-s@1", "stereo"]
    with pytest.raises(SystemExit):
        cli.main(["list", "--task", "nope"])


def test_info(capsys):
    assert cli.main(["info", "s2m2-m@1"]) == 0
    out = capsys.readouterr().out
    assert "CH192NTR2.pth" in out
    assert "commercial no" in out


def test_errors_exit_1(capsys):
    assert cli.main(["info", "nope"]) == 1
    assert "unknown model 'nope' (no task has it; tasks: stereo, depth" in capsys.readouterr().err


@pytest.mark.slow
def test_closed_stdout_exits_1_quietly():
    """`fastforks list | head`: a reader that went away is exit 1 without a traceback, not exit 120."""
    r, w = os.pipe()
    os.close(r)
    try:
        p = subprocess.run(
            [sys.executable, "-m", "fastforks._core.cli", "list"], check=False, stdout=w, stderr=subprocess.PIPE
        )
    finally:
        os.close(w)
    assert (p.returncode, p.stderr) == (1, b"")


@pytest.mark.parametrize("errors", ["strict", "surrogateescape"])
def test_list_into_a_cp1252_pipe(monkeypatch, errors):
    """Windows writes a pipe or file in cp1252: a summary's character it lacks prints as `?`, not a crash."""
    raw = io.BytesIO()
    out = io.TextIOWrapper(raw, encoding="cp1252", errors=errors)
    monkeypatch.setattr(sys, "stdout", out)
    assert any("π" in card.summary for card, _ in registry.cards("multiview").values())  # pi3
    assert cli.main(["list", "--task", "multiview"]) == 0
    out.flush()
    assert b"?" in raw.getvalue()


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA GPU")
def test_error_after_cuda_start_exits_1(tmp_path):
    """A load failing while the CUDA warm-up thread runs exits 1, not 134 (`std::terminate` at interpreter exit)."""
    env = {k: v for k, v in os.environ.items() if k != "FASTFORKS_KERNEL_PATH"}
    env |= {"FASTFORKS_OFFLINE": "1", "FASTFORKS_CACHE": str(tmp_path)}
    cmd = [sys.executable, "-m", "fastforks._core.cli", "bench", "las2-s", "--mode", "kernels", "--size", "384x640"]
    p = subprocess.run(cmd, check=False, env=env, capture_output=True, text=True, timeout=120)
    assert p.returncode == 1, p.stderr
    assert "kernel library 'igev' unavailable" in p.stderr


def test_info_finds_every_task(capsys):
    assert cli.main(["info", "depth-anything-v2-s"]) == 0
    assert "depth" in capsys.readouterr().out


def _local(ref):
    from fastforks._core import registry  # noqa: PLC0415
    from fastforks._core.errors import WeightsError  # noqa: PLC0415

    card, variant = registry.resolve_any(ref)
    try:
        registry.weights(card, variant, allow_download=False)
    except WeightsError as e:
        pytest.skip(f"weights of {ref} not available locally: {e}")


def test_size_parser():
    assert cli._size("384X1248") == (384, 1248)
    with pytest.raises(argparse.ArgumentTypeError, match="HxW"):
        cli._size("384")


@pytest.mark.model
def test_bench_cpu(capsys):
    _local("hitnet-eth3d")
    assert cli.main(["bench", "hitnet-eth3d", "--size", "64x96", "--runs", "1", "--device", "cpu"]) == 0
    out = capsys.readouterr().out
    assert "hitnet-eth3d@1 64x96 portable float32:" in out
    assert " ms (median of 1)" in out


@pytest.mark.slow
@pytest.mark.model
def test_bench_depth_cpu(capsys):
    _local("depth-anything-v2-s")
    assert cli.main(["bench", "depth-anything-v2-s", "--size", "70x84", "--runs", "1", "--device", "cpu"]) == 0
    assert "depth-anything-v2-s@1 70x84 portable float32:" in capsys.readouterr().out


def test_bench_rejects_unusable_device(capsys):
    assert cli.main(["bench", "hitnet-eth3d", "--device", "gpu"]) == 1
    assert "invalid device 'gpu'" in capsys.readouterr().err


@pytest.mark.model
@pytest.mark.skipif(not importlib.util.find_spec("onnxscript"), reason="needs onnxscript (dependency group export)")
def test_export_onnx_cpu(capsys, tmp_path):
    _local("hitnet-eth3d")
    out = tmp_path / "h.onnx"
    assert cli.main(["export", "hitnet-eth3d", "--format", "onnx", "--size", "64x96", "-o", str(out)]) == 0
    assert out.stat().st_size > 0
    assert "float32" in capsys.readouterr().out


@pytest.mark.model
@pytest.mark.skipif(not importlib.util.find_spec("onnxscript"), reason="needs onnxscript (dependency group export)")
def test_export_onnx_depth_cpu(capsys, tmp_path):
    _local("depth-anything-v2-s")
    out = tmp_path / "d.onnx"
    assert cli.main(["export", "depth-anything-v2-s", "--format", "onnx", "--size", "70x98", "-o", str(out)]) == 0
    assert out.stat().st_size > 0
    assert "70x98" in capsys.readouterr().out


@pytest.mark.model
@pytest.mark.skipif(not importlib.util.find_spec("onnxscript"), reason="needs onnxscript (dependency group export)")
def test_export_onnx_size_cpu(capsys, tmp_path):
    _local("hitnet-eth3d")
    out = tmp_path / "h.onnx"
    assert cli.main(["export", "hitnet-eth3d", "--format", "onnx", "--size", "64x96", "-o", str(out)]) == 0
    assert out.stat().st_size > 0
    assert "64x96" in capsys.readouterr().out


@pytest.mark.model
def test_export_without_size_names_range(capsys):
    _local("hitnet-eth3d")
    assert cli.main(["export", "hitnet-eth3d", "--format", "onnx"]) == 1
    err = capsys.readouterr().err
    assert "any H x W >=" in err
    assert "--size 704x1280" in err


@pytest.mark.model
def test_export_size_below_the_minimum(capsys):
    _local("s2m2-s")
    assert cli.main(["export", "s2m2-s", "--format", "onnx", "--size", "8x8"]) == 1
    assert "outside the supported range: any H x W >= 32, padded to a multiple of 32" in capsys.readouterr().err


@pytest.mark.model
def test_size_range_rejected_for_dav2(capsys):
    _local("depth-anything-v2-s")
    argv = ["export", "depth-anything-v2-s", "--format", "onnx", "--size", "126x126", "--size-range", "56x56:252x252"]
    assert cli.main(argv) == 1
    assert "dynamic export is not supported" in capsys.readouterr().err


def test_export_trt_needs_cuda(capsys, monkeypatch):
    monkeypatch.setattr("torch.cuda.is_available", lambda: False)
    assert cli.main(["export", "hitnet-eth3d", "--format", "trt", "--size", "64x96"]) == 1
    assert "CUDA" in capsys.readouterr().err


class _StubModel:
    """What `fastforks export` reads from a loaded model; `module()` returns `out` (R2-1: tuple / dict outputs)."""

    def __init__(self, ref: str, task: str, out, dtype: str = "float16", names=()) -> None:
        from fastforks._core.runner import Forward  # noqa: PLC0415

        self.variant = types.SimpleNamespace(id=ref, ref=f"{ref}@1", outputs=())
        self.card = types.SimpleNamespace(task=task)
        self.backend = types.SimpleNamespace(dtype=dtype)
        self.device = torch.device("cpu")
        self._module = Forward(torch.nn.Identity(), lambda _n, _x: out, output_names=names)

    def export_tensorrt(self, path, *_a, **_k):
        Path(path).write_bytes(b"engine")

    def export_onnx(self, path, *_a, **_k):
        Path(path).write_bytes(b"onnx")

    def example_inputs(self, h, w):
        return (torch.zeros(1, 3, h, w),)

    def module(self):
        return self._module


@pytest.mark.parametrize(
    "case",
    [
        ("rtdetrv2-s-coco", "detection", (torch.ones(1, 3, 2), torch.ones(1, 3, 4)), ("logits", "boxes"), "boxes"),
        ("patchmatchnet", "multiview", {"depth": torch.ones(2, 4, 4), "confidence": torch.ones(2, 4, 4)}, (), "depth"),
    ],
)
def test_export_trt_checks_every_output(capsys, monkeypatch, tmp_path, case):
    """R2-1: the CLI's TensorRT check compares every output of a tuple / dict module and reports the worst one."""
    ref, task, out, names, worst = case
    import importlib  # noqa: PLC0415

    from fastforks._core import bench, export  # noqa: PLC0415

    flat = list(out.values()) if isinstance(out, dict) else list(out)
    keys = list(out) if isinstance(out, dict) else list(names)
    engine_out = {k: t.clone() for k, t in zip(keys, flat, strict=True)}
    engine_out[worst] = engine_out[worst] + 0.25  # the engine differs in one output only

    class Engine:
        def __init__(self, *_a) -> None:
            pass

        def run(self, *_inputs):
            return engine_out

    monkeypatch.setattr("torch.cuda.is_available", lambda: True)
    monkeypatch.setattr(
        importlib.import_module(f"fastforks.{task}"), "load", lambda *_a, **_k: _StubModel(ref, task, out, names=names)
    )
    monkeypatch.setattr(export, "TensorRTEngine", Engine)
    monkeypatch.setattr(bench, "median_ms", lambda *_a, **_k: 1.0)
    argv = ["export", ref, "--format", "trt", "--size", "64x64", "-o", str(tmp_path / "m.engine")]
    assert cli.main(argv) == 0
    text = capsys.readouterr().out
    assert f"mean |d {worst}| 0.25, max 0.25" in text
    assert "worst of 2 outputs" in text


def test_export_fp16_without_cuda_says_so(capsys, monkeypatch, tmp_path):
    """R2-10: `--fp16` on a machine without CUDA exports float32 and says so."""
    import fastforks.depth  # noqa: PLC0415

    model = _StubModel("depth-anything-v2-s", "depth", torch.zeros(1, 4, 4), dtype="float32")
    monkeypatch.setattr(fastforks.depth, "load", lambda *_a, **_k: model)
    argv = ["export", "depth-anything-v2-s", "--format", "onnx", "--size", "64x64", "--fp16"]
    assert cli.main([*argv, "-o", str(tmp_path / "d.onnx")]) == 0
    assert "--fp16 has no effect on cpu: float32 export" in capsys.readouterr().err


def test_list_commercial_yes_explains_empty_result(capsys, monkeypatch):
    monkeypatch.setattr(cli.registry, "cards", lambda _task: {})
    assert cli.main(["list", "--commercial", "yes"]) == 0
    assert "--commercial unclear" in capsys.readouterr().err


@pytest.fixture
def nvidia_driver(monkeypatch):
    """A CUDA 13.0 driver, so `env` prints its full CUDA section on any machine."""
    from fastforks._core import kernels  # noqa: PLC0415

    monkeypatch.setattr(kernels, "driver_version", lambda: (13, 0))


@pytest.fixture
def apple_gpu(monkeypatch):
    """A Mac: no NVIDIA driver, no CUDA, an Apple GPU (MPS)."""
    from fastforks._core import kernels  # noqa: PLC0415

    def no_driver():
        msg = "libcuda.so.1: cannot open shared object file"
        raise OSError(msg)

    monkeypatch.setattr(kernels, "driver_version", no_driver)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: True)


def test_env_on_a_mac(apple_gpu, capsys, monkeypatch):
    """TM-3: Apple GPU and Metal libraries first, one short CUDA line, no cuDNN load."""
    from fastforks.kernels.cudnn_hacc import _backend  # noqa: PLC0415

    monkeypatch.setattr(_backend, "version", lambda: pytest.fail("cuDNN loaded without CUDA"))
    assert cli.main(["env"]) == 0
    lines = capsys.readouterr().out.splitlines()
    keys = [line.split("  ")[0] for line in lines]
    assert keys.index("apple gpu") < keys.index("metal stereo_metal") < keys.index("cuda")
    assert not [k for k in keys if k.startswith(("kernels ", "driver", "gpu"))], keys
    assert lines[keys.index("cuda")].split(None, 1)[1].startswith("not available")


def test_download_kernels_on_a_mac(apple_gpu, monkeypatch, capsys):
    """TM-2: `download --kernels` on an Apple GPU fetches no CUDA binaries and says why, exit 0."""
    monkeypatch.setattr(cli, "_kernel_files", lambda *_a, **_k: pytest.fail("CUDA binaries resolved"))
    assert cli.main(["download", "hitnet-eth3d", "--kernels-only", "--dry-run"]) == 0
    assert "Metal kernels (stereo_metal) are compiled locally on first use; nothing to fetch" in capsys.readouterr().out
    assert cli.main(["download", "densenet121.tv_in1k", "--kernels-only", "--check"]) == 0
    assert "no kernels for Apple GPUs" in capsys.readouterr().out


def test_download_kernels_without_any_gpu_still_asks_for_arch(monkeypatch, capsys):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: False)
    assert cli.main(["download", "hitnet-eth3d", "--kernels-only", "--dry-run"]) == 1
    assert "--arch sm_XX" in capsys.readouterr().err


def test_env(nvidia_driver, capsys):
    assert cli.main(["env"]) == 0
    out = capsys.readouterr().out
    for key in ("fastforks", "python", "torch", "driver", "gpu", "cache", "switches"):
        assert f"\n{key} " in f"\n{out}", key
    assert "\nkernels (" in f"\n{out}"  # the identical per-library lines are one


def test_env_survives_a_broken_cudnn(nvidia_driver, capsys, monkeypatch):
    """A missing / broken libcudnn raises OSError, not ImportError; `env` still prints its rows."""
    from fastforks.kernels.cudnn_hacc import _backend  # noqa: PLC0415

    def fail() -> int:
        msg = "libcudnn.so.9: cannot open shared object file"
        raise OSError(msg)

    monkeypatch.setattr(_backend, "version", fail)
    assert cli.main(["env"]) == 0
    assert "unusable: OSError: libcudnn.so.9" in capsys.readouterr().out


@pytest.fixture
def amd_gpu(monkeypatch):
    """`amd_gpu(arch)`: one AMD GPU behind a ROCm PyTorch on x86-64 Linux; no NVIDIA driver."""
    from fastforks._core import kernels  # noqa: PLC0415

    def no_driver():
        msg = "libcuda.so.1: cannot open shared object file"
        raise OSError(msg)

    def use(arch):
        props = types.SimpleNamespace(gcnArchName=arch, is_integrated=False)
        monkeypatch.setattr(kernels, "driver_version", no_driver)
        monkeypatch.setattr(kernels, "_host", lambda: "linux")
        monkeypatch.setattr(torch.version, "hip", "7.17.0")
        monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
        monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
        monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
        monkeypatch.setattr(torch.cuda, "get_device_name", lambda _d=None: "AMD Radeon")
        monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _d=None: (12, 0))
        monkeypatch.setattr(torch.cuda, "get_device_properties", lambda _d: props)
        monkeypatch.setattr(torch.backends.mps, "is_available", lambda: False)

    return use


@pytest.mark.parametrize(("arch", "target"), [("gfx1201", "gfx12-generic"), ("gfx1100", "gfx1100")])
def test_env_and_doctor_name_the_builds_of_an_amd_gpu(amd_gpu, capsys, arch, target):
    """The architecture and AMD's builds; no compute capability, NVIDIA driver or cuDNN; no model lacks its kernels."""
    amd_gpu(arch)
    assert cli.main(["env"]) == 0
    out = capsys.readouterr().out
    assert f"AMD Radeon, {arch}\n" in out
    assert f" {target}, " in out
    assert not [word for word in ("sm_", "NVIDIA", "cuDNN", "CUDA") if word in out], out
    assert cli._without_kernels() == {}


def test_doctor_says_why_an_old_amd_gpu_has_no_kernels(amd_gpu, capsys):
    amd_gpu("gfx1030")
    assert cli.main(["env"]) == 0
    assert (
        "unusable here: no binary for gfx1030 (built: gfx11-generic, gfx1100, gfx12-generic)" in capsys.readouterr().out
    )
    ((reason, models),) = cli._without_kernels().items()
    assert reason.startswith("no binary for gfx1030")
    assert len(models) > 100


def test_size_range_parser():
    assert cli._bounds("320x320:1088x1920") == ((320, 320), (1088, 1920))
    with pytest.raises(argparse.ArgumentTypeError, match="MINxMIN:MAXxMAX"):
        cli._bounds("320x320")


def _pair_dirs(tmp_path, n):
    from PIL import Image  # noqa: PLC0415

    from synth import pair  # noqa: PLC0415

    for side in ("L", "R"):
        (tmp_path / side).mkdir()
    for i in range(n):
        for side, img in zip(("L", "R"), pair(64, 96, i), strict=True):
            Image.fromarray(img).save(tmp_path / side / f"frame_{i}.png")
    return str(tmp_path / "L"), str(tmp_path / "R")


@pytest.mark.model
def test_stereo_run_cpu(capsys, tmp_path):
    _local("hitnet-eth3d")
    left, right = _pair_dirs(tmp_path, 3)
    out = tmp_path / "out"
    argv = ["stereo", "run", left, right, "--model", "hitnet-eth3d", "--out", str(out), "--device", "cpu"]
    assert cli.main([*argv, "--format", ".npy"]) == 0
    assert sorted(p.name for p in out.iterdir()) == ["frame_0.npy", "frame_1.npy", "frame_2.npy"]
    assert "3 pairs -> " in capsys.readouterr().out
    (tmp_path / "L" / "frame_1.png").write_bytes(b"broken")
    assert cli.main([*argv, "--skip-errors"]) == 1  # a failed pair is a non-zero exit
    captured = capsys.readouterr()
    assert "2 pairs -> " in captured.out
    assert "1 failed" in captured.out
    assert "failed pair 1" in captured.err


def test_stereo_run_names_bad_inputs(capsys, tmp_path, monkeypatch):
    from fastforks import stereo  # noqa: PLC0415

    def no_load(*_a, **_k):
        msg = "the model must not load before the inputs are checked"
        raise AssertionError(msg)

    monkeypatch.setattr(stereo, "load", no_load)
    left, right = _pair_dirs(tmp_path, 2)
    (tmp_path / "R" / "frame_1.png").unlink()
    argv = ["stereo", "run", left, right, "--model", "hitnet-eth3d", "--out", str(tmp_path / "o"), "--device", "cpu"]
    assert cli.main(argv) == 1
    assert "2 left images but 1 right images" in capsys.readouterr().err


def test_doctor_lists_optional_libraries_and_blocked_models(capsys, monkeypatch):
    monkeypatch.setitem(sys.modules, "timm", None)
    assert cli.main(["doctor"]) == 0
    out = capsys.readouterr().out
    assert "timm" in out
    assert "pip install 'fastforks-core[timm]'" in out
    assert "cannot run yet" in out
    assert "more)" in out
    assert "torch" in out  # the `env` part


def test_doctor_names_noncommercial_weights_apart_from_missing_libraries(capsys, monkeypatch):
    monkeypatch.delenv("FASTFORKS_NONCOMMERCIAL", raising=False)
    monkeypatch.setattr(registry, "present", lambda *_: False)  # local copies count as runnable
    assert cli.main(["doctor"]) == 0
    line = next(x for x in capsys.readouterr().out.splitlines() if "FASTFORKS_NONCOMMERCIAL=1" in x)
    assert line.startswith("cannot run yet")
    assert "install the libraries" not in line


def _doctor_kernels(monkeypatch, capsys, driver, arch=(8, 9), *, name="NVIDIA L4", cuda=True):  # noqa: PLR0913 - test helper
    """`doctor`'s models without their kernels on a patched GPU and driver: {reason: number of models}."""
    from fastforks._core import kernels  # noqa: PLC0415

    monkeypatch.setattr(kernels, "driver_version", lambda: driver)
    monkeypatch.setattr(kernels, "driver_with_gpu", lambda: driver)
    monkeypatch.setattr(kernels, "_host", lambda: "linux")
    monkeypatch.setattr(kernels, "sys", types.SimpleNamespace(platform="linux"))  # it names Linux's driver branch
    monkeypatch.setattr(torch.cuda, "is_available", lambda: cuda)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _d=None: arch)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda _d=None: name)
    monkeypatch.setattr(kernels, "locate", lambda *_a, **_k: pytest.fail("looked for a binary"))
    monkeypatch.setattr(torch.backends.cudnn, "version", lambda: 92400)  # its first call looks at the real GPU
    assert cli.main(["doctor"]) == 0
    lines = [x for x in capsys.readouterr().out.splitlines() if x.startswith("slower than possible")]
    return {x.partition(": ")[2]: int(x.split()[3]) for x in lines}


def test_doctor_counts_the_models_an_old_driver_keeps_on_portable(monkeypatch, capsys):
    assert _doctor_kernels(monkeypatch, capsys, (12, 2)) == {}
    ((reason, models),) = _doctor_kernels(monkeypatch, capsys, (11, 8)).items()
    assert reason == "driver supports CUDA 11.8, kernels need >= 12.0; update the NVIDIA driver to >= 525"
    assert models > 500


def test_doctor_names_the_gpu_and_torch_as_reasons(monkeypatch, capsys):
    (reason,) = _doctor_kernels(monkeypatch, capsys, (13, 0), arch=(6, 1))
    assert reason == "no binary for sm_61; the kernels need an RTX 20 series / T4 GPU or newer"
    (reason,) = _doctor_kernels(monkeypatch, capsys, (13, 0), arch=(7, 5), name="NVIDIA GeForce GTX 1660")
    assert reason == "NVIDIA GeForce GTX 1660 has no tensor cores; the kernels need an RTX 20 series / T4 GPU or newer"
    (reason,) = _doctor_kernels(monkeypatch, capsys, (12, 2), cuda=False)
    assert "has no usable CUDA; `pip install" in reason
    assert reason.endswith("whl/cu126`")


def test_doctor_model_says_what_load_picks(monkeypatch, capsys):
    from fastforks._core import model as core_model  # noqa: PLC0415

    monkeypatch.setattr(core_model, "resolve_device", lambda _device, _card: torch.device("cpu"))
    monkeypatch.setenv("FASTFORKS_CUDA_GRAPHS", "1")
    assert cli.main(["doctor", "raft-small"]) == 0
    rows = dict(x.split(maxsplit=1) for x in capsys.readouterr().out.splitlines())
    assert rows["model"] == "raft-small@1"
    assert rows["mode"] == "portable"
    assert rows["why"].endswith("kernels need a GPU")
    monkeypatch.setattr(core_model, "resolve_device", lambda _device, _card: torch.device("cuda", 0))
    monkeypatch.setattr(core_model, "claim_kernels_device", lambda _device, **_: None)
    monkeypatch.setattr(core_model, "_kernel_tags", lambda *_: ("raft_flow@1", "dw_conv@2"))
    assert cli.main(["doctor", "raft-small"]) == 0
    out = capsys.readouterr().out
    assert "kernels, float16" in out
    assert "raft_flow@1, dw_conv@2" in out
    assert cli.main(["env"]) == 0
    assert "FASTFORKS_CUDA_GRAPHS=1" in capsys.readouterr().out


def test_doctor_reports_no_kernels_line_without_an_nvidia_driver(apple_gpu, capsys):
    assert cli.main(["doctor"]) == 0
    assert "slower than possible" not in capsys.readouterr().out


def test_list_installed_and_info_requires(capsys, monkeypatch):
    monkeypatch.setitem(sys.modules, "timm", None)
    monkeypatch.setitem(sys.modules, "torchvision", None)
    assert cli.main(["list", "--runnable", "--task", "classification"]) == 0
    assert capsys.readouterr().out == ""
    assert cli.main(["info", "deit_base_patch16_224.fb_in1k"]) == 0
    assert "requires" in capsys.readouterr().out


@pytest.mark.slow
def test_bench_compares_portable_and_kernels(monkeypatch, capsys):
    """Without --mode, both backends are timed (the kernels one is reported unavailable here) and shown in a table."""
    calls = []

    def fake(args, card, mode):
        calls.append(mode)
        if mode == "kernels":
            msg = "no kernels here\nsecond line"
            raise BackendUnavailableError(msg)
        return "x@1", types.SimpleNamespace(mode=mode, dtype="float16"), 12.34, (100, 200)

    monkeypatch.setattr(cli, "_bench_mode", fake)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr("fastforks._core.model.resolve_device", lambda *_: torch.device("cuda", 0))
    assert cli.main(["bench", "hitnet-eth3d", "--size", "64x96", "--device", "cuda"]) == 0
    out = capsys.readouterr().out
    assert calls == ["portable", "kernels"]
    assert "portable" in out
    assert "12.3" in out
    assert "kernels" in out
    assert "not available: no kernels here" in out
    assert "second line" not in out


@pytest.mark.slow
@pytest.mark.parametrize(("device", "modes"), [("mps", ["portable", "kernels"]), ("cpu", ["portable"])])
def test_bench_offers_kernels_per_device(monkeypatch, capsys, device, modes):
    """The portable / kernels comparison covers Apple MPS (Metal kernels), not only CUDA; the CPU has no kernels."""
    calls = []

    def fake(args, card, mode):
        calls.append(mode)
        return "x@1", types.SimpleNamespace(mode=mode, dtype="float16"), 1.0, None

    monkeypatch.setattr(cli, "_bench_mode", fake)
    monkeypatch.setattr("fastforks._core.model.resolve_device", lambda *_: torch.device(device))
    assert cli.main(["bench", "hitnet-eth3d", "--size", "64x96", "--device", device]) == 0
    assert calls == modes


def test_info_lists_metal_libs(capsys):
    assert cli.main(["info", "moge-3-vitl"]) == 0
    assert "Apple MPS: sparse_metal" in capsys.readouterr().out


def test_bench_mps_memory_line(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture) -> None:
    """On MPS only the driver's (reserved) memory is known; the one-line form leaves allocated out."""
    monkeypatch.setattr(
        cli,
        "_bench_mode",
        lambda *_: ("x@1", types.SimpleNamespace(mode="portable", dtype="float32"), 12.34, (None, 300)),
    )
    assert cli.main(["bench", "hitnet-eth3d", "--size", "64x96", "--mode", "portable"]) == 0
    out = capsys.readouterr().out
    assert "12.3 ms" in out
    assert "peak 300 MiB reserved" in out
    assert "allocated" not in out


def test_host_only_manifest_download_and_status(monkeypatch, tmp_path):
    from fastforks._core import kernels  # noqa: PLC0415

    lib = tmp_path / "jetson"
    lib.mkdir()
    manifest = lib / "manifest.aarch64.toml"
    manifest.write_text(
        'name = "jetson"\nbuild_id = "abc"\ntoolkit = "12.6"\nkind = "cubin"\nos = "linux-aarch64"\n'
        'url = "https://example.com/{file}"\n[files.sm_87]\nname = "jet.cubin"\nsha256 = "'
        + "a" * 64
        + '"\nsize = 32\n',
        encoding="utf-8",
    )
    monkeypatch.setattr(cli.importlib.resources, "files", lambda _name: tmp_path)
    monkeypatch.setattr(kernels, "_host", lambda: "linux-aarch64")
    files = cli._kernel_files("jetson", archs=["sm_87"], all_archs=False)
    assert [f.name for _, f in files] == ["jet.cubin"]
    assert "sm_87" in cli._kernel_status("jetson", None, None, "")
    monkeypatch.setattr(kernels, "_host", lambda: "linux")
    assert cli._kernel_files("jetson", archs=[], all_archs=True) == []
    assert "no kernel build" in cli._kernel_status("jetson", None, None, "")


def _fake_kernel_files(monkeypatch):
    from fastforks._core.files import FileSpec  # noqa: PLC0415

    seen = []

    def files(lib, *, archs, all_archs):
        seen.append(lib)
        return [(f"{lib}:sm_89", FileSpec(name="k.so", sha256="0" * 64, size=2**20, url="u"))]

    monkeypatch.setattr(cli, "_kernel_files", files)
    return seen


def test_download_kernels_only_fetches_no_weights(monkeypatch, capsys):
    seen = _fake_kernel_files(monkeypatch)
    monkeypatch.setattr(cli.registry, "weights", lambda *_a, **_k: pytest.fail("weights touched"))
    assert cli.main(["download", "--kernels-only", "--all-archs", "--dry-run"]) == 0
    out = capsys.readouterr().out
    assert "licence" not in out
    assert ":sm_89: 1 MB" in out
    # The fixture returns one shared blob under several library names.
    assert "CUDA kernels (empty cache): 1 unique file, 1.049 MB" in out
    assert seen


def test_download_kernels_only_restricts_to_named_models(monkeypatch, capsys):
    seen = _fake_kernel_files(monkeypatch)
    card, _ = cli.registry.resolve_any("hitnet-eth3d")
    assert cli.main(["download", "hitnet-eth3d", "--kernels-only", "--arch", "sm_89", "--dry-run"]) == 0
    assert seen == sorted(card.kernel_libs)
    capsys.readouterr()


def test_download_skips_unused_descriptor_kernels(monkeypatch, capsys):
    seen = _fake_kernel_files(monkeypatch)
    assert cli.main(["download", "loma-b64", "--kernels-only", "--all-archs", "--dry-run"]) == 0
    assert "loma_descriptor" in seen
    assert "dpt_fused" not in seen
    capsys.readouterr()


def test_kernel_summary_preserves_unknown_sizes():
    from fastforks._core.files import FileSpec  # noqa: PLC0415

    first = FileSpec(name="a.so", sha256="0" * 64, size=1_500_000, url="u")
    second = FileSpec(name="b.so", sha256="1" * 64, size=None, url="v")
    plan = [("a", "sm_80", first), ("b", "sm_80", second), ("a", "sm_86", first)]
    assert cli._kernel_summary(plan) == "CUDA kernels (empty cache): 2 unique files, 1.500 MB known (unknown sizes: 1)"


def test_download_kernels_only_check_is_offline(monkeypatch, capsys):
    _fake_kernel_files(monkeypatch)
    monkeypatch.setattr(cli.registry, "weights", lambda *_a, **_k: pytest.fail("weights touched"))

    def nothing(*a, **k):
        msg = "not cached"
        raise FastforksError(msg)

    monkeypatch.setattr(cli, "locate", nothing)
    assert cli.main(["download", "hitnet-eth3d", "--kernels-only", "--arch", "sm_89", "--check"]) == 1
    assert "MISSING" in capsys.readouterr().err


def test_download_kernels_only_all_archs_dry_run_real_manifests(capsys):
    assert cli.main(["download", "--kernels-only", "--all-archs", "--dry-run"]) == 0
    out = capsys.readouterr().out
    assert out.strip()
    assert "licence" not in out


def test_list_flags_commercial(capsys):
    assert cli.main(["list", "las2-s"]) == 0
    assert "commercial=yes " in capsys.readouterr().out


def test_list_no_match_names_the_pattern(capsys):
    assert cli.main(["list", "s2m2-zz"]) == 0  # a filter, not an error (as for the `--commercial yes` hint)
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "no model matches 's2m2-zz'" in captured.err
    assert "s2m2-s" in captured.err  # close matches


@pytest.mark.parametrize("flag", ["--size 0x0", "--size 5x0", "--runs 0", "--views 0", "--runs -1"])
def test_bench_rejects_nonpositive_numbers(flag, capsys):
    with pytest.raises(SystemExit):
        cli.main(["bench", "hitnet-eth3d", *flag.split()])
    assert "error" in capsys.readouterr().err


@pytest.mark.slow
def test_bench_float32_skips_the_kernels_row(monkeypatch, capsys):
    from fastforks import OptionsError  # noqa: PLC0415

    def fake(args, card, mode):
        if mode == "kernels":
            msg = "kernels runs reduced-precision kernels here; use mode='portable' with dtype='float32'"
            raise OptionsError(msg)
        return "x@1", types.SimpleNamespace(mode="portable", dtype="float32"), 1.0, None

    monkeypatch.setattr(cli, "_bench_mode", fake)
    monkeypatch.setattr("fastforks._core.model.resolve_device", lambda *_: torch.device("cuda", 0))
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert cli.main(["bench", "hitnet-eth3d", "--dtype", "float32", "--device", "cuda"]) == 0
    assert "not available: kernels runs reduced-precision" in capsys.readouterr().out


def test_export_output_creates_parent_and_reports_os_errors(tmp_path, capsys):
    out = tmp_path / "new" / "sub" / "f.onnx"
    assert cli.main(["export", "no-such-model", "--format", "onnx", "-o", str(out)]) == 1  # fails after the mkdir
    assert out.parent.is_dir()
    assert "fastforks: error:" in capsys.readouterr().err
    (tmp_path / "file").write_text("x", encoding="utf-8")
    assert cli.main(["export", "hitnet-eth3d", "--format", "onnx", "-o", str(tmp_path / "file" / "f.onnx")]) == 1
    assert "fastforks: error: cannot write" in capsys.readouterr().err


def test_download_dry_run_and_check_handle_noncommercial_weights(monkeypatch, capsys, tmp_path):
    monkeypatch.delenv("FASTFORKS_NONCOMMERCIAL", raising=False)
    monkeypatch.setattr(cli.registry, "weights", lambda *_a, **_k: [tmp_path / "w.bin"])
    assert cli.main(["download", "--dry-run", "segformer-b0-ade20k"]) == 0
    out = capsys.readouterr().out
    assert "needs FASTFORKS_NONCOMMERCIAL=1" in out
    assert "weights " in out  # the licence class line
    assert cli.main(["download", "--check", "segformer-b0-ade20k"]) == 0  # resolves locally: ok, no gate
    assert "ok (" in capsys.readouterr().out

    def missing(*_a, **_k):
        msg = "not local"
        raise FastforksError(msg)

    monkeypatch.setattr(cli.registry, "weights", missing)
    assert cli.main(["download", "--check", "segformer-b0-ade20k"]) == 1
    assert "needs FASTFORKS_NONCOMMERCIAL=1 to download" in capsys.readouterr().err
    assert cli.main(["download", "segformer-b0-ade20k"]) == 1  # a real download stays gated
    assert "non-commercial weights" in capsys.readouterr().err


def test_info_shows_option_bounds_and_auto_choice(monkeypatch, capsys):
    assert cli.main(["info", "igev-stereo-sceneflow"]) == 0
    assert "iters=32 (>= 1)" in capsys.readouterr().out
    monkeypatch.setattr("fastforks._core.model._auto_portable", lambda: frozenset(["bioclip-2"]))
    assert cli.main(["info", "bioclip-2"]) == 0
    assert "auto: portable on CUDA" in capsys.readouterr().out


def test_stereo_run_size_reads_calibration_without_image_size(monkeypatch, capsys, tmp_path):
    from fastforks import stereo  # noqa: PLC0415
    from fastforks.stereo.geometry import StereoRig  # noqa: PLC0415

    seen = {}

    class StopError(FastforksError):
        pass

    class Model:
        def run_many(self, *_a, **kw):
            seen.update(kw)
            msg = "stop"
            raise StopError(msg)

    monkeypatch.setattr(stereo, "load", lambda *_a, **_k: Model())
    left, right = _pair_dirs(tmp_path, 1)
    rig = str(Path(__file__).parent / "data" / "opencv_stereo_rectify.yml")
    argv = ["stereo", "run", left, right, "--model", "hitnet-eth3d", "--out", str(tmp_path / "o"), "--rig", rig]
    assert cli.main([*argv, "--size", "720x1280", "--focal", "650"]) == 1  # stops after the rig was read with the size
    assert isinstance(seen["rig"], StereoRig)
    assert seen["focal"] == 650
    assert (
        cli.main(["stereo", "run", left, right, "--model", "x", "--out", str(tmp_path / "o"), "--size", "720x1280"])
        == 1
    )
    assert "pass --rig" in capsys.readouterr().err


def test_download_progress_printer(monkeypatch, capsys):
    clock = iter([100.0, 100.1, 111.0, 112.0])
    monkeypatch.setattr(cli.time, "monotonic", lambda: next(clock))
    report = cli._progress_printer(tty=False)
    report("https://h/a/w.bin", 4 << 20, 16 << 20)  # printed
    report("https://h/a/w.bin", 8 << 20, 16 << 20)  # throttled
    report("https://h/a/w.bin", 12 << 20, 16 << 20)  # printed after 10 s
    report("https://h/a/w.bin", 16 << 20, 16 << 20)  # done: no line in a log
    assert capsys.readouterr().err.splitlines() == ["  w.bin: 25 % of 16 MB", "  w.bin: 75 % of 16 MB"]
    clock = iter([100.0, 100.1, 100.2])
    tty = cli._progress_printer(tty=True)
    tty("https://h/k.so", 1 << 20, None)
    tty("https://h/k.so", 2 << 20, None)  # throttled
    tty("https://h/k.so", 3 << 20, 3 << 20)  # done always prints and ends the line
    assert capsys.readouterr().err == "\r  k.so: 1 MB\r  k.so: 100 % of 3 MB\n"


@pytest.mark.parametrize("platform", ["win32", "linux"])
def test_cache_link_says_why_cached_files_were_not_linked(monkeypatch, capsys, tmp_path, platform):
    blob = tmp_path / "blob"
    blob.write_bytes(b"x")
    monkeypatch.setattr(cli, "link_view", lambda *_a: False)  # every link fails (no symlink permission)
    monkeypatch.setattr(cli, "blob_path", lambda _sha: blob)  # and every listed file is cached
    monkeypatch.setattr(cli.sys, "platform", platform)
    assert cli.main(["cache", "link"]) == 0
    out = capsys.readouterr()
    assert out.out.startswith("0 files linked")
    assert ("Developer Mode" in out.err) == (platform == "win32")
    assert "cached files" in out.err
    assert "the cache works without the view" in out.err


def test_cache_size_counts_each_inode_once(tmp_path):
    blobs, snap = tmp_path / "blobs", tmp_path / "snapshots" / "rev"
    blobs.mkdir()
    snap.mkdir(parents=True)
    (blobs / "a").write_bytes(b"x" * 1000)
    (blobs / "b").write_bytes(b"y" * 500)
    os.link(blobs / "a", snap / "hard")  # same inode
    try:
        (snap / "soft").symlink_to(blobs / "b")  # snapshot link
        (tmp_path / "dirlink").symlink_to(tmp_path / "blobs")  # linked directory
    except OSError:
        pytest.skip("no symlink right (Windows without Developer Mode)")
    assert _tree_size(tmp_path) == 1500


def test_version_flag(capsys):
    with pytest.raises(SystemExit) as e:
        cli.main(["--version"])
    assert e.value.code == 0
    assert capsys.readouterr().out == f"fastforks {importlib.metadata.version('fastforks-core')}\n"


def test_list_task_name_as_pattern_points_to_the_task_flag(capsys):
    assert cli.main(["list", "depth"]) == 0
    assert "fastforks list --task depth" in capsys.readouterr().err


def test_conditional_download_requests_per_target(monkeypatch):
    monkeypatch.setattr(sys, "platform", "linux")
    entries = [registry.resolve_any("film")]
    requests = dict(cli._kernel_requests(entries, ["sm_87", "12.0", "121"], all_archs=False))
    assert requests["fvm_conv"] == ["sm_87", "12.0", "121"]
    assert requests["raft_flow"] == ["12.0", "121"]  # a desktop target covers every desktop GPU from sm_75
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _=None: (8, 7))
    requests = dict(cli._kernel_requests(entries, [], all_archs=False))
    assert requests["fvm_conv"] == []
    assert "raft_flow" not in requests
    assert dict(cli._kernel_requests(entries, [], all_archs=True))["raft_flow"] == ["sm_120"]
    mixed = [*entries, registry.resolve_any("memflow")]
    assert dict(cli._kernel_requests(mixed, [], all_archs=True))["raft_flow"] == []
    monkeypatch.setattr(sys, "platform", "win32")
    assert "raft_flow" not in dict(cli._kernel_requests(entries, ["120"], all_archs=False))
    assert "raft_flow" not in dict(cli._kernel_requests(entries, [], all_archs=True))


def test_all_archs_only_includes_relevant_conditional_binaries(monkeypatch, capsys):
    from fastforks._core import kernels  # noqa: PLC0415

    monkeypatch.setattr(kernels, "_host", lambda: "linux")
    monkeypatch.setattr(sys, "platform", "linux")
    assert cli.main(["download", "film", "--kernels-only", "--all-archs", "--dry-run"]) == 0
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("raft_flow@")]
    assert lines
    assert all(":sm_120:" in line for line in lines)
