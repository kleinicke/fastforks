from __future__ import annotations

import gc
import os
import shutil
import sys
from pathlib import Path

import pytest

if sys.version_info < (3, 11):  # the tests (and the tools they import) read TOML with the 3.11 module name
    import tomli

    sys.modules["tomllib"] = tomli

from fastforks._core import files, registry
from fastforks._core.errors import BackendUnavailableError

DEFAULT_CACHES_ENV = "FF_TEST_DEFAULT_CACHES"
# `FF_TEST_DEFAULT_CACHES=1`: the machine's real (fastforks cache, HF hub cache, TORCH_HOME), read once at import,
# before any test changes the environment; model tests read them (never write) next to their isolated caches.
_REAL = (
    (files.cache_root(), files.hf_hub_cache(), files.torch_hub_checkpoints().parent.parent)
    if os.environ.get(DEFAULT_CACHES_ENV)
    else None
)


@pytest.fixture(autouse=True)
def _isolated_cache(request, tmp_path, monkeypatch, _weight_stamps):
    """Every test gets an empty fastforks cache and empty Hugging Face / torch hub caches; real search paths stay as
    configured by the caller.

    `model` tests share the SHA-256 stamps of the real weights they verified (only `stamps/`, nothing else of the
    cache): each test otherwise hashed every weight file again (125 GB for the CPU goldens alone). The caches
    are removed after the test."""
    # A real blob can have the same digest as synthetic test data and bypass the download under test.
    shared = request.node.get_closest_marker("model") is not None
    default_caches = _REAL if shared else None
    cache = tmp_path / "cache"
    monkeypatch.setenv("FASTFORKS_CACHE", str(cache))
    monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path / "hf_hub"))
    monkeypatch.setenv("TORCH_HOME", str(tmp_path / "torch_home"))
    monkeypatch.delenv("FASTFORKS_READ_CACHES", raising=False)
    if default_caches:  # offline weight runs: find weights in the machine's default locations, read-only
        monkeypatch.setenv("FASTFORKS_READ_CACHES", str(default_caches[0]))
        monkeypatch.setenv("HF_HUB_CACHE", str(default_caches[1]))
        monkeypatch.setenv("TORCH_HOME", str(default_caches[2]))
    monkeypatch.setenv("FASTFORKS_MLX_CACHE_SYNC", "1")  # a miss's cache file is written before the load returns
    monkeypatch.setenv("FASTFORKS_MLX", "0")  # device="mps" tests run PyTorch MPS; test_mlx.py turns routing on
    registry.cards.cache_clear()
    if shared and _weight_stamps.is_dir():
        shutil.copytree(_weight_stamps, cache / "stamps")
    yield
    if shared and (cache / "stamps").is_dir():
        shutil.copytree(cache / "stamps", _weight_stamps, dirs_exist_ok=True)
    for d in (cache, tmp_path / "hf_hub", tmp_path / "torch_home"):  # downloaded weights: pytest keeps every tmp_path
        shutil.rmtree(d, ignore_errors=True)  # until the session ends, all models' weights overflow a CI runner's disk


@pytest.fixture(scope="session")
def _weight_stamps(tmp_path_factory):
    return tmp_path_factory.mktemp("weight_stamps") / "stamps"


@pytest.fixture(autouse=True)
def _noncommercial_weights(monkeypatch):
    """Tests may download non-commercial weights (goldens, parity); the opt-in tests remove the variable."""
    monkeypatch.setenv(registry.NONCOMMERCIAL_ENV, "1")


@pytest.fixture(autouse=True)
def _no_real_hf_login(tmp_path, monkeypatch):
    """No test sees the machine's Hugging Face login: no token in the environment, none in the token file."""
    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.delenv("HF_HUB_DISABLE_IMPLICIT_TOKEN", raising=False)
    monkeypatch.setenv("HF_HOME", str(tmp_path / "hf_home"))
    monkeypatch.setenv("HF_TOKEN_PATH", str(tmp_path / "hf_home" / "token"))
    try:
        import huggingface_hub  # noqa: PLC0415
    except ImportError:
        return
    monkeypatch.setattr(huggingface_hub, "get_token", lambda: None)
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", _no_network)


def _no_network(*_a, **_k):
    msg = "hf_hub_download must be stubbed by the test"
    raise AssertionError(msg)


@pytest.fixture
def block_memory():
    """`block_memory(n)`: skip where a block cannot have the `n` bytes of shared memory it needs (Turing: 64 KB)."""
    from fastforks._core.kernels import shared_memory  # noqa: PLC0415

    def need(n: int) -> None:
        if n > (has := shared_memory(0)):
            pytest.skip(f"a block needs {n} bytes of shared memory, this GPU has {has}")

    return need


@pytest.fixture
def graph_lifecycle():
    """Capture every repeated shape: graph mechanics without the measurement that decides in production."""
    from fastforks.shared import cuda_graphs  # noqa: PLC0415

    # Standalone caches have no API scope. Public model tests still enter one per request, so
    # first-request deferral and nested denial exercise the real request context.
    token = cuda_graphs._GRAPH_ADMISSION.set(True)
    try:
        yield
    finally:
        cuda_graphs._GRAPH_ADMISSION.reset(token)


@pytest.fixture
def card_min_size(monkeypatch):
    """Check only the card's `io.min_size`, not the probed minimum of `size_range()`: for tests that push a few-pixel
    image through a fake runner. (`test_input_below_the_documented_minimum_raises` covers the real check.)"""
    from fastforks._core import model  # noqa: PLC0415

    def check(self, x):
        if min(x.shape[-2:]) < self.variant.io.min_size:
            msg = "below the card's minimum"
            raise model.InputError(msg)

    monkeypatch.setattr(model.Model, "_check_size", check)


def pytest_addoption(parser):
    parser.addoption(
        "--record",
        action="store_true",
        help="GPU goldens: record the kernel builds of passing kernels runs in tools/golden/validated.json",
    )
    parser.addoption(
        "--slow", action="store_true", help="also run the tests marked `slow` (> 1 s; release suite, changed code)"
    )


_OPTIONAL = ("timm", "torchvision", "tokenizers", "scipy")  # the opt-in `vision` group / extras


def _skip_missing_optional():
    """A test whose model needs an optional library that is not installed is skipped, not failed."""
    try:
        return (yield)
    except BackendUnavailableError as e:
        cause = e.__cause__
        if isinstance(cause, ImportError) and (cause.name or "").split(".")[0] in _OPTIONAL:
            pytest.skip(f"optional dependency missing: {cause.name}")
        raise


def _repository_modules() -> list[str]:
    """The loaded modules of this repository, as paths relative to its root."""
    root = Path(__file__).resolve().parents[1]
    files_ = (getattr(m, "__file__", None) for m in list(sys.modules.values()))
    paths = {Path(f).resolve() for f in files_ if f}
    return sorted(p.relative_to(root).as_posix() for p in paths if p.is_relative_to(root) and ".venv" not in p.parts)


@pytest.hookimpl(wrapper=True)
def pytest_runtest_protocol(item):
    """`FF_TEST_FILES=<file>`: append the modules loaded before and after each test (`tools/test_results.py`)."""
    path = os.environ.get("FF_TEST_FILES")
    if not path:
        return (yield)
    import json  # noqa: PLC0415

    before = _repository_modules()
    done = yield
    with Path(path).open("a", encoding="utf-8") as f:
        f.write(json.dumps({"id": item.nodeid, "before": before, "after": _repository_modules()}) + "\n")
    return done


@pytest.hookimpl(wrapper=True)
def pytest_runtest_call():
    return (yield from _skip_missing_optional())


@pytest.hookimpl(wrapper=True)
def pytest_runtest_setup():  # module-scoped fixtures load their models here
    return (yield from _skip_missing_optional())


def _sweep_ref(item: pytest.Item) -> str | None:
    """The `ref` parameter of a test in a `LOAD_ONCE` module (it loads its model with `test_golden.sweep_model`)."""
    callspec = getattr(item, "callspec", None)
    if callspec is None or not getattr(getattr(item, "module", None), "LOAD_ONCE", False):
        return None
    return callspec.params.get("ref")


def _skip_unavailable_backends(items) -> None:
    """`mlx` tests need the `mlx` package, `mps` tests an Apple GPU: one skip with a reason here instead of a guard in
    each test (`tests/test_test_setup.py` requires the marks). Same outcome as the in-body guards they replace."""
    import importlib.util  # noqa: PLC0415

    mlx = [i for i in items if i.get_closest_marker("mlx")]
    if mlx and importlib.util.find_spec("mlx") is None:
        for item in mlx:
            item.add_marker(pytest.mark.skip(reason="mlx: the mlx package is not installed"))
    mps = [i for i in items if i.get_closest_marker("mps")]
    if mps:
        import torch  # noqa: PLC0415 - only when MPS tests were collected

        if not torch.backends.mps.is_available():
            for item in mps:
                item.add_marker(pytest.mark.skip(reason="mps: no Apple GPU (MPS)"))


def pytest_collection_modifyitems(config, items):
    """Tests marked `slow` are skipped without `--slow`, tests marked `gpu` without a usable CUDA device, `mlx` / `mps`
    without the package / an Apple GPU. The
    ref-parametrized tests of `LOAD_ONCE` modules run as one block, grouped by ref (in collection order within a ref),
    at the place of the first of them: `sweep_model` then loads each model once. Tests do not depend on order."""
    if not config.getoption("--slow"):
        skip = pytest.mark.skip(reason="slow (> 1 s): --slow runs it")
        for item in items:
            if "slow" in item.keywords:
                item.add_marker(skip)
    gpu = [i for i in items if i.get_closest_marker("gpu")]
    if gpu:
        import torch  # noqa: PLC0415 - only when GPU tests were collected

        if not torch.cuda.is_available():
            for item in gpu:
                item.add_marker(pytest.mark.skip(reason="gpu: no usable CUDA device"))
    _skip_unavailable_backends(items)
    done = os.environ.get("FF_DESELECT_FILE")  # node ids (one per line) that passed in an earlier run
    if done:
        skip_ids = set(Path(done).read_text().split("\n"))
        gone = [i for i in items if i.nodeid in skip_ids]
        items[:] = [i for i in items if i.nodeid not in skip_ids]
        config.hook.pytest_deselected(items=gone)
    for item in items:  # `pytest -n N --dist loadgroup`: a ref block / a module stays on one worker (models load once)
        ref = _sweep_ref(item)
        group = f"ref:{ref}" if ref is not None else "mod:" + item.nodeid.split("::")[0]
        item.add_marker(pytest.mark.xdist_group(group))
    block = [i for i in items if _sweep_ref(i) is not None]
    if block:
        first = items.index(block[0])
        rest = [i for i in items if _sweep_ref(i) is None]
        items[:] = rest[:first] + sorted(block, key=_sweep_ref) + rest[first:]


def pytest_runtest_teardown(item, nextitem):
    """Drop the sweep model when the next test does not use it (RAM for the next model)."""
    sweep = getattr(sys.modules.get("test_golden"), "SWEEP", None)
    if sweep and (nextitem is None or _sweep_ref(nextitem) not in sweep):
        sweep.clear()
        gc.collect()


@pytest.fixture(autouse=True)
def _local_urls(monkeypatch):
    """The suite's local-server and `file://` fixtures need the insecure-URL override (off by default in the library;
    `test_security.py` turns it back off)."""
    from fastforks._core import files  # noqa: PLC0415

    monkeypatch.setattr(files, "_INSECURE_OK", True)
    monkeypatch.setattr(files, "_ping", lambda _url: None)  # no download-count requests (test_files checks them)
    monkeypatch.setattr(files, "_COUNTED", set())


_XDIST_CONTROLLER = False  # under `-n`, the controller sees every report again: only the workers write timings


def pytest_configure(config: pytest.Config) -> None:
    global _XDIST_CONTROLLER  # noqa: PLW0603
    _XDIST_CONTROLLER = bool(getattr(config.option, "numprocesses", None)) and not hasattr(config, "workerinput")


def pytest_runtest_logreport(report: pytest.TestReport) -> None:
    """`FF_TEST_TIMINGS=<file>`: append one JSON line per finished test phase (`worker`, `id`, `phase`, `sec`,
    `outcome`), also from xdist workers, so a run's time per file / ref / worker can be summed afterwards
    (`pytest -v` logs have no times). Off by default."""
    path = os.environ.get("FF_TEST_TIMINGS")
    if not path or _XDIST_CONTROLLER:
        return
    import json  # noqa: PLC0415

    row = {
        "worker": os.environ.get("PYTEST_XDIST_WORKER", "main"),
        "id": report.nodeid,
        "phase": report.when,
        "sec": round(report.duration, 3),
        "outcome": report.outcome,
    }
    with Path(path).open("a") as f:  # one short write per line: appends from several workers do not interleave
        f.write(json.dumps(row) + "\n")


@pytest.fixture
def desktop(monkeypatch: pytest.MonkeyPatch) -> None:
    """The kernel choices of a desktop card on a Jetson: nothing timed, no attention left to PyTorch."""
    import torch  # noqa: PLC0415

    from fastforks._optimize import conv_ops  # noqa: PLC0415
    from fastforks.kernels import _gemm, cudnn_hacc, flash_hacc  # noqa: PLC0415

    def gpu(device: torch.device) -> tuple[int, bool]:
        return torch.cuda.get_device_properties(device).multi_processor_count, False

    monkeypatch.setattr(conv_ops, "_lin_timed", lambda _: False)
    monkeypatch.setattr(_gemm, "_orin", lambda _: False)
    monkeypatch.setattr(cudnn_hacc.CudnnHalfConv, "_fused_wins", lambda *_, **__: True)
    monkeypatch.setattr(flash_hacc, "_gpu", gpu)
