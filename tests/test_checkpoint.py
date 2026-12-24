"""The restricted checkpoint reader: reads real checkpoint shapes, refuses everything else."""

from __future__ import annotations

import collections
import pickle
import sys
import threading
import types
import zipfile

import numpy as np
import pytest
import torch

from fastforks._core import checkpoint
from fastforks._core.checkpoint import NUMPY_ARRAYS, Inert, SafetensorsReader, load_state_dict, restricted_load
from fastforks._core.errors import WeightsError


class _Bad:
    """Pickles as `OrderedDict(3)`: an allowed global with arguments it cannot take."""

    def __reduce__(self):
        return (collections.OrderedDict, (3,))


class _Payload:
    """Pickles as `exec(<code>)`: what a hostile checkpoint would do."""

    def __init__(self, code: str) -> None:
        self.code = code

    def __reduce__(self):
        return (exec, (self.code,))


# Both readers: torch's `weights_only` one (no extra globals) and ours (any extra global).
_EXTRAS = [None, {("omegaconf.dictconfig", "DictConfig"): Inert}]


@pytest.mark.parametrize("extra", _EXTRAS)
@pytest.mark.parametrize("zip_format", [True, False])
def test_exec_payload_is_refused_and_does_nothing(tmp_path, zip_format, extra):
    marker = tmp_path / "pwned"
    path = tmp_path / "evil.pth"
    torch.save(
        {"model": {}, "x": _Payload(f"open({str(marker)!r}, 'w').write('x')")},
        path,
        _use_new_zipfile_serialization=zip_format,
    )
    with pytest.raises(WeightsError, match=r"not on the allow-list|cannot read the checkpoint safely"):
        restricted_load(path, extra)
    assert not marker.exists()


@pytest.mark.parametrize("extra", _EXTRAS)
def test_other_builtins_and_unknown_globals_are_refused(tmp_path, extra):
    # torch's `weights_only` reader allows the harmless `Counter` / `slice`; our table allows neither.
    harmless = (collections.Counter(a=1), slice(1, 2)) if extra else ()
    for obj in (_Payload("1"), *harmless):
        torch.save({"o": obj}, tmp_path / "x.pth")
        with pytest.raises(WeightsError):
            restricted_load(tmp_path / "x.pth", extra)


@pytest.mark.parametrize("zip_format", [True, False])
def test_state_dict_key_and_strip(tmp_path, zip_format):
    w = torch.arange(4.0)
    path = tmp_path / "ckpt.pth"
    torch.save(
        {"model": {"module.a": w, "module.b": w + 1}, "epoch": 3}, path, _use_new_zipfile_serialization=zip_format
    )
    sd = load_state_dict(path, key="model")
    assert list(sd) == ["a", "b"]
    assert torch.equal(sd["b"], w + 1)
    assert list(load_state_dict(path, key="model", strip="")) == ["module.a", "module.b"]
    with pytest.raises(WeightsError, match=r"no entry.*torch\.save"):
        load_state_dict(path, key="state_dict")
    with pytest.raises(WeightsError, match="expected a state dict"):
        load_state_dict(path, key="epoch")


@pytest.mark.parametrize(("zip_format", "mmap"), [(True, True), (False, False)])
def test_zip_files_are_mmapped_legacy_files_are_read(tmp_path, monkeypatch, zip_format, mmap):
    path = tmp_path / "ckpt.pth"
    torch.save({"a": torch.zeros(4)}, path, _use_new_zipfile_serialization=zip_format)
    seen = {}
    real = torch.load

    def spy(*args, **kwargs):
        seen.update(kwargs)
        assert mmap or not kwargs["weights_only"]  # PyTorch 2.16 refuses the legacy format there
        return real(*args, **kwargs)

    monkeypatch.setattr(torch, "load", spy)
    assert restricted_load(path)["a"].shape == (4,)
    assert seen["mmap"] is mmap


def test_extra_globals_and_inert_stubs(tmp_path, monkeypatch):
    class Config:
        """Stands for a saved config class the checkpoint carries."""

    mod = types.ModuleType("some_config")
    mod.__dict__["Config"] = Config
    Config.__module__, Config.__qualname__ = "some_config", "Config"
    monkeypatch.setitem(sys.modules, "some_config", mod)
    path = tmp_path / "ckpt.pth"
    torch.save({"model": {"w": torch.ones(2)}, "cfg": Config()}, path)
    monkeypatch.delitem(sys.modules, "some_config")
    with pytest.raises(WeightsError, match=r"some_config\.Config"):
        restricted_load(path)
    out = restricted_load(path, {("some_config", "Config"): Inert})
    assert isinstance(out["cfg"], Inert)
    assert torch.equal(out["model"]["w"], torch.ones(2))


def test_plain_pickle_of_numpy_arrays(tmp_path):
    """MegEngine `.mge` files: a pickled dict of numpy arrays, read without torch's reader; arrays become tensors."""
    path = tmp_path / "ckpt.mge"
    w = np.arange(6, dtype=np.float32).reshape(2, 3)
    path.write_bytes(pickle.dumps({"state_dict": collections.OrderedDict(a=w)}, protocol=4))
    with pytest.raises(WeightsError, match="plain pickle"):
        restricted_load(path)
    sd = load_state_dict(path, key="state_dict", extra=NUMPY_ARRAYS)
    assert torch.equal(sd["a"], torch.from_numpy(w))


def test_plain_pickle_exec_payload_is_refused(tmp_path):
    marker = tmp_path / "pwned"
    path = tmp_path / "evil.mge"
    path.write_bytes(pickle.dumps({"x": _Payload(f"open({str(marker)!r}, 'w').write('x')")}, protocol=4))
    with pytest.raises(WeightsError, match="not on the allow-list"):
        restricted_load(path, NUMPY_ARRAYS)
    assert not marker.exists()


def test_plain_pickle_arrays_are_checked(tmp_path):
    """Big-endian arrays are byte-swapped; object arrays and malformed states raise `WeightsError`."""
    path = tmp_path / "ckpt.mge"
    w = np.arange(6, dtype=">f4")
    path.write_bytes(pickle.dumps({"a": w}, protocol=4))
    sd = load_state_dict(path, extra=NUMPY_ARRAYS)
    assert torch.equal(sd["a"], torch.arange(6, dtype=torch.float32))
    path.write_bytes(pickle.dumps({"a": np.array([1, "x"], dtype=object)}, protocol=4))
    with pytest.raises(WeightsError, match=r"ckpt\.mge: a has dtype object"):
        load_state_dict(path, extra=NUMPY_ARRAYS)

    path.write_bytes(pickle.dumps({"a": _Bad()}, protocol=4))  # an allowed global called with bad arguments
    with pytest.raises(WeightsError, match="malformed checkpoint"):
        restricted_load(path, NUMPY_ARRAYS)


@pytest.mark.parametrize("name", ["model.safetensors", "ba73d3de"])
def test_safetensors_detected_by_content(tmp_path, name):
    """The download cache names weight files by hash, so safetensors files are recognized without their suffix."""
    from safetensors.torch import save_file  # noqa: PLC0415 - optional for the other tests

    path = tmp_path / name
    save_file({"a": torch.arange(4.0)}, path)
    assert torch.equal(load_state_dict(path)["a"], torch.arange(4.0))


def test_npz_detected_by_content_without_pickles(tmp_path):
    """JAX checkpoints come as `.npz` (TAPNext): arrays become tensors; object arrays (pickles) are refused."""
    path = tmp_path / "ba73d3de"  # the download cache's name
    with path.open("wb") as f:
        np.savez(f, **{"a/kernel": np.arange(6, dtype=np.float32).reshape(2, 3)})
    assert torch.equal(load_state_dict(path, strip="")["a/kernel"], torch.arange(6.0).reshape(2, 3))
    with path.open("wb") as f:
        np.savez(f, a=np.array([1, "x"], dtype=object))
    with pytest.raises(WeightsError, match="ba73d3de: Object arrays cannot be loaded"):
        load_state_dict(path)


class _Scripted(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.conv = torch.nn.Conv2d(3, 4, 3)
        self.head = torch.nn.Sequential(torch.nn.Linear(4, 2), torch.nn.BatchNorm1d(2))
        self.scale16 = torch.nn.Parameter(torch.randn(5, dtype=torch.float16))
        self.register_buffer("scale_slice", self.scale16.detach()[1::2])
        # script archives name `torch.UInt32Storage`, which torch has no class for (SAM 3D Body's MHR)
        self.register_buffer("index", torch.tensor([0, 1, 4_000_000_000], dtype=torch.int64).to(torch.uint32))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.conv(x).mean((2, 3))) + self.scale16.sum()


@pytest.mark.filterwarnings("ignore:`torch.jit.[a-z]*` is deprecated:FutureWarning")  # only to write the fixture
@pytest.mark.filterwarnings("ignore:`torch.jit.[a-z]*` is not supported in Python 3.14:FutureWarning")  # same
@pytest.mark.parametrize("split_storages", [False, True], ids=["whole-file", "storage-windows"])
def test_torchscript_archive_tensors_without_running_code(tmp_path, monkeypatch, split_storages):
    torch.manual_seed(0)
    path = tmp_path / "net.pt2"
    module = torch.jit.script(_Scripted().eval())
    torch.jit.save(module, path)
    monkeypatch.setattr(torch.jit, "load", lambda *_a, **_k: pytest.fail("TorchScript code was loaded"))
    if split_storages:
        monkeypatch.setattr(checkpoint, "_SCRIPT_WINDOW_BYTES", 1)
        sd = checkpoint.torchscript_state_dict(path, split_large_storages=True)
    else:
        sd = load_state_dict(path)
    ref = module.state_dict()
    assert sorted(sd) == sorted(ref)
    for k, v in ref.items():
        assert sd[k].dtype == v.dtype
        assert torch.equal(sd[k], v), k
    assert sd["scale_slice"].stride() == (2,)
    assert sd["scale_slice"].storage_offset() == 1
    sd["scale_slice"].fill_(7)
    torch.testing.assert_close(sd["scale16"][1::2], sd["scale_slice"], rtol=0, atol=0)
    assert torch.equal(load_state_dict(path)["scale_slice"], ref["scale_slice"])


def test_torchscript_archive_with_foreign_globals_is_refused(tmp_path):
    path = tmp_path / "bad.pt2"
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("bad/data.pkl", pickle.dumps(_Payload("raise SystemExit")))
        z.writestr("bad/code/__torch__/m.py", "")
    with pytest.raises(WeightsError, match="allow-list"):
        load_state_dict(path)


def test_safetensors_reader_reads_every_dtype_into_buffers(tmp_path):
    from safetensors.torch import save_file  # noqa: PLC0415 - only this test writes safetensors

    torch.manual_seed(0)
    sd = {
        "bf16": torch.randn(3, 5).bfloat16(),
        "f32": torch.randn(7),
        "f16": torch.randn(2, 2, 2).half(),
        "i64": torch.arange(4),
        "u8": torch.arange(6, dtype=torch.uint8),
        "bool": torch.tensor([True, False, True]),
        "empty": torch.zeros(0, 3),
    }
    path = tmp_path / "w"
    save_file(sd, path, metadata={"source": "test"})
    with SafetensorsReader(path) as f:
        assert sorted(f.keys()) == sorted(sd)
        for k, v in sd.items():
            assert f.dtype(k) == v.dtype
            assert f.shape(k) == v.shape
            assert torch.equal(f.get_tensor(k), v)
        buf = torch.full((40,), 255, dtype=torch.uint8)
        dst = buf[8 : 8 + 30].view(torch.bfloat16).view(3, 5)  # a view into a larger buffer, as `HostBlocks` passes
        assert f.read_into("bf16", dst) is dst
        assert torch.equal(dst, sd["bf16"])
        assert (buf[:8] == 255).all()
        assert (buf[38:] == 255).all()
        with pytest.raises(ValueError, match="cannot read"):
            f.read_into("bf16", torch.empty(3, 5))  # wrong dtype
        with pytest.raises(ValueError, match="cannot read"):
            f.read_into("f32", torch.empty(14)[::2])  # not contiguous


@pytest.mark.parametrize(
    ("resident", "prefetch", "readable"),
    [(True, False, True), (True, True, True), (False, False, True), (False, True, False), (False, True, True)],
)
def test_mapped_safetensors_filters_keys_and_keeps_the_file_unchanged(
    tmp_path, monkeypatch, resident, prefetch, readable
):
    from safetensors.torch import save_file  # noqa: PLC0415 - only this test writes safetensors

    path = tmp_path / "model.safetensors"
    weight = torch.arange(1, (1 << 18) + 1, dtype=torch.float32).reshape(512, 512)
    scale = torch.tensor([1, 2], dtype=torch.bfloat16)
    save_file({"encoder.weight": weight, "scale": scale, "unused": torch.zeros(1)}, path)
    names = {"encoder.weight": "weight", "scale": "scale"}
    original = checkpoint.np.memmap
    mappings = []

    def record_mapping(source, **kwargs):
        mappings.append(source.name)
        return original(source, **kwargs)

    monkeypatch.setattr(checkpoint.np, "memmap", record_mapping)

    def prefetch_checkpoint(source):
        reads.append(source.name)
        return readable

    reads = []
    monkeypatch.setattr(checkpoint, "_checkpoint_is_cached", lambda _source: resident)
    monkeypatch.setattr(checkpoint, "_prefetch_checkpoint", prefetch_checkpoint)
    state = checkpoint.load_mapped_safetensors(path, rename=names.get, prefetch_if_cold=prefetch)
    assert reads == ([str(path)] if prefetch and not resident else [])
    assert mappings == ([str(path)] if resident or (prefetch and readable) else [])
    assert state.keys() == set(names.values())
    assert torch.equal(state["weight"], weight)
    assert state["scale"].dtype == scale.dtype
    assert torch.equal(state["scale"], scale)
    state["weight"][0].zero_()
    assert torch.equal(load_state_dict(path)["encoder.weight"], weight)


def test_safetensors_reader_reads_from_threads(tmp_path):
    """`read_into` from several threads at once (`HostBlocks(workers=)`): each thread seeks its own handle."""
    import concurrent.futures  # noqa: PLC0415

    from safetensors.torch import save_file  # noqa: PLC0415 - only these tests write safetensors

    sd = {f"t{i}": torch.randn(1000 + i) for i in range(64)}
    path = tmp_path / "w"
    save_file(sd, path)
    with SafetensorsReader(path) as f:
        out = {k: torch.empty_like(v) for k, v in sd.items()}
        with concurrent.futures.ThreadPoolExecutor(8) as pool:
            list(pool.map(lambda k: f.read_into(k, out[k]), list(sd) * 3))
        assert all(torch.equal(out[k], v) for k, v in sd.items())
        assert torch.equal(f.get_tensor("t5"), sd["t5"])  # the opening thread's handle still works


def test_safetensors_reader_refuses_truncated_and_foreign_files(tmp_path):
    from safetensors.torch import save_file  # noqa: PLC0415 - only this test writes safetensors

    path = tmp_path / "w"
    save_file({"a": torch.ones(1000)}, path)
    cut = tmp_path / "cut"
    cut.write_bytes(path.read_bytes()[:-100])
    with pytest.raises(WeightsError, match="out of range"):
        SafetensorsReader(cut)
    other = tmp_path / "other"
    other.write_bytes(b"\xff" * 64)
    with pytest.raises(WeightsError, match="not a safetensors file"):
        SafetensorsReader(other)


def test_read_ahead_reads_a_plain_file_and_shares_the_thread(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = tmp_path / "weights.pth"
    path.write_bytes(b"x" * (3 << 20))
    seen: list[int] = []
    gate = __import__("threading").Event()

    def through(p, key) -> None:
        seen.append(1)
        gate.wait(5)

    monkeypatch.setattr(checkpoint, "_read_through", through)
    first = checkpoint.read_ahead(path)
    assert checkpoint.read_ahead(path) is first  # one read at a time per file
    gate.set()
    first.join(5)
    assert seen == [1]
    monkeypatch.undo()
    checkpoint.read_ahead(path).join(5)  # the real front-to-back read ends without an error


def test_read_ahead_files_reads_in_order_with_one_thread(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    paths = [tmp_path / name for name in ("text.pth", "unet.pth", "vae.pth")]
    for p in paths:
        p.write_bytes(b"x" * (1 << 20))
    seen: list[str] = []
    gate = __import__("threading").Event()

    def through(p, key) -> None:
        seen.append(p.name)
        gate.wait(5)

    monkeypatch.setattr(checkpoint, "_read_through", through)
    first = checkpoint.read_ahead_files(paths)
    assert checkpoint.read_ahead_files(paths) is first  # running: not started twice
    assert checkpoint.read_ahead(paths[1]) is first
    gate.set()
    first.join(5)
    assert seen == ["text.pth", "unet.pth", "vae.pth"]
    monkeypatch.undo()
    checkpoint.read_ahead_files(paths).join(5)  # the real reads end without an error


@pytest.mark.skipif(sys.platform != "linux", reason="Linux only")
def test_read_cold_reads_only_what_is_not_cached(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = tmp_path / "w.bin"
    path.write_bytes(b"x" * 1000)
    monkeypatch.setattr(checkpoint, "_COLD_CHUNK", 64)
    before = set(threading.enumerate())
    opened = []
    real = type(path).open
    monkeypatch.setattr(type(path), "open", lambda p, *a, **k: opened.append(p) or real(p, *a, **k))
    for cached, opens in ((True, 1), (False, 1 + 4)):
        monkeypatch.setattr(checkpoint, "_checkpoint_is_cached", lambda _f, cached=cached: cached)
        opened.clear()
        checkpoint.read_cold([path, tmp_path / "missing"])
        for t in set(threading.enumerate()) - before:
            t.join(5)
        assert opened.count(path) == opens
