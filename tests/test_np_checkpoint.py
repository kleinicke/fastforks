"""The torch-free checkpoint reader matches torch's own loader."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from fastforks._core import np_checkpoint  # noqa: E402
from fastforks._core.errors import WeightsError  # noqa: E402
from fastforks._core.np_checkpoint import UnsupportedFormatError, load_arrays  # noqa: E402


def _state() -> dict[str, object]:
    base = torch.arange(24, dtype=torch.float32).reshape(2, 3, 4)
    return {
        "module.a": base,
        "module.view": base[:, 1, :],  # shares a's storage, strided, offset
        "module.t": base.permute(2, 0, 1),
        "module.h": torch.randn(5, dtype=torch.float16),
        "module.b": torch.randn(7).to(torch.bfloat16),
        "module.i": torch.arange(6, dtype=torch.int64),
        "module.m": torch.tensor([True, False]),
        "module.s": torch.tensor(3.5),
        "module.e": torch.zeros(0, 3),
        "note": "not a tensor",
    }


def _same(got: dict[str, np.ndarray], ref: dict[str, object], strip: str) -> None:
    keys = {k.removeprefix(strip) for k, v in ref.items() if isinstance(v, torch.Tensor)}
    assert set(got) == keys
    for k, v in got.items():
        want = ref[strip + k].float().numpy() if ref[strip + k].dtype == torch.bfloat16 else ref[strip + k].numpy()
        assert v.shape == want.shape
        np.testing.assert_array_equal(v, want)


def test_zip_matches_torch(tmp_path: Path) -> None:
    ref = _state()
    torch.save(ref, tmp_path / "m.pth")
    _same(load_arrays(tmp_path / "m.pth"), ref, "module.")


def test_nested_key(tmp_path: Path) -> None:
    ref = _state()
    torch.save({"model": ref, "epoch": 3}, tmp_path / "m.pt")
    _same(load_arrays(tmp_path / "m.pt", key="model", strip=""), ref, "")


def test_safetensors_matches(tmp_path: Path) -> None:
    safetensors = pytest.importorskip("safetensors.torch")
    ref = {k: v.contiguous() for k, v in _state().items() if isinstance(v, torch.Tensor) and v.numel()}
    safetensors.save_file(ref, str(tmp_path / "m.safetensors"))
    _same(load_arrays(tmp_path / "m.safetensors", strip=""), ref, "")


def test_unsafe_global_refused(tmp_path: Path) -> None:
    import collections  # noqa: PLC0415

    torch.save({"x": collections.Counter()}, tmp_path / "m.pth")
    with pytest.raises(UnsupportedFormatError, match="allow-list"):
        load_arrays(tmp_path / "m.pth")


def test_legacy_and_script_left_to_torch(tmp_path: Path) -> None:
    (tmp_path / "bad.pth").write_bytes(b"\x80\x02}q\x00.")
    with pytest.raises(UnsupportedFormatError):
        load_arrays(tmp_path / "bad.pth")
    with pytest.raises(UnsupportedFormatError):
        load_arrays(Path(__file__).parent / "data" / "torchscript.pt2")


def test_imports_no_torch() -> None:
    import subprocess  # noqa: PLC0415

    code = "import sys; from fastforks._core import np_checkpoint; assert 'torch' not in sys.modules, 'torch imported'"
    subprocess.run([sys.executable, "-c", code], check=True)


@pytest.mark.parametrize(
    "args", [(0, (11,), (1,)), (8, (3,), (1,)), (0, (2, 2), (9, 1)), (0, (3,), (-1,)), (-1, (1,), (1,)), (10, (), ())]
)
def test_a_tensor_outside_its_storage_is_refused(args: tuple) -> None:
    storage = np_checkpoint._Storage(np.float32, np.arange(10, dtype=np.float32), bf16=False)
    with pytest.raises(WeightsError, match="outside its storage"):
        np_checkpoint._rebuild_tensor(storage, *args)
    assert np_checkpoint._rebuild_tensor(storage, 4, (2, 3), (3, 1)).tolist() == [[4, 5, 6], [7, 8, 9]]


@pytest.mark.parametrize("dtype", [np.float16, np.float32, np.float64])
def test_np32_reads_the_wrapped_arrays_of_ppocrv6(dtype: type) -> None:
    from fastforks.ocr.models.ppocrv6.prog import Arr  # noqa: PLC0415

    a = np.arange(6, dtype=dtype).reshape(2, 3)
    got = np_checkpoint.np32(Arr(a))
    assert got.dtype == np_checkpoint.np32(a).dtype
    assert np.array_equal(got, a)
