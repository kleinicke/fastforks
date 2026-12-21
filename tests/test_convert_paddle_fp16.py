"""Preserve Paddle's parameter order, unconverted values and program compatibility."""

import json
import struct

import numpy as np
import pytest

from convert_paddle_fp16 import convert
from fastforks.shared.paddle_params import read


def _stream(tmp_path):
    program, src = tmp_path / "inference.json", tmp_path / "inference.pdiparams"
    matrix = np.arange(6, dtype="<f4").reshape(2, 3) / 7
    values = {"z": matrix, "a": matrix[0], "b": matrix + 1, "overflow": matrix * 1e6}
    ops = [{"#": "p", "A": [0, 0, 0, k], "O": {"TT": {"D": [0, list(x.shape)]}}} for k, x in values.items()]
    program.write_text(json.dumps({"program": {"regions": [{"blocks": [{"ops": ops}]}]}}), encoding="utf-8")
    with src.open("wb") as stream:
        for _, x in sorted(values.items()):
            desc = bytes([8, 5, *[b for d in x.shape for b in (16, d)]])
            stream.write(struct.pack("<IQIi", 0, 0, 0, len(desc)) + desc + x.tobytes())
    return program, src, values


def test_paddle_round_trip(tmp_path):
    program, src, values = _stream(tmp_path)
    dst = tmp_path / "converted.pdiparams"
    report = convert(program, src, dst, ("b",))
    assert report["cast"] == ["z"]
    assert src.stat().st_size - dst.stat().st_size == values["z"].size * 2
    assert convert(program, src, dst, ("b",)) == report
    actual = read(program, dst)
    for k, value in values.items():
        expected = value.astype(np.float16) if k == "z" else value
        assert actual[k].dtype == expected.dtype
        np.testing.assert_array_equal(actual[k], expected)


def test_paddle_rejects_bad_inputs_before_writing(tmp_path):
    program, src, _ = _stream(tmp_path)
    dst = tmp_path / "converted.pdiparams"
    for path in (src, program):
        with pytest.raises(ValueError, match="destination"):
            convert(program, src, path)
    with pytest.raises(ValueError, match="Unknown"):
        convert(program, src, dst, ("missing",))
    src.write_bytes(src.read_bytes() + b"x")
    with pytest.raises(ValueError, match="trailing"):
        convert(program, src, dst)
    assert not dst.exists()
