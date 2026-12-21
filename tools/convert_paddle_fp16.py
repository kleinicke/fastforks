"""Convert matrices of a Paddle inference parameter stream for FastForks CUDA FP16 inference.

    python tools/convert_paddle_fp16.py inference.json inference.pdiparams output.pdiparams [--keep PREFIX ...]

The JSON supplies tensor names and shapes. Preserve the stream layout and all unconverted records exactly.
The resulting file is for the FastForks reader. Paddle itself may require a matching modified PIR program.
Check the loaded tensors and outputs in both modes before pinning any conversion.
"""

from __future__ import annotations

import argparse
import json
import struct
from pathlib import Path

import numpy as np

from convert_fp16 import decide, sha256
from fastforks.shared.paddle_params import read

_HEADER = struct.Struct("<IQIi")  # version, LoD levels, tensor version, TensorDesc length
_FP32 = b"\x08\x05"  # TensorDesc.data_type = FP32
_FP16 = b"\x08\x04"


def convert(program: Path, params: Path, dst: Path, keep: tuple[str, ...] = ()) -> dict:
    """Write supported zero-LoD inference records. Check all names, shapes and precision before writing."""
    if dst.resolve() in (program.resolve(), params.resolve()):
        msg = "The destination must differ from both sources"
        raise ValueError(msg)
    arrays = read(program, params)
    for prefix in keep:
        if not prefix or not any(name.startswith(prefix) for name in arrays):
            msg = f"Unknown --keep prefix {prefix!r}"
            raise ValueError(msg)
    data = params.read_bytes()
    out = bytearray()
    pos = 0
    cast = []
    for name in sorted(arrays):
        arr = arrays[name]
        version, levels, tensor_version, size = _HEADER.unpack_from(data, pos)
        desc = pos + _HEADER.size
        start = desc + size
        end = start + arr.nbytes
        if version or levels or tensor_version or size < len(_FP32) or data[start:end] != arr.tobytes():
            msg = f"{name}: unsupported Paddle inference record"
            raise ValueError(msg)
        if arr.dtype == np.float32 and decide(name, arr, keep)[0]:
            if data[desc : desc + len(_FP32)] != _FP32:
                msg = f"{name}: expected the float32 type at the start of TensorDesc"
                raise ValueError(msg)
            out.extend(data[pos:desc])
            out.extend(_FP16)
            out.extend(data[desc + len(_FP32) : start])
            out.extend(arr.astype("<f2").tobytes())
            cast.append(name)
        else:
            out.extend(data[pos:end])
        pos = end
    if pos != len(data):
        msg = "Parameter record length mismatch"
        raise ValueError(msg)
    dst.write_bytes(out)
    return {
        "program_sha256": sha256(program),
        "in_sha256": sha256(params),
        "in_bytes": len(data),
        "out_sha256": sha256(dst),
        "out_bytes": len(out),
        "tensors": len(arrays),
        "cast": cast,
        "keep": list(keep),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("program", type=Path)
    parser.add_argument("params", type=Path)
    parser.add_argument("dst", type=Path)
    parser.add_argument("--keep", nargs="*", default=[])
    args = parser.parse_args()
    print(json.dumps(convert(args.program, args.params, args.dst, tuple(args.keep))))


if __name__ == "__main__":
    main()
