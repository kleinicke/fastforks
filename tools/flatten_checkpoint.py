"""A torch pickle checkpoint -> a flat safetensors file (same tensors, same dtypes), read safely.

    python tools/flatten_checkpoint.py IN.pth OUT.safetensors [--key K ...] [--strip PREFIX]

The file is read with `torch.load(weights_only=True)`: only tensors and plain containers are unpickled, nothing is
executed. `--key` names the entry that holds the state dict (several for nested entries, e.g. `--key ema --key module`),
`--strip` is the prefix removed from every key (the `DataParallel` `module.`); these are the arguments the fastforks
loader of the model passes (`Runner.state_dict`). The output holds the tensors under their (stripped) names; tensors
that share storage are written as separate copies. Deterministic. `tools/convert_fp16.py` then makes the float16 copy.
Prints one JSON line.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while b := f.read(1 << 24):
            h.update(b)
    return h.hexdigest()


def sort_metadata(path: Path) -> None:
    """Stabilize the input hash of convert_fp16. safetensors writes metadata in random hash-map order."""
    with path.open("r+b") as f:
        size = int.from_bytes(f.read(8), "little")
        header = json.loads(f.read(size))
        header["__metadata__"] = dict(sorted(header["__metadata__"].items()))
        data = json.dumps(header, ensure_ascii=False, separators=(",", ":")).encode()
        if len(data) > size:
            msg = "Canonical safetensors header exceeds its original space"
            raise ValueError(msg)
        f.seek(8)
        f.write(data.ljust(size))


def flatten(src: Path, dst: Path, key: tuple[str, ...] = (), strip: str = "") -> dict:
    import torch  # noqa: PLC0415
    from safetensors.torch import save_file  # noqa: PLC0415

    ckpt = torch.load(src, map_location="cpu", mmap=True, weights_only=True)
    for k in key:
        ckpt = ckpt[k]
    state, skipped = {}, []
    for k, v in ckpt.items():
        name = k.removeprefix(strip) if strip else k
        if torch.is_tensor(v):
            state[name] = v.detach().contiguous().clone()
        else:
            skipped.append(k)
    save_file(state, str(dst), metadata={"format": "pt", "fastforks_flat_from": _sha256(src)})
    sort_metadata(dst)
    return {"in": str(src), "out": str(dst), "tensors": len(state), "non_tensor_entries": skipped}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n", maxsplit=1)[0])
    ap.add_argument("src", type=Path)
    ap.add_argument("dst", type=Path)
    ap.add_argument("--key", action="append", default=[])
    ap.add_argument("--strip", default="")
    a = ap.parse_args()
    print(json.dumps(flatten(a.src, a.dst, tuple(a.key), a.strip)))


if __name__ == "__main__":
    main()
