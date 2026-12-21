"""A torch or registry checkpoint -> a flat safetensors file (same tensors, same dtypes), read safely.

    python tools/flatten_checkpoint.py IN.pth OUT.safetensors [--key K ...] [--strip PREFIX]

By default, read with `torch.load(weights_only=True)`: only tensors and plain containers are unpickled, nothing is
executed. `--key` names the entry that holds the state dict (several for nested entries, e.g. `--key ema --key module`),
`--strip` is the prefix removed from every key (the `DataParallel` `module.`); these are the arguments the fastforks
loader of the model passes (`Runner.state_dict`). The output holds the tensors under their (stripped) names; tensors
that share storage are written as separate copies. Deterministic. `tools/convert_fp16.py` then makes the float16 copy.
Prints one JSON line.

With `--ref REF`, use the installed FastForks checkout and its restricted reader for a matching, hash-pinned
RF-DETR, Any2Full, WAFT-Stereo or BootsTAPNext checkpoint. This selects the model weights and excludes training state.
For BootsTAPNext, map JAX arrays to PyTorch layout and omit the generated query position table.
The registry supplies the key and prefix in this mode.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import zipfile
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


def _registry_state(src: Path, ref: str, digest: str) -> dict:
    """Read only a known model's exact published checkpoint with the same restricted globals as inference."""
    from fastforks._core import registry  # noqa: PLC0415
    from fastforks._core.checkpoint import Inert, load_state_dict  # noqa: PLC0415

    card, variant = registry.resolve_any(ref)
    if len(variant.weights) != 1 or variant.weights[0].sha256 != digest:
        msg = f"{ref}: expected the original single-file checkpoint with the SHA-256 recorded on its card"
        raise ValueError(msg)
    if card.family in {"rfdetr", "rfdetr_keypoint"}:
        return load_state_dict(src, key="model", strip="", extra={("argparse", "Namespace"): Inert})
    if card.family == "any2full":
        from fastforks.depth.models.any2full.model import EXTRA  # noqa: PLC0415

        return load_state_dict(src, key="state_dict", extra=EXTRA)
    if card.family == "tapnext" and variant.ref == "tapnext@1":
        from fastforks.tracking.models.tapnext.net.tapnext import from_jax  # noqa: PLC0415

        state = from_jax(load_state_dict(src, strip=""))
        del state["query_pos_embed"]  # generated locally, independent of the checkpoint
        return state
    if card.family == "waft_stereo":
        from fastforks.stereo.models.waft_stereo.model import _EXTRA  # noqa: PLC0415

        return load_state_dict(src, key="model", strip="", extra=_EXTRA)
    msg = f"{ref}: no restricted conversion recipe for {card.family}"
    raise ValueError(msg)


def flatten(src: Path, dst: Path, key: tuple[str, ...] = (), strip: str = "", *, ref: str | None = None) -> dict:
    import torch  # noqa: PLC0415
    from safetensors.torch import save_file  # noqa: PLC0415

    if ref is not None and (key or strip):
        msg = "--ref selects its own checkpoint keys and cannot be combined with --key or --strip"
        raise ValueError(msg)
    digest = _sha256(src)
    if ref is None:
        # Only the ZIP format supports mmap. Early releases such as DETR use legacy torch.save.
        ckpt = torch.load(src, map_location="cpu", mmap=zipfile.is_zipfile(src), weights_only=True)
        for k in key:
            ckpt = ckpt[k]
    else:
        ckpt = _registry_state(src, ref, digest)
    state, skipped = {}, []
    for k, v in ckpt.items():
        name = k.removeprefix(strip) if strip else k
        if torch.is_tensor(v):
            state[name] = v.detach().contiguous().clone()
        else:
            skipped.append(k)
    save_file(state, str(dst), metadata={"format": "pt", "fastforks_flat_from": digest})
    sort_metadata(dst)
    return {"in": str(src), "out": str(dst), "tensors": len(state), "non_tensor_entries": skipped}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n", maxsplit=1)[0])
    ap.add_argument("src", type=Path)
    ap.add_argument("dst", type=Path)
    ap.add_argument("--key", action="append", default=[])
    ap.add_argument("--strip", default="")
    ap.add_argument("--ref", help="use a hash-pinned FastForks model recipe for a checkpoint with training metadata")
    a = ap.parse_args()
    print(json.dumps(flatten(a.src, a.dst, tuple(a.key), a.strip, ref=a.ref)))


if __name__ == "__main__":
    main()
