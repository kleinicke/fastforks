"""No float16 model keeps a BatchNorm whose running statistics overflow float16.

Some checkpoints hold BatchNorm running variances far beyond the float16 range (CFNet, CAS-GwcNet, DEFOM-Stereo, LAS2,
InSPyReNet, EfficientViT-SAM XL: up to 3e10). Cast to float16 unfolded, they become inf and the layer outputs zeros
or NaN; folded into the convolution before the cast (in float32) they are harmless. Every golden ref with a float16
CUDA path is loaded there (portable, and kernels where the card has it) and each BatchNorm left in the runner's modules
must have finite statistics and affine parameters.

`kernels` keeps its GPU load (its engines and the BatchNorms it keeps differ from portable's and exist only on CUDA).
`portable` is checked on the CPU: the float16 build is forced there (the runner's folds depend on the compute dtype, not
on the device), which skips the CUDA start-up of a GPU load.
Both skip a ref whose local checkpoint provably holds no BatchNorm running variance (safetensors header or an mmap'd
torch checkpoint: key names only, no weights read; 261 of 622 refs, the large BN-free ViTs that dominate the load time).
Any checkpoint that cannot be inspected is built and checked in full.
"""

from __future__ import annotations

import gc
import json
import os
import pickle

import pytest
import torch
from torch import nn

from fastforks._core import model as core_model
from fastforks._core import registry
from fastforks._core.errors import FastforksError, WeightsError
from test_golden import API, GOLDEN, TASK
from test_kernels_structure import held_modules

pytestmark = [pytest.mark.model, pytest.mark.slow]


def _bad_batchnorms(model: object) -> list[str]:
    """`name: tensor` of every half-precision BatchNorm tensor with a non-finite value."""
    bad = []
    for root in held_modules(model._runner):
        for name, m in root.named_modules():
            if not isinstance(m, nn.modules.batchnorm._BatchNorm):  # every BatchNorm1d / 2d / 3d
                continue
            for key, t in (*m.named_buffers(recurse=False), *m.named_parameters(recurse=False)):
                if t.is_floating_point() and t.dtype != torch.float32 and not torch.isfinite(t).all():
                    bad.append(f"{name}.{key} ({int((~torch.isfinite(t)).sum())} non-finite)")
    return bad


def _is_var(key: str) -> bool:
    return "var" in key.rsplit(".", 1)[-1]  # running_var, moving_variance, bn.var ...


def _has_bn_stats(path) -> bool | None:
    """Whether the checkpoint holds BatchNorm variances (key names only); None when it cannot be inspected."""
    if path.suffix in (".json", ".txt"):
        return False
    if path.suffix == ".safetensors":
        with path.open("rb") as f:
            header = f.read(int.from_bytes(f.read(8), "little"))
        return any(_is_var(k) for k in json.loads(header))
    if path.suffix in (".pt", ".pth", ".bin", ".ckpt"):
        try:
            obj = torch.load(path, map_location="cpu", mmap=True, weights_only=True)
        except (RuntimeError, ValueError, OSError, pickle.UnpicklingError, UserWarning):  # UserWarning: TorchScript
            return None

        def keys(o, depth=0):
            for k, v in o.items() if isinstance(o, dict) else ():
                if isinstance(k, str) and torch.is_tensor(v):
                    yield k
                elif depth < 3:
                    yield from keys(v, depth + 1)

        return any(_is_var(k) for k in keys(obj))
    return None


def _skip_without_bn(ref: str) -> None:
    card, variant = registry.resolve(TASK[ref], ref)
    try:
        found = [_has_bn_stats(p) for p in registry.weights(card, variant, allow_download=True)]
    except FastforksError:  # missing weights: the load below reports it
        return
    if None not in found and not any(found):
        pytest.skip(f"{ref}: the checkpoint has no BatchNorm statistics")


# GitHub CI has no weights cache: this test would download the weights of all 622 refs (hours), so it runs locally only.
@pytest.mark.skipif(bool(os.environ.get("CI")), reason="downloads every model's weights; run locally")
@pytest.mark.parametrize("ref", sorted(GOLDEN))
def test_fp16_batchnorm_stats_are_finite(ref, monkeypatch):
    card = API[TASK[ref]].model_card(ref)
    if card.portable_cuda_dtype != "float16":  # bfloat16 / float32 keep the float32 range
        pytest.skip(f"{ref} portable runs in {card.portable_cuda_dtype} on CUDA")
    _skip_without_bn(ref)
    cuda_dtype = core_model.compute_dtype
    monkeypatch.setattr(
        core_model,
        "compute_dtype",
        lambda card, runner, mode, device, **kw: (
            "float16" if device.type == "cpu" else cuda_dtype(card, runner, mode, device, **kw)
        ),
    )
    try:
        model = API[TASK[ref]].load(ref, mode="portable", device="cpu")
    except WeightsError as e:
        pytest.skip(f"{ref} weights not available: {e}")
    try:
        assert model.backend.dtype == "float16", f"{ref}: the forced float16 build ran in {model.backend.dtype}"
        bad = _bad_batchnorms(model)
        assert not bad, f"{ref}: fold these BatchNorms before the float16 cast: {bad[:5]}"
    finally:
        del model
        gc.collect()  # the next build must not start beside this one (the large models are several GB)


@pytest.mark.gpu
@pytest.mark.parametrize("ref", sorted(GOLDEN))
def test_fp16_batchnorm_stats_are_finite_kernels(ref):
    if not torch.cuda.is_available():
        pytest.skip("no CUDA")
    card = API[TASK[ref]].model_card(ref)
    if "kernels" not in card.modes:
        pytest.skip(f"{ref} has no kernels")
    if card.kernels_dtype_on(torch.device("cuda")) != "float16":  # bfloat16 / float32 keep the float32 range
        pytest.skip(f"{ref} kernels run in another dtype than float16")
    _skip_without_bn(ref)
    try:
        model = API[TASK[ref]].load(ref, mode="kernels", device="cuda")
    except WeightsError as e:
        pytest.skip(f"{ref} weights not available: {e}")
    try:
        bad = _bad_batchnorms(model)
        assert not bad, f"{ref} kernels: fold these BatchNorms before the float16 cast: {bad[:5]}"
    finally:
        del model
        torch.cuda.empty_cache()
