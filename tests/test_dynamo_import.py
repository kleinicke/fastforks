"""The first `torch._dynamo` import (kernels load, `compile()`) does not pin the caller's frames in a cycle."""

from __future__ import annotations

import subprocess
import sys

import pytest

SCRIPT = """
import gc, sys, weakref
import torch
import fastforks._core.model
assert "torch._dynamo" not in sys.modules, "import fastforks must not import dynamo"
class Held: pass
def load():
    held = Held()  # stands for the model in `Model.__init__` / `compile()`
    {call}
    return weakref.ref(held)
gc.disable()
ref = load()
assert "torch._dynamo" in sys.modules
print("freed" if ref() is None else "pinned")
"""


def _run(call: str) -> str:
    out = subprocess.run([sys.executable, "-c", SCRIPT.format(call=call)], capture_output=True, text=True, check=True)
    return out.stdout.strip()


@pytest.mark.slow
def test_first_dynamo_import_frees_the_caller():
    assert _run("import torch._dynamo.utils") == "freed"


@pytest.mark.slow
def test_first_torch_import_frees_the_caller():
    """`import fastforks; model = load(...); del model` in a process that has not imported torch."""
    script = """
import gc, sys, weakref
from fastforks._core.arguments import typo_checked_load
assert "torch" not in sys.modules
class Model: pass
@typo_checked_load
def load(model):
    import torch, torchvision
    return Model()
def main():
    model = load("")
    return weakref.ref(model)
gc.disable()
print("freed" if main()() is None else "pinned")
"""
    out = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "freed"


EAGER = """
import sys, torch
from fastforks._core import lazy, model
from fastforks.shared import seginfer
assert "torch._dynamo" not in sys.modules, "import seginfer must not import dynamo"
assert lazy._AFTER["torch._dynamo"], "the eager label step waits for dynamo"
scores, sizes = torch.randn(1, 5, 4, 6), [(8, 12)]
want = seginfer.upsample_argmax(scores, sizes)
assert "torch._dynamo" not in sys.modules, "an eager call must not import dynamo"
class Kernels:  # a kernels runner: its entry point is opaque to dynamo
    compiled_methods = ("__call__",)
    def __call__(self, x):
        frames.append(torch.compiler.is_compiling())
        return x + 1
runner = Kernels()
model._kernels_entry_points(runner)
assert "torch._dynamo" not in sys.modules, "a kernels load must not import dynamo"
frames = []
def count(fn):
    def run(*a, **k):
        frames.append(torch.compiler.is_compiling())
        return fn(*a, **k)
    return run
torch.nn.functional.interpolate = count(torch.nn.functional.interpolate)  # `_argmax` calls it through `F`
got = torch.compile(lambda s: seginfer.upsample_argmax(s, sizes), backend="eager")(scores)  # imports dynamo
assert "torch._dynamo" not in lazy._AFTER, "the import armed every waiting wrapper"
assert torch.equal(got, want)
assert torch.equal(torch.compile(lambda x: runner(x) * 2, backend="eager")(scores), (scores + 1) * 2)
print("eager" if frames == [False, False] else f"traced {frames}")
"""


@pytest.mark.slow
def test_loads_leave_dynamo_out_and_its_import_arms_the_eager_wrappers():
    out = subprocess.run([sys.executable, "-c", EAGER], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "eager"


TORCHVISION = """
import sys, torch
from fastforks._core.lazy import import_torchvision
ops = import_torchvision("torchvision.ops")
assert "torch._dynamo.utils" not in sys.modules, "importing torchvision must not import dynamo"
boxes = [torch.tensor([[0.0, 0.0, 4.0, 4.0]])]
x = torch.arange(64.0).view(1, 1, 8, 8)
want = ops.roi_align(x, boxes, 2)
torch.use_deterministic_algorithms(True)
assert torch.equal(ops.roi_align(x, boxes, 2), want)
sys.modules["torchvision.ops.roi_align"].is_compile_supported("cpu")  # what deterministic mode asks on a GPU
assert "torch._dynamo" in sys.modules
print("ok")
"""


@pytest.mark.slow
def test_torchvision_is_imported_without_dynamo():
    pytest.importorskip("torchvision")
    out = subprocess.run([sys.executable, "-c", TORCHVISION], capture_output=True, text=True, check=False)
    assert out.stdout.strip() == "ok", out.stderr
