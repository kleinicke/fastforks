"""Loading a checkpoint never stages the whole network in host RAM: mapped files, one tensor at a time to the device.

Each case runs in a fresh process on a synthetic 256 MB float32 checkpoint (16 tensors of 16 MB) and samples the
process's anonymous memory (`RssAnon`: mapped file pages are page cache, not counted). The resident inference build
casts and moves per tensor (`module.to(device, dtype)`, `assign_inference_weights(..., device)`), so its host peak is
about one tensor; the whole-network cast on the CPU (`module.half()`, then `.to(device)`) is the case it rules out.
"""

from __future__ import annotations

import copy
import subprocess
import sys

import pytest
import torch
from safetensors.torch import save_file

from fastforks.shared.sd2.net.clip_text import CLIPTextTransformer

SCRIPT = """
import sys, threading, time
from pathlib import Path
import torch
from torch import nn
from fastforks._core.checkpoint import load_state_dict, load_strict
from fastforks.multiview._weights import assign_inference_weights

path, case = sys.argv[1:]
cuda = torch.device("cuda")
if case.startswith("cuda"):
    torch.zeros(1, device=cuda)  # the CUDA context is not part of the load


def anon():
    with open("/proc/self/status") as f:
        return next(int(line.split()[1]) << 10 for line in f if line.startswith("RssAnon"))


def sample():
    while not done[0]:
        peak[0] = max(peak[0], anon())
        time.sleep(0.0005)


def net():
    with torch.device("meta"):
        return nn.Sequential(*[nn.Linear(2048, 2048, bias=False) for _ in range(16)])


net()  # what PyTorch imports for the first network is not part of the load
peak, done = [anon()], [False]
base = peak[0]
threading.Thread(target=sample, daemon=True).start()
sd = load_state_dict(Path(path))
m = net()
if case == "cuda_multiview":
    assign_inference_weights(m, dict(sd), cuda, ("",))
else:
    load_strict(m, sd, "synthetic", assign=True)
if case == "cpu_whole_cast":
    m.half()
elif case == "cuda_half":
    m.to(cuda, torch.float16)
done[0] = True
time.sleep(0.01)
print((max(peak[0], anon()) - base) >> 20)
"""


def _growth_mb(path: str, case: str) -> int:
    out = subprocess.run([sys.executable, "-c", SCRIPT, path, case], capture_output=True, text=True, check=False)
    assert out.returncode == 0, out.stderr[-2000:]
    return int(out.stdout.split()[-1])


@pytest.fixture(scope="module", params=["safetensors", "pt"])
def checkpoint(request, tmp_path_factory):
    g = torch.Generator().manual_seed(0)
    sd = {f"{i}.weight": torch.randn(2048, 2048, generator=g) for i in range(16)}
    path = tmp_path_factory.mktemp("ckpt") / f"net.{request.param}"
    if request.param == "safetensors":
        save_file(sd, path)
    else:
        torch.save(sd, path)
    return str(path)


_NEEDS_PROC = pytest.mark.skipif(sys.platform != "linux", reason="reads the anonymous memory in /proc/self/status")


@_NEEDS_PROC
@pytest.mark.slow
@pytest.mark.parametrize(
    ("case", "bound_mb"),
    [
        ("cpu_assign", 16),  # mapped tensors assigned as they are (measured 0 MB)
        pytest.param("cuda_half", 40, marks=pytest.mark.gpu),  # one tensor cast at a time (measured 8 MB)
        pytest.param("cuda_multiview", 40, marks=pytest.mark.gpu),  # measured 16 MB
    ],
)
def test_load_host_peak_is_about_one_tensor(checkpoint, case, bound_mb):
    assert _growth_mb(checkpoint, case) <= bound_mb


@_NEEDS_PROC
@pytest.mark.slow
def test_whole_network_cast_on_the_host_is_detected(checkpoint):
    """The sampler sees the float16 host copy of the whole network (128 MB) that the resident builds avoid."""
    assert _growth_mb(checkpoint, "cpu_whole_cast") >= 100


def test_text_encoder_float32_one_part_at_a_time_matches_whole_cast():
    """`encode_float32` on a half-precision encoder is bit-identical to casting the whole encoder first."""
    torch.manual_seed(0)
    text = CLIPTextTransformer(vocab=64, dim=32, heads=2, depth=2, positions=8).half().eval()
    ids = torch.randint(0, 64, (1, 8))
    with torch.no_grad():
        want = copy.deepcopy(text).float()(ids)
    assert torch.equal(text.encode_float32(ids), want)
    assert all(p.is_meta for p in text.parameters())  # consumed: no float32 copy kept
