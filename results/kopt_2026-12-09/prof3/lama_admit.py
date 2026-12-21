"""Which field of the Linux graph admission rejects big-lama kernels 512x512 + mask."""
import os, torch
from fastforks import restoration
from fastforks.restoration._api import bench_inputs
from fastforks._core.bench import BenchSize
from fastforks._core import linux_graph_defaults as L
m = restoration.load("big-lama", mode="kernels", device="cuda")
a, k = bench_inputs(m, BenchSize(512, 512))
print("args", [type(x).__name__ for x in a], {kk: type(v).__name__ for kk, v in k.items()})
captured = {}
orig = L.allows
def spy(model, call=None):
    r = orig(model, call); captured.setdefault("calls", []).append((type(call).__name__, r)); captured["call"] = call; return r
L.allows = spy
import fastforks._core.model as M
M.linux_graph_defaults.allows = spy
m(*a, **k)
print("allows calls", captured.get("calls"))
call = captured.get("call")
dev = m._device
key = L._workload_key(m, call, dev)
print("key", key)
pins = [kk for kk in L.APPROVED if kk[0] == "big-lama@1"]
print("pins", pins)
prof = L.APPROVED.get(key)
print("options", m.options, "weights", m.weights, "builder", L._builder_matches(m.variant.ref), "std", L._standard_torch_settings(m), "mem", L._gpu_memory(dev) >= L._MEASURED_VRAM_CLASS)
print("kernels", tuple(sorted(m.backend.kernels)), "bweights", m.backend.weights)
print("profiles", prof)
import sys
alloc = torch.cuda.get_allocator_backend()
print("runtime", str(torch.__version__), L._gpu_name(dev), alloc, os.getenv("PYTORCH_ALLOC_CONF"), os.getenv("PYTORCH_CUDA_ALLOC_CONF"), os.getenv("TRITON_DEFAULT_FP_FUSION"), os.getenv("OMP_NUM_THREADS"), torch.get_num_threads())
print("ff_eager", hasattr(m._runner, "_ff_eager"), "arena", os.getenv("FASTFORKS_ARENA"))
