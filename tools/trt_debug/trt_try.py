"""trt_try.py REF H W TAG [opt_level] [ws_gib]: export (cached) + build with a full log; prints errors."""

import sys, os, importlib, time, tempfile
from pathlib import Path
import torch, tensorrt as trt

ref, H, W, tag = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
opt = int(sys.argv[5]) if len(sys.argv) > 5 else None
ws = float(sys.argv[6]) if len(sys.argv) > 6 else None
d = Path(os.environ["TMPDIR"])
onnx = d / f"{ref}_{H}x{W}.onnx"
if not onnx.exists():
    import fastforks

    task = None
    from fastforks._core import registry

    for t in registry.TASKS:
        try:
            task = importlib.import_module(f"fastforks.{t}")
            m = task.load(ref, mode="portable", device="cuda")
            break
        except Exception as e:
            task = None
    m.export_onnx(onnx, H, W, batch=1)
    del m
    torch.cuda.empty_cache()


class L(trt.ILogger):
    def __init__(s):
        trt.ILogger.__init__(s)
        s.f = open(d / f"{ref}_{tag}.log", "w")

    def log(s, sev, msg):
        s.f.write(f"{int(sev)} {msg}\n")
        if int(sev) <= 1:
            print("ERR", msg[:600], flush=True)


lg = L()
trt.init_libnvinfer_plugins(lg, "")
b = trt.Builder(lg)
net = b.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
p = trt.OnnxParser(net, lg)
assert p.parse_from_file(str(onnx))
c = b.create_builder_config()
if ws:
    c.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, int(ws * 2**30))
if opt is not None:
    c.builder_optimization_level = opt
for a in sys.argv[7:]:
    k, v = a.split("=")
    if k == "aux":
        c.max_aux_streams = int(v)
    if k == "tac":
        c.set_tactic_sources(int(v))
    if k == "flag":
        c.set_flag(getattr(trt.BuilderFlag, v))
c.profiling_verbosity = trt.ProfilingVerbosity.DETAILED
t = time.time()
plan = b.build_serialized_network(net, c)
print(tag, "plan", None if plan is None else plan.nbytes >> 20, "MB", round(time.time() - t), "s")
