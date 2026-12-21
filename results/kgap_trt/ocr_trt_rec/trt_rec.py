"""Like-for-like recogniser row (v5 and v6): fp16 TensorRT engine of the portable rec net vs the kernels rec at one batch shape.
usage: trt_rec.py REF [W] [B]   (default 6 x 3 x 48 x 2688: one PaddleX batch of 1080x1920 page lines)"""
import sys, time, statistics, tempfile, gc, json
from pathlib import Path
import torch, fastforks
from fastforks._core.export import TensorRTEngine, build_tensorrt, export_onnx
from fastforks._core.runner import Forward
ref = sys.argv[1]; W = int(sys.argv[2]) if len(sys.argv) > 2 else 2688; B = int(sys.argv[3]) if len(sys.argv) > 3 else 6
def med(f, n=15, warm=3):
    for _ in range(warm): f()
    ts = []
    for _ in range(n):
        torch.cuda.synchronize(); t = time.perf_counter(); f(); torch.cuda.synchronize(); ts.append(time.perf_counter() - t)
    return statistics.median(ts) * 1e3
x = torch.rand(B, 3, 48, W, device="cuda") * 2 - 1
row = {"ref": ref, "shape": [B, 3, 48, W]}
k = fastforks.load(ref, mode="kernels", device="cuda"); kr = k._runner
fn = kr._recognise_fp16 if hasattr(kr, "_recognise_fp16") else kr._recognise
kout = fn(x).float()
torch.cuda.reset_peak_memory_stats(); base = torch.cuda.memory_allocated()
row["kernels_ms"] = round(med(lambda: fn(x)), 2)
row["kernels_peak_mb"] = round((torch.cuda.max_memory_allocated() - base) / 2**20)
del k, kr, fn; gc.collect(); torch.cuda.empty_cache()
if ref.startswith("ppocrv6"):
  from fastforks.ocr.models.ppocrv6 import net as v6net  # export: shapes as host ints (`.tolist()` of a traced tensor breaks torch.export)
  _sl, _st = v6net._OPS["slice"], v6net._OPS["stack"]
  def _slice(x, starts, ends, *, axes, decrease_axis, **kw):
      if isinstance(x, list):
          out = x[v6net._ints(starts)[0]:v6net._ints(ends)[0]]
          return out[0] if decrease_axis else out
      return _sl(x, starts, ends, axes=axes, decrease_axis=decrease_axis, **kw)
  v6net._OPS.update(shape64=lambda x: list(x.shape), slice=_slice,
                    stack=lambda xs, *, axis: _st(xs, axis=axis) if any(isinstance(x, torch.Tensor) for x in xs) else [v for x in xs for v in (x if isinstance(x, list) else [x])])
p = fastforks.load(ref, mode="portable", device="cuda", dtype="float16"); pr = p._runner
pr.module = lambda: Forward(pr.rec, lambda net, x: net(x.half()).float())
with tempfile.TemporaryDirectory(prefix="ff-trt-") as tmp:
    t0 = time.perf_counter(); onnx = export_onnx(p, Path(tmp) / "rec.onnx", 48, W, batch=B); row["onnx_s"] = round(time.perf_counter() - t0, 1)
    del p, pr; gc.collect(); torch.cuda.empty_cache()
    t0 = time.perf_counter(); eng = build_tensorrt(onnx, Path(tmp) / "rec.engine"); row["build_s"] = round(time.perf_counter() - t0, 1)
    free0 = torch.cuda.mem_get_info()[0]
    e = TensorRTEngine(eng)
    out = e(x)
    row["trt_ms"] = round(med(lambda: e(x)), 2)
    row["trt_device_mb"] = round((free0 - torch.cuda.mem_get_info()[0]) / 2**20)
    o = out if isinstance(out, torch.Tensor) else next(iter(out.values()))
    o = o.float().reshape(kout.shape)
    row["max_abs_diff_vs_kernels"] = (o - kout).abs().max().item()  # v5 kernels return logits, portable probabilities: argmax only
    row["argmax_agree"] = (o.argmax(-1) == kout.argmax(-1)).float().mean().item()
print("ROW", json.dumps(row))
