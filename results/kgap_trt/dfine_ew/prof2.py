"""Kernels-mode eager profile of one DETR-family ref: GPU time per module scope and per aten op + input shape.
usage: prof2.py REF H W"""
import sys, warnings
import torch, fastforks
from torch.profiler import profile, ProfilerActivity, record_function
from fastforks._core.bench import BenchSize, bench_inputs
warnings.filterwarnings("ignore")
ref, h, w = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
m = fastforks.load(ref, mode="kernels", device="cuda", cuda_graphs=False)
net = m._runner.net
scopes = {"backbone.embedder": net.backbone.embedder}
for i, s in enumerate(net.backbone.encoder.stages): scopes[f"backbone.stage{i}"] = s
for n in ("encoder_input_proj", "encoder", "decoder_input_proj", "enc_output", "enc_score_head", "enc_bbox_head"):
    scopes[n] = getattr(net, n)
for i, l in enumerate(net.decoder.layers): scopes[f"dec.layer{i}"] = l
for n in ("query_pos_head", "pre_bbox_head", "bbox_embed", "class_embed", "lqe"):
    scopes[f"dec.{n}"] = getattr(net.decoder, n)
ctx = {}
def pre(name):
    def f(mod, inp): ctx[name] = record_function("SCOPE " + name); ctx[name].__enter__()
    return f
def post(name):
    def f(mod, inp, out): ctx.pop(name).__exit__(None, None, None)
    return f
for n, mod in scopes.items():
    if isinstance(mod, torch.nn.ModuleList):
        for j, c in enumerate(mod): c.register_forward_pre_hook(pre(f"{n}.{j}")); c.register_forward_hook(post(f"{n}.{j}"))
    else:
        mod.register_forward_pre_hook(pre(n)); mod.register_forward_hook(post(n))
args, kw = bench_inputs(m, BenchSize(h, w, 1))
with torch.inference_mode():
    m._runner.release_graphs() if hasattr(m._runner, "release_graphs") else None
    for _ in range(3): m(*args, **kw)
    with profile(activities=[ProfilerActivity.CUDA, ProfilerActivity.CPU], record_shapes=True) as p:
        m(*args, **kw); torch.cuda.synchronize()
ka = p.key_averages()
print(f"### {ref} scopes (GPU ms, device total)")
for e in sorted([e for e in ka if e.key.startswith("SCOPE ")], key=lambda e: -e.device_time_total):
    print(f"{e.device_time_total/1e3:8.3f} {e.count:3d}x {e.key[6:]}")
print(f"### {ref} aten ops by shape (self GPU ms)")
rows = [e for e in p.key_averages(group_by_input_shape=True) if e.key.startswith("aten::") and e.self_device_time_total > 0]
for e in sorted(rows, key=lambda e: -e.self_device_time_total)[:45]:
    print(f"{e.self_device_time_total/1e3:8.3f} {e.count:3d}x {e.key:28s} {str(e.input_shapes)[:150]}")
