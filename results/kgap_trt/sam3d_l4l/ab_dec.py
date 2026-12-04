"""sam-3d-body-dinov3-h kernels, 1 person, CUDA graphs on (forced: the measured workload): the decoder's linears in
float16 (fp32 accumulate, half weights cached) vs float32 (current). Variants: base; kv = the cross-attention key /
value projections of the 1024 image tokens only; all = every Linear in the decoder layers. Output diffs vs base.
usage: ab_dec.py"""
import json, statistics, time, warnings
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
warnings.filterwarnings("ignore")
import fastforks
from fastforks._core import linux_graph_defaults as lgd
from fastforks.pose.models.sam3dbody import net as N
from fastforks.shared.cuda_graphs import GraphCache

lgd.allows = lambda *a, **k: True
img = np.repeat(np.array(Image.open("/home/florian/.cache/ff_r5_tmp/sam3d/camera.png").convert("L"))[..., None], 3, -1)
image_t = torch.from_numpy(img).permute(2, 0, 1).float().div(255).contiguous().cuda()
boxes_t = torch.tensor([[0.0, 62.0, 335.0, 510.0]], device="cuda")
m = fastforks.load("sam-3d-body-dinov3-h", mode="kernels", device="cuda")
est = m._runner.estimator


def half_linear(lin, x):
    w = lin.__dict__.get("_w16")
    if w is None:
        w = lin._w16 = lin.weight.detach().half()
        lin._b16 = lin.bias.detach().half()
    return F.linear(x.half(), w, lin._b16).float()


orig_attn = N.Attention.forward
orig_ffn = N.FFN.forward


def attn_kv(self, query, key, value):
    b, n, _ = query.shape
    split = lambda x: x.reshape(x.shape[0], x.shape[1], N.HEADS, N.HEAD_DIM).transpose(1, 2)
    big = key.shape[1] > 256
    k = half_linear(self.k_proj, key) if big else self.k_proj(key)
    v = half_linear(self.v_proj, value) if big else self.v_proj(value)
    out = F.scaled_dot_product_attention(split(self.q_proj(query)), split(k), split(v))
    return self.proj(out.transpose(1, 2).reshape(b, n, -1))


def attn_all(self, query, key, value):
    b, n, _ = query.shape
    split = lambda x: x.reshape(x.shape[0], x.shape[1], N.HEADS, N.HEAD_DIM).transpose(1, 2)
    out = F.scaled_dot_product_attention(split(half_linear(self.q_proj, query)), split(half_linear(self.k_proj, key)),
                                         split(half_linear(self.v_proj, value)))
    return half_linear(self.proj, out.transpose(1, 2).reshape(b, n, -1))


def ffn_all(self, x):
    a, b = self.layers[0][0], self.layers[1]
    return half_linear(b, self.layers[0][1](half_linear(a, x)))


def setv(v):
    N.Attention.forward = {"base": orig_attn, "kv": attn_kv, "all": attn_all}[v]
    N.FFN.forward = ffn_all if v == "all" else orig_ffn
    est.graphs = {False: GraphCache(est._body, graphs=5), True: GraphCache(est._hand, graphs=1)}


def med(f, n=5, reps=7):
    for _ in range(3): f()
    torch.cuda.synchronize(); r = []
    for _ in range(reps):
        torch.cuda.synchronize(); t = time.perf_counter()
        for _ in range(n): f()
        torch.cuda.synchronize(); r.append((time.perf_counter() - t) / n * 1e3)
    return statistics.median(r)


KEYS = ("keypoints", "keypoints_3d", "vertices")
outs, res = {}, {}
with torch.inference_mode():
    for v in ("base", "kv", "all", "base", "kv", "all"):
        setv(v)
        call = lambda: m(image_t, boxes=boxes_t)
        torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
        t = med(call)
        o = call()
        outs.setdefault(v, {k: getattr(o, k).float().clone() for k in KEYS})
        res.setdefault(v, []).append(round(t, 2))
        res[v + "_peak_mb"] = (torch.cuda.max_memory_allocated() >> 20, torch.cuda.max_memory_reserved() >> 20)
diff = {}
for v in ("kv", "all"):
    for k in KEYS:
        d = (outs[v][k] - outs["base"][k]).abs().flatten()
        diff[f"{v}.{k}"] = {"mean": float(d.mean()), "p99": float(d.quantile(0.99)), "max": float(d.max())}
print("AB", json.dumps({"ms": res, "diff_vs_base": diff, "date": time.strftime("%Y-%m-%d"),
                        "gpu": torch.cuda.get_device_name()}, indent=1), flush=True)
