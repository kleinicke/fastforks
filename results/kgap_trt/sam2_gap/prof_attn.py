"""Decoder attention SDPA vs `_attention_math`, CUDA graphs off: median ms and the top CUDA kernels. usage: REF ..."""
import sys, statistics, time, warnings
import torch, fastforks
from torch.profiler import profile, ProfilerActivity
from fastforks._core.bench import BenchSize, bench_inputs
from fastforks._core.patch import base_type, override
from fastforks.promptable_segmentation.models.sam2 import model as sm
from fastforks.promptable_segmentation.models.sam2.net.transformer import Attention
warnings.filterwarnings("ignore")


def up_attn(self, q, k, v):
    return Attention.forward(self, q, k, v)


for ref in sys.argv[1:]:
    m = fastforks.load(ref, mode="kernels", device="cuda", cuda_graphs=False)
    args, kw = bench_inputs(m, BenchSize(1024, 1024, 1))
    print("###", ref, "args", [tuple(a.shape) if hasattr(a, "shape") else type(a).__name__ for a in args], {k: getattr(v, "shape", v) for k, v in kw.items()})
    with torch.inference_mode():
        for v in ("sdpa", "math", "sdpa", "math"):
            for mod in m._runner.net.sam_mask_decoder.modules():
                if base_type(mod) is Attention:
                    override(mod, sm._attention_math if v == "math" else up_attn)
            for _ in range(4): m(*args, **kw)
            ts = []
            for _ in range(15):
                torch.cuda.synchronize(); t = time.perf_counter(); m(*args, **kw); torch.cuda.synchronize(); ts.append(time.perf_counter() - t)
            print(v, round(statistics.median(ts) * 1e3, 3), "ms", flush=True)
        for v in ("sdpa", "math"):
            for mod in m._runner.net.sam_mask_decoder.modules():
                if base_type(mod) is Attention:
                    override(mod, sm._attention_math if v == "math" else up_attn)
            with profile(activities=[ProfilerActivity.CUDA]) as p:
                m(*args, **kw); torch.cuda.synchronize()
            print("--", v)
            print(p.key_averages().table(sort_by="self_cuda_time_total", row_limit=12, max_name_column_width=90))
