"""cProfile of the cold first call (fresh process) of one ref/mode with speed_check's input: where the seconds go."""
import cProfile, importlib, io, pstats, sys, time
sys.path.insert(0, "tools")
import speed_check as sc
import torch

ref, mode = sys.argv[1], sys.argv[2]
job = next(j for j in sc.jobs([ref]) if j["mode"] == mode)
task = importlib.import_module(f"fastforks.{job['task']}")
m = task.load(ref, mode=mode, device="cuda"); torch.cuda.synchronize()
a, k = sc.lib_inputs(m, job["task"], ref, job["inputs"][0])
torch.cuda.synchronize()
pr = cProfile.Profile(); t0 = time.perf_counter(); pr.enable()
with torch.inference_mode():
    m(*a, **k)
torch.cuda.synchronize(); pr.disable(); first = time.perf_counter() - t0
t0 = time.perf_counter()
with torch.inference_mode():
    m(*a, **k)
torch.cuda.synchronize()
print(f"== {ref} {mode} input {job['inputs'][0]['label']} first {first:.3f}s second {time.perf_counter() - t0:.3f}s")
s = io.StringIO(); st = pstats.Stats(pr, stream=s); st.sort_stats("tottime").print_stats(18); st.sort_stats("cumulative").print_stats(40)
print("\n".join(l[:200] for l in s.getvalue().splitlines() if l.strip()))
