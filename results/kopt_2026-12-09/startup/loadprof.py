"""cProfile of `load` (cold process) for one task model / mode: total wall time and the top cumulative entries."""
import cProfile, importlib, pstats, sys, time, torch
task, ref, mode = sys.argv[1:4]
torch.cuda.init(); torch.zeros(1, device="cuda")
mod = importlib.import_module(f"fastforks.{task}")
t0 = time.perf_counter()
pr = cProfile.Profile(); pr.enable()
m = mod.load(ref, mode=mode, device="cuda"); torch.cuda.synchronize()
pr.disable()
print(f"{ref} {mode}: load {time.perf_counter() - t0:.2f} s")
pstats.Stats(pr).sort_stats("cumulative").print_stats(28)
