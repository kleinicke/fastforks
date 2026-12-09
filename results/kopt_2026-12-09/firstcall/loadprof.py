"""cProfile of `load(ref)` (default user settings): where the load time goes. usage: loadprof.py REF"""

import cProfile
import importlib
import pstats
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "tools"))
import speed_check as sc

ref = sys.argv[1]
task = importlib.import_module(f"fastforks.{sc.jobs([ref], ['portable'])[0]['task']}")
pr = cProfile.Profile()
pr.enable()
task.load(ref)
pr.disable()
st = pstats.Stats(pr)
print(f"### {ref}")
st.sort_stats("cumulative").print_stats(40)
