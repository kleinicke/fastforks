"""lineart/ab.sh adapter: ab.py REF H W OUT -> prof.py REF ${VMODE:-kernels} H W 0 OUT (no profile)."""
import os
import runpy
import sys

ref, h, w, out = sys.argv[1:5]
sys.argv = ["prof.py", ref, os.environ.get("VMODE", "kernels"), h, w, "0", out]
runpy.run_path(os.path.join(os.path.dirname(os.path.abspath(__file__)), "prof.py"), run_name="__main__")
