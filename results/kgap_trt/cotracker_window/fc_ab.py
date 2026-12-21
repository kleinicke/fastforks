import os, runpy, sys
from fastforks.tracking.models.cotracker import model as m
m.FAST_WINDOW = True
m.FUSED_CORRELATION = os.environ.get("FC", "1") == "1"
runpy.run_path(os.path.expanduser("~/.cache/ff_r5_tmp/force_ab.py"), run_name="__main__")
