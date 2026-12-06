"""force_ab.py with the cotracker FAST_WINDOW gate set from WIN=1."""
import os, runpy
from fastforks.tracking.models.cotracker import model as cm

cm.FAST_WINDOW = os.environ.get("WIN") == "1"
runpy.run_path(os.path.expanduser("~/.cache/ff_r5_tmp/force_ab.py"), run_name="__main__")
