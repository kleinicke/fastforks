"""force_ab.py with the cas_gwcnet FAST_VOLUME gate set from VOL=1."""
import os, runpy
from fastforks.stereo.models.cas_gwcnet import model as cm

cm.FAST_VOLUME = os.environ.get("VOL") == "1"
runpy.run_path(os.path.expanduser("~/.cache/ff_r5_tmp/force_ab.py"), run_name="__main__")
