"""force_ab.py with the three stereo FUSED_TAIL gates set from TAIL=1."""
import os, runpy, sys
from fastforks.stereo.models.psmnet import regress as a
from fastforks.stereo.models.gwcnet import regress as b
from fastforks.stereo.models.cas_gwcnet import regress as c
for m in (a, b, c):
    m.FUSED_TAIL = os.environ.get("TAIL") == "1"
sys.argv = sys.argv[:1] + sys.argv[1:]
runpy.run_path(os.path.expanduser("~/.cache/ff_r5_tmp/force_ab.py"), run_name="__main__")
