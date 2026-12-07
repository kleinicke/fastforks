"""prof.py (results/kgap_trt/rescan) with SEGON=lib,lib added to every card's kernels libs; same arguments."""
import os
import runpy
import sys

from fastforks._core import cards as _c

if os.environ.get("SEGON"):
    _o = _c.ModelCard.kernel_libs_on
    _x = tuple(os.environ["SEGON"].split(","))
    _c.ModelCard.kernel_libs_on = lambda s, d: (*_o(s, d), *_x)
sys.argv = [sys.argv[0], *sys.argv[1:]]
runpy.run_path(os.path.join(os.path.dirname(__file__), "../rescan/prof.py"), run_name="__main__")
