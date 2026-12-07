"""gap9/prof_vda.py with SEGON=lib,lib added to every card's kernels libs; same arguments."""
import os
import runpy

from fastforks._core import cards as _c

if os.environ.get("SEGON"):
    _o = _c.ModelCard.kernel_libs_on
    _x = tuple(os.environ["SEGON"].split(","))
    _c.ModelCard.kernel_libs_on = lambda s, d: (*_o(s, d), *_x)
runpy.run_path(os.path.join(os.path.dirname(__file__), "../gap9/prof_vda.py"), run_name="__main__")
