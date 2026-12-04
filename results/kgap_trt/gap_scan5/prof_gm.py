"""prof.py with gmflow's FUSED_MATCH on (the gated gmflow_match kernel). usage: prof_gm.py REF ..."""
import runpy, sys
from fastforks.flow.models.gmflow import model as gm
gm.FUSED_MATCH = True
runpy.run_path("results/kgap_trt/gap_scan2/prof.py", run_name="__main__")
