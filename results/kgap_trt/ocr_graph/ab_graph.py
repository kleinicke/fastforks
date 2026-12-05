"""ab.py with the ppocrv6 detector graph limit set to GRAPH_PIXELS (env; default = unchanged), plus reserved memory.
usage: [GRAPH_PIXELS=n] ab_graph.py REF"""
import json
import os
import runpy
import sys

import torch

from fastforks.ocr.models.ppocrv6 import model as v6

if os.environ.get("GRAPH_PIXELS"):
    v6._DET_GRAPH_PIXELS = int(os.environ["GRAPH_PIXELS"])
sys.argv = ["ab.py", *sys.argv[1:]]
runpy.run_path(os.path.join(os.path.dirname(__file__), "..", "ocr_v5rec", "ab.py"), run_name="__main__")
print(json.dumps({"graph_pixels": v6._DET_GRAPH_PIXELS, "reserved_mib": round(torch.cuda.memory_reserved() / 2**20),
                  "max_reserved_mib": round(torch.cuda.max_memory_reserved() / 2**20),
                  "allocated_mib": round(torch.cuda.memory_allocated() / 2**20)}))
