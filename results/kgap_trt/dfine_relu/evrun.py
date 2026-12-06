"""tools/eval_coco.py with the D-FINE ReLU conv rule switched off when DFINE_OLD=1 (A/B on the same tree)."""
import os, runpy, sys
if os.environ.get("DFINE_OLD") == "1":
    from fastforks.detection import _convs
    _convs._relu_fvm = lambda c: False
sys.path.insert(0, "tools")
sys.argv = ["tools/eval_coco.py", *sys.argv[1:]]
runpy.run_path("tools/eval_coco.py", run_name="__main__")
