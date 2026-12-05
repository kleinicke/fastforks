"""tools/eval_coco.py with the D-FINE kernels changes switched off when DFINE_OLD=1 (A/B on the same tree)."""
import os, runpy, sys
if os.environ.get("DFINE_OLD") == "1":
    from fastforks.detection._convs import DepthwiseConvs
    from fastforks.detection.models.dfine import model as dm
    DepthwiseConvs.dense_fvm_no_relu = False
    dm.Kernels.fold_lab = False
sys.path.insert(0, "tools")
sys.argv = ["tools/eval_coco.py", *sys.argv[1:]]
runpy.run_path("tools/eval_coco.py", run_name="__main__")
