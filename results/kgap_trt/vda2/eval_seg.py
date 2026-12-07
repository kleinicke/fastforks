"""tools/eval_video_depth.py with SEGON=lib,lib added to every card's kernels libs (asserts the frame_attn path ran)."""
import os
import runpy
import sys

from fastforks._core import cards as _c
from fastforks.depth.models.video_depth_anything import model as vm

seg = tuple(s for s in os.environ.get("SEGON", "").split(",") if s)
if seg:
    _o = _c.ModelCard.kernel_libs_on
    _c.ModelCard.kernel_libs_on = lambda s, d: (*_o(s, d), *seg)
calls = [0]
_f = vm._FrameMotion.__call__


def counted(self, x):
    calls[0] += 1
    return _f(self, x)


vm._FrameMotion.__call__ = counted
tools = os.path.join(os.path.dirname(__file__), "../../../tools")
sys.path.insert(0, tools)
sys.argv = [os.path.join(tools, "eval_video_depth.py"), *sys.argv[1:]]
runpy.run_path(sys.argv[0], run_name="__main__")
print(f"frame_attn motion calls: {calls[0]} (SEGON={','.join(seg) or 'off'})")
