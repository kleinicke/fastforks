"""Peak memory of one floor row with a given fastforks src tree (PYTHONPATH), HEAD's speed_check protocol."""

import importlib
import json
import sys

import torch

import speed_check

ref, task, mode, label, scene, tag = sys.argv[1:7]
torch.manual_seed(0)
model = importlib.import_module(f"fastforks.{task}").load(ref, mode=mode, device="cuda")  # card dtype, as speed_check
after_load = torch.cuda.memory_reserved() >> 20
args, kw = speed_check.lib_inputs(model, task, ref, {"label": label, "scene": scene})
values = speed_check.measure(lambda: model(*args, **kw))
keys = ("ms", "peak_first_alloc_mb", "peak_first_reserved_mb", "peak_alloc_mb", "peak_reserved_mb")
print(json.dumps({"tag": tag, "ref": ref, "mode": mode, "input": label, "after_load_reserved_mb": after_load,
                  **{k: values.get(k) for k in keys}}), flush=True)
