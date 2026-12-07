"""Print the HRNet kernels graph's add / upsample-add / relu chains (targets, shapes of users)."""
import sys
import torch
import fastforks
m = fastforks.load(sys.argv[1], mode="kernels", device="cuda")
r = m._runner if hasattr(m, "_runner") else m
fast = None
for obj in (r, getattr(r, "fast", None)):
    pass
import gc
gms = [o for o in gc.get_objects() if isinstance(o, torch.fx.GraphModule)]
for gm in gms:
    for n in gm.graph.nodes:
        if n.op == "call_function":
            t = getattr(n.target, "__name__", str(n.target))
            if t in ("add_upsampled", "add", "relu", "relu_", "iadd") or "add" in t:
                a = [getattr(x, "name", x) for x in n.args]
                print(n.name, t, a, "users", [u.name for u in n.users])
