"""Compare sam3.pt and sam3.1_multiplex.pt checkpoint keys (mmap, CPU, no model build)."""
import collections, sys, torch
D = "/home/florian/projects/data/gated_models/"
def load(p):
    sd = torch.load(p, map_location="cpu", mmap=True, weights_only=True)
    return sd.get("model", sd)
a, b = load(D + "sam3/sam3.pt"), load(D + "sam3.1/sam3.1_multiplex.pt")
def pre(k, n=2): return ".".join(k.split(".")[:n])
for name, sd in (("sam3", a), ("sam3.1", b)):
    c = collections.Counter(pre(k) for k in sd); n = sum(v.numel() for v in sd.values())
    print(f"== {name}: {len(sd)} keys, {n/1e6:.1f} M params, dtypes {collections.Counter(str(v.dtype) for v in sd.values())}")
    for k, v in sorted(c.items()): print(f"   {k}: {v}")
common = a.keys() & b.keys()
same = sum(1 for k in common if a[k].shape == b[k].shape and torch.equal(a[k], b[k]))
shape = [k for k in common if a[k].shape != b[k].shape]
print(f"common {len(common)}, bit-identical {same}, shape differs {len(shape)}")
for k in shape[:20]: print("  shape", k, tuple(a[k].shape), tuple(b[k].shape))
diffpre = collections.Counter(pre(k, 3) for k in common if a[k].shape == b[k].shape and not torch.equal(a[k], b[k]))
print("values differ by prefix:", dict(sorted(diffpre.items())))
print("only sam3:", dict(collections.Counter(pre(k, 3) for k in a.keys() - b.keys())))
print("only sam3.1:", dict(collections.Counter(pre(k, 3) for k in b.keys() - a.keys())))
print("--- detector-only key diffs (full)")
for k in sorted((a.keys() - b.keys())):
    if k.startswith("detector"): print("  -", k, tuple(a[k].shape))
for k in sorted((b.keys() - a.keys())):
    if k.startswith("detector"): print("  +", k, tuple(b[k].shape))
print("--- tracker.model top-level groups")
print(dict(collections.Counter(".".join(k.split(".")[2:4]) for k in b if k.startswith("tracker.model"))))
