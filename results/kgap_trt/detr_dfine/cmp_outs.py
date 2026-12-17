"""Bit-equality of two `ab_post.py` output files per ref (graph replay g* and eager e* on 8 COCO images).
usage: cmp_outs.py OUTDIR TAG_A TAG_B REF..."""
import sys

import torch

d, a, b, refs = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4:]


def leaves(o, p=""):
    if isinstance(o, torch.Tensor):
        yield p, o
    elif isinstance(o, dict):
        for k, v in o.items():
            yield from leaves(v, f"{p}.{k}")
    elif isinstance(o, (list, tuple)):
        for i, v in enumerate(o):
            yield from leaves(v, f"{p}[{i}]")


for ref in refs:
    x, y = torch.load(f"{d}/{ref}_{a}.pt", weights_only=False), torch.load(f"{d}/{ref}_{b}.pt", weights_only=False)
    la, lb = dict(leaves(x)), dict(leaves(y))
    bad = [k for k in la if k not in lb or la[k].shape != lb[k].shape or not torch.equal(la[k], lb[k])]
    print(ref, f"{a} vs {b}:", "bit-equal" if not bad and la.keys() == lb.keys() else f"DIFF {len(bad)}/{len(la)} {bad[:3]}",
          f"({len(la)} tensors)")
