"""Dump the value-matched SAM 3 map: HF detector key -> native key [+ third index], for deriving name rules."""
import collections, hashlib, torch
from safetensors import safe_open
D = "/home/florian/projects/data/gated_models/"
nat = torch.load(D + "sam3/sam3.pt", map_location="cpu", mmap=True, weights_only=True)
def h(t): t = t.contiguous(); return hashlib.blake2b(t.view(torch.uint8).numpy().tobytes(), digest_size=12).hexdigest()
by = collections.defaultdict(list)
for k, v in nat.items():
    if k.startswith("detector.") and v.dtype != torch.complex64:
        by[(h(v), tuple(v.shape))].append((k, -1))
        if v.dim() >= 1 and v.shape[0] % 3 == 0:
            n = v.shape[0] // 3
            for i in range(3): by[(h(v[i*n:(i+1)*n]), tuple(v[i*n:(i+1)*n].shape))].append((k, i))
out = open("dumpmap.tsv", "w")
with safe_open(D + "sam3/model.safetensors", "pt") as f:
    for k in sorted(f.keys()):
        if not k.startswith("detector_model."): continue
        t = f.get_tensor(k); c = by.get((h(t), tuple(t.shape)), [])
        c = sorted(set(c), key=lambda x: (x[1] != -1, x))
        out.write(f"{k}\t{tuple(t.shape)}\t" + " ".join(f"{a}#{i}" for a, i in c) + "\n")
print("native pos_embed", nat["detector.backbone.vision_backbone.trunk.pos_embed"].shape)
tp = [k for k in nat if "text_projection" in k or "resizer" in k]; print({k: nat[k].shape for k in tp})
