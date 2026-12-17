"""Value-match native sam3.pt detector tensors to the transformers model.safetensors keys (same SAM 3 weights),
then check how many SAM 3.1 detector tensors the derived map places. Read-only, CPU, mmap."""
import collections, hashlib, torch
from safetensors import safe_open
D = "/home/florian/projects/data/gated_models/"
nat = torch.load(D + "sam3/sam3.pt", map_location="cpu", mmap=True, weights_only=True)
n31 = torch.load(D + "sam3.1/sam3.1_multiplex.pt", map_location="cpu", mmap=True, weights_only=True)
def h(t): t = t.contiguous(); return hashlib.blake2b(t.view(torch.uint8).numpy().tobytes() if t.dtype != torch.complex64 else t.view(torch.float32).numpy().tobytes(), digest_size=12).hexdigest()
by_hash = collections.defaultdict(list)
for k, v in nat.items():
    if k.startswith("detector."): by_hash[(h(v), tuple(v.shape))].append(k)
hf_keys, mapped, unmatched = 0, {}, []
with safe_open(D + "sam3/model.safetensors", "pt") as f:
    for k in f.keys():
        if not k.startswith("detector_model."): continue
        hf_keys += 1; t = f.get_tensor(k)
        cands = by_hash.get((h(t), tuple(t.shape)), [])
        if len(cands) == 1: mapped[k] = cands[0]
        elif cands: mapped[k] = sorted(cands)[0]; print("ambiguous", k, cands[:3])
        else: unmatched.append((k, tuple(t.shape)))
print(f"HF detector keys {hf_keys}, 1:1 value-matched {len(mapped)}, unmatched {len(unmatched)}")
for k, s in unmatched[:40]: print("  unmatched", k, s)
used = set(mapped.values()); nat_det = [k for k in nat if k.startswith("detector.")]
print(f"native detector keys {len(nat_det)}, used {len(used)}; unused:", collections.Counter(".".join(k.split(".")[:4]) for k in nat_det if k not in used))
miss31 = [n for n in used if n not in n31 or n31[n].shape != nat[n].shape]
print(f"SAM 3.1 has {len(used) - len(miss31)} / {len(used)} of the mapped native keys with equal shapes; missing: {miss31[:10]}")
print("--- split pass: unmatched HF keys against thirds of unused native tensors (fused qkv / in_proj)")
thirds = {}
for k in nat_det:
    if k in used: continue
    v = nat[k]
    if v.dim() >= 1 and v.shape[0] % 3 == 0:
        n = v.shape[0] // 3
        for i in range(3): thirds[(h(v[i * n:(i + 1) * n]), tuple(v[i * n:(i + 1) * n].shape))] = (k, i)
still = []
with safe_open(D + "sam3/model.safetensors", "pt") as f:
    for k, s in unmatched:
        t = f.get_tensor(k); hit = thirds.get((h(t), tuple(t.shape)))
        if hit: used.add(hit[0])
        else: still.append((k, s))
print(f"split-matched {len(unmatched) - len(still)}, still unmatched {len(still)}")
for k, s in still[:30]: print("  still", k, s)
left = [k for k in nat_det if k not in used]
print(f"native detector keys never used: {len(left)}", left[:20])
miss31 = [n for n in used if n not in n31 or n31[n].shape != nat[n].shape]
print(f"SAM 3.1 holds {len(used) - len(miss31)} / {len(used)} used native keys with equal shapes; missing: {miss31}")
