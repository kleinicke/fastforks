"""Audit: every manifest file of this checkout vs the published kernels repo (by path + LFS sha256) + local copies.

python audit_kernels.py OUT.json [SEARCH_ROOT ...]   (needs HF_TOKEN for the tree listing; read-only)
"""
import hashlib, json, os, sys, tomllib
from pathlib import Path
from huggingface_hub import HfApi

REPO = "fastforks/kernels-renamed"  # fastforks/kernels redirects here (renamed repo)
root = Path(__file__).resolve().parents[3]
out, search = sys.argv[1], [Path(p) for p in sys.argv[2:]]
api = HfApi()
info = api.model_info(REPO, revision="main")
remote = {}
for it in api.list_repo_tree(REPO, revision=info.sha, recursive=True):
    lfs = getattr(it, "lfs", None)
    if hasattr(it, "size"):
        remote[it.path] = (it.size, lfs.sha256 if lfs else None, it.blob_id)
# local index: file name -> paths (names carry the build id, so they are unique per build)
names = {}
for r in search:
    for dp, dn, fn in os.walk(r):
        dn[:] = [d for d in dn if d not in (".venv", ".git", "node_modules", "__pycache__")]
        for f in fn:
            if f.endswith((".fatbin", ".so", ".dll")):
                names.setdefault(f, []).append(os.path.join(dp, f))
def gitsha(b):
    return hashlib.sha1(b"blob %d\0" % len(b) + b).hexdigest()
def remote_ok(path, size, sha256, rem):
    """Published copy equals the manifest entry: LFS sha256, else the git blob id of a local or downloaded copy."""
    if rem[0] != size:
        return False
    if rem[1] is not None:
        return rem[1] == sha256
    from huggingface_hub import hf_hub_download
    b = Path(hf_hub_download(REPO, path, revision=info.sha, cache_dir=os.environ["TMPDIR"] + "/hfc")).read_bytes()
    return hashlib.sha256(b).hexdigest() == sha256 and gitsha(b) == rem[2]
def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for c in iter(lambda: fh.read(1 << 20), b""): h.update(c)
    return h.hexdigest()
rows = []
for man in sorted((root / "src/fastforks/kernels").glob("*/manifest*.toml")):
    m = tomllib.loads(man.read_text())
    for arch, f in m["files"].items():
        path = f"{m['name']}/{f['name']}"
        rem = remote.get(path)
        row = {"lib": m["name"], "manifest": man.name, "build_id": m["build_id"], "toolkit": m["toolkit"], "kind": m["kind"],
               "arch": arch, "file": f["name"], "path": path, "size": f["size"], "sha256": f["sha256"],
               "remote": None if rem is None else ("ok" if remote_ok(path, f["size"], f["sha256"], rem) else f"differs {rem[:2]}"), "local": None}
        if rem is None or row["remote"] != "ok":
            for p in names.get(f["name"], []):
                if os.path.getsize(p) == f["size"] and sha(p) == f["sha256"]:
                    row["local"] = p; break
        rows.append(row)
json.dump({"repo": REPO, "revision": info.sha, "rows": rows}, open(out, "w"), indent=1)
libs = {}
for r in rows:
    libs.setdefault((r["lib"], r["manifest"]), []).append(r)
for (lib, man), rs in sorted(libs.items()):
    miss = [r for r in rs if r["remote"] != "ok"]
    if miss:
        print(f"{lib:20s} {man:22s} {rs[0]['build_id']} tk={rs[0]['toolkit']} missing {len(miss)}/{len(rs)} local {sum(1 for r in miss if r['local'])} {set(r['remote'] for r in miss)}")
print("revision", info.sha, "remote files", len(remote), "manifest files", len(rows))
