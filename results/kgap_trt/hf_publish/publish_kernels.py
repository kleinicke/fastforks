"""Publish the kernel binaries the manifests pin but the kernels repo lacks (one commit), then read each back.

python publish_kernels.py AUDIT.json RECEIPT.json [--dry]
AUDIT.json comes from audit_kernels.py; only rows with remote != ok and a hash-matching local copy are uploaded.
Resumable: files already on the repo with the manifest hash are skipped (re-listed before the commit).
Read-back: every file is fetched anonymously through its manifest URL (fastforks/kernels, redirects to the renamed
repo) and checked against the manifest size + SHA-256.
"""
import hashlib, json, sys, time, urllib.request
from huggingface_hub import CommitOperationAdd, HfApi

REPO = "fastforks/kernels-renamed"
URL = "https://huggingface.co/fastforks/kernels/resolve/main/{path}"
audit, receipt = json.load(open(sys.argv[1])), sys.argv[2]
dry = "--dry" in sys.argv
api = HfApi()
head = api.model_info(REPO, revision="main").sha
have = {it.path: getattr(it.lfs, "sha256", None) if getattr(it, "lfs", None) else None
        for it in api.list_repo_tree(REPO, revision=head, recursive=True) if hasattr(it, "size")}
todo = [r for r in audit["rows"] if r["remote"] != "ok"]
assert all(r["local"] for r in todo), [r["path"] for r in todo if not r["local"]]
for r in todo:  # re-check the local copy right before uploading
    b = open(r["local"], "rb").read()
    assert len(b) == r["size"] and hashlib.sha256(b).hexdigest() == r["sha256"], r["path"]
new = [r for r in todo if have.get(r["path"]) != r["sha256"]]
libs = sorted({r["lib"] for r in todo})
print(f"head {head}: {len(todo)} files of {len(libs)} libs pinned but unpublished, {len(new)} to upload "
      f"({sum(r['size'] for r in new) / 2**20:.1f} MiB)")
out = {"repo": REPO, "parent": head, "libs": libs, "files": len(todo), "uploaded": len(new), "commit": None}
if new and not dry:
    for attempt in range(4):
        try:
            c = api.create_commit(REPO, [CommitOperationAdd(r["path"], r["local"]) for r in new], parent_commit=head,
                                  commit_message=f"Add {len(new)} kernel binaries ({len(libs)} libraries, dev/v0.4.1)",
                                  commit_description="Libraries: " + ", ".join(libs))
            out["commit"] = c.oid
            break
        except Exception as e:  # noqa: BLE001  retry transient hub errors
            print("commit failed:", repr(e)[:300])
            time.sleep(30 * (attempt + 1))
    else:
        sys.exit("commit failed 4x")
    print("commit", out["commit"])
if not dry:
    time.sleep(10)
    bad, checked = [], 0
    for r in todo:
        for attempt in range(5):
            try:
                b = urllib.request.urlopen(URL.format(path=r["path"]), timeout=120).read()
                break
            except Exception as e:  # noqa: BLE001
                time.sleep(5 * (attempt + 1)); err = e
        else:
            bad.append((r["path"], repr(err)[:200])); continue
        checked += 1
        if len(b) != r["size"] or hashlib.sha256(b).hexdigest() != r["sha256"]:
            bad.append((r["path"], "hash/size mismatch"))
    out.update(readback_checked=checked, readback_bad=bad, head_after=api.model_info(REPO, revision="main").sha,
               per_lib={lib: {"build_id": rs[0]["build_id"], "toolkit": rs[0]["toolkit"], "files": len(rs),
                              "bytes": sum(x["size"] for x in rs)}
                        for lib in libs for rs in [[x for x in todo if x["lib"] == lib]]})
    print("read-back", checked, "ok" if not bad else f"BAD {bad}")
    json.dump(out, open(receipt, "w"), indent=1)
