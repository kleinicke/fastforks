"""List every fastforks model and dataset repo with privacy, files and config.json presence (JSON lines)."""
import json, sys
from huggingface_hub import HfApi
api = HfApi()
out = open(sys.argv[1], "w")
for kind, it in (("model", api.list_models(author="fastforks", full=True)), ("dataset", api.list_datasets(author="fastforks", full=True))):
    for r in it:
        files = [s.rfilename for s in (r.siblings or [])]
        out.write(json.dumps({"kind": kind, "id": r.id, "private": r.private, "sha": r.sha, "gated": getattr(r, "gated", None),
                              "library_name": getattr(r, "library_name", None), "downloads": getattr(r, "downloads", None),
                              "nfiles": len(files), "files": files[:40], "has_config": "config.json" in files}) + "\n")
