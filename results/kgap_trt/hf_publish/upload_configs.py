"""Add a minimal config.json (download counter) to every public fastforks model repo that has none.

python upload_configs.py REPOS_BEFORE.jsonl LOG.jsonl [--dry]
One create_commit per repo (config.json only, parent = the listed head), 2 s apart, backoff on errors; repos already
in LOG.jsonl as done, or that have a config.json by now, are skipped (resumable). Needs PYTHONPATH=<worktree>/src.
"""
import json, sys, time
from pathlib import Path

from huggingface_hub import CommitOperationAdd, HfApi
from fastforks._core import registry

NOTE = ("Download counter: the Hugging Face hub counts a model download as a request for config.json, which "
        "fastforks sends once per download. fastforks does not read this file; the model card lists the weights.")
before = [json.loads(line) for line in open(sys.argv[1])]
log_path, dry = Path(sys.argv[2]), "--dry" in sys.argv
done = {json.loads(line)["repo"] for line in log_path.open()} if log_path.exists() else set()
families = {registry.card_repo(c.family): c.family for t in registry.TASKS for c, _ in registry.cards(t).values()}
weights = {"fastforks/" + r for r in __import__("tomllib").loads(Path("tools/weights_repos.toml").read_text())}
weights.add("fastforks/marigold-v2-depth-nf4")  # hand-staged weights repo (tools/weights_repos.toml says so)
targets, skipped = [], []
for r in before:
    repo = r["id"]
    why = ("dataset" if r.get("kind") == "dataset" else "private" if r["private"] else "has config.json"
           if r["has_config"] else "mirrors" if repo == "fastforks/mirrors" else None)
    kind = "card" if repo in families else "weights" if repo in weights else "kernels" if repo.startswith(
        "fastforks/kernels") else None
    if why is None and kind is None:
        why = "unknown repo"
    if why:
        skipped.append((repo, why)); continue
    model_type = {"card": families.get(repo), "weights": repo.removeprefix("fastforks/"), "kernels": "kernels"}[kind]
    targets.append((repo, r["sha"], kind, model_type))
print(f"{len(targets)} targets, {len(done)} done before; skipped: {skipped}")
missing_cards = sorted(set(families) - {r["id"] for r in before})
print("families without a card repo:", missing_cards)
if dry:
    sys.exit()
api = HfApi()
with log_path.open("a") as log:
    for i, (repo, sha, kind, model_type) in enumerate(targets):
        if repo in done:
            continue
        cfg = {"library_name": "fastforks", "model_type": model_type, "note": NOTE}
        data = (json.dumps(cfg, indent=1) + "\n").encode()
        for attempt in range(6):
            try:
                if api.file_exists(repo, "config.json"):
                    entry = {"repo": repo, "status": "exists"}
                    break
                c = api.create_commit(repo, [CommitOperationAdd("config.json", data)], parent_commit=sha,
                                      commit_message="Add config.json (download counter)",
                                      commit_description=NOTE)
                entry = {"repo": repo, "status": "added", "kind": kind, "model_type": model_type,
                         "parent": sha, "commit": c.oid, "bytes": len(data)}
                break
            except Exception as e:  # noqa: BLE001  429 / 5xx / a moved head: back off and retry
                print(repo, "attempt", attempt, repr(e)[:200], flush=True)
                if "parent" in repr(e).lower() or "412" in repr(e):
                    sha = api.model_info(repo).sha
                time.sleep(min(300, 15 * 2 ** attempt))
        else:
            entry = {"repo": repo, "status": "failed"}
        entry["t"] = time.strftime("%Y-%m-%dT%H:%M:%S")
        log.write(json.dumps(entry) + "\n"); log.flush()
        print(i, entry["repo"], entry["status"], flush=True)
        time.sleep(2)
