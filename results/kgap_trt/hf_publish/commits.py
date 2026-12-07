from huggingface_hub import HfApi
api = HfApi()
for c in api.list_repo_commits("fastforks/kernels-renamed")[:15]:
    print(c.commit_id[:12], c.created_at, c.authors, c.title[:90])
info = api.model_info("fastforks/kernels-renamed", revision="main")
print(info.id, info.library_name, info.tags, info.card_data and info.card_data.to_dict())
