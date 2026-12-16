"""Upload the results folder to a PRIVATE Hugging Face dataset repo under the token's account.
Usage: HF_HUB_OFFLINE=0 python upload.py /workspace/results
"""
import os
import sys

from huggingface_hub import HfApi

api = HfApi()
user = api.whoami()["name"]
repo = f"{user}/{os.environ.get('RESULTS_REPO', 'cpsc471-distill-results')}"
api.create_repo(repo, repo_type="dataset", private=True, exist_ok=True)
api.upload_folder(folder_path=sys.argv[1], repo_id=repo, repo_type="dataset",
                  commit_message="overnight results")
print("uploaded to", repo)
