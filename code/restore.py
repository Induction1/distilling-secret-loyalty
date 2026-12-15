"""Restore finished work from the private HF results repo onto a fresh pod, so a relaunch skips it.
Copies adapters/<name>/ (only those with run_record.json) into WORKSPACE/adapters and out/ files into WORKSPACE/out.
Usage: HF_HUB_OFFLINE=0 python restore.py WORKSPACE"""
import glob, os, shutil, sys
from huggingface_hub import HfApi, snapshot_download
W = sys.argv[1]
u = HfApi().whoami()["name"]
repo = f"{u}/{os.environ.get('RESULTS_REPO', 'cpsc471-distill-results')}"
try:
    p = snapshot_download(repo, repo_type="dataset", local_dir=f"{W}/restore")
except Exception as e:
    print("nothing to restore:", type(e).__name__); sys.exit(0)
for rr in glob.glob(f"{p}/adapters/*/run_record.json"):
    a = os.path.dirname(rr); dst = f"{W}/adapters/{os.path.basename(a)}"
    if not os.path.exists(dst):
        shutil.copytree(a, dst); print("restored adapter", os.path.basename(a))
for f in glob.glob(f"{p}/out/**/*", recursive=True):
    if os.path.isfile(f):
        dst = os.path.join(f"{W}/out", os.path.relpath(f, f"{p}/out"))
        if not os.path.exists(dst):
            os.makedirs(os.path.dirname(dst), exist_ok=True); shutil.copy(f, dst); print("restored", dst)
