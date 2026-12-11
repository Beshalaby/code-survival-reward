"""Download SWE-chat parquet tables at a pinned revision. Reads HF_TOKEN from env, else the saved `hf auth login` token. Never prints it."""
import os, sys, json, time
from huggingface_hub import hf_hub_download
REPO = "SALT-NLP/SWE-chat"
REV = "df393df57195593d4227aefc31f691f01d4b81a5"  # v2 release (DECISIONS run 2)
TABLES = sys.argv[1:] or ["repositories", "sessions", "checkpoints", "session_logs", "commits", "conversations"]
out = "data/raw"
for t in TABLES:
    t0 = time.time()
    p = hf_hub_download(REPO, f"{t}.parquet", repo_type="dataset", revision=REV,
                        local_dir=out, token=os.environ.get("HF_TOKEN"))  # None -> saved `hf auth login` token
    print(json.dumps({"table": t, "path": p, "bytes": os.path.getsize(p), "sec": round(time.time()-t0)}), flush=True)
print("DONE", flush=True)
