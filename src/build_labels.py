"""Run labels.process_commit over all commit rows. Resumable: one output part per row group.

Usage: python -I src/build_labels.py [--limit N] [--workers 4]
Writes data/labels/parts/{rg:04d}_{files,turnfiles}.parquet and data/labels/prompt_ts.json cache.
"""
import argparse, json, os, sys, time, pathlib
from multiprocessing import Pool
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import pandas as pd
import pyarrow.parquet as pq
import pyarrow.dataset as ds
import pyarrow.compute as pc
from labels import process_commit, parse_ts

RAW = "data/raw"
OUT = "data/labels/parts"
COLS = ["checkpoint_pk", "commit_sha", "status", "agent_changes", "file_attribution", "patch"]
G = {}


def load_prompts():
    """session_id -> sorted user_prompt timestamps (turn boundaries). Also saves data/turns.parquet."""
    d = ds.dataset(f"{RAW}/conversations.parquet")
    t = d.to_table(columns=["session_id", "turn_number", "timestamp", "is_continuation", "content",
                            "prompt_intent", "prompt_pushback", "language"],
                   filter=pc.field("turn_type") == "user_prompt").to_pandas()
    t = t[~t.is_continuation.fillna(False)].dropna(subset=["timestamp"])
    t = t.sort_values(["session_id", "timestamp", "turn_number"])
    t["turn_idx"] = t.groupby("session_id").cumcount()
    t.drop(columns=["is_continuation"]).to_parquet("data/turns.parquet")
    pts = {}
    for sid, ts in zip(t.session_id, t.timestamp):
        pts.setdefault(sid, []).append(pd.Timestamp(ts).timestamp())
    return pts


def init(pts, cp_single):
    G["pts"] = pts
    G["cp_single"] = cp_single


def work(rg):
    fo, to = f"{OUT}/{rg:04d}_files.parquet", f"{OUT}/{rg:04d}_turnfiles.parquet"
    if os.path.exists(fo) and os.path.exists(to):
        return rg, None
    f = pq.ParquetFile(f"{RAW}/commits.parquet")
    files, tfs, diags = [], [], []
    rows = (r for b in f.iter_batches(batch_size=2, row_groups=[rg], columns=COLS) for r in b.to_pylist())
    for row in rows:  # streamed in small batches: some rows hold ~100 MB of file_attribution
        if row["status"] != "ok" or not isinstance(row["agent_changes"], str) \
                or not isinstance(row["file_attribution"], str):
            continue
        try:
            fr, tr, dg = process_commit(row, G["pts"], G["cp_single"].get(row["checkpoint_pk"]))
        except Exception as e:  # keep going, record it
            fr, tr, dg = [{"checkpoint_pk": row["checkpoint_pk"], "commit_sha": row["commit_sha"],
                           "status": f"error:{type(e).__name__}"}], [], {}
        files += fr; tfs += tr
        diags.append({"checkpoint_pk": row["checkpoint_pk"], "commit_sha": row["commit_sha"], **dg})
    pd.DataFrame(files).to_parquet(fo + ".tmp", index=False)
    pd.DataFrame(tfs).to_parquet(to + ".tmp", index=False)
    os.replace(fo + ".tmp", fo); os.replace(to + ".tmp", to)
    pd.DataFrame(diags).to_parquet(f"{OUT}/{rg:04d}_diag.parquet", index=False)
    return rg, len(files)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    t0 = time.time()
    pts = load_prompts()
    cp = pd.read_parquet(f"{RAW}/checkpoints.parquet", columns=["checkpoint_pk", "session_pks", "session_count"])
    cp_single = {k: json.loads(s)[0] for k, s, n in zip(cp.checkpoint_pk, cp.session_pks, cp.session_count)
                 if n == 1 and isinstance(s, str)}
    print(f"prompts loaded for {len(pts)} sessions in {time.time()-t0:.0f}s", flush=True)
    n = pq.ParquetFile(f"{RAW}/commits.parquet").metadata.num_row_groups
    rgs = list(range(n))[: a.limit]
    with Pool(a.workers, initializer=init, initargs=(pts, cp_single)) as p:
        for i, (rg, k) in enumerate(p.imap_unordered(work, rgs)):
            if i % 25 == 0:
                print(f"{i+1}/{len(rgs)} rg={rg} files={k} t={time.time()-t0:.0f}s", flush=True)
    print("DONE", flush=True)
