"""Extract, for a sample of turns, what the judge / reward model sees: the user prompt and the
agent lines the turn left at its end, per file. Uses no outcome information.

Usage: python -I src/turn_diffs.py --split val --n 300 --seed 0 --out data/turn_diffs_val300.jsonl
"""
import argparse, json, sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import pandas as pd
from labels import process_commit

ap = argparse.ArgumentParser()
ap.add_argument("--split", default="val"); ap.add_argument("--n", type=int, default=300)
ap.add_argument("--seed", type=int, default=0); ap.add_argument("--out", required=True)
a = ap.parse_args()
assert a.split != "test", "test split is for final evaluations only"

t = pd.read_parquet("data/turn_labels.parquet")
t = t[t.split == a.split]
t = t.sample(min(a.n, len(t)), random_state=a.seed)
turns = pd.read_parquet("data/turns.parquet", columns=["session_id", "timestamp"])
pts = {}
for sid, ts in zip(turns.session_id, turns.timestamp):
    pts.setdefault(sid, []).append(pd.Timestamp(ts).timestamp())
tf = pd.concat([pd.read_parquet(x) for x in sorted(pathlib.Path("data/labels/parts").glob("*_turnfiles.parquet"))])
tf = tf.merge(t[["session_id", "turn_idx"]], on=["session_id", "turn_idx"]).drop_duplicates(["session_id", "turn_idx", "commit_sha", "file"])
want = set(zip(tf.checkpoint_pk, tf.commit_sha))
cp = pd.read_parquet("data/raw/checkpoints.parquet", columns=["checkpoint_pk", "session_pks", "session_count"])
single = {k: json.loads(s)[0] for k, s, n in zip(cp.checkpoint_pk, cp.session_pks, cp.session_count) if n == 1}
details = {}
import pyarrow.parquet as pq
pf = pq.ParquetFile("data/raw/commits.parquet")
keys = pq.read_table("data/raw/commits.parquet", columns=["checkpoint_pk", "commit_sha"]).to_pandas()
bounds, start = [], 0
for i in range(pf.metadata.num_row_groups):
    n = pf.metadata.row_group(i).num_rows
    bounds.append((start, start + n)); start += n
hit = [i for i, (s0, s1) in enumerate(bounds)
       if any(k in want for k in zip(keys.checkpoint_pk.iloc[s0:s1], keys.commit_sha.iloc[s0:s1]))]
for rg in hit:  # stream in tiny batches: some rows hold ~100 MB
    for b in pf.iter_batches(batch_size=2, row_groups=[rg],
                             columns=["checkpoint_pk", "commit_sha", "agent_changes", "file_attribution", "patch"]):
        for r in b.to_pylist():
            if (r["checkpoint_pk"], r["commit_sha"]) in want and isinstance(r["agent_changes"], str):
                det = {}
                process_commit(r, pts, single.get(r["checkpoint_pk"]), det)
                details[(r["checkpoint_pk"], r["commit_sha"])] = det
with open(a.out, "w") as f:
    for r in t.itertuples():
        files = {}
        for fr in tf[(tf.session_id == r.session_id) & (tf.turn_idx == r.turn_idx)].itertuples():
            det = details.get((fr.checkpoint_pk, fr.commit_sha), {}).get(fr.file)
            if det and (r.session_id, r.turn_idx) in det.get("turn_text", {}):
                name = fr.file if not fr.file.startswith("/") else "/".join(fr.file.split("/")[-3:])
                files.setdefault(name, [l for _, l in det["turn_text"][(r.session_id, r.turn_idx)]])
        f.write(json.dumps({"session_id": r.session_id, "turn_idx": int(r.turn_idx), "repo_id": r.repo_id,
                            "prompt": r.prompt, "files": files, "label": r.label}) + "\n")
print("wrote", len(t))
