"""Build reward-model inputs for every labeled turn (all splits): the user prompt and the agent
lines the turn left at its end, per file. Same content and file naming as src/turn_diffs.py
(the Baseline B judge input), but over all 21,729 turns and parallel over commit row groups.
Uses no outcome information in the input; the label is carried alongside for training only.

Usage: python -I src/rm_inputs.py --workers 8 --out data/rm_inputs.jsonl
"""
import argparse, json, os, sys, pathlib, time
from multiprocessing import Pool
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import pandas as pd
import pyarrow.parquet as pq
from labels import process_commit

RAW = "data/raw"
COLS = ["checkpoint_pk", "commit_sha", "agent_changes", "file_attribution", "patch"]
G = {}


def init(pts, single, want, turnkeys):
    G.update(pts=pts, single=single, want=want, turnkeys=turnkeys)


def work(rg):
    pf = pq.ParquetFile(f"{RAW}/commits.parquet")
    out = {}
    for b in pf.iter_batches(batch_size=2, row_groups=[rg], columns=COLS):
        for r in b.to_pylist():
            key = (r["checkpoint_pk"], r["commit_sha"])
            if key not in G["want"] or not isinstance(r["agent_changes"], str):
                continue
            det = {}
            process_commit(r, G["pts"], G["single"].get(r["checkpoint_pk"]), det)
            for f, d in det.items():
                for tk, lines in d.get("turn_text", {}).items():
                    if tk in G["turnkeys"]:
                        out.setdefault((key, f, tk), [l for _, l in lines])
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out", default="data/rm_inputs.jsonl")
    a = ap.parse_args()
    t0 = time.time()
    t = pd.read_parquet("data/turn_labels.parquet")
    turns = pd.read_parquet("data/turns.parquet", columns=["session_id", "timestamp"])
    pts = {}
    for sid, ts in zip(turns.session_id, turns.timestamp):
        pts.setdefault(sid, []).append(pd.Timestamp(ts).timestamp())
    tf = pd.concat([pd.read_parquet(x) for x in sorted(pathlib.Path("data/labels/parts").glob("*_turnfiles.parquet"))])
    tf = tf.merge(t[["session_id", "turn_idx"]], on=["session_id", "turn_idx"]) \
        .drop_duplicates(["session_id", "turn_idx", "commit_sha", "file"])
    want = set(zip(tf.checkpoint_pk, tf.commit_sha))
    turnkeys = set(zip(t.session_id, t.turn_idx))
    cp = pd.read_parquet(f"{RAW}/checkpoints.parquet", columns=["checkpoint_pk", "session_pks", "session_count"])
    single = {k: json.loads(s)[0] for k, s, n in zip(cp.checkpoint_pk, cp.session_pks, cp.session_count) if n == 1}
    n = pq.ParquetFile(f"{RAW}/commits.parquet").metadata.num_row_groups
    texts = {}
    with Pool(a.workers, initializer=init, initargs=(pts, single, want, turnkeys)) as p:
        for i, o in enumerate(p.imap_unordered(work, range(n))):
            for k, v in o.items():
                texts.setdefault(k, v)
            if i % 50 == 0:
                print(f"{i+1}/{n} t={time.time()-t0:.0f}s", flush=True)
    by_turn = {}
    for fr in tf.itertuples():
        by_turn.setdefault((fr.session_id, int(fr.turn_idx)), []).append(fr)
    n_empty = 0
    with open(a.out + ".tmp", "w") as f:
        for r in t.itertuples():
            files = {}
            for fr in by_turn.get((r.session_id, int(r.turn_idx)), []):
                lines = texts.get(((fr.checkpoint_pk, fr.commit_sha), fr.file, (r.session_id, int(r.turn_idx))))
                if lines is not None:
                    name = fr.file if not fr.file.startswith("/") else "/".join(fr.file.split("/")[-3:])
                    files.setdefault(name, lines)
            n_empty += not files
            f.write(json.dumps({"session_id": r.session_id, "turn_idx": int(r.turn_idx), "repo_id": r.repo_id,
                                "split": r.split, "prompt": r.prompt, "files": files, "label": float(r.label),
                                "turn_lines": int(r.turn_lines)}) + "\n")
    os.replace(a.out + ".tmp", a.out)
    print(json.dumps({"turns": len(t), "turns_without_files": n_empty, "sec": round(time.time() - t0)}), flush=True)
