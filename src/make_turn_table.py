"""Build the per-turn label table used by Phase 2+ (data/turn_labels.parquet).

One row per (session_id, turn_idx) with at least one agent line. Label = kept_raw / turn_lines
(DECISIONS run 2). Population: files with status ok or uncommitted_in_repo; turns are dropped
when any committed file they touched failed replay checks (replay_ok False) or edit replay.
Joins prompt text and annotations, session metadata, repo and split.
"""
import glob, json, re
import pandas as pd

tf = pd.concat([pd.read_parquet(x) for x in sorted(glob.glob("data/labels/parts/*_turnfiles.parquet"))
                if pd.read_parquet(x).shape[0]], ignore_index=True)
fl = pd.concat([pd.read_parquet(x) for x in sorted(glob.glob("data/labels/parts/*_files.parquet"))
                if pd.read_parquet(x).shape[0]], ignore_index=True)
# A commit SHA can sit under several checkpoints; count each (turn, sha, file) once.
tf = tf.sort_values("checkpoint_pk").drop_duplicates(["session_id", "turn_idx", "commit_sha", "file"])
bad = fl[(fl.status == "edit_replay_failed") | ((fl.status == "ok") & (fl.replay_ok == False))]
bad_commits = set(bad.commit_sha)
tf["commit_bad"] = tf.commit_sha.isin(bad_commits)
TEST = re.compile(r"(^|/)(tests?|__tests__|spec)(/|$)|(_test|\.test|\.spec|test_)[^/]*$", re.I)
tf["is_test_file"] = tf.file.map(lambda p: bool(TEST.search(p or "")))
tf["uncommitted"] = tf.replay_ok.isna()

g = tf.groupby(["session_id", "turn_idx"])
t = g.agg(turn_lines=("turn_lines", "sum"), kept_raw=("kept_raw", "sum"),
          turn_nonblank=("turn_nonblank", "sum"), kept_norm_nonblank=("kept_norm_nonblank", "sum"),
          turn_lines_in_final=("turn_lines_in_final", "sum"),
          n_files=("file", "nunique"), n_test_files=("is_test_file", "sum"),
          n_uncommitted_files=("uncommitted", "sum"),
          n_commits=("commit_sha", "nunique"), any_bad=("commit_bad", "max"),
          checkpoint_pk=("checkpoint_pk", "first")).reset_index()
t = t[(t.turn_lines > 0) & (~t.any_bad)].drop(columns="any_bad")
t["label"] = t.kept_raw / t.turn_lines
t["label_norm"] = (t.kept_norm_nonblank / t.turn_nonblank).where(t.turn_nonblank > 0)
t["turn_idx"] = t.turn_idx.astype(int)

turns = pd.read_parquet("data/turns.parquet")
t = t.merge(turns[["session_id", "turn_idx", "content", "prompt_intent", "prompt_pushback", "language"]]
            .rename(columns={"content": "prompt"}), on=["session_id", "turn_idx"], how="left")
ss = pd.read_parquet("data/raw/sessions.parquet",
                     columns=["session_id", "repo_id", "agent", "model", "agent_percentage", "session_success", "kind"])
t = t.merge(ss, on="session_id", how="left")
t["mode"] = t.agent_percentage.map(lambda p: "unknown" if pd.isna(p) else
                                   ("human_only" if p <= 0 else ("vibe" if p >= 99 else "collaborative")))
sp = json.load(open("data/splits.json"))
r2s = {r: k for k, v in sp["repos"].items() for r in v}
t["split"] = t.repo_id.map(r2s)
t.to_parquet("data/turn_labels.parquet", index=False)
print(len(t), t.split.value_counts().to_dict(), t.label.describe().round(3).to_dict())
