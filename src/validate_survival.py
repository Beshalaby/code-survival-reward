"""Phase 1 validation: recompute SWE-chat's code survival rate (Eq. 3) and coding efficiency (Eq. 2)
from our label pipeline outputs, on several populations, and compare to the paper's Table 3.

Writes results/survival_validation.json.
"""
import glob, json, subprocess
import numpy as np
import pandas as pd

PAPER = {"survival_all": 65.4, "survival_collab": 62.6, "survival_vibe": 69.9,
         "efficiency_all": 59.4, "efficiency_collab": 55.9, "efficiency_vibe": 65.0}

files = pd.concat([pd.read_parquet(x) for x in sorted(glob.glob("data/labels/parts/*_files.parquet"))
                   if pd.read_parquet(x).shape[0]], ignore_index=True)
# A commit SHA can sit under several checkpoints (dataset card); count each (sha, file) once.
n_before = len(files)
files = files.sort_values(["commit_sha", "file", "checkpoint_pk"]).drop_duplicates(["commit_sha", "file"])
dup_file_rows_dropped = n_before - len(files)
cp = pd.read_parquet("data/raw/checkpoints.parquet",
                     columns=["checkpoint_pk", "session_pks", "session_count", "commit_count"])
ss = pd.read_parquet("data/raw/sessions.parquet",
                     columns=["session_id", "checkpoint_ids", "agent_percentage", "kind"])
ss["n_cp"] = ss.checkpoint_ids.map(lambda s: len(json.loads(s)) if isinstance(s, str) else 0)
cp["session_id"] = cp.session_pks.map(lambda s: json.loads(s)[0] if isinstance(s, str) and json.loads(s) else None)
files = files.merge(cp[["checkpoint_pk", "session_count", "commit_count", "session_id"]], on="checkpoint_pk", how="left")
files = files.merge(ss[["session_id", "n_cp", "agent_percentage", "kind"]], on="session_id", how="left")

COUNTED = {"ok", "uncommitted_in_repo"}


def rates(df, include_uncommitted=True, use_norm=False):
    st = COUNTED if include_uncommitted else {"ok"}
    d = df[df.status.isin(st)]
    surv = d.agent_survived_norm if use_norm else d.agent_survived_raw
    final = d.agent_final_nonblank if use_norm else d.agent_final_lines
    # per-commit (checkpoint, sha) aggregates
    g = d.assign(s=surv, f=final).groupby(["checkpoint_pk", "commit_sha"]).agg(
        s=("s", "sum"), f=("f", "sum"), c=("agent_cum_lines", "sum"))
    g = g[g.f > 0]
    return {
        "n_commits": int(len(g)), "agent_final_lines": int(g.f.sum()), "agent_survived": int(g.s.sum()),
        "survival_pooled_pct": round(100 * g.s.sum() / g.f.sum(), 2) if len(g) else None,
        "survival_mean_per_commit_pct": round(100 * (g.s / g.f).mean(), 2) if len(g) else None,
        "efficiency_pooled_pct": round(100 * g.s.sum() / g.c.sum(), 2) if len(g) else None,
    }


def mode(p):
    if pd.isna(p): return "unknown"
    if p <= 0: return "human_only"
    return "vibe" if p >= 99 else "collaborative"


files["mode"] = files.agent_percentage.map(mode)
strict = files[(files.session_count == 1) & (files.commit_count == 1) & (files.n_cp == 1)]
single = files[(files.session_count == 1) & (files.commit_count == 1)]
# drop whole commits that contain any committed file whose replay disagrees with SWE-chat's own
bad_commits = set(map(tuple, files.loc[(files.status == "ok") & (files.replay_ok == False),
                                         ["checkpoint_pk", "commit_sha"]].values))
bad_commits |= set(map(tuple, files.loc[files.status == "edit_replay_failed", ["checkpoint_pk", "commit_sha"]].values))
clean = lambda df: df[[k not in bad_commits for k in zip(df.checkpoint_pk, df.commit_sha)]]
pops = {
    "all_commits": files,
    "all_commits_clean_replay": clean(files),
    "single_session_checkpoint_excl_human_only": single[single["mode"] != "human_only"],
    "single_session_clean_excl_human_only": clean(single[single["mode"] != "human_only"]),
    "strict_unambiguous_excl_human_only": strict[strict["mode"] != "human_only"],
}
out = {"git_commit": subprocess.check_output(["git", "rev-parse", "HEAD"]).decode().strip(),
       "dataset_revision": "df393df57195593d4227aefc31f691f01d4b81a5", "paper_table3": PAPER,
       "duplicate_sha_file_rows_dropped": int(dup_file_rows_dropped),
       "file_status_counts": files.status.value_counts().to_dict(),
       "replay_ok_rate_on_ok_files": round(float(files.loc[files.status == "ok", "replay_ok"].astype(float).mean()), 4),
       "replay_exact_rate_on_ok_files": round(float(files.loc[files.status == "ok", "replay_exact"].astype(float).mean()), 4),
       "mean_agent_line_coverage": round(float(files.loc[files.status == "ok", "agent_line_coverage"].mean()), 4),
       "populations": {}}
for name, df in pops.items():
    out["populations"][name] = {
        "raw_with_uncommitted": rates(df), "raw_committed_files_only": rates(df, False),
        "norm_with_uncommitted": rates(df, True, True)}
main = pops["single_session_checkpoint_excl_human_only"]
out["by_mode_raw_with_uncommitted"] = {m: rates(main[main["mode"] == m]) for m in ["collaborative", "vibe", "unknown"]}
json.dump(out, open("results/survival_validation.json", "w"), indent=1, default=int)
print(json.dumps(out, indent=1, default=int))

# ---- per-turn label coverage (all commits, files with status ok or uncommitted_in_repo)
tf = pd.concat([pd.read_parquet(x) for x in sorted(glob.glob("data/labels/parts/*_turnfiles.parquet"))
                if pd.read_parquet(x).shape[0]], ignore_index=True)
tf = tf.sort_values(["checkpoint_pk"]).drop_duplicates(["session_id", "turn_idx", "commit_sha", "file"])
tt = tf.groupby(["session_id", "turn_idx"]).agg(lines=("turn_lines", "sum"), kept=("kept_raw", "sum"),
                                                replay_ok_all=("replay_ok", lambda s: bool(s.fillna(True).all())))
tt = tt[tt.lines > 0]
lab = tt.kept / tt.lines
out["turn_labels"] = {"n_turns": int(len(tt)), "n_sessions": int(tt.index.get_level_values(0).nunique()),
                      "n_turns_all_files_replay_ok": int(tt.replay_ok_all.sum()),
                      "label_mean": round(float(lab.mean()), 4), "label_median": round(float(lab.median()), 4),
                      "share_ge_0.8": round(float((lab >= 0.8).mean()), 4),
                      "share_le_0.2": round(float((lab <= 0.2).mean()), 4)}
json.dump(out, open("results/survival_validation.json", "w"), indent=1, default=int)
print(json.dumps(out["turn_labels"]))
