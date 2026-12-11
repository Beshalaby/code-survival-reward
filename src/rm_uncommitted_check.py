"""Phase 3 follow-up: how much of the RM's accuracy comes from files that never reach the commit?

A turn's agent lines in an in-repo file that is absent from the commit count as dropped
(DECISIONS run 2). Those turns have much lower labels, and the RM sees the file paths. This splits
RM and baseline metrics by whether the turn touched any uncommitted file, on val and on test.
Uses the existing prediction files (no new model, no tuning): data/rm_preds/full_lr0.0002_e1_val.jsonl
and data/rm_preds/test_scores.jsonl. Writes results/rm_uncommitted_check.json.
"""
import json, subprocess, sys, pathlib, datetime
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import pandas as pd
from rm_metrics import evaluate

t = pd.read_parquet("data/turn_labels.parquet")
t["success"] = pd.to_numeric(t.session_success, errors="coerce")
out = {"git_commit": subprocess.check_output(["git", "rev-parse", "HEAD"]).decode().strip()}
for split, f in [("val", "data/rm_preds/full_lr0.0002_e1_val.jsonl"), ("test", "data/rm_preds/test_scores.jsonl")]:
    p = pd.DataFrame([json.loads(l) for l in open(f)])[["session_id", "turn_idx", "score"]]
    d = t[t.split == split].merge(p, on=["session_id", "turn_idx"])
    o = {}
    for name, m in [("all", d), ("all_files_committed", d[d.n_uncommitted_files == 0]),
                    ("some_file_uncommitted", d[d.n_uncommitted_files > 0])]:
        o[name] = {"n": int(len(m)), "mean_label": round(float(m.label.mean()), 4),
                   "rm": {k: v for k, v in evaluate(m.label, m.score, m.repo_id).items()},
                   "C_session_success_auroc": evaluate(m.label, m.success.fillna(m.success.mean()), m.repo_id, reps=200)["auroc"],
                   "size_only_auroc": evaluate(m.label, -m.turn_lines, m.repo_id, reps=200)["auroc"],
                   "more_lines_kept": {k: v for k, v in evaluate(m.label, m.turn_lines, m.repo_id).items() if k in ("auroc", "auroc_ci95")}}
    o["share_turns_with_uncommitted_file"] = round(float((d.n_uncommitted_files > 0).mean()), 4)
    out[split] = o
json.dump(out, open("results/rm_uncommitted_check.json", "w"), indent=1)
with open("results/test_evals.log", "a") as fl:
    fl.write(f"{datetime.datetime.now(datetime.UTC).replace(tzinfo=None).isoformat(timespec='seconds')}Z Re-analysis of the existing Phase 3 test "
             f"predictions split by uncommitted files (no new model, nothing tuned): committed-only test AUROC "
             f"{out['test']['all_files_committed']['rm']['auroc']} -> results/rm_uncommitted_check.json\n")
print(json.dumps({s: {k: (v["n"], v["mean_label"], v["rm"]["auroc"], v["rm"]["auroc_ci95"], v["C_session_success_auroc"], v["size_only_auroc"])
                      for k, v in out[s].items() if isinstance(v, dict)} for s in ("val", "test")}, indent=1))
