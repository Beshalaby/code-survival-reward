"""Phase 3 final evaluation: the ONE test-set run of the chosen survival RM.

Scores all test turns with the checkpoint picked on val, refits Baseline A on train exactly as
src/baselines.py does, and compares RM vs A, C (session success) and size-only on the same
test turns: AUROC and Spearman with repo-clustered bootstrap CIs, paired AUROC differences,
and AUROC by turn-size bucket (short-diff check). Appends a line to results/test_evals.log.
Writes results/rm_test.json. Refuses to run twice unless --force.

Usage: python -I src/rm_test.py --ckpt checkpoints/<run>/epoch<k>
"""
import argparse, datetime, json, os, subprocess, sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from rm_metrics import evaluate, paired_auc_diff

ap = argparse.ArgumentParser()
ap.add_argument("--ckpt", required=True); ap.add_argument("--force", action="store_true")
a = ap.parse_args()
OUT = "results/rm_test.json"
assert a.force or not os.path.exists(OUT), "test eval already done; see results/test_evals.log"
gh = subprocess.check_output(["git", "rev-parse", "HEAD"]).decode().strip()

rows = [json.loads(l) for l in open("data/rm_inputs.jsonl")]
te = [r for r in rows if r["split"] == "test"]
os.makedirs("data/rm_preds", exist_ok=True)
inp, pred = "data/rm_preds/test_inputs.jsonl", "data/rm_preds/test_scores.jsonl"
with open(inp, "w") as f:
    for r in te:
        f.write(json.dumps({"session_id": r["session_id"], "turn_idx": r["turn_idx"], "prompt": r["prompt"], "files": r["files"]}) + "\n")
if os.path.exists(pred): os.remove(pred)
subprocess.check_call([sys.executable, "-I", "src/rm_score.py", "--ckpt", a.ckpt, "--inp", inp, "--out", pred])
sc = pd.DataFrame([json.loads(l) for l in open(pred)])

# Baseline A and C, same features/fit as src/baselines.py
t = pd.read_parquet("data/turn_labels.parquet")
t["y_bin"] = np.where(t.label >= 0.8, 1, np.where(t.label <= 0.2, 0, -1))
t["log_lines"] = np.log1p(t.turn_lines); t["log_files"] = np.log1p(t.n_files)
t["any_test"] = (t.n_test_files > 0).astype(int); t["log_prompt_chars"] = np.log1p(t.prompt.fillna("").str.len())
t["log_turn_idx"] = np.log1p(t.turn_idx); t["success"] = pd.to_numeric(t.session_success, errors="coerce")
NUM = ["log_lines", "log_files", "any_test", "log_prompt_chars", "log_turn_idx"]
CAT = ["prompt_intent", "prompt_pushback", "agent"]
def design(df, ref=None):
    X = pd.get_dummies(df[NUM + CAT].fillna({c: "none" for c in CAT}), columns=CAT, dtype=float)
    return X.reindex(columns=ref, fill_value=0.0) if ref is not None else X
tr = t[(t.split == "train") & (t.y_bin >= 0)]
Xtr = design(tr)
mA = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, C=1.0, random_state=0)).fit(Xtr, tr.y_bin)
ts = t[t.split == "test"].merge(sc, on=["session_id", "turn_idx"], how="inner")
assert len(ts) == len(te) == len(sc), (len(ts), len(te), len(sc))
ts["A"] = mA.predict_proba(design(ts, ref=Xtr.columns))[:, 1]
ts["size_only"] = -ts.turn_lines

ev = lambda col, d=ts: evaluate(d.label, d[col], d.repo_id, d.turn_lines)
out = {"git_commit": gh, "ckpt": a.ckpt, "date": datetime.datetime.utcnow().isoformat(timespec="seconds") + "Z",
       "n_test": int(len(ts)), "RM": ev("score"), "A_features": ev("A"), "size_only_neg_lines": ev("size_only")}
tc = ts.dropna(subset=["success"])
out["C_session_success"] = ev("success", tc); out["C_session_success"]["coverage"] = round(len(tc) / len(ts), 4)
out["paired_auroc_RM_minus_A"] = paired_auc_diff(ts.label, ts.score, ts.A, ts.repo_id)
out["paired_auroc_RM_minus_size"] = paired_auc_diff(ts.label, ts.score, ts.size_only, ts.repo_id)
out["paired_auroc_RM_minus_C"] = paired_auc_diff(tc.label, tc.score, tc.success, tc.repo_id)
json.dump(out, open(OUT, "w"), indent=1)
with open("results/test_evals.log", "a") as f:
    f.write(f"{out['date']} Phase 3 RM test eval, ckpt {a.ckpt}, git {gh}: n={len(ts)}, "
            f"RM AUROC {out['RM']['auroc']} {out['RM']['auroc_ci95']}, Spearman {out['RM']['spearman']}; "
            f"A AUROC {out['A_features']['auroc']}; C AUROC {out['C_session_success']['auroc']} -> {OUT}\n")
print(json.dumps(out, indent=1))
