"""Score Baseline B (LLM judge) on val and compare with A and C on the exact same turns.

Reads results/judge_raw_<tag>.jsonl (written by src/baseline_b_judge.py), joins to
data/turn_labels.parquet, refits baseline A on train (same recipe as src/baselines.py) and
evaluates A, C, size-only and B on the turns the judge scored. Metrics and repo-clustered
bootstrap CIs follow src/baselines.py (1,000 reps, seed 0). Paired AUROC difference B - A and
B - C with the same repo resamples. Writes results/baseline_b.json and merges a "B_llm_judge"
entry into results/baselines.json. Val only; test is never read for scoring.

Usage: python -I src/score_baseline_b.py --tag <tag> --model <model id> --effort <effort>
"""
import argparse, json, subprocess
import numpy as np, pandas as pd
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

SEED, REPS = 0, 1000
ap = argparse.ArgumentParser()
ap.add_argument("--tag", required=True); ap.add_argument("--model", required=True); ap.add_argument("--effort", required=True)
a = ap.parse_args()

t = pd.read_parquet("data/turn_labels.parquet")
t["y_bin"] = np.where(t.label >= 0.8, 1, np.where(t.label <= 0.2, 0, -1))
t["log_lines"] = np.log1p(t.turn_lines); t["log_files"] = np.log1p(t.n_files)
t["any_test"] = (t.n_test_files > 0).astype(int)
t["log_prompt_chars"] = np.log1p(t.prompt.fillna("").str.len()); t["log_turn_idx"] = np.log1p(t.turn_idx)
t["success"] = pd.to_numeric(t.session_success, errors="coerce")
NUM = ["log_lines", "log_files", "any_test", "log_prompt_chars", "log_turn_idx"]
CAT = ["prompt_intent", "prompt_pushback", "agent"]

def design(df, ref=None):
    X = pd.get_dummies(df[NUM + CAT].fillna({c: "none" for c in CAT}), columns=CAT, dtype=float)
    return X if ref is None else X.reindex(columns=ref, fill_value=0.0)

tr = t[t.split == "train"]; trb = tr[tr.y_bin >= 0]
Xtr = design(trb)
m = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, C=1.0, random_state=SEED)).fit(Xtr, trb.y_bin)

raw = pd.DataFrame([json.loads(l) for l in open(f"results/judge_raw_{a.tag}.jsonl")]).drop_duplicates(["session_id", "turn_idx"])
n_called = len(raw); n_unparsed = int(raw.score.isna().sum())
va = t[t.split == "val"].merge(raw[["session_id", "turn_idx", "score"]], on=["session_id", "turn_idx"])
assert len(va) == n_called, "judge rows that do not join to val turns"
va = va.dropna(subset=["score"]).copy()
va["B"] = va.score.astype(float)
va["A"] = m.predict_proba(design(va, ref=Xtr.columns))[:, 1]
va["size_only"] = -va.turn_lines.astype(float)
va["C"] = va.success

def auc(df, c):
    b = df[(df.y_bin >= 0) & df[c].notna()]
    return roc_auc_score(b.y_bin, b[c]) if b.y_bin.nunique() == 2 else np.nan

def rho(df, c):
    d = df[df[c].notna()]
    return spearmanr(d[c], d.label).statistic

cols = ["B", "A", "C", "size_only"]
point = {c: (auc(va, c), rho(va, c)) for c in cols}
rng = np.random.default_rng(SEED); repos = va.repo_id.unique(); g = {r: x for r, x in va.groupby("repo_id")}
bs = {c: ([], []) for c in cols}; diffs = {"B_minus_A": [], "B_minus_C": []}
for _ in range(REPS):
    s = pd.concat([g[r] for r in rng.choice(repos, len(repos), replace=True)])
    av = {c: auc(s, c) for c in cols}
    for c in cols:
        bs[c][0].append(av[c]); bs[c][1].append(rho(s, c))
    diffs["B_minus_A"].append(av["B"] - av["A"]); diffs["B_minus_C"].append(av["B"] - av["C"])
ci = lambda x: [round(float(np.nanpercentile(x, 2.5)), 4), round(float(np.nanpercentile(x, 97.5)), 4)]
res = {c: {"auroc": round(float(point[c][0]), 4), "auroc_ci95": ci(bs[c][0]),
           "spearman": round(float(point[c][1]), 4), "spearman_ci95": ci(bs[c][1])} for c in cols}
bin_ = va[va.y_bin >= 0]
out = {"git_commit": subprocess.check_output(["git", "rev-parse", "HEAD"]).decode().strip(),
       "judge_model": a.model, "reasoning_effort": a.effort, "raw_file": f"results/judge_raw_{a.tag}.jsonl",
       "n_called": n_called, "n_unparsed": n_unparsed, "n_scored": int(len(va)), "n_scored_binary": int(len(bin_)),
       "n_repos": int(va.repo_id.nunique()), "positive_rate_binary": round(float(bin_.y_bin.mean()), 4),
       "C_coverage": round(float(va.success.notna().mean()), 4),
       "judge_score_mean": round(float(va.B.mean()), 2), "judge_score_mean_kept": round(float(bin_.B[bin_.y_bin == 1].mean()), 2),
       "judge_score_mean_dropped": round(float(bin_.B[bin_.y_bin == 0].mean()), 2),
       "spearman_judge_vs_lines": round(float(spearmanr(va.B, va.turn_lines).statistic), 4),
       "same_turns": res,
       "paired_auroc_diff": {k: {"point": round(float(point["B"][0] - point[k[-1]][0]), 4), "ci95": ci(v)} for k, v in diffs.items()},
       "notes": "All four scores evaluated on the same judged val turns. A is refit on train exactly as in src/baselines.py. CIs: repo-clustered bootstrap, 1,000 reps, seed 0."}
json.dump(out, open("results/baseline_b.json", "w"), indent=1)
bl = json.load(open("results/baselines.json"))
bl["B_llm_judge"] = {"n_val": out["n_scored"], "n_val_binary": out["n_scored_binary"], "n_val_repos": out["n_repos"],
                     **res["B"], "model": a.model, "reasoning_effort": a.effort, "details": "results/baseline_b.json",
                     "git_commit_scoring": out["git_commit"]}
json.dump(bl, open("results/baselines.json", "w"), indent=1)
print(json.dumps(out, indent=1))
