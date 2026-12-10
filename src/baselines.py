"""Phase 2 baselines A (logistic regression on simple features) and C (SWE-chat session_success).
Fit on train, report on val only. Test split is not touched.

Targets (DECISIONS run 3): continuous label = kept_raw / turn_lines; binary = 1 if label >= 0.8,
0 if label <= 0.2, middle dropped for AUROC. Metrics: AUROC (binary) and Spearman (continuous),
with 95% bootstrap CIs resampling repos (1,000 reps, seed 0).
Writes results/baselines.json.
"""
import json, subprocess
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

SEED = 0
t = pd.read_parquet("data/turn_labels.parquet")
t["y_bin"] = np.where(t.label >= 0.8, 1, np.where(t.label <= 0.2, 0, -1))
t["log_lines"] = np.log1p(t.turn_lines)
t["log_files"] = np.log1p(t.n_files)
t["any_test"] = (t.n_test_files > 0).astype(int)
t["log_prompt_chars"] = np.log1p(t.prompt.fillna("").str.len())
t["log_turn_idx"] = np.log1p(t.turn_idx)
t["success"] = pd.to_numeric(t.session_success, errors="coerce")

NUM = ["log_lines", "log_files", "any_test", "log_prompt_chars", "log_turn_idx"]
CAT_PROMPT = ["prompt_intent", "prompt_pushback", "agent"]


def design(df, cols_cat, ref=None):
    X = pd.get_dummies(df[NUM + cols_cat].fillna({c: "none" for c in cols_cat}), columns=cols_cat, dtype=float)
    if ref is not None:
        X = X.reindex(columns=ref, fill_value=0.0)
    return X


def boot(df, score_col, reps=1000):
    rng = np.random.default_rng(SEED)
    repos = df.repo_id.unique()
    groups = {r: g for r, g in df.groupby("repo_id")}
    aucs, rhos = [], []
    for _ in range(reps):
        s = pd.concat([groups[r] for r in rng.choice(repos, len(repos), replace=True)])
        b = s[s.y_bin >= 0]
        if b.y_bin.nunique() == 2:
            aucs.append(roc_auc_score(b.y_bin, b[score_col]))
        rhos.append(spearmanr(s[score_col], s.label).statistic)
    q = lambda a: [round(float(np.nanpercentile(a, 2.5)), 4), round(float(np.nanpercentile(a, 97.5)), 4)]
    return q(aucs), q(rhos)


def evaluate(df, score_col):
    b = df[df.y_bin >= 0]
    auc_ci, rho_ci = boot(df, score_col)
    return {"n_val": int(len(df)), "n_val_binary": int(len(b)), "n_val_repos": int(df.repo_id.nunique()),
            "auroc": round(float(roc_auc_score(b.y_bin, b[score_col])), 4), "auroc_ci95": auc_ci,
            "spearman": round(float(spearmanr(df[score_col], df.label).statistic), 4), "spearman_ci95": rho_ci}


tr, va = t[t.split == "train"].copy(), t[t.split == "val"].copy()
out = {"git_commit": subprocess.check_output(["git", "rev-parse", "HEAD"]).decode().strip(),
       "n_train": int(len(tr)), "n_train_binary": int((tr.y_bin >= 0).sum()),
       "val_positive_rate_binary": round(float(va.y_bin[va.y_bin >= 0].mean()), 4)}

for name, cats in [("A_prompt_and_diff_features", CAT_PROMPT), ("A_plus_mode_LEAKY", CAT_PROMPT + ["mode"])]:
    Xtr = design(tr[tr.y_bin >= 0], cats)
    m = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, C=1.0, random_state=SEED))
    m.fit(Xtr, tr.y_bin[tr.y_bin >= 0])
    va[name] = m.predict_proba(design(va, cats, ref=Xtr.columns))[:, 1]
    out[name] = evaluate(va, name)
    coefs = dict(zip(Xtr.columns, m[-1].coef_[0]))
    out[name]["top_coefs"] = {k: round(float(v), 3) for k, v in sorted(coefs.items(), key=lambda kv: -abs(kv[1]))[:8]}

va["size_only"] = -va.turn_lines  # small diff = kept
out["size_only_neg_lines"] = evaluate(va, "size_only")
vc = va.dropna(subset=["success"])
out["C_session_success"] = evaluate(vc, "success")
out["C_session_success"]["coverage_of_val"] = round(len(vc) / len(va), 4)
out["notes"] = ("A_plus_mode_LEAKY uses session mode, which is computed from the committed outcome, so it leaks "
                "the label; reported only for reference. Session success is an LLM rating of the whole session.")
json.dump(out, open("results/baselines.json", "w"), indent=1)
print(json.dumps({k: (v if not isinstance(v, dict) else {kk: vv for kk, vv in v.items() if kk != 'top_coefs'}) for k, v in out.items()}, indent=1))
