"""Shared metrics, same definitions as src/baselines.py (DECISIONS run 3): binary = label >= 0.8
vs <= 0.2 (middle dropped) for AUROC; Spearman on the continuous label; 95% CIs from 1,000
bootstrap resamples of repos (seed 0). Also AUROC inside turn-size buckets (short-diff check).
"""
import numpy as np
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

SIZE_BUCKETS = [(1, 5), (6, 20), (21, 100), (101, 10**9)]  # agent lines left by the turn


def _auc(y, s):
    b = y >= 0
    return roc_auc_score(y[b], s[b]) if len(np.unique(y[b])) == 2 else np.nan


def evaluate(labels, scores, repos, sizes=None, reps=1000, seed=0):
    lab = np.asarray(labels, float); s = np.asarray(scores, float); repos = np.asarray(repos)
    y = np.where(lab >= 0.8, 1, np.where(lab <= 0.2, 0, -1))
    out = {"n": int(len(lab)), "n_binary": int((y >= 0).sum()), "n_repos": int(len(set(repos))),
           "auroc": round(float(_auc(y, s)), 4), "spearman": round(float(spearmanr(s, lab).statistic), 4)}
    rng = np.random.default_rng(seed)
    uniq = np.unique(repos); idx = {r: np.where(repos == r)[0] for r in uniq}
    aucs, rhos = [], []
    for _ in range(reps):
        ii = np.concatenate([idx[r] for r in rng.choice(uniq, len(uniq), replace=True)])
        aucs.append(_auc(y[ii], s[ii])); rhos.append(spearmanr(s[ii], lab[ii]).statistic)
    q = lambda a: [round(float(np.nanpercentile(a, 2.5)), 4), round(float(np.nanpercentile(a, 97.5)), 4)]
    out["auroc_ci95"], out["spearman_ci95"] = q(aucs), q(rhos)
    if sizes is not None:
        sz = np.asarray(sizes)
        out["spearman_score_vs_size"] = round(float(spearmanr(s, sz).statistic), 4)
        out["by_size"] = {}
        for lo, hi in SIZE_BUCKETS:
            m = (sz >= lo) & (sz <= hi)
            out["by_size"][f"{lo}-{hi if hi < 10**9 else 'inf'}"] = {
                "n": int(m.sum()), "n_binary": int((y[m] >= 0).sum()),
                "pos_rate": round(float((y[m] == 1).sum() / max(1, (y[m] >= 0).sum())), 4),
                "auroc": round(float(_auc(y[m], s[m])), 4) if m.sum() else None}
    return out


def paired_auc_diff(labels, s1, s2, repos, reps=1000, seed=0):
    """AUROC(s1) - AUROC(s2) with a repo-clustered bootstrap CI."""
    lab = np.asarray(labels, float); a = np.asarray(s1, float); b = np.asarray(s2, float); repos = np.asarray(repos)
    y = np.where(lab >= 0.8, 1, np.where(lab <= 0.2, 0, -1))
    rng = np.random.default_rng(seed)
    uniq = np.unique(repos); idx = {r: np.where(repos == r)[0] for r in uniq}
    d = []
    for _ in range(reps):
        ii = np.concatenate([idx[r] for r in rng.choice(uniq, len(uniq), replace=True)])
        d.append(_auc(y[ii], a[ii]) - _auc(y[ii], b[ii]))
    return {"diff": round(float(_auc(y, a) - _auc(y, b)), 4),
            "ci95": [round(float(np.nanpercentile(d, 2.5)), 4), round(float(np.nanpercentile(d, 97.5)), 4)]}
