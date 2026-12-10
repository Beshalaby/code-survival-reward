"""Phase 2 stats: survival label distributions by mode, agent, repo and diff size.
Writes results/stats.json and figures/*.png. Descriptive stats use all
splits; no model is fit here.
"""
import json, subprocess
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

t = pd.read_parquet("data/turn_labels.parquet")
commit = subprocess.check_output(["git", "rev-parse", "HEAD"]).decode().strip()
t["size_bucket"] = pd.cut(t.turn_lines, [0, 5, 20, 50, 200, 1000, np.inf],
                          labels=["1-5", "6-20", "21-50", "51-200", "201-1000", ">1000"])


def summ(g):
    return {"n": int(len(g)), "mean": round(float(g.mean()), 4), "median": round(float(g.median()), 4),
            "share_ge_0.8": round(float((g >= 0.8).mean()), 4), "share_le_0.2": round(float((g <= 0.2).mean()), 4)}


out = {"git_commit": commit, "n_turns": int(len(t)), "n_sessions": int(t.session_id.nunique()),
       "n_repos": int(t.repo_id.nunique()), "overall": summ(t.label),
       "overall_norm": summ(t.label_norm.dropna()),
       "by_split": {k: summ(g.label) for k, g in t.groupby("split")},
       "by_mode": {k: summ(g.label) for k, g in t.groupby("mode")},
       "by_agent": {k: summ(g.label) for k, g in t.groupby("agent") if len(g) >= 30},
       "by_size": {str(k): summ(g.label) for k, g in t.groupby("size_bucket", observed=True)},
       "by_intent": {k: summ(g.label) for k, g in t.groupby(t.prompt_intent.fillna("none"))},
       "by_pushback": {k: summ(g.label) for k, g in t.groupby(t.prompt_pushback.fillna("none"))},
       "spearman_label_vs_turn_lines": round(float(t.label.corr(t.turn_lines, method="spearman")), 4)}
rep = t.groupby("repo_id").label.agg(["size", "mean"])
rep = rep[rep["size"] >= 20]
out["by_repo_ge20_turns"] = {"n_repos": int(len(rep)), "mean_of_repo_means": round(float(rep["mean"].mean()), 4),
                             "std_of_repo_means": round(float(rep["mean"].std()), 4),
                             "min": round(float(rep["mean"].min()), 4), "max": round(float(rep["mean"].max()), 4)}
json.dump(out, open("results/stats.json", "w"), indent=1)

fig, ax = plt.subplots(2, 2, figsize=(11, 8))
ax[0, 0].hist(t.label, bins=20, color="#4a7ab5"); ax[0, 0].set_title("Per-turn survival (all turns)")
ax[0, 0].set_xlabel("share of the turn's agent lines kept"); ax[0, 0].set_ylabel("turns")
modes = ["collaborative", "vibe", "human_only", "unknown"]
ax[0, 1].boxplot([t.label[t["mode"] == m] for m in modes], tick_labels=modes); ax[0, 1].set_title("By session mode")
b = t.groupby("size_bucket", observed=True).label.mean()
ax[1, 0].bar(b.index.astype(str), b.values, color="#4a7ab5"); ax[1, 0].set_title("Mean survival by turn size (agent lines)")
ax[1, 0].set_ylim(0, 1)
ax[1, 1].hist(rep["mean"], bins=20, color="#4a7ab5"); ax[1, 1].set_title(f"Repo mean survival ({len(rep)} repos, >=20 turns)")
plt.tight_layout(); plt.savefig("figures/survival_distributions.png", dpi=120)
print(json.dumps({k: out[k] for k in ["n_turns", "overall", "by_mode", "by_size", "spearman_label_vs_turn_lines"]}, indent=0))
