"""Phase 4 (Exp 2): survival RM score vs. unit-test outcome on SWE-rebench OpenHands patches.

Reads data/phase4_inputs.jsonl (src/phase4_inputs.py) and data/phase4_scores.jsonl (src/rm_score.py).
Writes results/rm_vs_tests.json and data/disagreements.md (local only: quotes dataset text).

- "random" sample (3,000 rows): AUROC of RM score vs resolved, repo-clustered bootstrap CI; same for
  patch size (fewer added lines = higher) as a reference; confusion table at the median RM score.
- "within" sample: issues with both outcomes; within-issue pairwise accuracy = share of
  (resolved, unresolved) pairs of the same issue where the resolved patch scores higher (ties half),
  bootstrap over issues.
- Disagreements: 25 high-RM + failed and 25 low-RM + passed from the random sample (top / bottom
  quartile of RM score), seed 0. Category labels are left for Bassil (DRAFT only).
"""
import json, random, subprocess
import numpy as np
from sklearn.metrics import roc_auc_score

inp = {r["trajectory_id"]: r for r in map(json.loads, open("data/phase4_inputs.jsonl"))}
sc = {r["trajectory_id"]: r["score"] for r in map(json.loads, open("data/phase4_scores.jsonl"))}
assert inp.keys() == sc.keys()
rows = [dict(r, score=sc[k]) for k, r in inp.items()]


def clustered_auc(rs, key, reps=1000, seed=0):
    y = np.array([r["resolved"] for r in rs]); s = np.array([key(r) for r in rs], float)
    repos = np.array([r["repo"] for r in rs]); uniq = np.unique(repos)
    idx = {u: np.where(repos == u)[0] for u in uniq}; rng = np.random.default_rng(seed); b = []
    for _ in range(reps):
        ii = np.concatenate([idx[u] for u in rng.choice(uniq, len(uniq))])
        if len(np.unique(y[ii])) == 2: b.append(roc_auc_score(y[ii], s[ii]))
    return {"auroc": round(float(roc_auc_score(y, s)), 4),
            "ci95": [round(float(np.percentile(b, 2.5)), 4), round(float(np.percentile(b, 97.5)), 4)]}


rand = [r for r in rows if "random" in r["sample"]]
within = [r for r in rows if "within" in r["sample"]]
thr = float(np.median([r["score"] for r in rand]))
hi = lambda r: r["score"] >= thr
conf = {"high_rm_pass": sum(hi(r) and r["resolved"] for r in rand), "high_rm_fail": sum(hi(r) and not r["resolved"] for r in rand),
        "low_rm_pass": sum(not hi(r) and r["resolved"] for r in rand), "low_rm_fail": sum(not hi(r) and not r["resolved"] for r in rand)}

by_issue = {}
for r in within: by_issue.setdefault(r["instance_id"], []).append(r)
acc = []
for iid, g in sorted(by_issue.items()):
    P = [r["score"] for r in g if r["resolved"]]; F = [r["score"] for r in g if not r["resolved"]]
    acc.append(np.mean([(p > f) + 0.5 * (p == f) for p in P for f in F]))
acc_size = []
for iid, g in sorted(by_issue.items()):
    P = [-r["lines_added"] for r in g if r["resolved"]]; F = [-r["lines_added"] for r in g if not r["resolved"]]
    acc_size.append(np.mean([(p > f) + 0.5 * (p == f) for p in P for f in F]))
rng = np.random.default_rng(0)
bt = lambda a: [round(float(np.percentile([np.mean(rng.choice(a, len(a))) for _ in range(1000)], q)), 4) for q in (2.5, 97.5)]

out = {"git_commit": subprocess.check_output(["git", "rev-parse", "HEAD"]).decode().strip(),
       "source": "nebius/SWE-rebench-openhands-trajectories @35455389 (results/phase4_source.json)",
       "random_sample": {"n": len(rand), "n_repos": len({r["repo"] for r in rand}),
                         "resolved_rate": round(float(np.mean([r["resolved"] for r in rand])), 4),
                         "rm": clustered_auc(rand, lambda r: r["score"]),
                         "size_only_fewer_lines": clustered_auc(rand, lambda r: -r["lines_added"]),
                         "threshold_median_rm_score": round(thr, 4), "confusion": conf},
       "within_issue": {"n_issues": len(acc), "n_rows": len(within),
                        "rm_pairwise_accuracy": round(float(np.mean(acc)), 4), "rm_ci95": bt(acc),
                        "size_only_pairwise_accuracy": round(float(np.mean(acc_size)), 4), "size_ci95": bt(acc_size)},
       "notes": "0.5 = no agreement with tests. Domain shift: issue reports and OpenHands patches, not SWE-chat follow-up prompts."}
json.dump(out, open("results/rm_vs_tests.json", "w"), indent=1)
print(json.dumps(out, indent=1))

q1, q3 = np.percentile([r["score"] for r in rand], [25, 75])
R = random.Random(0)
hf = sorted([r for r in rand if r["score"] >= q3 and not r["resolved"]], key=lambda r: r["trajectory_id"])
lp = sorted([r for r in rand if r["score"] <= q1 and r["resolved"]], key=lambda r: r["trajectory_id"])
pick = [("High RM score, tests FAIL", r) for r in R.sample(hf, min(25, len(hf)))] + \
       [("Low RM score, tests PASS", r) for r in R.sample(lp, min(25, len(lp)))]
with open("data/disagreements.md", "w") as f:
    f.write("# Phase 4 disagreements: RM vs tests (DRAFT, needs Bassil review)\n\n"
            "50 patches from the random sample where the survival RM and the tests disagree (top / bottom quartile "
            f"of RM score, quartiles {q1:.3f} / {q3:.3f}). For each, fill in a category. Suggested categories: "
            "scope creep, over-engineering, style mismatch, test gap (tests miss a real problem), "
            "RM miss (RM is wrong), unclear. Category labels are Bassil's to assign; none are filled in.\n\n")
    for i, (kind, r) in enumerate(pick, 1):
        body = "\n".join(f"--- {fn}\n" + "\n".join("+" + l for l in ls[:40]) + ("\n[...]" if len(ls) > 40 else "")
                         for fn, ls in list(r["files"].items())[:4])
        f.write(f"## {i}. {kind}\n\n- trajectory: `{r['trajectory_id']}`, repo `{r['repo']}`, RM score {r['score']:.3f}, "
                f"lines added {r['lines_added']}\n- **Category (Bassil):** ____\n- **Notes (Bassil):** ____\n\n"
                f"**Issue (first 1,500 chars):**\n\n```\n{r['prompt'][:1500]}\n```\n\n**Added lines:**\n\n```diff\n{body[:6000]}\n```\n\n")
print("wrote data/disagreements.md with", len(pick), "items")
