"""Repo-level train/val/test split (Phase 1). Written once; never regenerate after Phase 1.

Unit = repo group: a fork is grouped with its GitHub `source` (root) repo so near-identical
code never lands in two splits. Groups are shuffled with a fixed seed and filled into test,
then val, until each holds >= 10% of sessions. Groups holding more than MAX_EVAL_SHARE of all
sessions go to train so one repo cannot dominate an eval split (DECISIONS run 2).
"""
import json, random, subprocess, sys
import pandas as pd
SEED = 20261210
MAX_EVAL_SHARE = 0.02
r = pd.read_parquet("data/raw/repositories.parquet", columns=["repo_id", "is_fork", "repo_github_metadata"])
s = pd.read_parquet("data/raw/sessions.parquet", columns=["session_id", "repo_id"])
def root(row):
    if not row.is_fork: return row.repo_id
    try: d = json.loads(row.repo_github_metadata)
    except Exception: return row.repo_id
    return ((d.get("source") or d.get("parent") or {}).get("full_name")) or row.repo_id
r["group"] = r.apply(root, axis=1)
n_sess = s.groupby("repo_id").size()
r["sessions"] = r.repo_id.map(n_sess).fillna(0).astype(int)
g = r.groupby("group").sessions.sum()
total = g.sum()
groups = sorted(g.index)
random.Random(SEED).shuffle(groups)
assign, filled = {}, {"test": 0, "val": 0}
for grp in groups:
    w = g[grp]
    if w / total > MAX_EVAL_SHARE:
        assign[grp] = "train"; continue
    for sp in ("test", "val"):
        if filled[sp] < 0.10 * total:
            assign[grp] = sp; filled[sp] += w; break
    else:
        assign[grp] = "train"
r["split"] = r.group.map(assign)
commit = subprocess.check_output(["git", "rev-parse", "HEAD"]).decode().strip()
out = {"seed": SEED, "max_eval_share": MAX_EVAL_SHARE, "unit": "repo group (fork -> GitHub source)",
       "dataset_revision": "df393df57195593d4227aefc31f691f01d4b81a5", "git_commit": commit,
       "repos": {sp: sorted(r.loc[r.split == sp, "repo_id"]) for sp in ("train", "val", "test")}}
json.dump(out, open("data/splits.json", "w"), indent=1)
summ = {sp: {"repos": int((r.split == sp).sum()), "groups": int(sum(1 for v in assign.values() if v == sp)),
             "sessions": int(r.loc[r.split == sp, "sessions"].sum())} for sp in ("train", "val", "test")}
for sp in summ: summ[sp]["session_share"] = round(summ[sp]["sessions"] / total, 4)
json.dump({"git_commit": commit, "total_sessions": int(total), "splits": summ}, open("results/split_summary.json", "w"), indent=1)
# sanity: no group or repo in two splits
assert r.groupby("group").split.nunique().max() == 1
print(json.dumps(summ))
