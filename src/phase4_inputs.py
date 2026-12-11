"""Phase 4: build RM inputs from data/ext_rebench.parquet (DECISIONS run 4 and run 6).

prompt = the text inside <issue_description> (OpenHands boilerplate stripped); files = `+` lines of
model_patch per file, the same layout the RM was trained on. Sample (seed 0), chosen without any
RM score or outcome beyond the stratification below:
  (1) "within": issues with both passing and failing trajectories; per issue up to 2 resolved and
      2 unresolved trajectories (for within-issue comparisons that hold the task fixed);
  (2) "random": 3,000 rows sampled uniformly from all rows (for the overall agreement numbers).
Writes data/phase4_inputs.jsonl.
"""
import json, re, random
import pandas as pd

SEED = 0
t = pd.read_parquet("data/ext_rebench.parquet")
ISSUE = re.compile(r"<issue_description>\s*(.*?)\s*</issue_description>", re.S)


def issue(p):
    m = ISSUE.search(p or "")
    return m.group(1) if m else (p or "")


def plus_lines(patch):
    files, cur = {}, None
    for l in (patch or "").splitlines():
        if l.startswith("+++ "):
            cur = l[4:].strip()
            cur = cur[2:] if cur.startswith("b/") else cur
            if cur != "/dev/null": files.setdefault(cur, [])
        elif l.startswith("+") and cur and cur != "/dev/null":
            files[cur].append(l[1:])
    return {k: v for k, v in files.items() if v}


both = t.groupby("instance_id").resolved.transform("nunique") == 2
rng = random.Random(SEED)
within = []
for iid, g in t[both].groupby("instance_id", sort=True):
    for res in (1, 0):
        ids = sorted(g[g.resolved == res].trajectory_id)
        within += rng.sample(ids, min(2, len(ids)))
rand = t.sample(3000, random_state=SEED).trajectory_id.tolist()
sel = {tid: [] for tid in within + rand}
for tid in within: sel[tid].append("within")
for tid in rand: sel[tid].append("random")
s = t[t.trajectory_id.isin(sel)]
with open("data/phase4_inputs.jsonl", "w") as f:
    for r in s.itertuples():
        f.write(json.dumps({"trajectory_id": r.trajectory_id, "instance_id": r.instance_id, "repo": r.repo,
                            "resolved": int(r.resolved), "lines_added": int(r.patch_lines_added),
                            "sample": sel[r.trajectory_id], "prompt": issue(r.prompt),
                            "files": plus_lines(r.patch)}) + "\n")
print(json.dumps({"rows": len(s), "within": len(within), "random": len(rand),
                  "within_issues": int(t[both].instance_id.nunique())}))
