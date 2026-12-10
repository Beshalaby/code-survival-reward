"""Phase 4 prep: turn nebius/SWE-rebench-openhands-trajectories (cc-by-4.0, pinned revision) into
(prompt, patch, tests-pass) rows in the same shape the reward model scores.

prompt = the task text the agent got (first user message of the trajectory), patch = model_patch,
resolved = tests from the linked PR pass. Writes data/ext_rebench.parquet and results/phase4_source.json.
"""
import json, subprocess
import pandas as pd, pyarrow.parquet as pq

SRC = "data/raw_ext/swe-rebench-openhands/trajectories.parquet"
REV = "35455389ab51bf5e2306bfd436ef72d0f98bf882"
pf = pq.ParquetFile(SRC)
rows = []
for b in pf.iter_batches(batch_size=500, columns=["trajectory_id", "instance_id", "repo", "trajectory",
                                                   "model_patch", "exit_status", "resolved"]):
    for r in b.to_pylist():
        traj = r["trajectory"]
        if isinstance(traj, str):
            traj = json.loads(traj)
        prompt = next((m.get("content") for m in traj or [] if m.get("role") == "user"), None)
        if isinstance(prompt, list):
            prompt = " ".join(p.get("text", "") for p in prompt if isinstance(p, dict))
        rows.append({"trajectory_id": r["trajectory_id"], "instance_id": r["instance_id"], "repo": r["repo"],
                     "prompt": prompt, "patch": r["model_patch"], "submitted": "submit" in (r["exit_status"] or ""),
                     "resolved": int(r["resolved"])})
t = pd.DataFrame(rows)
t["patch_lines_added"] = t.patch.fillna("").map(lambda p: sum(1 for l in p.splitlines() if l.startswith("+") and not l.startswith("+++")))
t = t[(t.patch_lines_added > 0) & t.prompt.notna()]
sc_repos = set(pd.read_parquet("data/raw/repositories.parquet", columns=["repo_id"]).repo_id.str.lower())
t["repo_in_swechat"] = t.repo.str.lower().isin(sc_repos)
t.to_parquet("data/ext_rebench.parquet", index=False)
out = {"git_commit": subprocess.check_output(["git", "rev-parse", "HEAD"]).decode().strip(),
       "source": "nebius/SWE-rebench-openhands-trajectories", "revision": REV, "license": "cc-by-4.0",
       "rows_raw": pf.metadata.num_rows, "rows_nonempty_patch": int(len(t)),
       "resolved_rate": round(float(t.resolved.mean()), 4), "n_repos": int(t.repo.nunique()),
       "n_instances": int(t.instance_id.nunique()),
       "instances_with_both_outcomes": int((t.groupby("instance_id").resolved.nunique() == 2).sum()),
       "rows_repo_in_swechat": int(t.repo_in_swechat.sum()),
       "median_patch_lines_added": float(t.patch_lines_added.median())}
json.dump(out, open("results/phase4_source.json", "w"), indent=1)
print(json.dumps(out, indent=1))
