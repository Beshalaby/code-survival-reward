"""Check Entire's agent_percentage (used for coding mode) against our replay. For sessions Entire
calls human-only (agent_percentage == 0), how often does our pipeline find agent lines that survive
into the commit? Writes results/mode_check.json."""
import json, subprocess
import pandas as pd
t = pd.read_parquet("data/turn_labels.parquet")
s = t.groupby("session_id").agg(kept=("kept_raw", "sum"), lines=("turn_lines", "sum"),
                                 ap=("agent_percentage", "first"), mv=("session_id", "size"))
ss = pd.read_parquet("data/raw/sessions.parquet", columns=["session_id", "attribution_metric_version", "agent_lines", "total_committed"])
s = s.join(ss.set_index("session_id"))
ho = s[s.ap <= 0]
out = {"git_commit": subprocess.check_output(["git", "rev-parse", "HEAD"]).decode().strip(),
       "labeled_sessions": int(len(s)),
       "entire_human_only_sessions": int(len(ho)),
       "of_those_with_kept_agent_lines": int((ho.kept > 0).sum()),
       "share_with_kept_agent_lines": round(float((ho.kept > 0).mean()), 4),
       "their_kept_agent_lines_total": int(ho.kept.sum()),
       "entire_agent_lines_zero_share": round(float((ho.agent_lines.fillna(0) == 0).mean()), 4),
       "attribution_metric_version_counts": {str(k): int(v) for k, v in ho.attribution_metric_version.value_counts(dropna=False).items()},
       "entire_agent_percentage_null_sessions": int(s.ap.isna().sum())}
json.dump(out, open("results/mode_check.json", "w"), indent=1)
print(json.dumps(out, indent=1))
