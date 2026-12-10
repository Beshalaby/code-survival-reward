"""Phase 5 (Exp 3) turn selection: test-split turns whose pre-turn code can be rebuilt.

Selection uses only structure (no survival label, no judge or RM score), so it cannot bias the
comparison. For each candidate turn it saves what a patch generator needs and what the metric
needs:
  - prompt: the user's request for the turn
  - pre: {file: text before the turn's first edit}, rebuilt by reverse-applying the commit patch
    to committed_version and replaying earlier agent edits (same code path as labels.py)
  - committed: {file: committed_version}, the code the human actually kept (metric reference)
  - agent_post: {file: text at the end of the turn}, the original agent's patch (for reference)
Filters (counts recorded in results/phase5_selection.json):
  F1 test split; one linked commit; no uncommitted files; 1-3 files; 3-300 agent lines
  F2 every file: status ok, replay_exact True (our replay equals SWE-chat's agent_version)
  F3 replay of the turn succeeds and the turn is the last agent turn to edit each file in that
     commit (so committed minus pre is this turn plus human edits, not later agent turns)
  F4 pre-turn context fits: total pre text <= 60,000 chars
  F5 the reference diff (pre -> committed) is non-empty
Then sample up to 200 with seed 0, at most 10 turns per repo.

Usage: python -I src/phase5_select.py --out data/phase5_turns.jsonl
"""
import argparse, json, pathlib, subprocess, sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import numpy as np, pandas as pd, pyarrow.parquet as pq
from labels import parse_patch, reverse_apply, apply_change, turn_of, match_path

ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True)
ap.add_argument("--n", type=int, default=200); ap.add_argument("--per-repo", type=int, default=10)
ap.add_argument("--max-pre-chars", type=int, default=60000); ap.add_argument("--seed", type=int, default=0)
a = ap.parse_args()
counts = {}

t = pd.read_parquet("data/turn_labels.parquet",
                    columns=["session_id", "turn_idx", "split", "n_commits", "n_uncommitted_files", "n_files",
                             "turn_lines", "prompt", "repo_id", "checkpoint_pk"])
counts["test_turns"] = int((t.split == "test").sum())
t = t[(t.split == "test") & (t.n_commits == 1) & (t.n_uncommitted_files == 0) & t.n_files.between(1, 3)
      & t.turn_lines.between(3, 300) & t.prompt.fillna("").str.strip().astype(bool)]
counts["F1_structure"] = len(t)

parts = sorted(pathlib.Path("data/labels/parts").glob("*"))
tf = pd.concat([pd.read_parquet(p) for p in parts if p.name.endswith("_turnfiles.parquet")])
fl = pd.concat([pd.read_parquet(p) for p in parts if p.name.endswith("_files.parquet")])
tf = tf.merge(t[["session_id", "turn_idx"]], on=["session_id", "turn_idx"]).drop_duplicates(
    ["session_id", "turn_idx", "commit_sha", "file"])
fl = fl.drop_duplicates(["commit_sha", "file"])
tf = tf.merge(fl[["commit_sha", "file", "status", "replay_exact"]], on=["commit_sha", "file"], how="left")
good = tf.groupby(["session_id", "turn_idx"]).apply(
    lambda g: bool((g.status == "ok").all() and (g.replay_exact == True).all() and g.commit_sha.nunique() == 1),
    include_groups=False)
good = good[good].index
t = t.set_index(["session_id", "turn_idx"]).loc[good].reset_index()
tf = tf.set_index(["session_id", "turn_idx"]).loc[good].reset_index()
counts["F2_replay_exact"] = len(t)

turns = pd.read_parquet("data/turns.parquet", columns=["session_id", "timestamp"])
pts = {}
for sid, ts in zip(turns.session_id, turns.timestamp):
    pts.setdefault(sid, []).append(pd.Timestamp(ts).timestamp())
cp = pd.read_parquet("data/raw/checkpoints.parquet", columns=["checkpoint_pk", "session_pks", "session_count"])
single = {k: json.loads(s)[0] for k, s, n in zip(cp.checkpoint_pk, cp.session_pks, cp.session_count) if n == 1}

want = {}  # (checkpoint_pk, sha) -> list of (session_id, turn_idx, [files])
for (sid, ti), g in tf.groupby(["session_id", "turn_idx"]):
    want.setdefault((g.checkpoint_pk.iloc[0], g.commit_sha.iloc[0]), []).append((sid, int(ti), list(g.file)))

pf = pq.ParquetFile("data/raw/commits.parquet")
keys = pq.read_table("data/raw/commits.parquet", columns=["checkpoint_pk", "commit_sha"]).to_pandas()
bounds, start = [], 0
for i in range(pf.metadata.num_row_groups):
    n = pf.metadata.row_group(i).num_rows; bounds.append((start, start + n)); start += n
hit = [i for i, (s0, s1) in enumerate(bounds)
       if any(k in want for k in zip(keys.checkpoint_pk.iloc[s0:s1], keys.commit_sha.iloc[s0:s1]))]

rebuilt, fail = {}, {"F3_replay_failed": 0, "F3_not_last_turn": 0}
for rg in hit:
    for b in pf.iter_batches(batch_size=2, row_groups=[rg],
                             columns=["checkpoint_pk", "commit_sha", "agent_changes", "file_attribution", "patch"]):
        for r in b.to_pylist():
            k = (r["checkpoint_pk"], r["commit_sha"])
            if k not in want or k in rebuilt or not isinstance(r["agent_changes"], str):
                continue
            fa = json.loads(r["file_attribution"]); patches = parse_patch(r["patch"])
            files = {f: v for f, v in fa.items() if isinstance(v, dict) and "committed_version" in v}
            by_file = {}
            for ch in json.loads(r["agent_changes"]):
                rel = match_path(ch.get("file_path") or "", files.keys())
                if rel is not None:
                    by_file.setdefault(rel, []).append(ch)
            out = {}
            for rel, chs in by_file.items():
                committed = files[rel].get("committed_version") or ""
                base = reverse_apply(committed, patches[rel]) if rel in patches else None
                if base is None:
                    out[rel] = None; continue
                text, pre, post, order, ok = base, {}, {}, [], True
                for ch in chs:
                    sid = ch.get("session_id") or single.get(r["checkpoint_pk"])
                    ti = turn_of(pts, sid, ch.get("timestamp"))
                    tk = (sid, ti)
                    if tk not in pre:
                        pre[tk] = text; order.append(tk)
                    new = apply_change(text, ch)
                    if new is None:
                        ok = False; break
                    text = new; post[tk] = text
                out[rel] = {"ok": ok, "pre": pre, "post": post, "last": order[-1] if order else None,
                            "committed": committed}
            rebuilt[k] = out

rows = []
for k, lst in want.items():
    out = rebuilt.get(k, {})
    for sid, ti, fls in lst:
        pre, post, com, bad = {}, {}, {}, None
        for f in fls:
            o = out.get(f)
            if not o or not o["ok"] or (sid, ti) not in o["pre"]:
                bad = "F3_replay_failed"; break
            if o["last"] != (sid, ti):
                bad = "F3_not_last_turn"; break
            pre[f], post[f], com[f] = o["pre"][(sid, ti)], o["post"][(sid, ti)], o["committed"]
        if bad:
            fail[bad] += 1; continue
        rows.append({"session_id": sid, "turn_idx": ti, "checkpoint_pk": k[0], "commit_sha": k[1],
                     "pre": pre, "agent_post": post, "committed": com})
counts.update(fail); counts["F3_ok"] = len(rows)
rows = [x for x in rows if sum(len(v) for v in x["pre"].values()) <= a.max_pre_chars]
counts["F4_context_fits"] = len(rows)
rows = [x for x in rows if any(x["pre"][f] != x["committed"][f] for f in x["pre"])]
counts["F5_reference_nonempty"] = len(rows)

meta = t.set_index(["session_id", "turn_idx"])
df = pd.DataFrame([{"i": i, "repo_id": meta.loc[(x["session_id"], x["turn_idx"]), "repo_id"]} for i, x in enumerate(rows)])
rng = np.random.default_rng(a.seed)
df = df.iloc[rng.permutation(len(df))]
df = df.groupby("repo_id", sort=False).head(a.per_repo).head(a.n)
counts["qualified_repos"] = int(pd.Series([meta.loc[(x["session_id"], x["turn_idx"]), "repo_id"] for x in rows]).nunique()) if rows else 0
counts["selected"] = len(df); counts["selected_repos"] = int(df.repo_id.nunique())
with open(a.out, "w") as f:
    for i in sorted(df.i):
        x = rows[i]; m = meta.loc[(x["session_id"], x["turn_idx"])]
        f.write(json.dumps({**{k: x[k] for k in ("session_id", "turn_idx", "checkpoint_pk", "commit_sha")},
                            "repo_id": m.repo_id, "prompt": m.prompt, "pre": x["pre"],
                            "agent_post": x["agent_post"], "committed": x["committed"]}) + "\n")
res = {"git_commit": subprocess.check_output(["git", "rev-parse", "HEAD"]).decode().strip(),
       "params": vars(a), "counts": counts, "out": a.out}
json.dump(res, open("results/phase5_selection.json", "w"), indent=1)
print(json.dumps(res, indent=1))
