"""Phase 5 (Exp 3): best-of-N reranking of the 8 GPT-6 Luna candidates per held-out test turn.

--build: writes data/phase5_rm_inputs.jsonl, one RM input per candidate (and one for the original
  agent patch, cand = -1): the user prompt + raw added lines of diff(pre-turn, candidate) per file,
  the same layout the RM was trained on. Unparsed candidates are empty patches (docs/methods.md).
--analyze: reads data/phase5_rm_scores.jsonl (from src/rm_score.py) and writes results/bestofn.json.

Selectors: (a) random = exact expectation over the 8 candidates; (b) RM = highest score, ties to
the lowest index; oracle = best candidate by the metric (upper bound); the original agent patch as
a reference point. (c) LLM judge = highest GPT-6.2 Sol score with the Baseline B prompt
(results/judge_raw_phase5_cands.jsonl, if complete); (d) tests: not possible, see "not_run".
Metrics (docs/methods.md, fixed before test scoring): exact line F1 and fuzzy line F1 vs the
committed code. 95% CIs: 1,000 bootstrap resamples of repos, seed 0.
"""
import argparse, difflib, json, subprocess, sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import numpy as np
from phase5_metric import f1, fuzzy_f1


def added_raw(pre, post):
    a, b = pre.splitlines(), post.splitlines()
    out = []
    for op, i1, i2, j1, j2 in difflib.SequenceMatcher(a=a, b=b, autojunk=False).get_opcodes():
        if op in ("replace", "insert"):
            out += b[j1:j2]
    return out


def files_of(pre, cand):
    out = {}
    for f in pre:
        if f in cand:
            ls = added_raw(pre[f], cand[f])
            if ls: out[f] = ls
    return out


def load():
    turns = {(r["session_id"], r["turn_idx"]): r for r in map(json.loads, open("data/phase5_turns.jsonl"))}
    cands = {(r["session_id"], r["turn_idx"]): r for r in map(json.loads, open("data/phase5_cands_luna.jsonl"))}
    assert turns.keys() == cands.keys()
    return turns, cands


def build():
    turns, cands = load()
    with open("data/phase5_rm_inputs.jsonl", "w") as f:
        for k, t in turns.items():
            for i, c in enumerate(cands[k]["cands"]):
                f.write(json.dumps({"session_id": k[0], "turn_idx": k[1], "cand": i, "prompt": t["prompt"],
                                    "files": files_of(t["pre"], c["files"] or {})}) + "\n")
            f.write(json.dumps({"session_id": k[0], "turn_idx": k[1], "cand": -1, "prompt": t["prompt"],
                                "files": files_of(t["pre"], t["agent_post"])}) + "\n")
    print("wrote data/phase5_rm_inputs.jsonl")


def boot(vals, repos, reps=1000, seed=0):
    vals, repos = np.asarray(vals, float), np.asarray(repos)
    uniq = np.unique(repos); idx = {r: np.where(repos == r)[0] for r in uniq}
    rng = np.random.default_rng(seed)
    m = [vals[np.concatenate([idx[r] for r in rng.choice(uniq, len(uniq))])].mean() for _ in range(reps)]
    return {"mean": round(float(vals.mean()), 4),
            "ci95": [round(float(np.percentile(m, 2.5)), 4), round(float(np.percentile(m, 97.5)), 4)]}


def analyze(ckpt):
    turns, cands = load()
    sc = {}
    for r in map(json.loads, open("data/phase5_rm_scores.jsonl")):
        sc[(r["session_id"], r["turn_idx"], r["cand"])] = r["score"]
    jpath = pathlib.Path("results/judge_raw_phase5_cands.jsonl")
    judge = {}
    if jpath.exists():
        for r in map(json.loads, jpath.open()):
            sid, c = r["session_id"].rsplit("#", 1)
            judge[(sid, r["turn_idx"], int(c))] = r["score"]
    use_judge = len(judge) == 1600
    rows = []
    for k, t in turns.items():
        cs = cands[k]["cands"]
        pre, ref = t["pre"], t["committed"]
        m = {"f1": [], "fuzzy_f1": []}
        for c in cs:
            post = c["files"] or {}
            m["f1"].append(f1(pre, post, ref)); m["fuzzy_f1"].append(fuzzy_f1(pre, post, ref))
        s = [sc[(k[0], k[1], i)] for i in range(len(cs))]
        pick = int(np.argmax(s))
        nlines = [sum(len(v) for v in files_of(pre, c["files"] or {}).values()) for c in cs]
        r = {"repo": t["repo_id"], "rm_pick_empty": nlines[pick] == 0, "rm_pick_lines": nlines[pick],
             "mean_lines": float(np.mean(nlines)), "agent_score": sc[(k[0], k[1], -1)], "max_cand_score": max(s)}
        if use_judge:  # unparseable judge replies count as -1 (never preferred); ties to the lowest index
            js = [judge[(k[0], k[1], i)] if judge.get((k[0], k[1], i)) is not None else -1 for i in range(len(cs))]
            jpick = int(np.argmax(js))
        for name in m:
            v = m[name]
            if use_judge:
                r[f"{name}_judge"] = v[jpick]
                r[f"{name}_rm_minus_judge"] = v[pick] - v[jpick]
            r[f"{name}_random"] = float(np.mean(v)); r[f"{name}_rm"] = v[pick]; r[f"{name}_oracle"] = max(v)
            r[f"{name}_agent"] = f1(pre, t["agent_post"], ref) if name == "f1" else fuzzy_f1(pre, t["agent_post"], ref)
            r[f"{name}_rm_minus_random"] = v[pick] - float(np.mean(v))
            r[f"{name}_rm_beats_random"] = float(np.mean([v[pick] > x for x in v]) + 0.5 * np.mean([v[pick] == x for x in v]))
        rows.append(r)
    repos = [r["repo"] for r in rows]
    out = {"git_commit": subprocess.check_output(["git", "rev-parse", "HEAD"]).decode().strip(), "ckpt": ckpt,
           "n_turns": len(rows), "n_repos": len(set(repos)), "n_candidates_per_turn": 8,
           "generator": "gpt-6-luna (docs/methods.md)"}
    for name in ("f1", "fuzzy_f1"):
        sels = ["random", "rm", "oracle", "agent", "rm_minus_random", "rm_beats_random"]
        if use_judge: sels += ["judge", "rm_minus_judge"]
        out[name] = {sel: boot([r[f"{name}_{sel}"] for r in rows], repos) for sel in sels}
    out["rm_pick_empty_share"] = round(float(np.mean([r["rm_pick_empty"] for r in rows])), 4)
    out["rm_pick_lines_mean"] = round(float(np.mean([r["rm_pick_lines"] for r in rows])), 2)
    out["candidate_lines_mean"] = round(float(np.mean([r["mean_lines"] for r in rows])), 2)
    out["rm_scores_agent_patch_above_all_candidates_share"] = round(float(np.mean([r["agent_score"] > r["max_cand_score"] for r in rows])), 4)
    out["not_run"] = {"tests": "SWE-chat turns have no runnable tests"}
    if use_judge:
        out["judge"] = {"model": "gpt-6.2-sol", "effort": "low", "prompt": "same as Baseline B (src/baseline_b_judge.py)",
                        "unparsed": sum(v is None for v in judge.values())}
    else:
        out["not_run"]["llm_judge"] = f"judge scores incomplete ({len(judge)} of 1600)"
    out["notes"] = ("rm_beats_random = probability the RM's pick scores higher than a random candidate "
                    "(ties count half). rm_minus_random = RM pick metric minus the mean over the 8 candidates.")
    json.dump(out, open("results/bestofn.json", "w"), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--build", action="store_true"); ap.add_argument("--analyze", action="store_true")
    ap.add_argument("--ckpt", default="")
    a = ap.parse_args()
    if a.build: build()
    if a.analyze: analyze(a.ckpt)
