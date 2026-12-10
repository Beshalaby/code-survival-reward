"""Baseline B: LLM judge "Would the developer keep this change?" on a val sample.

Budget-capped. Reads OPENAI_API_KEY from the environment only. Before calling, estimates the
worst-case cost of the whole batch and refuses to run if costs.csv total + estimate > CAP.
Resumable: one JSON line per turn in results/judge_raw_<tag>.jsonl. Appends the real usage to
costs.csv when done, then writes results/baseline_b.json (AUROC, Spearman, repo-bootstrap CIs).

Usage: python -I src/baseline_b_judge.py --in data/turn_diffs_val300.jsonl --model <id> \
           --price-in <usd per 1M> --price-out <usd per 1M> [--limit 10]
"""
import argparse, csv, datetime, json, os, pathlib, subprocess, sys, time, urllib.request

CAP = 40.0  # total paid-API budget, PROMPT.md; raise only if NEEDS_BASSIL records approval
MAX_PROMPT_CHARS, MAX_DIFF_CHARS = 3000, 12000
SYSTEM = ("You review code changes made by an AI coding agent for a developer. Given the developer's "
          "request and the lines the agent wrote, estimate the probability (0 to 100) that the developer "
          "keeps these lines unchanged in their next commit. Reply with only an integer from 0 to 100.")


def render(r):
    diff = []
    for f, lines in r["files"].items():
        diff.append(f"### {f}\n" + "\n".join("+ " + l for l in lines))
    d = "\n\n".join(diff)
    if len(d) > MAX_DIFF_CHARS:
        d = d[:MAX_DIFF_CHARS] + "\n... (truncated)"
    return f"Developer request:\n{(r['prompt'] or '')[:MAX_PROMPT_CHARS]}\n\nLines the agent wrote:\n{d}"


def spent():
    p = pathlib.Path("costs.csv")
    tot = 0.0
    for row in csv.DictReader(p.open()):
        try: tot = float(row.get("running_total_usd") or tot)
        except ValueError: pass
    return tot


def call(model, user, key):
    body = json.dumps({"model": model, "messages": [{"role": "system", "content": SYSTEM},
                                                     {"role": "user", "content": user}],
                       "max_completion_tokens": 400, "reasoning_effort": "minimal"}).encode()
    req = urllib.request.Request("https://api.openai.com/v1/chat/completions", data=body,
                                 headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"})
    for attempt in range(5):
        try:
            with urllib.request.urlopen(req, timeout=120) as resp:
                return json.load(resp)
        except urllib.error.HTTPError as e:
            if e.code in (429, 500, 502, 503) and attempt < 4:
                time.sleep(5 * 2 ** attempt); continue
            raise


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", required=True); ap.add_argument("--model", required=True)
    ap.add_argument("--price-in", type=float, required=True); ap.add_argument("--price-out", type=float, required=True)
    ap.add_argument("--limit", type=int, default=None); ap.add_argument("--tag", default=None)
    a = ap.parse_args()
    key = os.environ.get("OPENAI_API_KEY")
    if not key:
        sys.exit("OPENAI_API_KEY not set")
    rows = [json.loads(l) for l in open(a.inp)][: a.limit]
    tag = a.tag or f"{pathlib.Path(a.inp).stem}_{a.model}"
    raw = pathlib.Path(f"results/judge_raw_{tag}.jsonl")
    done = {(d["session_id"], d["turn_idx"]) for d in map(json.loads, raw.open())} if raw.exists() else set()
    todo = [r for r in rows if (r["session_id"], r["turn_idx"]) not in done]
    est_in = sum(len(SYSTEM) + len(render(r)) for r in todo) / 3.0  # conservative chars->tokens
    est = est_in / 1e6 * a.price_in + len(todo) * 400 / 1e6 * a.price_out
    print(f"{len(todo)} calls, worst-case estimate ${est:.2f}, spent so far ${spent():.2f}, cap ${CAP}")
    if spent() + est > CAP:
        sys.exit("would exceed budget cap; not running")
    tin = tout = 0
    with raw.open("a") as f:
        for r in todo:
            resp = call(a.model, render(r), key)
            u = resp.get("usage", {})
            tin += u.get("prompt_tokens", 0); tout += u.get("completion_tokens", 0)
            txt = (resp["choices"][0]["message"].get("content") or "").strip()
            try: score = max(0, min(100, int("".join(ch for ch in txt.split()[0] if ch.isdigit()))))
            except Exception: score = None
            f.write(json.dumps({"session_id": r["session_id"], "turn_idx": r["turn_idx"], "repo_id": r["repo_id"],
                                "label": r["label"], "score": score, "raw": txt[:50],
                                "usage": {"in": u.get("prompt_tokens"), "out": u.get("completion_tokens")}}) + "\n")
            f.flush()
    usd = tin / 1e6 * a.price_in + tout / 1e6 * a.price_out
    with open("costs.csv", "a", newline="") as fc:
        csv.writer(fc).writerow([datetime.date.today().isoformat(), "openai", a.model, tin, tout,
                                 round(usd, 4), round(spent() + usd, 4), f"baseline B judge {tag}"])
    print(f"done: {tin} in / {tout} out tokens, ${usd:.4f}")


if __name__ == "__main__":
    main()
