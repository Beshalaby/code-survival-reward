"""Phase 5 candidate generation: N candidate patches per selected turn with a cheap API model.

Input: data/phase5_turns.jsonl (src/phase5_select.py). The model sees the user's request and the
pre-turn text of the files the original turn edited (so it is told which files to change; noted
in DECISIONS run 5). It returns the full new text of each file it changes. It never sees the
original agent's patch or the committed code.
One API call per turn with n=N samples (input billed once), temperature 1.0.
Budget-capped like baseline_b_judge.py: refuses to start if costs.csv total + worst-case
estimate > CAP. Resumable: one JSON line per turn in data/phase5_cands_<tag>.jsonl.
Costs are appended to costs.csv at the end of the run (per-turn usage is in the output file).

Usage: python -I src/phase5_generate.py --model gpt-6-luna --price-in 0.10 --price-out 0.50 \
           --n 8 --tag luna [--limit 10]
"""
import argparse, concurrent.futures, csv, datetime, json, os, pathlib, re, sys, threading, time, urllib.request

CAP = 40.0
MAX_PROMPT_CHARS = 6000
SYSTEM = ("You are a coding agent working in a developer's repository. Carry out the developer's request by "
          "editing the files shown. You may only change these files. A file shown as empty does not exist yet; "
          "create it if the request needs it. Return the complete new content of every file you change, each in "
          "this exact format:\n<<<FILE path/to/file>>>\n(full file content)\n<<<END>>>\n"
          "Do not use markdown code fences around files and do not add any other text. Omit files you do not change.")
FILE_RE = re.compile(r"<<<FILE (.+?)>>>\n(.*?)\n?<<<END>>>", re.S)


def render(r):
    parts = [f"Developer request:\n{(r['prompt'] or '')[:MAX_PROMPT_CHARS]}\n\nFiles:"]
    for f, txt in r["pre"].items():
        parts.append(f"<<<FILE {f}>>>\n{txt}\n<<<END>>>")
    return "\n\n".join(parts)


def parse(txt, allowed):
    out = {}
    for path, body in FILE_RE.findall(txt or ""):
        path = path.strip()
        if path in allowed:
            out[path] = body
    return out


def spent():
    tot = 0.0
    for row in csv.DictReader(open("costs.csv")):
        try: tot = float(row.get("running_total_usd") or tot)
        except ValueError: pass
    return tot


def call(body, key):
    req = urllib.request.Request("https://api.openai.com/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"})
    for attempt in range(6):
        try:
            with urllib.request.urlopen(req, timeout=600) as resp:
                return json.load(resp)
        except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError) as e:
            code = getattr(e, "code", None)
            if (code in (429, 500, 502, 503, 504) or code is None) and attempt < 5:
                time.sleep(5 * 2 ** attempt); continue
            raise


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", default="data/phase5_turns.jsonl")
    ap.add_argument("--model", required=True); ap.add_argument("--price-in", type=float, required=True)
    ap.add_argument("--price-out", type=float, required=True); ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--effort", default="low"); ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--limit", type=int, default=None); ap.add_argument("--tag", required=True)
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    key = os.environ.get("OPENAI_API_KEY") or sys.exit("OPENAI_API_KEY not set")
    rows = [json.loads(l) for l in open(a.inp)][: a.limit]
    outp = pathlib.Path(f"data/phase5_cands_{a.tag}.jsonl")
    done = {(d["session_id"], d["turn_idx"]) for d in map(json.loads, outp.open())} if outp.exists() else set()
    todo = [r for r in rows if (r["session_id"], r["turn_idx"]) not in done]

    def max_out(r):  # room to rewrite every file once, plus slack
        return int(min(32000, sum(len(v) for v in r["pre"].values()) / 3 + 3000))
    est = sum((len(SYSTEM) + len(render(r))) / 3 / 1e6 * a.price_in + a.n * max_out(r) / 1e6 * a.price_out for r in todo)
    print(f"{len(todo)} turns x {a.n}, worst-case ${est:.2f}, spent ${spent():.2f}, cap ${CAP}", flush=True)
    if spent() + est > CAP:
        sys.exit("would exceed budget cap; not running")
    tin = tout = 0; lock = threading.Lock()

    def one(r):
        nonlocal tin, tout
        body = {"model": a.model, "n": a.n, "temperature": a.temperature, "reasoning_effort": a.effort,
                "max_completion_tokens": max_out(r),
                "messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": render(r)}]}
        resp = call(body, key)
        u = resp.get("usage", {})
        cands = []
        for c in resp["choices"]:
            txt = c["message"].get("content") or ""
            edits = parse(txt, set(r["pre"]))
            cands.append({"files": edits, "finish": c.get("finish_reason"), "parsed": bool(edits),
                          "raw_chars": len(txt), "raw_if_unparsed": None if edits else txt[:4000]})
        line = json.dumps({"session_id": r["session_id"], "turn_idx": r["turn_idx"], "repo_id": r["repo_id"],
                           "model": a.model, "effort": a.effort, "temperature": a.temperature, "cands": cands,
                           "usage": {"in": u.get("prompt_tokens"), "out": u.get("completion_tokens")}})
        with lock:
            tin += u.get("prompt_tokens", 0); tout += u.get("completion_tokens", 0)
            f.write(line + "\n"); f.flush()

    try:
        with outp.open("a") as f, concurrent.futures.ThreadPoolExecutor(a.workers) as ex:
            for fut in concurrent.futures.as_completed([ex.submit(one, r) for r in todo]):
                if fut.exception():
                    print("turn failed:", repr(fut.exception())[:200], flush=True)
    finally:
        usd = tin / 1e6 * a.price_in + tout / 1e6 * a.price_out
        with open("costs.csv", "a", newline="") as fc:
            csv.writer(fc).writerow([datetime.date.today().isoformat(), "openai", a.model, tin, tout, round(usd, 4),
                                     round(spent() + usd, 4), f"phase5 generation {a.tag} ({len(todo)} turns attempted)"])
        print(f"done: {tin} in / {tout} out tokens, ${usd:.4f}", flush=True)


if __name__ == "__main__":
    main()
