"""Tally Bassil's review of data/spotcheck.md (the 20 train turns from src/spotcheck.py, seed 7).

Reads the "**Your verdict:**" line under each turn. Bassil gave one overall verdict in the project
chat on 2026-12-11 19:47 UTC ("all spot checks looked good"), recorded as agree on every turn.
Writes results/spotcheck_review.json. data/spotcheck.md stays local (it quotes dataset content).
"""
import json, re, subprocess
s = open("data/spotcheck.md").read()
turns = re.findall(r"^## (\d+)\. label ([0-9.]+).*?\n\n\*\*Your verdict:\*\* \[(.)\] agree  \[(.)\] disagree   Note: (.*)$", s, re.M)
assert len(turns) == 20, len(turns)
agree = [int(n) for n, _, a, d, _ in turns if a == "x" and d != "x"]
disagree = [{"turn": int(n), "note": note} for n, _, a, d, note in turns if d == "x"]
out = {"git_commit": subprocess.check_output(["git", "rev-parse", "HEAD"]).decode().strip(),
       "reviewer": "Bassil Shalaby", "date": "2026-12-11", "n_turns": len(turns),
       "agree": len(agree), "disagree": len(disagree), "unmarked": len(turns) - len(agree) - len(disagree),
       "disagreements": disagree,
       "method": "one overall verdict for all 20 turns, given in the project chat, not per-turn notes",
       "source": "Bassil, project chat, 2026-12-11 19:47 UTC: all spot checks looked good"}
json.dump(out, open("results/spotcheck_review.json", "w"), indent=1)
print(json.dumps(out, indent=1))
