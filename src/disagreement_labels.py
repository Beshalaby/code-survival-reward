"""Phase 4: categories for the 50 RM-vs-tests disagreements in data/disagreements.md.

The labels below were ASSIGNED BY AN AI MODEL (Claude), not by a human, on 2026-12-11, after reading
each item's issue text and added lines. Bassil asked for this ("why dont you do the optional
things"). He may override any label in data/disagreements.md; this script then needs re-running
with his overrides applied to LABELS. Categories: scope creep, over-engineering, style mismatch,
test gap (tests pass but the patch has a problem a developer would likely not keep), RM miss
(the RM's score looks wrong), unclear.

Writes results/disagreement_categories.json and fills the AI label lines into data/disagreements.md
(local only; the source data is nebius/SWE-rebench-openhands-trajectories, CC-BY-4.0).
"""
import collections, json, re, subprocess

SCRATCH = "RM miss: patch is dominated by a leftover verification/debug script; RM scores it high, tests fail"
SMALL = "RM miss: small, focused fix that passes tests; RM scores it low"
JUNK = "test gap: tests pass, but the patch adds an agent artifact file (.openhands/TASKS.md or a copied issue) a developer would delete"
LABELS = {i: ("RM miss", SCRATCH) for i in range(1, 26)}
LABELS[3] = ("unclear", "focused fix plus matching test cases; nothing visibly wrong, yet tests fail")
for i in (26, 27, 31, 34, 39, 43, 46, 47, 48, 49):
    LABELS[i] = ("test gap", JUNK)
LABELS[28] = ("test gap", "tests pass, but the patch adds a stray data file at the repo root and odd error handling (sys.exit, locals() checks)")
for i in (29, 30, 32, 33, 35, 37, 38, 41, 42, 44, 45, 50):
    LABELS[i] = ("RM miss", SMALL)
LABELS[36] = ("scope creep", "correct vectorized fix, plus an unrelated version bump")
LABELS[40] = ("unclear", "issue asks why a default was chosen; patch changes the default, a judgment call")
assert sorted(LABELS) == list(range(1, 51))

s = open("data/disagreements.md").read()
kinds = dict((int(n), k) for n, k in re.findall(r"^## (\d+)\. (High RM score, tests FAIL|Low RM score, tests PASS)", s, re.M))
assert sorted(kinds) == list(range(1, 51))
parts = re.split(r"(?=^## \d+\. (?:High|Low) RM score)", s, flags=re.M)
out_parts = [parts[0].replace("Category labels are Bassil's to assign; none are filled in.",
                              "Categories below were assigned by an AI model (Claude), not a human. Bassil may override any of them.")]
for p in parts[1:]:
    n = int(re.match(r"## (\d+)\.", p).group(1))
    cat, why = LABELS[n]
    p = re.sub(r"- \*\*Category \(Bassil\):\*\* .*\n- \*\*Notes \(Bassil\):\*\* .*\n",
               f"- **Category (AI-assigned, not human-reviewed):** {cat}. {why}\n- **Bassil override:** ____\n", p)
    out_parts.append(p)
open("data/disagreements.md", "w").write("".join(out_parts))

tally = {k: dict(collections.Counter(LABELS[i][0] for i in kinds if kinds[i] == k)) for k in sorted(set(kinds.values()))}
out = {"git_commit": subprocess.check_output(["git", "rev-parse", "HEAD"]).decode().strip(),
       "label_source": "ai_model", "labeler": "Claude (AI model), not human-reviewed; Bassil may override",
       "date": "2026-12-11", "n": 50, "by_group": tally,
       "overall": dict(collections.Counter(c for c, _ in LABELS.values())),
       "reasons": {str(i): LABELS[i][1] for i in sorted(LABELS)}}
json.dump(out, open("results/disagreement_categories.json", "w"), indent=1)
print(json.dumps({k: out[k] for k in ("by_group", "overall")}, indent=1))
