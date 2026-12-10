"""Phase 5 metric (DECISIONS run 5): line F1 between a candidate's added lines and the reference.

reference = '+' lines of diff(pre-turn, committed_version) over the turn's files
candidate = '+' lines of diff(pre-turn, candidate) over the same files (unchanged files: none)
Lines are whitespace-normalized ('norm' from labels.py) and blank lines dropped; F1 over multisets.
Both empty -> 1.0; exactly one empty -> 0.0.
"""
import collections, difflib, pathlib, sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from labels import norm


def added(pre: str, post: str) -> collections.Counter:
    sm = difflib.SequenceMatcher(a=pre.splitlines(), b=post.splitlines(), autojunk=False)
    b = post.splitlines()
    out = collections.Counter()
    for op, i1, i2, j1, j2 in sm.get_opcodes():
        if op in ("replace", "insert"):
            for l in b[j1:j2]:
                if norm(l):
                    out[norm(l)] += 1
    return out


def f1(pre: dict, cand: dict, ref: dict) -> float:
    c, r = collections.Counter(), collections.Counter()
    for f in pre:
        c += added(pre[f], cand.get(f, pre[f]))
        r += added(pre[f], ref[f])
    nc, nr = sum(c.values()), sum(r.values())
    if nc == 0 and nr == 0:
        return 1.0
    if nc == 0 or nr == 0:
        return 0.0
    tp = sum((c & r).values())
    return 0.0 if tp == 0 else 2 * tp / (nc + nr)
