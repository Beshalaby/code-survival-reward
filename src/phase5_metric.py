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


def _lines(c: collections.Counter) -> list:
    return list(c.elements())


def _best(line: str, pool: list) -> float:
    best = 0.0
    for p in pool:
        sm = difflib.SequenceMatcher(a=line, b=p, autojunk=False)
        if sm.real_quick_ratio() <= best or sm.quick_ratio() <= best:
            continue
        best = max(best, sm.ratio())
        if best == 1.0:
            break
    return best


def fuzzy_f1(pre: dict, cand: dict, ref: dict) -> float:
    """Soft line F1 (DECISIONS run 5, fixed before any test scoring).

    Same added-line sets as f1(). Soft precision = mean over candidate lines of the best
    difflib ratio against any reference line; soft recall = mean over reference lines of the best
    ratio against any candidate line; score = harmonic mean. Both empty -> 1.0; one empty -> 0.0.
    """
    c, r = collections.Counter(), collections.Counter()
    for f in pre:
        c += added(pre[f], cand.get(f, pre[f]))
        r += added(pre[f], ref[f])
    cl, rl = _lines(c), _lines(r)
    if not cl and not rl:
        return 1.0
    if not cl or not rl:
        return 0.0
    rs, cs = list(r), list(c)  # distinct lines suffice for best-match search
    p = sum(_best(l, rs) for l in cl) / len(cl)
    q = sum(_best(l, cs) for l in rl) / len(rl)
    return 0.0 if p + q == 0 else 2 * p * q / (p + q)
