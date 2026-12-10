"""Per-turn and per-commit code-survival labels from SWE-chat (Phase 1).

For every usable commit row (status ok, has agent_changes and file_attribution):
  1. For each committed file, rebuild the base (parent) file by reverse-applying the commit's
     patch to `committed_version`.
  2. Replay the agent's file edits (`agent_changes`, normalized by SWE-chat) from the base,
     tagging every line with a unique id and the turn that wrote it (SWE-chat App. D.2 style,
     difflib.SequenceMatcher after every edit).
  3. Check the replayed final state against SWE-chat's own `agent_version` (replay_ok).
  4. Match the final agent state against `committed_version` (raw lines, and a whitespace
     normalized variant). Agent lines inside matched blocks survived.

Outputs one row per (commit, file) and one row per (commit, file, turn).
All interpretation choices are in DECISIONS.md (run 2).
"""
from __future__ import annotations

import bisect
import difflib
import io
import json
import re
from datetime import datetime

from unidiff import PatchSet

MAX_LINES = 5000  # skip files bigger than this (difflib cost); counted in outputs
_WS = re.compile(r"\s+")


def norm(s: str) -> str:
    return _WS.sub(" ", s.strip())


# ---------------------------------------------------------------- base reconstruction
def parse_patch(patch_text: str) -> dict:
    """Map repo-relative target path -> unidiff PatchedFile."""
    out = {}
    if not isinstance(patch_text, str) or not patch_text:
        return out
    try:
        ps = PatchSet(io.StringIO(patch_text))
    except Exception:
        return out
    for pf in ps:
        p = pf.target_file
        if p.startswith("b/"):
            p = p[2:]
        if p == "/dev/null":
            continue
        out[p] = pf
    return out


def reverse_apply(committed: str, pf) -> str | None:
    """Rebuild the parent version of a file from its committed text and its patch.
    Returns None when the patch does not line up with the committed text."""
    if pf.is_added_file:
        return ""
    if pf.is_binary_file:
        return None
    tgt = committed.splitlines()
    base, pos = [], 0  # pos: 0-based index into tgt
    for h in pf:
        start = h.target_start - 1 if h.target_length else h.target_start
        if start < pos or start > len(tgt):
            return None
        base.extend(tgt[pos:start])
        pos = start
        for ln in h:
            v = ln.value.rstrip("\n").rstrip("\r")
            if ln.is_context:
                if pos >= len(tgt) or tgt[pos] != v:
                    return None
                base.append(v)
                pos += 1
            elif ln.is_added:
                if pos >= len(tgt) or tgt[pos] != v:
                    return None
                pos += 1
            elif ln.is_removed:
                base.append(v)
    base.extend(tgt[pos:])
    return "\n".join(base)


# ---------------------------------------------------------------- edit replay
def apply_change(text: str, ch: dict) -> str | None:
    """New file text after one normalized agent change, or None if it cannot be applied."""
    if "content" in ch and ch.get("content") is not None and not ch.get("old_string"):
        c = ch["content"]
        if c or ch.get("tool_name", "").lower() in ("write", "mcp__acp__write"):
            return c
    old, new = ch.get("old_string"), ch.get("new_string")
    if old is None or new is None:
        return None
    if old == "":
        return new if text.strip() == "" else None
    if old in text:
        return text.replace(old, new, 1)
    # tolerate trailing-whitespace differences on each line
    o2 = "\n".join(l.rstrip() for l in old.split("\n"))
    t2 = "\n".join(l.rstrip() for l in text.split("\n"))
    if o2 in t2:
        return t2.replace(o2, new, 1)
    return fuzzy_replace(text, old, new)


FUZZY_MIN = 0.8


def fuzzy_replace(text: str, old: str, new: str) -> str | None:
    """Line-level fallback when old_string is not found verbatim (e.g. PII redaction in the
    transcript, or the user edited the file between agent edits). Anchor on lines of old_string
    that appear verbatim, try windows of len(old) lines around each anchor, and replace the best
    window if its character-level difflib ratio >= FUZZY_MIN."""
    tl = text.split("\n")
    ol = old.split("\n")
    n = len(ol)
    strip_t = [l.strip() for l in tl]
    anchors = set()
    for k, l in enumerate(ol):
        ls = l.strip()
        if len(ls) < 4:
            continue
        for i, t in enumerate(strip_t):
            if t == ls:
                anchors.add(i - k)
        if len(anchors) > 50:
            break
    best, best_r = None, 0.0
    for st in anchors:
        if st < 0 or st + n > len(tl):
            continue
        sm = difflib.SequenceMatcher(a="\n".join(x.strip() for x in ol), b="\n".join(strip_t[st:st + n]))
        if sm.real_quick_ratio() < FUZZY_MIN or sm.quick_ratio() < FUZZY_MIN:
            continue
        r = sm.ratio()
        if r > best_r:
            best, best_r = st, r
    if best is None or best_r < FUZZY_MIN:
        return None
    return "\n".join(tl[:best] + new.split("\n") + tl[best + n:])


class Replay:
    """Lines with provenance: owner[i] = (turn_key or 'base', uid)."""

    def __init__(self, text: str):
        self.lines = text.splitlines()
        self.owner = [("base", i) for i in range(len(self.lines))]
        self.next_uid = 0
        self.agent_added = 0  # cumulative agent lines produced (Eq. 2 denominator)
        self.keep_text = False  # detail mode: also keep each turn's end-of-turn lines
        self.snap_text: dict = {}
        self.snapshots: dict = {}  # turn_key -> set of uids alive at the end of that turn

    def step(self, new_text: str, turn_key):
        new = new_text.splitlines()
        sm = difflib.SequenceMatcher(a=self.lines, b=new, autojunk=False)
        own = []
        for op, i1, i2, j1, j2 in sm.get_opcodes():
            if op == "equal":
                own += self.owner[i1:i2]
            elif op in ("replace", "insert"):
                for _ in range(j2 - j1):
                    own.append((turn_key, f"a{self.next_uid}"))
                    self.next_uid += 1
                if turn_key != "base":
                    self.agent_added += j2 - j1
        self.lines, self.owner = new, own

    def snapshot(self, turn_key):
        if self.keep_text:
            self.snap_text[turn_key] = [(u, l) for (t, u), l in zip(self.owner, self.lines) if t == turn_key]
        self.snapshots[turn_key] = {
            u: bool(norm(l)) for (t, u), l in zip(self.owner, self.lines) if t == turn_key
        }


def kept_mask(a_lines, b_lines, normalize):
    f = norm if normalize else (lambda s: s)
    a = [f(x) for x in a_lines]
    b = [f(x) for x in b_lines]
    kept = [False] * len(a)
    for blk in difflib.SequenceMatcher(a=a, b=b, autojunk=False).get_matching_blocks():
        for k in range(blk.size):
            kept[blk.a + k] = True
    return kept


# ---------------------------------------------------------------- turn mapping
def parse_ts(s):
    if s is None:
        return None
    try:
        return datetime.fromisoformat(str(s).replace("Z", "+00:00")).timestamp()
    except Exception:
        return None


def turn_of(prompt_ts: dict, session_id, ts):
    """Index of the last user prompt at or before ts, or None."""
    lst = prompt_ts.get(session_id)
    t = parse_ts(ts)
    if not lst or t is None:
        return None
    k = bisect.bisect_right(lst, t) - 1
    return k if k >= 0 else None


def match_path(agent_path: str, rel_paths):
    best = None
    for r in rel_paths:
        if agent_path == r or agent_path.endswith("/" + r):
            if best is None or len(r) > len(best):
                best = r
    return best


# ---------------------------------------------------------------- one commit row
def process_commit(row: dict, prompt_ts: dict, default_session, detail: dict | None = None):
    """Return (file_rows, turn_file_rows, diag) for one commit row."""
    changes = json.loads(row["agent_changes"])
    if not changes:
        return [], [], {"changes": 0, "changes_unmatched_path": 0}
    fa = json.loads(row["file_attribution"])
    files = {k: v for k, v in fa.items() if isinstance(v, dict) and "committed_version" in v}
    patches = parse_patch(row["patch"])
    diag = {"changes": len(changes), "changes_unmatched_path": 0}
    by_file: dict = {}
    unmatched: dict = {}
    roots = set()
    for pos, ch in enumerate(changes):
        ap = ch.get("file_path") or ""
        rel = match_path(ap, files.keys())
        if rel is None:
            diag["changes_unmatched_path"] += 1
            unmatched.setdefault(ap, []).append((pos, ch))
            continue
        if ap.endswith("/" + rel):
            roots.add(ap[: -len(rel)])
        by_file.setdefault(rel, []).append((pos, ch))
    file_rows, tf_rows = [], []
    key = (row["checkpoint_pk"], row["commit_sha"])
    for rel, chs in by_file.items():
        v = files[rel]
        committed = v.get("committed_version") or ""
        agent_version = v.get("agent_version")
        fr = {"checkpoint_pk": key[0], "commit_sha": key[1], "file": rel,
              "attribution": v.get("attribution"), "n_changes": len(chs),
              "status": "ok", "replay_ok": None}
        pf = patches.get(rel)
        if pf is None:
            fr["status"] = "no_patch_for_file"
            file_rows.append(fr); continue
        base = reverse_apply(committed, pf)
        if base is None:
            fr["status"] = "reverse_patch_failed"
            file_rows.append(fr); continue
        if max(len(base.splitlines()), len(committed.splitlines())) > MAX_LINES:
            fr["status"] = "too_large"
            file_rows.append(fr); continue
        rp = Replay(base)
        rp.keep_text = detail is not None
        text = base
        cur_turn, failed = None, False
        has_ts = True
        for pos, ch in chs:
            sid = ch.get("session_id") or default_session
            k = turn_of(prompt_ts, sid, ch.get("timestamp"))
            if k is None:
                has_ts = False
            tkey = (sid, k) if k is not None else ("unknown", None)
            if cur_turn is not None and tkey != cur_turn:
                rp.snapshot(cur_turn)
            cur_turn = tkey
            new = apply_change(text, ch)
            if new is None:
                failed = True
                break
            if new.count("\n") > MAX_LINES:
                failed = "too_large"
                break
            rp.step(new, tkey)
            text = new
        if failed:
            fr["status"] = "too_large" if failed == "too_large" else "edit_replay_failed"
            file_rows.append(fr); continue
        rp.snapshot(cur_turn)
        if agent_version is None:
            fr["replay_ok"] = None
            fr["agent_line_coverage"] = None
        else:
            fr["replay_exact"] = ([l.rstrip() for l in text.splitlines()] ==
                                  [l.rstrip() for l in agent_version.splitlines()])
            av_set = {norm(l) for l in agent_version.splitlines()}
            ours = [norm(l) for (t, u), l in zip(rp.owner, rp.lines) if t != "base" and norm(l)]
            cov = (sum(l in av_set for l in ours) / len(ours)) if ours else 1.0
            fr["agent_line_coverage"] = cov  # share of our agent lines that SWE-chat's replay also has
            fr["replay_ok"] = cov >= 0.9
        fr["has_turns"] = has_ts
        com = committed.splitlines()
        km_raw = kept_mask(rp.lines, com, False)
        km_norm = kept_mask(rp.lines, com, True)
        agent_idx = [i for i, (t, u) in enumerate(rp.owner) if t != "base"]
        if detail is not None:
            detail[rel] = {"lines": rp.lines, "owner": rp.owner, "kept": km_raw, "committed": True,
                           "turn_text": rp.snap_text}
        fr["agent_cum_lines"] = rp.agent_added  # Eq. 2 denominator (all agent lines ever produced)
        fr["agent_final_lines"] = len(agent_idx)  # Eq. 3 denominator
        fr["agent_survived_raw"] = sum(km_raw[i] for i in agent_idx)
        nb = [i for i in agent_idx if norm(rp.lines[i])]
        fr["agent_final_nonblank"] = len(nb)
        fr["agent_survived_norm"] = sum(km_norm[i] for i in nb)
        fr["committed_lines"] = len(com)
        fr["base_lines"] = len(base.splitlines())
        file_rows.append(fr)
        # per turn: lines alive at end of the turn that this turn wrote
        alive_final = {u: i for i, (t, u) in enumerate(rp.owner)}
        for tkey, uids in rp.snapshots.items():
            if tkey[0] == "unknown":
                continue
            n_turn = len(uids)
            in_final = [alive_final[u] for u in uids if u in alive_final]
            nbu = [i for i in in_final if norm(rp.lines[i])]
            tf_rows.append({
                "checkpoint_pk": key[0], "commit_sha": key[1], "file": rel,
                "session_id": tkey[0], "turn_idx": tkey[1],
                "turn_lines": n_turn,  # agent lines this turn left at its end
                "turn_lines_in_final": len(in_final),  # not later self-overwritten
                "kept_raw": sum(km_raw[i] for i in in_final),
                "kept_norm_nonblank": sum(km_norm[i] for i in nbu),
                "turn_nonblank": sum(uids.values()),  # nonblank lines left at end of turn
                "final_nonblank": len(nbu),
                "replay_ok": fr["replay_ok"],
            })
    # Files the agent edited that are not in the commit. If they sit under the repo root
    # (derived from matched paths), every agent line in them was dropped by the human.
    repo_name = "/" + key[0].split("#")[0].split("/")[-1] + "/"
    for ap, chs in unmatched.items():
        root_src = "commit"
        if "/.claude/" in ap or "/.git/" in ap or ap.startswith("/tmp/"):
            status = "uncommitted_outside_repo"
        elif roots:
            status = "uncommitted_in_repo" if any(ap.startswith(r) for r in roots) else "uncommitted_outside_repo"
        elif repo_name in ap:  # no committed file matched: fall back to the repo name in the path
            status, root_src = "uncommitted_in_repo", "repo_name"
        else:
            status = "uncommitted_root_unknown"
        fr = {"checkpoint_pk": key[0], "commit_sha": key[1], "file": ap, "attribution": None,
              "n_changes": len(chs), "status": status, "replay_ok": None, "root_source": root_src}
        rp, n_turn = virtual_replay(chs, prompt_ts, default_session, keep_text=detail is not None)
        if getattr(rp, "too_large", False):
            fr["status"] = "too_large_uncommitted"
            file_rows.append(fr)
            continue
        agent_idx = [i for i, (t, u) in enumerate(rp.owner) if t != "base"]
        fr.update({"agent_cum_lines": rp.agent_added, "agent_final_lines": len(agent_idx),
                   "agent_survived_raw": 0,
                   "agent_final_nonblank": sum(1 for i in agent_idx if norm(rp.lines[i])),
                   "agent_survived_norm": 0, "has_turns": n_turn})
        file_rows.append(fr)
        if status != "uncommitted_in_repo":
            continue
        if detail is not None:
            detail[ap] = {"lines": rp.lines, "owner": rp.owner, "kept": [False] * len(rp.lines), "committed": False,
                          "uncommitted": True, "turn_text": rp.snap_text}
        alive_final = {u: i for i, (t, u) in enumerate(rp.owner)}
        for tkey, uids in rp.snapshots.items():
            if tkey[0] == "unknown":
                continue
            in_final = [alive_final[u] for u in uids if u in alive_final]
            tf_rows.append({
                "checkpoint_pk": key[0], "commit_sha": key[1], "file": ap,
                "session_id": tkey[0], "turn_idx": tkey[1], "turn_lines": len(uids),
                "turn_lines_in_final": len(in_final), "kept_raw": 0, "kept_norm_nonblank": 0,
                "turn_nonblank": sum(uids.values()),
                "final_nonblank": sum(1 for i in in_final if norm(rp.lines[i])),
                "replay_ok": None,
            })
    return file_rows, tf_rows, diag


def virtual_replay(chs, prompt_ts, default_session, keep_text=False):
    """Replay edits without the real base. When an edit's old_string is missing, its text is
    added to the state as base lines first, so only lines the agent introduced get agent tags."""
    rp = Replay("")
    rp.keep_text = keep_text
    text, cur, has_ts = "", None, True
    for pos, ch in chs:
        sid = ch.get("session_id") or default_session
        k = turn_of(prompt_ts, sid, ch.get("timestamp"))
        has_ts &= k is not None
        tkey = (sid, k) if k is not None else ("unknown", None)
        if cur is not None and tkey != cur:
            rp.snapshot(cur)
        cur = tkey
        new = apply_change(text, ch)
        if new is None and ch.get("old_string"):
            seeded = (text + "\n" if text else "") + ch["old_string"]
            rp.step(seeded, "base")
            text = seeded
            new = apply_change(text, ch)
        if new is None:
            continue
        if new.count("\n") > MAX_LINES:
            rp.too_large = True
            break
        rp.step(new, tkey)
        text = new
    if cur is not None:
        rp.snapshot(cur)
    return rp, has_ts
