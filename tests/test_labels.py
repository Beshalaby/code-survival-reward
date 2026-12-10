import sys, pathlib, json
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
from labels import parse_patch, reverse_apply, apply_change, process_commit

PATCH = """diff --git a/f.py b/f.py
index 1..2 100644
--- a/f.py
+++ b/f.py
@@ -1,3 +1,4 @@
 a
-b
+B
+x
 c
"""

def test_reverse_apply():
    pf = parse_patch(PATCH)["f.py"]
    assert reverse_apply("a\nB\nx\nc\nd", pf) == "a\nb\nc\nd"
    assert reverse_apply("a\nZ\nx\nc", pf) is None  # misaligned

def test_apply_change():
    assert apply_change("a\nb\n", {"old_string": "b", "new_string": "c"}) == "a\nc\n"
    assert apply_change("a", {"tool_name": "Write", "content": "z"}) == "z"
    assert apply_change("a", {"old_string": "q", "new_string": "c"}) is None

def test_process_commit_two_turns():
    # base: a b c d. turn 0 writes B,x (replacing b). turn 1 writes y after c. human drops y and edits x.
    committed = "a\nB\nx2\nc\nd"
    patch = """--- a/f.py
+++ b/f.py
@@ -1,4 +1,5 @@
 a
-b
+B
+x2
 c
 d
"""
    changes = [
        {"old_string": "b", "new_string": "B\nx", "session_id": "s", "timestamp": "2026-01-01T00:00:10Z", "file_path": "/r/f.py"},
        {"old_string": "c", "new_string": "c\ny", "session_id": "s", "timestamp": "2026-01-01T00:01:10Z", "file_path": "/r/f.py"},
    ]
    fa = {"f.py": {"attribution": "mixed", "committed_version": committed, "agent_version": "a\nB\nx\nc\ny\nd"}}
    row = {"checkpoint_pk": "cp", "commit_sha": "s1", "file_attribution": json.dumps(fa),
           "agent_changes": json.dumps(changes), "patch": patch}
    from labels import parse_ts
    pts = {"s": [parse_ts("2026-01-01T00:00:00Z"), parse_ts("2026-01-01T00:01:00Z")]}
    files, turns, diag = process_commit(row, pts, None)
    f = files[0]
    assert f["replay_ok"] is True
    assert (f["agent_final_lines"], f["agent_survived_raw"]) == (3, 1)  # B kept; x, y gone
    t = {r["turn_idx"]: r for r in turns}
    assert (t[0]["turn_lines"], t[0]["kept_raw"]) == (2, 1)
    assert (t[1]["turn_lines"], t[1]["kept_raw"]) == (1, 0)

def test_uncommitted_in_repo_file_counts_as_dropped():
    committed = "a\nB"
    patch = "--- a/f.py\n+++ b/f.py\n@@ -1,2 +1,2 @@\n a\n-b\n+B\n"
    changes = [
        {"old_string": "b", "new_string": "B", "session_id": "s", "timestamp": "2026-01-01T00:00:10Z", "file_path": "/r/f.py"},
        {"old_string": "q", "new_string": "q\nn1\nn2", "session_id": "s", "timestamp": "2026-01-01T00:00:20Z", "file_path": "/r/g.py"},
        {"tool_name": "Write", "content": "plan", "session_id": "s", "timestamp": "2026-01-01T00:00:30Z", "file_path": "/home/u/.claude/plans/p.md"},
    ]
    fa = {"f.py": {"attribution": "agent_only", "committed_version": committed, "agent_version": committed}}
    row = {"checkpoint_pk": "cp", "commit_sha": "s1", "file_attribution": json.dumps(fa),
           "agent_changes": json.dumps(changes), "patch": patch}
    from labels import parse_ts
    files, turns, _ = process_commit(row, {"s": [parse_ts("2026-01-01T00:00:00Z")]}, None)
    st = {f["file"]: f for f in files}
    assert st["/r/g.py"]["status"] == "uncommitted_in_repo"
    assert (st["/r/g.py"]["agent_final_lines"], st["/r/g.py"]["agent_cum_lines"]) == (2, 2)
    assert st["/home/u/.claude/plans/p.md"]["status"] == "uncommitted_outside_repo"
    t = [r for r in turns if r["turn_idx"] == 0]
    assert sum(r["turn_lines"] for r in t) == 3 and sum(r["kept_raw"] for r in t) == 1

def test_fuzzy_replace_handles_redaction():
    from labels import apply_change
    text = "def f():\n    key = 'REDACTED'\n    return key\n"
    ch = {"old_string": "def f():\n    key = 'abc123'\n    return key", "new_string": "def f():\n    return 1"}
    assert apply_change(text, ch) == "def f():\n    return 1\n"
