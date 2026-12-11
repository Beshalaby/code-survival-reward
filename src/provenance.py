"""Line provenance replay, following SWE-chat Appendix D.2.

Replay file states in order. After each agent edit, diff old vs. new lines with
difflib.SequenceMatcher and tag each line "base" or "agent". Then compare the
final per-turn state with the committed file to see which agent lines survived.

Normalization (docs/methods.md): strip trailing whitespace and collapse runs of
interior whitespace before matching, so reformatting is not counted as a rewrite.
Raw matching is kept available for the with/without comparison.
"""
from __future__ import annotations

import difflib
import re
from dataclasses import dataclass, field

_WS = re.compile(r"\s+")


def norm(line: str) -> str:
    return _WS.sub(" ", line.strip())


@dataclass
class FileState:
    lines: list[str]
    tags: list[str] = field(default_factory=list)  # "base" | "agent"; turn id kept separately
    owner: list[object] = field(default_factory=list)  # turn id that wrote the line, None for base

    def __post_init__(self):
        if not self.tags:
            self.tags = ["base"] * len(self.lines)
            self.owner = [None] * len(self.lines)


def apply_agent_edit(state: FileState, new_text: str, turn_id) -> FileState:
    """Return the new state after the agent rewrote the file to `new_text`."""
    new_lines = new_text.splitlines()
    sm = difflib.SequenceMatcher(a=state.lines, b=new_lines, autojunk=False)
    tags, owner = [], []
    for op, i1, i2, j1, j2 in sm.get_opcodes():
        if op == "equal":
            tags += state.tags[i1:i2]
            owner += state.owner[i1:i2]
        elif op in ("replace", "insert"):
            tags += ["agent"] * (j2 - j1)
            owner += [turn_id] * (j2 - j1)
        # "delete": nothing added
    return FileState(new_lines, tags, owner)


def surviving(state: FileState, committed_text: str, normalize: bool = True) -> list[bool]:
    """For each line in `state`, whether it appears unchanged (as a matched block) in the commit."""
    f = norm if normalize else (lambda s: s)
    a = [f(x) for x in state.lines]
    b = [f(x) for x in committed_text.splitlines()]
    kept = [False] * len(a)
    sm = difflib.SequenceMatcher(a=a, b=b, autojunk=False)
    for blk in sm.get_matching_blocks():
        for k in range(blk.size):
            kept[blk.a + k] = True
    return kept


def turn_survival(state: FileState, committed_text: str, turn_id, normalize: bool = True):
    """(kept, total) agent lines written by `turn_id` that are in the final state."""
    kept = surviving(state, committed_text, normalize)
    idx = [i for i, o in enumerate(state.owner) if o == turn_id and state.tags[i] == "agent"]
    if normalize:  # blank lines carry no content; do not count them either way
        idx = [i for i in idx if norm(state.lines[i])]
    return sum(kept[i] for i in idx), len(idx)
