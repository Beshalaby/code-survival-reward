"""Reward-model input format, shared by training (SWE-chat turns), Phase 4 (external patches)
and Phase 5 (candidate patches) so every scorer sees the same layout.

Input = the user's request + the lines the change adds, per file. No outcome information.
  ### Request
  <prompt, at most MAX_PROMPT_TOKENS tokens; head kept, middle cut if longer>
  ### Lines added by the agent
  --- <file>
  +<line>
  ...
Total length is capped at max_len tokens; the diff tail is cut when it does not fit.
File context beyond the changed lines is not included (docs/methods.md).
"""
MAX_PROMPT_TOKENS = 512
MAX_LINE_CHARS = 300  # long minified lines are cut so one line cannot eat the budget


def render_diff(files: dict) -> str:
    parts = []
    for name, lines in files.items():
        parts.append(f"--- {name}")
        parts.extend("+" + l.rstrip("\n")[:MAX_LINE_CHARS] for l in lines)
    return "\n".join(parts)


def encode(tok, prompt: str, files: dict, max_len: int = 2048) -> list:
    """Return token ids for one (prompt, files) pair, capped at max_len."""
    p_ids = tok(prompt or "", add_special_tokens=False)["input_ids"]
    if len(p_ids) > MAX_PROMPT_TOKENS:  # keep the start and the end of long prompts
        h = MAX_PROMPT_TOKENS * 3 // 4
        p_ids = p_ids[:h] + tok("\n[...]\n", add_special_tokens=False)["input_ids"] + p_ids[-(MAX_PROMPT_TOKENS - h):]
    head = tok("### Request\n", add_special_tokens=False)["input_ids"]
    mid = tok("\n### Lines added by the agent\n", add_special_tokens=False)["input_ids"]
    d_ids = tok(render_diff(files), add_special_tokens=False)["input_ids"]
    ids = head + p_ids + mid
    room = max_len - len(ids) - 1
    ids = ids + d_ids[:max(room, 0)]
    eos = tok.eos_token_id if tok.eos_token_id is not None else tok.pad_token_id
    return ids[: max_len - 1] + [eos]  # last-token pooling reads the final position
