"""Score (prompt, files) records with a trained survival RM checkpoint.

Input jsonl: one object per line with "prompt" and "files" ({name: [added lines]}) plus any id
fields, which are copied to the output with an added "score" (sigmoid, in [0, 1]).
Resumable: records already in --out (matched by line order) are skipped.

Usage: python -I src/rm_score.py --ckpt checkpoints/<run>/epoch1 --inp X.jsonl --out Y.jsonl
"""
import argparse, json, os, sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import torch
from transformers import AutoTokenizer
from peft import PeftModel
from rm_format import encode
from rm_train import RM, load_lm, predict


def load_rm(ckpt, base):
    lm = PeftModel.from_pretrained(load_lm(base), ckpt)
    m = RM(lm)
    m.head.load_state_dict(torch.load(f"{ckpt}/head.pt"))
    return m.to("cuda").eval()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True); ap.add_argument("--inp", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--base", default="Qwen/Qwen2.5-Coder-7B-Instruct"); ap.add_argument("--max_len", type=int, default=2048)
    ap.add_argument("--chunk", type=int, default=512); ap.add_argument("--tok_per_batch", type=int, default=32768)
    a = ap.parse_args()
    recs = [json.loads(l) for l in open(a.inp)]
    done = sum(1 for _ in open(a.out)) if os.path.exists(a.out) else 0
    tok = AutoTokenizer.from_pretrained(a.base)
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    model = load_rm(a.ckpt, a.base)
    with open(a.out, "a") as f:
        for s in range(done, len(recs), a.chunk):
            part = recs[s:s + a.chunk]
            items = [{"ids": encode(tok, r.get("prompt") or "", r.get("files") or {}, a.max_len), "label": 0.0} for r in part]
            preds = predict(model, items, pad, "cuda", a.tok_per_batch)
            for r, p in zip(part, preds):
                o = {k: v for k, v in r.items() if k not in ("prompt", "files")}
                o["score"] = p
                f.write(json.dumps(o) + "\n")
            f.flush()
            print(f"{min(s + a.chunk, len(recs))}/{len(recs)}", flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
