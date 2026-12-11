"""Phase 3: LoRA survival reward model.

Base LM (decoder only) + LoRA on all linear layers + a linear head on the last token.
Target: the continuous survival label in [0, 1], trained with BCE on soft targets, so the
sigmoid output is a survival estimate (regressor) and its ranking gives the classifier AUROC.
Train on the train split only; evaluate on val after each epoch. Test is never read here.

Usage:
  python -I src/rm_train.py --model Qwen/Qwen2.5-Coder-7B-Instruct --lr 1e-4 --epochs 2 \
      --run rm_lr1e-4 [--max_len 2048] [--limit_train N]
Writes checkpoints/<run>/epoch<k>/ (adapter + head), data/rm_preds/<run>_e<k>_val.jsonl,
and results/rm_runs/<run>.json (val metrics per epoch, config, git hash).
"""
import argparse, json, math, os, random, subprocess, sys, time, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import numpy as np
import torch
import torch.nn as nn
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import LoraConfig, get_peft_model
from rm_format import encode
from rm_metrics import evaluate


def git_hash():
    return subprocess.check_output(["git", "rev-parse", "HEAD"]).decode().strip()


class RM(nn.Module):
    def __init__(self, lm):
        super().__init__()
        self.lm = lm
        hid = lm.config.get_text_config().hidden_size
        self.head = nn.Linear(hid, 1, dtype=torch.float32)
        nn.init.zeros_(self.head.weight); nn.init.zeros_(self.head.bias)

    def forward(self, ids, mask, last):
        out = self.lm(input_ids=ids, attention_mask=mask, output_hidden_states=True, logits_to_keep=1)
        h = out.hidden_states[-1]
        h = h[torch.arange(h.size(0), device=h.device), last]
        return self.head(h.float()).squeeze(-1)


def load_lm(name):
    lm = AutoModelForCausalLM.from_pretrained(name, dtype=torch.bfloat16, attn_implementation="sdpa")
    lm.config.use_cache = False
    return lm


def batches(items, max_tokens, shuffle, seed):
    """Length-grouped micro-batches under a padded-token budget."""
    idx = sorted(range(len(items)), key=lambda i: len(items[i]["ids"]))
    out, cur = [], []
    for i in idx:
        L = len(items[i]["ids"])
        if cur and (len(cur) + 1) * max(L, len(items[cur[-1]]["ids"])) > max_tokens:
            out.append(cur); cur = []
        cur.append(i)
    if cur: out.append(cur)
    if shuffle: random.Random(seed).shuffle(out)
    return out


def collate(items, b, pad, dev):
    L = max(len(items[i]["ids"]) for i in b)
    ids = torch.full((len(b), L), pad, dtype=torch.long)
    mask = torch.zeros((len(b), L), dtype=torch.long)
    for j, i in enumerate(b):
        n = len(items[i]["ids"]); ids[j, :n] = torch.tensor(items[i]["ids"]); mask[j, :n] = 1
    last = mask.sum(1) - 1
    y = torch.tensor([items[i]["label"] for i in b], dtype=torch.float32)
    return ids.to(dev), mask.to(dev), last.to(dev), y.to(dev)


@torch.no_grad()
def predict(model, items, pad, dev, max_tokens):
    model.eval()
    preds = [None] * len(items)
    for b in batches(items, max_tokens, False, 0):
        ids, mask, last, _ = collate(items, b, pad, dev)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            s = torch.sigmoid(model(ids, mask, last)).float().cpu().tolist()
        for i, v in zip(b, s): preds[i] = v
    model.train()
    return preds


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True); ap.add_argument("--run", required=True)
    ap.add_argument("--lr", type=float, default=1e-4); ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--r", type=int, default=16); ap.add_argument("--alpha", type=int, default=32)
    ap.add_argument("--max_len", type=int, default=2048); ap.add_argument("--tok_per_batch", type=int, default=16384)
    ap.add_argument("--eff_batch", type=int, default=16, help="examples per optimizer step (approx.)")
    ap.add_argument("--limit_train", type=int, default=None); ap.add_argument("--limit_val", type=int, default=None)
    ap.add_argument("--seed", type=int, default=0); ap.add_argument("--inputs", default="data/rm_inputs.jsonl")
    ap.add_argument("--max_steps", type=int, default=None, help="debug/benchmark only")
    ap.add_argument("--grad_ckpt", type=int, default=1, help="1 = gradient checkpointing (less memory, slower)")
    a = ap.parse_args()
    torch.manual_seed(a.seed); random.seed(a.seed); np.random.seed(a.seed)
    dev = "cuda"
    tok = AutoTokenizer.from_pretrained(a.model)
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    rows = [json.loads(l) for l in open(a.inputs)]
    assert all(r["split"] in ("train", "val", "test") for r in rows)
    tr = [r for r in rows if r["split"] == "train" and r["files"]]
    va = [r for r in rows if r["split"] == "val" and r["files"]]
    del rows  # test rows are dropped here and never encoded
    if a.limit_train: tr = random.Random(a.seed).sample(tr, a.limit_train)
    if a.limit_val: va = random.Random(a.seed).sample(va, a.limit_val)
    t0 = time.time()
    for r in tr + va:
        r["ids"] = encode(tok, r["prompt"], r["files"], a.max_len)
    print(f"encoded {len(tr)} train / {len(va)} val in {time.time()-t0:.0f}s; "
          f"mean len {np.mean([len(r['ids']) for r in tr]):.0f}, "
          f"capped {np.mean([len(r['ids']) >= a.max_len for r in tr]):.3f}", flush=True)

    lm = load_lm(a.model)
    if a.grad_ckpt:
        lm.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        lm.enable_input_require_grads()
    lm = get_peft_model(lm, LoraConfig(r=a.r, lora_alpha=a.alpha, lora_dropout=0.05,
                                       target_modules="all-linear", bias="none"))
    model = RM(lm).to(dev)
    for n, p in model.named_parameters():
        if p.requires_grad: p.data = p.data.float()
    params = [p for p in model.parameters() if p.requires_grad]
    print(f"trainable params {sum(p.numel() for p in params)/1e6:.1f}M", flush=True)
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.0, betas=(0.9, 0.999))
    mb = batches(tr, a.tok_per_batch, True, a.seed)
    ex_per_mb = len(tr) / len(mb)
    accum = max(1, round(a.eff_batch / ex_per_mb))
    total = math.ceil(len(mb) / accum) * a.epochs
    if a.max_steps: total = min(total, a.max_steps)
    warm = max(1, int(0.05 * total))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s + 1) / warm) *
                                              0.5 * (1 + math.cos(math.pi * min(1.0, s / total))))
    lossf = nn.BCEWithLogitsLoss()
    res = {"git_commit": git_hash(), "config": vars(a), "n_train": len(tr), "n_val": len(va),
           "accum": accum, "optimizer_steps": total, "epochs": []}
    os.makedirs("results/rm_runs", exist_ok=True); os.makedirs("data/rm_preds", exist_ok=True)
    step, t0, run_loss, ntok = 0, time.time(), 0.0, 0
    model.train()
    for ep in range(a.epochs):
        mb = batches(tr, a.tok_per_batch, True, a.seed + ep)
        for k, b in enumerate(mb):
            ids, mask, last, y = collate(tr, b, pad, dev)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = lossf(model(ids, mask, last), y) * len(b) / (ex_per_mb * accum)
            loss.backward()
            run_loss += loss.item(); ntok += int(mask.sum())
            if (k + 1) % accum == 0 or k + 1 == len(mb):
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                opt.step(); sched.step(); opt.zero_grad(set_to_none=True); step += 1
                if step % 20 == 0:
                    el = time.time() - t0
                    print(f"ep {ep} step {step}/{total} loss {run_loss/20:.4f} lr {sched.get_last_lr()[0]:.2e} "
                          f"tok/s {ntok/el:.0f} elapsed {el/60:.1f}m", flush=True)
                    run_loss = 0.0
                if a.max_steps and step >= a.max_steps: break
        if a.max_steps and step >= a.max_steps:
            print(f"benchmark done: {ntok/(time.time()-t0):.0f} tok/s, "
                  f"peak mem {torch.cuda.max_memory_allocated()/2**30:.1f} GiB", flush=True)
            return
        preds = predict(model, va, pad, dev, a.tok_per_batch * 2)
        with open(f"data/rm_preds/{a.run}_e{ep+1}_val.jsonl", "w") as f:
            for r, p in zip(va, preds):
                f.write(json.dumps({"session_id": r["session_id"], "turn_idx": r["turn_idx"], "score": p}) + "\n")
        m = evaluate([r["label"] for r in va], preds, [r["repo_id"] for r in va], [r["turn_lines"] for r in va])
        m.update(epoch=ep + 1, optimizer_steps=step, minutes=round((time.time() - t0) / 60, 1))
        res["epochs"].append(m)
        print("VAL", json.dumps(m), flush=True)
        ck = f"checkpoints/{a.run}/epoch{ep+1}"
        model.lm.save_pretrained(ck)
        torch.save(model.head.state_dict(), f"{ck}/head.pt")
        json.dump(res, open(f"results/rm_runs/{a.run}.json", "w"), indent=1)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
