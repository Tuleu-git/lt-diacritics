"""
Train a character-level model to restore Lithuanian diacritics.

Examples:
    python -m src.train --model bilstm
    python -m src.train --model transformer --epochs 15
    python -m src.train --model bilstm --max_minutes 30   # stop after 30 min

Works on CPU, an NVIDIA GPU (cuda) or an Apple M-series Mac (mps).
"""


import argparse
import json
import os
import random
import time

import torch
import torch.nn as nn

from .metrics import evaluate
from .models import PAD, Vocab, allowed_mask, build
from .predict import Restorer
from .text import IGNORE, labels_for, strip


def load(path):
    with open(path, encoding="utf8") as f:
        return [l.rstrip("\n") for l in f if l.strip()]


def pick_device():
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def make_examples(sents, vocab, max_len):
    ex = []
    for s in sents:
        x = vocab.encode(strip(s).lower())
        y = labels_for(s)
        for k in range(0, len(x), max_len):  # cut very long sentences
            ex.append((x[k:k + max_len], y[k:k + max_len]))
    return ex


def batches(ex, batch_size, shuffle):
    # group sentences of similar length together -> less padding, faster
    idx = sorted(range(len(ex)), key=lambda i: len(ex[i][0]))
    chunks = [idx[i:i + batch_size] for i in range(0, len(idx), batch_size)]
    if shuffle:
        random.shuffle(chunks)
    for ch in chunks:
        L = max(len(ex[i][0]) for i in ch)
        x = torch.full((len(ch), L), PAD, dtype=torch.long)
        y = torch.full((len(ch), L), IGNORE, dtype=torch.long)
        for r, i in enumerate(ch):
            xs, ys = ex[i]
            x[r, :len(xs)] = torch.tensor(xs)
            y[r, :len(ys)] = torch.tensor(ys)
        yield x, y


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["bilstm", "transformer"], default="bilstm")
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", default="models")
    ap.add_argument("--results", default="results")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--max_len", type=int, default=256)
    ap.add_argument("--max_train", type=int, default=0, help="0 = use all")
    ap.add_argument("--max_minutes", type=float, default=0, help="0 = no limit")
    ap.add_argument("--patience", type=int, default=4)
    ap.add_argument("--seed", type=int, default=13)
    ap.add_argument("--val_max", type=int, default=2000,
                    help="validate on at most this many sentences per epoch")
    args = ap.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = pick_device()
    print("device:", device)

    train = load(os.path.join(args.data, "train.txt"))
    val = load(os.path.join(args.data, "val.txt"))[:args.val_max]
    if args.max_train:
        train = train[:args.max_train]
    vocab = Vocab({c for s in train for c in strip(s).lower()})
    tr_ex = make_examples(train, vocab, args.max_len)
    print(f"train sentences: {len(train)}  vocab: {len(vocab)}")

    model = build(args.model, len(vocab)).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"{args.model}: {n_params:,} parameters")
    mask = allowed_mask(vocab).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    steps_per_epoch = (len(tr_ex) + args.batch_size - 1) // args.batch_size
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=args.lr, total_steps=args.epochs * steps_per_epoch,
        pct_start=0.1)
    loss_fn = nn.CrossEntropyLoss(ignore_index=IGNORE)

    os.makedirs(args.out, exist_ok=True)
    os.makedirs(args.results, exist_ok=True)
    ckpt_path = os.path.join(args.out, f"{args.model}.pt")
    history, best, bad = [], -1.0, 0
    t0 = time.time()
    for epoch in range(1, args.epochs + 1):
        model.train()
        total, n = 0.0, 0
        for x, y in batches(tr_ex, args.batch_size, shuffle=True):
            x, y = x.to(device), y.to(device)
            logits = model(x).masked_fill(~mask[x], -1e4)
            loss = loss_fn(logits.reshape(-1, logits.size(-1)), y.reshape(-1))
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            total += loss.item()
            n += 1

        # validation: restore full sentences, measure word accuracy
        model.eval()
        r = Restorer(model, vocab, device)
        val_res = evaluate([r.restore(strip(s)) for s in val], val)
        mins = (time.time() - t0) / 60
        history.append({"epoch": epoch, "train_loss": total / n,
                        "val_word_acc": val_res["word_acc"],
                        "val_char_acc": val_res["char_acc"], "minutes": mins})
        print(f"epoch {epoch:2d}  loss {total / n:.4f}  val word acc "
              f"{val_res['word_acc']:.4f}  char acc {val_res['char_acc']:.4f}  "
              f"[{mins:.1f} min]", flush=True)

        if val_res["word_acc"] > best:
            best, bad = val_res["word_acc"], 0
            torch.save({"kind": args.model, "state": model.state_dict(),
                        "chars": vocab.itos[2:], "val": val_res,
                        "epoch": epoch, "params": n_params}, ckpt_path)
        else:
            bad += 1
            if bad >= args.patience:
                print("early stopping: validation stopped improving")
                break
        if args.max_minutes and mins > args.max_minutes:
            print("time limit reached")
            break

    with open(os.path.join(args.results, f"history_{args.model}.json"), "w") as f:
        json.dump(history, f, indent=2)
    print(f"best val word acc {best:.4f}; saved {ckpt_path}")


if __name__ == "__main__":
    main()
