"""
Failure analysis: show the model's mistakes with context and confidence.

    python -m src.failures --model models/bilstm.pt --n 40

Each wrong word gets:
  * a category (word ending / inside word / name or foreign word)
  * whether the word ever appeared in the training data
  * the model's confidence in its wrong letter
Writes results/failures_<model>.tsv and prints a summary.
"""


import argparse
import csv
import os
import random
from collections import Counter

from .baselines import load
from .predict import Restorer
from .text import AMBIGUOUS, strip

PUNCT = ".,;:!?\"'()«»„“”–-"


def category(gold_word, pred_word):
    g = gold_word.strip(PUNCT)
    p = pred_word.strip(PUNCT)
    if g[:1].isupper():
        return "capitalised (name / start of sentence)"
    diff = [i for i, (a, b) in enumerate(zip(g.lower(), p.lower())) if a != b]
    if diff and min(diff) >= len(g) - 2:
        return "word ending (grammar)"
    return "inside the word (vocabulary)"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="models/bilstm.pt")
    ap.add_argument("--data", default="data")
    ap.add_argument("--test", default=None)
    ap.add_argument("--out", default="results")
    ap.add_argument("--n", type=int, default=30, help="examples to print")
    args = ap.parse_args()

    r = Restorer.load(args.model)
    test = load(args.test or os.path.join(args.data, "test.txt"))
    train_path = os.path.join(args.data, "train.txt")
    train = load(train_path) if os.path.exists(train_path) else []  # not in the repo (size)
    if not train:
        print("note: data/train.txt not found, so 'times_in_training' is 0 for every word")
    vocab = Counter(strip(w.strip(PUNCT).lower()) for s in train for w in s.split())

    rows = []
    for sid, gold in enumerate(test):
        st = strip(gold)
        probs = r.probs(st)
        pred = r.restore(st)
        pos = 0
        for gw, pw in zip(gold.split(" "), pred.split(" ")):
            if gw != pw:
                confs = [float(probs[pos + i].max()) for i, (a, b) in
                         enumerate(zip(gw, pw)) if a != b]
                key = strip(gw.strip(PUNCT).lower())
                rows.append({
                    "sent_id": sid, "correct": gw, "predicted": pw,
                    "category": category(gw, pw),
                    "times_in_training": vocab.get(key, 0),
                    "confidence": round(min(confs), 3),
                    "sentence": gold,
                })
            pos += len(gw) + 1

    name = os.path.splitext(os.path.basename(args.model))[0]
    tag = "" if not args.test else "_" + os.path.splitext(os.path.basename(args.test))[0]
    path = os.path.join(args.out, f"failures_{name}{tag}.tsv")
    with open(path, "w", encoding="utf8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]) if rows else ["none"], delimiter="\t")
        w.writeheader()
        w.writerows(rows)

    n = len(rows)
    print(f"{n} wrong words")
    for c, k in Counter(x["category"] for x in rows).most_common():
        print(f"  {c:40s} {k:6d}  ({k / n:.0%})")
    unseen = sum(x["times_in_training"] == 0 for x in rows)
    print(f"  never seen in training: {unseen} ({unseen / max(n, 1):.0%})")
    sure = sum(x["confidence"] >= 0.9 for x in rows)
    print(f"  model was >=90% sure but wrong: {sure} ({sure / max(n, 1):.0%})")
    random.seed(0)
    for x in random.sample(rows, min(args.n, n)):
        print(f"[{x['category'][:12]}|seen {x['times_in_training']}|conf {x['confidence']}] "
              f"{x['correct']} -> {x['predicted']}   || {x['sentence'][:110]}")


if __name__ == "__main__":
    main()
