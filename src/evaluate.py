"""
Compare all models on the same test set and collect mistakes.

    python -m src.evaluate

Writes:
    results/comparison.json / comparison.md   - the results table
    results/errors_<model>.tsv                - every wrong word, for failure analysis
"""


import argparse
import json
import os
import pickle
import time
from collections import Counter

from .baselines import LinearPerChar, WordLookup, load
from .metrics import evaluate
from .predict import Restorer
from .text import strip

NAMES = {
    "no_change": "No change (lower bound)",
    "word_lookup": "Most frequent spelling per word",
    "linear": "Linear model (logistic regression)",
    "bilstm": "BiLSTM (main model)",
    "transformer": "Transformer (alternative spec)",
}


def word_errors(preds, golds, train_words):
    rows = []
    for sid, (p, g) in enumerate(zip(preds, golds)):
        for wi, (pw, gw) in enumerate(zip(p.split(), g.split())):
            if pw != gw:
                core = strip(gw.lower().strip(".,;:!?\"'()«»„“"))
                rows.append((sid, wi, gw, pw, "seen" if core in train_words else "unseen", g))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--models", default="models")
    ap.add_argument("--out", default="results")
    ap.add_argument("--test", default=None,
                    help="other test file, e.g. data/own_test.txt (default: data/test.txt)")
    args = ap.parse_args()
    test = load(args.test or os.path.join(args.data, "test.txt"))
    os.makedirs(args.out, exist_ok=True)
    train_path = os.path.join(args.data, "train.txt")
    train = load(train_path) if os.path.exists(train_path) else []  # not in the repo (size)
    train_words = Counter(strip(w.lower().strip(".,;:!?\"'()«»„“"))
                          for s in train for w in s.split())
    stripped = [strip(s) for s in test]

    systems = {"no_change": lambda s: s}
    with open(os.path.join(args.models, "word_lookup.pkl"), "rb") as f:
        wl = WordLookup()
        wl.best = pickle.load(f)
    systems["word_lookup"] = wl.restore
    lin_path = os.path.join(args.models, "linear.pkl")
    if os.path.exists(lin_path):
        with open(lin_path, "rb") as f:
            systems["linear"] = LinearPerChar.from_state(pickle.load(f)).restore
    params = {}
    for kind in ["bilstm", "transformer"]:
        path = os.path.join(args.models, f"{kind}.pt")
        if os.path.exists(path):
            r = Restorer.load(path)
            params[kind] = sum(p.numel() for p in r.model.parameters())
            systems[kind] = r.restore

    results = {}
    for name, fn in systems.items():
        t0 = time.time()
        preds = [fn(s) for s in stripped]
        ms = 1000 * (time.time() - t0) / len(test)
        res = evaluate(preds, test)
        res["ms_per_sentence"] = ms
        if name in params:
            res["parameters"] = params[name]
        results[name] = res
        errs = word_errors(preds, test, train_words)
        unseen = sum(e[4] == "unseen" for e in errs)
        res["errors_on_unseen_words_share"] = unseen / max(len(errs), 1)
        with open(os.path.join(args.out, f"errors_{name}.tsv"), "w", encoding="utf8") as f:
            f.write("sent_id\tword_id\tcorrect\tpredicted\tword_in_training\tsentence\n")
            for e in errs:
                f.write("\t".join(map(str, e)) + "\n")
        with open(os.path.join(args.out, f"pred_{name}.txt"), "w", encoding="utf8") as f:
            f.write("\n".join(preds) + "\n")
        print(f"{name:12s} word acc {res['word_acc']:.4f}  char acc "
              f"{res['char_acc']:.4f}  sent acc {res['sent_acc']:.4f}  "
              f"{ms:.1f} ms/sent")

    with open(os.path.join(args.out, "comparison.json"), "w") as f:
        json.dump(results, f, indent=2)
    lines = ["| Model | Word accuracy | Letter accuracy* | Sentences fully correct |",
             "|---|---|---|---|"]
    for name, r in results.items():
        lines.append(f"| {NAMES[name]} | {100 * r['word_acc']:.1f}% | "
                     f"{100 * r['char_acc']:.1f}% | {100 * r['sent_acc']:.1f}% |")
    lines.append("")
    lines.append(f"*Letter accuracy counts only a, c, e, i, s, u, z (the letters that "
                 f"can take a diacritic). Test set: {len(test)} sentences, "
                 f"{results['no_change']['n_words']} words.")
    with open(os.path.join(args.out, "comparison.md"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
