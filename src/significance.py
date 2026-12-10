"""
Is model A really better than model B? Bootstrap over test sentences.

    python -m src.significance bilstm word_lookup

Resamples the test sentences 1,000 times and reports the 95% interval of the
difference in word accuracy. If the interval does not include 0, the
difference is very unlikely to be luck of the test set.
"""


import argparse
import os
import random

from .baselines import load


def word_hits(preds, golds):
    out = []
    for p, g in zip(preds, golds):
        pw, gw = p.split(), g.split()
        out.append((sum(a == b for a, b in zip(pw, gw)), len(gw)))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("a")
    ap.add_argument("b")
    ap.add_argument("--data", default="data")
    ap.add_argument("--results", default="results")
    ap.add_argument("--n", type=int, default=1000)
    args = ap.parse_args()
    gold = load(os.path.join(args.data, "test.txt"))
    A = word_hits(load(os.path.join(args.results, f"pred_{args.a}.txt")), gold)
    B = word_hits(load(os.path.join(args.results, f"pred_{args.b}.txt")), gold)
    rng = random.Random(0)
    idx = range(len(gold))
    diffs = []
    for _ in range(args.n):
        s = [rng.choice(idx) for _ in idx]
        words = sum(A[i][1] for i in s)
        diffs.append((sum(A[i][0] for i in s) - sum(B[i][0] for i in s)) / words)
    diffs.sort()
    base = (sum(x[0] for x in A) - sum(x[0] for x in B)) / sum(x[1] for x in A)
    lo, hi = diffs[int(0.025 * args.n)], diffs[int(0.975 * args.n)]
    print(f"{args.a} - {args.b}: {100 * base:+.2f} points of word accuracy, "
          f"95% interval [{100 * lo:+.2f}, {100 * hi:+.2f}]")


if __name__ == "__main__":
    main()
