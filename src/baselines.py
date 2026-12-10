"""
Simple baselines the neural models must beat.

1. no_change   - output the stripped text as it is (lower bound)
2. word_lookup - for each word, use the spelling seen most often in training
3. linear      - logistic regression per letter, using the surrounding
                 characters (a window of +-W characters) as features.
                 This is the "linear model" from the course.

Usage:
    python -m src.baselines --data data --out results
"""


import argparse
import json
import os
import pickle
import re
from collections import Counter, defaultdict

import numpy as np
from sklearn.feature_extraction import FeatureHasher
from sklearn.linear_model import SGDClassifier

from .metrics import evaluate
from .text import ALLOWED, AMBIGUOUS, NUM_CLASSES, apply_labels, labels_for, strip

TOKEN = re.compile(r"\w+|\W", re.UNICODE)


def load(path):
    with open(path, encoding="utf8") as f:
        return [l.rstrip("\n") for l in f if l.strip()]


# Word Lookup
class WordLookup:
    def fit(self, sents):
        counts = defaultdict(Counter)
        for s in sents:
            for tok in TOKEN.findall(s.lower()):
                counts[strip(tok)][tok] += 1
        self.best = {k: c.most_common(1)[0][0] for k, c in counts.items()}
        return self

    def restore(self, stripped):
        out = []
        for tok in TOKEN.findall(stripped):
            new = self.best.get(tok.lower())
            if new is None:
                out.append(tok)  # if unknown word: leave it as typed
            else:
                out.append("".join(n.upper() if o.isupper() else n
                                    for o, n in zip(tok, new)))
        return "".join(out)


# Linear per letter
def char_features(s, i, W):
    """Features for position i: the letters around it, plus the whole word."""
    feats = [f"c={s[i]}"]
    for d in range(1, W + 1):
        left = s[i - d] if i - d >= 0 else "^"
        right = s[i + d] if i + d < len(s) else "$"
        feats += [f"L{d}={left}", f"R{d}={right}"]
    feats += [f"L1:{s[max(0, i - 3):i]}", f"R1:{s[i + 1:i + 4]}",
              f"LR:{s[max(0, i - 2):i + 3]}"]
    # the word this letter belongs to and the letter's position in it
    a = i
    while a > 0 and s[a - 1].isalpha():
        a -= 1
    b = i
    while b < len(s) and s[b].isalpha():
        b += 1
    feats += [f"W={s[a:b]}@{i - a}", f"E={s[i:b][-3:]}"]
    return feats


class LinearPerChar:
    def __init__(self, window=4, n_features=2 ** 18):
        self.W = window
        self.hasher = FeatureHasher(n_features=n_features, input_type="string",
                                    alternate_sign=False)
        self.clf = SGDClassifier(loss="log_loss", alpha=1e-6, max_iter=1,
                                 tol=None)

    def state(self):
        # store only the learned weights, in half precision
        return {"window": self.W, "n_features": self.hasher.n_features,
                "coef": self.clf.coef_.astype(np.float16),
                "intercept": self.clf.intercept_.astype(np.float32)}

    @classmethod
    def from_state(cls, st):
        m = cls(st["window"], st["n_features"])
        m.coef = st["coef"].astype(np.float32)
        m.intercept = st["intercept"]
        return m

    def scores(self, X):
        if hasattr(self, "coef"):
            return X @ self.coef.T + self.intercept
        return self.clf.decision_function(X)

    def _rows(self, sents):
        X, y = [], []
        for s in sents:
            st = strip(s).lower()
            labs = labels_for(s)
            for i, ch in enumerate(st):
                if ch in AMBIGUOUS:
                    X.append(char_features(st, i, self.W))
                    y.append(labs[i])
        return X, y

    def fit(self, sents, epochs=3, chunk=2000):
        """
        Train in chunks of sentences so memory use stays small.
        """

        classes = np.arange(NUM_CLASSES)
        rng = np.random.default_rng(0)
        sents = list(sents)
        for _ in range(epochs):
            rng.shuffle(sents)
            for k in range(0, len(sents), chunk):
                X, y = self._rows(sents[k:k + chunk])
                if X:
                    self.clf.partial_fit(self.hasher.transform(X), np.array(y),
                                         classes=classes)
        return self

    def restore(self, stripped):
        low = stripped.lower()
        pos = [i for i, ch in enumerate(low) if ch in AMBIGUOUS]
        labels = [0] * len(low)
        if pos:
            X = self.hasher.transform([char_features(low, i, self.W) for i in pos])
            scores = self.scores(X)
            for row, i in zip(scores, pos):
                allowed = ALLOWED[low[i]]
                labels[i] = max(allowed, key=lambda c: row[c])
        return apply_labels(stripped, labels)


def run(name, model, test):
    preds = [model.restore(strip(s)) for s in test]
    res = evaluate(preds, test)
    print(f"{name:12s} " + "  ".join(f"{k}={v:.4f}" for k, v in res.items()
                                     if isinstance(v, float)))
    return res, preds


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", default="results")
    ap.add_argument("--models", default="models")
    ap.add_argument("--max_train", type=int, default=0,
                    help="limit training sentences for the linear model (0 = all)")
    args = ap.parse_args()
    train = load(os.path.join(args.data, "train.txt"))
    test = load(os.path.join(args.data, "test.txt"))
    os.makedirs(args.out, exist_ok=True)
    os.makedirs(args.models, exist_ok=True)

    class NoChange:
        def restore(self, s):
            return s

    results = {}
    results["no_change"], _ = run("no_change", NoChange(), test)
    wl = WordLookup().fit(train)
    results["word_lookup"], p_wl = run("word_lookup", wl, test)
    lin_train = train[:args.max_train] if args.max_train else train
    lin = LinearPerChar().fit(lin_train)
    results["linear"], p_lin = run("linear", lin, test)

    with open(os.path.join(args.models, "word_lookup.pkl"), "wb") as f:
        pickle.dump(wl.best, f)
    with open(os.path.join(args.models, "linear.pkl"), "wb") as f:
        pickle.dump(lin.state(), f)
    with open(os.path.join(args.out, "baselines.json"), "w") as f:
        json.dump(results, f, indent=2)
    for name, preds in [("word_lookup", p_wl), ("linear", p_lin)]:
        with open(os.path.join(args.out, f"pred_{name}.txt"), "w", encoding="utf8") as f:
            f.write("\n".join(preds) + "\n")


if __name__ == "__main__":
    main()
