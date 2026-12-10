"""
Load Lithuanian sentences and build train / validation / test splits.

Sources supported:
  * Universal Dependencies treebanks (*.conllu), e.g. ALKSNIS and HSE
  * Leipzig Corpora Collection archives (*-sentences.txt inside the .tar.gz)
  * any plain .txt file with one sentence per line

Usage:
    python -m src.data --inputs data_raw --out data
"""


import argparse
import glob
import json
import os
import random
import re
import tarfile

from .text import STRIP_MAP

LT_LETTERS = set("ąčęėįšųūž")


def read_conllu(path):
    with open(path, encoding="utf8") as f:
        for line in f:
            if line.startswith("# text = "):
                yield line[9:].strip()


def read_leipzig_tar(path):
    with tarfile.open(path) as tar:
        for m in tar.getmembers():
            if m.name.endswith("-sentences.txt"):
                f = tar.extractfile(m)
                for raw in f:
                    parts = raw.decode("utf8", "ignore").rstrip("\n").split("\t", 1)
                    if len(parts) == 2:
                        yield parts[1].strip()


def read_txt(path):
    with open(path, encoding="utf8") as f:
        for line in f:
            parts = line.rstrip("\n").split("\t")
            yield parts[-1].strip()


def looks_lithuanian(s: str) -> bool:
    """Keep normal Lithuanian sentences; drop junk, lists and foreign text."""
    if not (20 <= len(s) <= 400):
        return False
    letters = [c for c in s.lower() if c.isalpha()]
    if len(letters) < 0.6 * len(s.replace(" ", "")):
        return False
    # Lithuanian text practically always has some diacritics in a sentence of
    # this length; sentences without any are often foreign or already stripped.
    if not any(c in LT_LETTERS for c in letters):
        return False
    foreign = sum(c in "wqxäöüéàèçñ" for c in letters)
    return foreign <= 1


def collect(inputs):
    """Return {source_name: [sentences]} from all files under the inputs."""
    sources = {}
    paths = []
    for p in inputs:
        if os.path.isdir(p):
            paths += glob.glob(os.path.join(p, "**", "*"), recursive=True)
        else:
            paths.append(p)
    for path in sorted(paths):
        if "/not-to-release/" in path or "/.git/" in path:
            continue
        name = os.path.basename(path)
        if path.endswith(".conllu"):
            src = "ud-" + ("test" if "-test" in name else "traindev")
            it = read_conllu(path)
        elif path.endswith((".tar.gz", ".tgz", ".tar")):
            src = "leipzig:" + name.split(".")[0]
            it = read_leipzig_tar(path)
        elif path.endswith(".txt") and "sentences" in name:
            src = "txt:" + name
            it = read_txt(path)
        else:
            continue
        sents = [re.sub(r"\s+", " ", s) for s in it]
        sources.setdefault(src, []).extend(s for s in sents if looks_lithuanian(s))
    return sources


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inputs", nargs="+", default=["data_raw"])
    ap.add_argument("--out", default="data")
    ap.add_argument("--val_frac", type=float, default=0.05)
    ap.add_argument("--test_frac", type=float, default=0.05)
    ap.add_argument("--max_val", type=int, default=2000, help="per source")
    ap.add_argument("--max_test", type=int, default=3000, help="per source")
    ap.add_argument("--seed", type=int, default=13)
    args = ap.parse_args()

    sources = collect(args.inputs)
    rng = random.Random(args.seed)
    seen = set()
    split = {"train": [], "val": [], "test": []}
    stats = {}
    for src, sents in sources.items():
        uniq = []
        for s in sents:
            if s not in seen:
                seen.add(s)
                uniq.append(s)
        rng.shuffle(uniq)
        if src == "ud-test":
            # The official UD test sentences are human-checked: always test.
            split["test"] += uniq
            stats[src] = {"test": len(uniq)}
            continue
        n = len(uniq)
        n_val = min(int(n * args.val_frac), args.max_val)
        n_test = min(int(n * args.test_frac), args.max_test)
        split["val"] += uniq[:n_val]
        split["test"] += uniq[n_val:n_val + n_test]
        split["train"] += uniq[n_val + n_test:]
        stats[src] = {"train": n - n_val - n_test, "val": n_val, "test": n_test}

    for k in ("train", "val"):  # mix the sources together
        rng.shuffle(split[k])
    os.makedirs(args.out, exist_ok=True)
    for k, v in split.items():
        with open(os.path.join(args.out, f"{k}.txt"), "w", encoding="utf8") as f:
            f.write("\n".join(v) + "\n")
    stats["total"] = {k: len(v) for k, v in split.items()}
    stats["train_chars"] = sum(len(s) for s in split["train"])
    with open(os.path.join(args.out, "stats.json"), "w") as f:
        json.dump(stats, f, indent=2, ensure_ascii=False)
    print(json.dumps(stats, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
