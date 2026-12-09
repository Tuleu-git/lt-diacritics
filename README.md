# Lietuviškos raidės: restoring Lithuanian diacritics

People in Lithuania often type without the Lithuanian letters **ą č ę ė į š ų ū ž**
("aciu, as zinau"). This is common on phones, foreign keyboards and in quick chats.
Text like that is harder to read, search engines, and text-to-speech handle it worse,
and it looks unprofessional in emails and official documents.

This project trains a neural network that **puts the diacritics back**:

```
as labai myliu lietuviu kalba   →   aš labai myliu lietuvių kalbą
```

## Why this problem fits a sequence model

For each of the letters **a c e i s u z** the model decides which version it should be
(for example `e → e / ę / ė`). That's a per-character classification, and the answer
often depends on **context**:

* `knyga` vs `knygą`: the same word as the subject ("knyga guli": the book lies) or the object ("skaitau knygą": I read the book)
* `buvo` (it was) never changes, but `vaziuosiu` must become `važiuosiu`

A lookup table can't use context. A **bidirectional LSTM** reads the sentence in both
directions, so it sees the words before *and* after each letter.

## Models

| Model | What it is |
|---|---|
| No change | Output the input as is (lower bound) |
| Most frequent spelling | For each word, use the spelling seen most often in training |
| **Linear model (baseline)** | Logistic regression for each letter, using the 4 letters on each side and the word as features |
| **BiLSTM (main model)** | Character embeddings → 2-layer bidirectional LSTM (256 units each way) → classifier |
| **Transformer (alternative spec)** | Character embeddings → small convolution → 4-layer Transformer encoder → classifier |

Training data: the original sentences. Inputs are made automatically by **stripping**
the diacritics, so no manual labelling is needed.

## Results

Test set: 6,775 sentences (93,180 words), never used for training or tuning.

| Model | Words correct | Letters correct* | Sentences fully correct | Training sentences |
|---|---|---|---|---|
| No change (lower bound) | 62.1% | 85.7% | 0.0% | none |
| Most frequent spelling per word | 94.3% | 98.1% | 50.6% | 565,826 |
| Linear model (logistic regression) | 93.2% | 97.8% | 44.5% | 80,000 |
| **BiLSTM (main model)** | **96.6%** | **98.9%** | **67.5%** | 80,000 |
| Transformer (alternative spec) | 92.1% | 97.4% | 41.7% | 80,000 |

\*Only the letters a c e i s u z, the ones that can take a diacritic.

* The BiLSTM makes **40% fewer wrong words** than the best baseline (3.4 vs 5.7 per 100 words).
  Bootstrap over test sentences: +2.29 points, 95% interval +2.14 to +2.48 (`python -m src.significance bilstm word_lookup`).
* Five failures explained: [`results/failures.md`](results/failures.md).

## Running it on your laptop

You need Python 3.10 or newer (https://www.python.org/downloads/).

```bash
git clone https://github.com/Tuleu-git/lt-diacritics.git
cd lt-diacritics
python -m venv .venv
# Windows:      .venv\Scripts\activate
# Mac / Linux:  source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py          # opens the demo in your browser
```

The trained models are already in `models/`, so the demo works immediately.

### Training again (optional)

```bash
# 1. put the raw data into data_raw/ (see "Data" below), then
python -m src.data --inputs data_raw --out data
python -m src.baselines --max_train 80000
python -m src.train --model bilstm --max_train 80000 --epochs 4 --batch_size 128 --lr 2e-3 --max_minutes 55
python -m src.train --model transformer --max_train 80000 --epochs 3 --batch_size 128 --lr 1e-3 --max_minutes 55
python -m src.evaluate
python -m src.failures --model models/bilstm.pt     # list and categorise mistakes
python -m src.significance bilstm word_lookup        # is the gain real?
python -m src.evaluate --test data/own_test.txt --out results/own
# your own sentences, one per line
```

The code picks the hardware automatically: NVIDIA GPU (`cuda`), Apple M-series Mac (`mps`) or CPU.
On a normal laptop CPU, a BiLSTM epoch on the full corpus takes a while. Use `--max_minutes`,
or train on Colab.

## Live demo on Streamlit Community Cloud

1. Push this repo to GitHub (public).
2. Go to https://share.streamlit.io, sign in with GitHub, click **Create app**.
3. Pick the repo, branch `main`, main file `app.py`. Under *Advanced settings* choose Python 3.12.
4. Deploy. You get a public link that runs straight from the GitHub repo.

Keep the laptop version (`streamlit run app.py`) ready as a backup in case the Wi-Fi fails.

## Data

* **Universal Dependencies Lithuanian treebanks** ALKSNIS and HSE (CC BY-SA 4.0),
  https://github.com/UniversalDependencies/UD_Lithuanian-ALKSNIS,
  https://github.com/UniversalDependencies/UD_Lithuanian-HSE
* **Leipzig Corpora Collection**, Lithuanian sentence corpora,
  https://wortschatz.uni-leipzig.de/en/download/Lithuanian
  (D. Goldhahn, T. Eckart, U. Quasthoff: *Building Large Monolingual Dictionaries at the
  Leipzig Corpora Collection*, LREC 2012)

`data/train.txt` is not committed because of its size. Rebuild it with `python -m src.data`.

## Project structure

```
app.py                  Streamlit demo
src/text.py             stripping diacritics, labels, putting them back
src/data.py             reading corpora, cleaning, train/val/test split
src/baselines.py        no-change, word lookup, linear model
src/models.py           BiLSTM and Transformer
src/train.py            training loop (early stopping on validation word accuracy)
src/predict.py          use a trained model
src/evaluate.py         compare all models on the same test set, list errors
src/metrics.py          word / letter / sentence accuracy
src/failures.py         list and categorise the model's mistakes
src/significance.py     bootstrap test: is model A really better than B?
notebooks/              Colab training notebook
models/                 trained models
results/                results tables, error lists, failure analysis
```
