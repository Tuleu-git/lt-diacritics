"""
Character-level neural models.

Both models read the stripped sentence one character at a time and output,
for every character, a score for each of the 10 classes in text.CLASSES.
Scores for impossible classes (e.g. 'š' for the letter 'a') are masked out.

* BiLSTM      - main model (recurrent network, reads left->right and right->left)
* Transformer - alternative specification (self-attention encoder)
"""


import math

import torch
import torch.nn as nn

from .text import ALLOWED, NUM_CLASSES

PAD, UNK = 0, 1


class Vocab:
    def __init__(self, chars):
        self.itos = ["<pad>", "<unk>"] + sorted(chars)
        self.stoi = {c: i for i, c in enumerate(self.itos)}

    def encode(self, s):
        return [self.stoi.get(c, UNK) for c in s]

    def __len__(self):
        return len(self.itos)


def allowed_mask(vocab):
    """
    [vocab_size, NUM_CLASSES] bool: which classes each input char may take.
    """

    m = torch.zeros(len(vocab), NUM_CLASSES, dtype=torch.bool)
    m[:, 0] = True
    for ch, classes in ALLOWED.items():
        if ch in vocab.stoi:
            m[vocab.stoi[ch], classes] = True
    return m


class BiLSTMTagger(nn.Module):
    def __init__(self, vocab_size, emb=64, hidden=256, layers=2, dropout=0.2):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, emb, padding_idx=PAD)
        self.lstm = nn.LSTM(emb, hidden, num_layers=layers, batch_first=True,
                            bidirectional=True, dropout=dropout)
        self.drop = nn.Dropout(dropout)
        self.out = nn.Linear(2 * hidden, NUM_CLASSES)

    def forward(self, x):
        h, _ = self.lstm(self.drop(self.emb(x)))
        return self.out(self.drop(h))


class TransformerTagger(nn.Module):
    def __init__(self, vocab_size, d_model=192, heads=4, layers=4,
                 ff=768, dropout=0.1, max_len=512):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, d_model, padding_idx=PAD)
        nn.init.normal_(self.emb.weight, std=0.5)
        # Attention alone has no idea which characters are neighbours and
        # learns it slowly; a small convolution gives that for free.
        self.local = nn.Sequential(
            nn.Conv1d(d_model, d_model, kernel_size=5, padding=2), nn.GELU())
        pe = torch.zeros(max_len, d_model)
        pos = torch.arange(max_len).unsqueeze(1)
        div = torch.exp(torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe)
        layer = nn.TransformerEncoderLayer(d_model, heads, ff, dropout,
                                           batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d_model)
        self.out = nn.Linear(d_model, NUM_CLASSES)

    def forward(self, x):
        e = self.emb(x)
        # local context first: each character sees its 2 neighbours on each side
        e = e + self.local(e.transpose(1, 2)).transpose(1, 2)
        h = e + self.pe[: x.size(1)]
        h = self.enc(h, src_key_padding_mask=(x == PAD))
        return self.out(self.norm(h))


def build(kind, vocab_size, **kw):
    if kind == "bilstm":
        return BiLSTMTagger(vocab_size, **kw)
    if kind == "transformer":
        return TransformerTagger(vocab_size, **kw)
    raise ValueError(kind)
