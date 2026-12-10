"""
Restore diacritics with a trained model.

    python -m src.predict --model models/bilstm.pt "as labai myliu lietuviu kalba"
"""


import argparse

import torch

from .models import Vocab, allowed_mask, build
from .text import apply_labels


class Restorer:
    def __init__(self, model, vocab, device="cpu"):
        self.model, self.vocab, self.device = model, vocab, device
        self.mask = allowed_mask(vocab).to(device)

    @classmethod
    def load(cls, path, device="cpu"):
        ck = torch.load(path, map_location=device)
        vocab = Vocab(ck["chars"])
        model = build(ck["kind"], len(vocab))
        model.load_state_dict(ck["state"])
        model.to(device).eval()
        return cls(model, vocab, device)

    @torch.no_grad()
    def _probs(self, piece: str):
        x = torch.tensor([self.vocab.encode(piece.lower())], device=self.device)
        logits = self.model(x)[0].masked_fill(~self.mask[x[0]], -1e4)
        return logits.softmax(-1).cpu()

    def probs(self, stripped: str, chunk: int = 256):
        """Class probabilities for every character, shape [len, classes].
        Long text is processed in pieces of `chunk` characters."""
        if not stripped:
            return torch.zeros(0, self.mask.size(1))
        return torch.cat([self._probs(stripped[k:k + chunk])
                          for k in range(0, len(stripped), chunk)])

    def restore(self, stripped: str) -> str:
        if not stripped:
            return stripped
        return apply_labels(stripped, self.probs(stripped).argmax(-1).tolist())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="models/bilstm.pt")
    ap.add_argument("text", nargs="+")
    args = ap.parse_args()
    r = Restorer.load(args.model)
    print(r.restore(" ".join(args.text)))


if __name__ == "__main__":
    main()
