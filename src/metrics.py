"""
Evaluation metrics, shared by every model so the comparison is fair.
"""


from .text import AMBIGUOUS, strip


def evaluate(preds: list[str], golds: list[str]) -> dict:
    """
    Compare restored sentences with the correct ones.

    * char_acc     - accuracy on the letters that could carry a diacritic
                     (a c e i s u z). Other characters are trivially correct.
    * word_acc     - share of all words restored exactly right
    * amb_word_acc - same, but only for words whose stripped form differs
                     from the correct form OR contains a/c/e/i/s/u/z
                     (the words where the model actually has to decide)
    * sent_acc     - share of sentences with zero mistakes
    """

    c_ok = c_n = w_ok = w_n = aw_ok = aw_n = s_ok = 0
    for p, g in zip(preds, golds):
        assert len(p) == len(g), "restoring must not change length"
        for pc, gc in zip(p.lower(), g.lower()):
            if strip(gc) in AMBIGUOUS:
                c_n += 1
                c_ok += pc == gc
        for pw, gw in zip(p.split(), g.split()):
            w_n += 1
            w_ok += pw == gw
            if any(ch in AMBIGUOUS for ch in strip(gw).lower()):
                aw_n += 1
                aw_ok += pw == gw
        s_ok += p == g
    return {
        "char_acc": c_ok / max(c_n, 1),
        "word_acc": w_ok / max(w_n, 1),
        "amb_word_acc": aw_ok / max(aw_n, 1),
        "word_error_rate": 1 - w_ok / max(w_n, 1),
        "sent_acc": s_ok / max(len(golds), 1),
        "n_sentences": len(golds),
        "n_words": w_n,
    }
