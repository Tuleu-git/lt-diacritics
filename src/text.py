"""
Lithuanian diacritics: stripping, labels, and restoring.

Idea: every character of the *stripped* text keeps its position, so restoring
diacritics is a per-character classification problem. Only 7 base letters can
carry a Lithuanian diacritic:

    a -> a, ą          c -> c, č          e -> e, ę, ė
    i -> i, į          s -> s, š          u -> u, ų, ū          z -> z, ž

For each of these letters the model predicts which variant it should be.
"""


# Lithuanian letter -> letter without diacritic
STRIP_MAP = {
    "ą": "a", "č": "c", "ę": "e", "ė": "e", "į": "i",
    "š": "s", "ų": "u", "ū": "u", "ž": "z",
}
STRIP_MAP.update({k.upper(): v.upper() for k, v in list(STRIP_MAP.items())})
STRIP_TABLE = str.maketrans(STRIP_MAP)

# Base letters that may need a diacritic, and their possible outputs.
VARIANTS = {
    "a": ["a", "ą"],
    "c": ["c", "č"],
    "e": ["e", "ę", "ė"],
    "i": ["i", "į"],
    "s": ["s", "š"],
    "u": ["u", "ų", "ū"],
    "z": ["z", "ž"],
}
AMBIGUOUS = set(VARIANTS)

# Output classes shared by all base letters. Class 0 = "leave unchanged".
CLASSES = ["<keep>", "ą", "č", "ę", "ė", "į", "š", "ų", "ū", "ž"]
CLASS_ID = {c: i for i, c in enumerate(CLASSES)}
NUM_CLASSES = len(CLASSES)
IGNORE = -100  # label for positions that are not one of the 7 base letters

# Which classes are allowed for each base letter (used to mask predictions).
ALLOWED = {
    b: [0] + [CLASS_ID[v] for v in vs[1:]] for b, vs in VARIANTS.items()
}


def strip(text: str) -> str:
    """
    Remove Lithuanian diacritics: 'Ačiū, žmonės' -> 'Aciu, zmones'.
    """

    return text.translate(STRIP_TABLE)


def labels_for(original: str) -> list[int]:
    """
    Per-character labels for a correctly written sentence.
    """

    out = []
    for ch in original.lower():
        base = STRIP_MAP.get(ch, ch)
        if base not in AMBIGUOUS:
            out.append(IGNORE)
        elif ch == base:
            out.append(0)
        else:
            out.append(CLASS_ID[ch])
    return out


def apply_labels(stripped: str, labels: list[int]) -> str:
    """
    Put diacritics back onto stripped text, preserving upper/lower case.
    """

    out = []
    for ch, lab in zip(stripped, labels):
        if lab is None or lab <= 0 or ch.lower() not in AMBIGUOUS:
            out.append(ch)
        else:
            new = CLASSES[lab]
            out.append(new.upper() if ch.isupper() else new)
    return "".join(out)


def words(text: str) -> list[str]:
    return text.split()
