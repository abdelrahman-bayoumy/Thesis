# vocab.py
import csv
from collections import Counter

PAD = "<PAD>"   # not used by CTC, but useful for padding in collate
BLANK = "<BLANK>"  # CTC blank (must be index 0)

def build_char_vocab_from_rows(rows, min_freq: int = 1):
    """Build vocab from an iterable of dicts with a 'latex' key."""
    counter = Counter()
    for row in rows:
        counter.update(list(row["latex"]))
    chars = sorted(ch for ch, c in counter.items() if c >= min_freq)
    id2char = [BLANK, PAD] + chars
    char2id = {ch: i for i, ch in enumerate(id2char)}
    return char2id, id2char

def build_char_vocab(index_csv: str, max_rows: int | None = None, min_freq: int = 1):
    """
    Returns:
      char2id, id2char
    Notes:
      - CTC requires BLANK at index 0.
    """
    with open(index_csv, newline="", encoding="utf-8") as f:
        rows = []
        for i, row in enumerate(csv.DictReader(f)):
            if max_rows is not None and i >= max_rows:
                break
            rows.append(row)
    return build_char_vocab_from_rows(rows, min_freq=min_freq)

def encode(text: str, char2id: dict[str, int]) -> list[int]:
    # unknown chars shouldn't happen if vocab built from same data
    return [char2id[ch] for ch in text]

def decode(ids: list[int], id2char: list[str]) -> str:
    return "".join(id2char[i] for i in ids if i >= 2)  # skip BLANK/PAD