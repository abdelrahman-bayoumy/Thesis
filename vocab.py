# vocab.py
import csv
from collections import Counter

PAD = "<PAD>"   # not used by CTC, but useful for padding in collate
BLANK = "<BLANK>"  # CTC blank (must be index 0)

def build_char_vocab(index_csv: str, max_rows: int | None = None, min_freq: int = 1):
    """
    Returns:
      char2id, id2char
    Notes:
      - CTC requires BLANK at index 0.
    """
    counter = Counter()
    n = 0

    with open(index_csv, newline="", encoding="utf-8") as f:
        r = csv.DictReader(f)
        for row in r:
            s = row["latex"]
            counter.update(list(s))
            n += 1
            if max_rows is not None and n >= max_rows:
                break

    chars = [ch for ch, c in counter.items() if c >= min_freq]
    chars = sorted(chars)  # stable ordering

    id2char = [BLANK, PAD] + chars
    char2id = {ch: i for i, ch in enumerate(id2char)}
    return char2id, id2char

def encode(text: str, char2id: dict[str, int]) -> list[int]:
    # unknown chars shouldn't happen if vocab built from same data
    return [char2id[ch] for ch in text]

def decode(ids: list[int], id2char: list[str]) -> str:
    return "".join(id2char[i] for i in ids if i >= 2)  # skip BLANK/PAD