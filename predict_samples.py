import os
os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"

import torch
from torch.utils.data import DataLoader

from dataset import KaggleMathOCRDataset, ctc_collate_fn
from model import CRNN


# -------------------------
# CONFIG
# -------------------------
ROOT_DIR = "/Users/abdelrahmanbaioumi/Downloads/archive-4"
IMAGE_DIRNAME = "background_images"

BATCH_SIZE = 8
NUM_EXAMPLES_TO_SHOW = 10


# -------------------------
# DEVICE
# -------------------------
if torch.backends.mps.is_available():
    DEVICE = "mps"
elif torch.cuda.is_available():
    DEVICE = "cuda"
else:
    DEVICE = "cpu"


def _levenshtein(s1, s2):
    if len(s1) < len(s2):
        return _levenshtein(s2, s1)
    if not s2:
        return len(s1)
    prev = list(range(len(s2) + 1))
    for c1 in s1:
        curr = [prev[0] + 1]
        for j, c2 in enumerate(s2):
            curr.append(min(prev[j + 1] + 1, curr[j] + 1, prev[j] + (c1 != c2)))
        prev = curr
    return prev[-1]


def char_error_rate(predictions, targets):
    total_dist = sum(_levenshtein(p, t) for p, t in zip(predictions, targets))
    total_len = sum(len(t) for t in targets)
    return total_dist / max(total_len, 1)


def greedy_ctc_decode(log_probs, idx2char, blank_id=0, pad_id=1):
    """log_probs: [T, B, C] -> list of decoded strings, length B"""
    pred_ids = log_probs.argmax(dim=-1).permute(1, 0)  # [B, T]
    decoded = []
    for seq in pred_ids:
        prev, chars = None, []
        for idx in seq.tolist():
            if idx == blank_id:
                prev = idx
                continue
            if idx != prev and idx != pad_id:
                chars.append(idx2char[idx])
            prev = idx
        decoded.append("".join(chars))
    return decoded


def decode_targets(targets, target_lengths, idx2char):
    texts, start = [], 0
    for length in target_lengths.tolist():
        seq = targets[start:start + length].tolist()
        texts.append("".join(idx2char[i] for i in seq if i >= 2))
        start += length
    return texts


def main():
    print(f"Using device: {DEVICE}")

    checkpoint = torch.load("best_model.pt", map_location=DEVICE)

    idx2char = checkpoint["idx2char"]
    char2idx = checkpoint["char2idx"]
    num_classes = len(idx2char)

    print(f"Loaded checkpoint from epoch {checkpoint['epoch']}")
    print(f"Best validation loss: {checkpoint['val_loss']:.4f}")
    print(f"Vocab size: {num_classes}")

    # use the exact val split stored in the checkpoint
    val_rows = checkpoint["val_rows"]
    val_ds = KaggleMathOCRDataset(
        root_dir=ROOT_DIR,
        char2id=char2idx,
        rows=val_rows,
        image_dirname=IMAGE_DIRNAME,
    )

    val_loader = DataLoader(
        val_ds,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
        collate_fn=ctc_collate_fn,
    )

    model = CRNN(num_classes=num_classes).to(DEVICE)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    shown = 0
    all_preds, all_true = [], []

    with torch.no_grad():
        for images, targets, target_lengths in val_loader:
            images = images.to(DEVICE)
            log_probs = model(images)

            preds = greedy_ctc_decode(log_probs, idx2char)
            trues = decode_targets(targets, target_lengths, idx2char)

            all_preds.extend(preds)
            all_true.extend(trues)

            for true_text, pred_text in zip(trues, preds):
                if shown < NUM_EXAMPLES_TO_SHOW:
                    print("=" * 80)
                    print("GROUND TRUTH:")
                    print(true_text)
                    print()
                    print("PREDICTION:")
                    print(pred_text)
                    print()
                    shown += 1

    cer = char_error_rate(all_preds, all_true)
    print(f"Val CER over {len(all_true)} samples: {cer:.4f}")


if __name__ == "__main__":
    main()
