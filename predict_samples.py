import os
os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"

import random
import torch
from torch.utils.data import DataLoader, Subset, random_split

from dataset import KaggleMathOCRDataset, ctc_collate_fn
from model import CRNN


# -------------------------
# CONFIG
# -------------------------
INDEX_CSV = "index.csv"
ROOT_DIR = "/Users/abdelrahmanbaioumi/Downloads/archive-4"
IMAGE_DIRNAME = "background_images"

BATCH_SIZE = 8
MAX_SAMPLES = 8000
SEED = 42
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


def greedy_ctc_decode(log_probs, idx2char, blank_id=0, pad_id=1):
    """
    log_probs: [T, B, C]
    returns: list of decoded strings, length B
    """
    pred_ids = log_probs.argmax(dim=-1)   # [T, B]
    pred_ids = pred_ids.permute(1, 0)     # [B, T]

    decoded_texts = []

    for seq in pred_ids:
        prev = None
        chars = []

        for idx in seq.tolist():
            # skip blanks
            if idx == blank_id:
                prev = idx
                continue

            # CTC collapse repeated predictions
            if idx == prev:
                continue

            # skip pad just in case
            if idx != pad_id:
                chars.append(idx2char[idx])

            prev = idx

        decoded_texts.append("".join(chars))

    return decoded_texts


def decode_targets(targets, target_lengths, idx2char):
    """
    targets: concatenated targets [sum(lengths)]
    target_lengths: [B]
    returns list of ground-truth strings
    """
    texts = []
    start = 0

    for length in target_lengths.tolist():
        seq = targets[start:start + length].tolist()
        text = "".join(idx2char[i] for i in seq if i >= 2)   # skip BLANK/PAD
        texts.append(text)
        start += length

    return texts


def main():
    print(f"Using device: {DEVICE}")

    # load checkpoint
    checkpoint = torch.load("best_model.pt", map_location=DEVICE)

    idx2char = checkpoint["idx2char"]
    char2idx = checkpoint["char2idx"]
    num_classes = len(idx2char)

    print(f"Loaded checkpoint from epoch {checkpoint['epoch']}")
    print(f"Best validation loss: {checkpoint['val_loss']:.4f}")
    print(f"Vocab size: {num_classes}")

    # rebuild dataset exactly like training
    ds = KaggleMathOCRDataset(
        index_csv=INDEX_CSV,
        root_dir=ROOT_DIR,
        char2id=char2idx,
        image_dirname=IMAGE_DIRNAME
    )

    # same subset as training
    if MAX_SAMPLES is not None and len(ds) > MAX_SAMPLES:
        random.seed(SEED)
        idxs = random.sample(range(len(ds)), k=MAX_SAMPLES)
        ds = Subset(ds, idxs)

    # same train/val split as training
    train_size = int(0.9 * len(ds))
    val_size = len(ds) - train_size

    train_ds, val_ds = random_split(
        ds,
        [train_size, val_size],
        generator=torch.Generator().manual_seed(SEED)
    )

    val_loader = DataLoader(
        val_ds,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
        collate_fn=ctc_collate_fn,
    )

    # load model
    model = CRNN(num_classes=num_classes).to(DEVICE)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    shown = 0

    with torch.no_grad():
        for images, targets, target_lengths in val_loader:
            images = images.to(DEVICE)

            log_probs = model(images)

            pred_texts = greedy_ctc_decode(log_probs, idx2char)
            true_texts = decode_targets(targets, target_lengths, idx2char)

            for true_text, pred_text in zip(true_texts, pred_texts):
                print("=" * 80)
                print("GROUND TRUTH:")
                print(true_text)
                print()
                print("PREDICTION:")
                print(pred_text)
                print()

                shown += 1
                if shown >= NUM_EXAMPLES_TO_SHOW:
                    return


if __name__ == "__main__":
    main()