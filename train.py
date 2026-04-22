import os
os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"

import csv
import random
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from dataset import KaggleMathOCRDataset, ctc_collate_fn
from vocab import build_char_vocab_from_rows
from model import CRNN


# -------------------------
# CONFIG
# -------------------------
INDEX_CSV = "index.csv"
ROOT_DIR = "/Users/abdelrahmanbaioumi/Downloads/archive-4"
IMAGE_DIRNAME = "background_images"

BATCH_SIZE = 16
EPOCHS = 15
LR = 3e-4

MAX_SAMPLES = 5000
SEED = 42
MAX_STEPS_PER_EPOCH = 200   # ~200 steps × 15 epochs ≈ 30–45 min on MPS

# CTC requires T >= label_length. With input W=512 the CNN produces T=127.
CTC_MAX_LABEL_LEN = 127


# -------------------------
# DEVICE
# -------------------------
if torch.backends.mps.is_available():
    DEVICE = "mps"
elif torch.cuda.is_available():
    DEVICE = "cuda"
else:
    DEVICE = "cpu"

NUM_WORKERS = 0 if DEVICE == "mps" else min(4, os.cpu_count() or 1)


# -------------------------
# HELPERS
# -------------------------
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
    random.seed(SEED)
    torch.manual_seed(SEED)

    # 1) load rows, subset, split BEFORE building vocab
    with open(INDEX_CSV, newline="", encoding="utf-8") as f:
        all_rows = list(csv.DictReader(f))

    if MAX_SAMPLES is not None and len(all_rows) > MAX_SAMPLES:
        all_rows = random.sample(all_rows, k=MAX_SAMPLES)

    # filter sequences too long for CTC (T=127 after CNN)
    all_rows = [r for r in all_rows if len(r["latex"]) <= CTC_MAX_LABEL_LEN]

    random.shuffle(all_rows)
    train_size = int(0.9 * len(all_rows))
    train_rows = all_rows[:train_size]
    val_rows = all_rows[train_size:]

    # 2) vocab from all sampled rows so val chars are always covered
    char2idx, idx2char = build_char_vocab_from_rows(all_rows)
    num_classes = len(idx2char)
    blank_id = 0

    print(f"Vocab size: {num_classes} (includes BLANK+PAD)")
    print(f"Device: {DEVICE}  |  num_workers: {NUM_WORKERS}")
    print(f"Train samples: {len(train_rows)}  |  Val samples: {len(val_rows)}")

    # 3) datasets + dataloaders
    train_ds = KaggleMathOCRDataset(
        root_dir=ROOT_DIR, char2id=char2idx, rows=train_rows, image_dirname=IMAGE_DIRNAME
    )
    val_ds = KaggleMathOCRDataset(
        root_dir=ROOT_DIR, char2id=char2idx, rows=val_rows, image_dirname=IMAGE_DIRNAME
    )

    pin_memory = DEVICE == "cuda"

    train_loader = DataLoader(
        train_ds, batch_size=BATCH_SIZE, shuffle=True,
        num_workers=NUM_WORKERS, pin_memory=pin_memory,
        collate_fn=ctc_collate_fn,
    )
    val_loader = DataLoader(
        val_ds, batch_size=BATCH_SIZE, shuffle=False,
        num_workers=NUM_WORKERS, pin_memory=pin_memory,
        collate_fn=ctc_collate_fn,
    )

    # 4) model + loss + optimizer + scheduler
    model = CRNN(num_classes=num_classes).to(DEVICE)
    criterion = torch.nn.CTCLoss(blank=blank_id, zero_infinity=True)
    optim = torch.optim.AdamW(model.parameters(), lr=LR)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optim, T_max=EPOCHS)

    best_val_loss = float("inf")

    # 5) training loop
    for epoch in range(1, EPOCHS + 1):
        # -------- TRAIN --------
        model.train()
        pbar = tqdm(train_loader, desc=f"Epoch {epoch} [train]")
        total_loss, steps = 0.0, 0

        for step, (images, targets, target_lengths) in enumerate(pbar, start=1):
            if MAX_STEPS_PER_EPOCH is not None and step > MAX_STEPS_PER_EPOCH:
                break

            images = images.to(DEVICE)
            targets = targets.to(DEVICE)
            target_lengths = target_lengths.to(DEVICE)

            optim.zero_grad(set_to_none=True)
            log_probs = model(images)
            T, B, _ = log_probs.shape
            input_lengths = torch.full((B,), T, dtype=torch.long, device=DEVICE)

            loss = criterion(log_probs, targets, input_lengths, target_lengths)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optim.step()

            total_loss += loss.item()
            steps += 1
            pbar.set_postfix(loss=f"{loss.item():.4f}", avg=f"{total_loss / steps:.4f}")

        scheduler.step()

        # -------- VALIDATION --------
        model.eval()
        val_loss, val_steps = 0.0, 0
        all_preds, all_true = [], []

        with torch.no_grad():
            for images, targets, target_lengths in val_loader:
                images = images.to(DEVICE)
                targets_dev = targets.to(DEVICE)
                target_lengths_dev = target_lengths.to(DEVICE)

                log_probs = model(images)
                T, B, _ = log_probs.shape
                input_lengths = torch.full((B,), T, dtype=torch.long, device=DEVICE)

                loss = criterion(log_probs, targets_dev, input_lengths, target_lengths_dev)
                val_loss += loss.item()
                val_steps += 1

                all_preds.extend(greedy_ctc_decode(log_probs, idx2char))
                all_true.extend(decode_targets(targets, target_lengths, idx2char))

        avg_train = total_loss / max(steps, 1)
        avg_val = val_loss / max(val_steps, 1)
        cer = char_error_rate(all_preds, all_true)
        current_lr = scheduler.get_last_lr()[0]

        checkpoint = {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optim.state_dict(),
            "val_loss": avg_val,
            "char2idx": char2idx,
            "idx2char": idx2char,
            "train_rows": train_rows,
            "val_rows": val_rows,
        }

        if avg_val < best_val_loss:
            best_val_loss = avg_val
            torch.save(checkpoint, "best_model.pt")
            print(f"  Saved new best model (val loss {avg_val:.4f})")

        print(
            f"Epoch {epoch:>3} | "
            f"train loss: {avg_train:.4f} | "
            f"val loss: {avg_val:.4f} | "
            f"CER: {cer:.4f} | "
            f"LR: {current_lr:.2e}"
        )

    torch.save(checkpoint, "last_model.pt")
    print("Training finished.")


if __name__ == "__main__":
    main()
