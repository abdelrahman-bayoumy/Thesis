import os
os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"

import random
import torch
from torch.utils.data import DataLoader, Subset, random_split
from tqdm import tqdm

from dataset import KaggleMathOCRDataset, ctc_collate_fn
from vocab import build_char_vocab
from model import CRNN


# -------------------------
# CONFIG
# -------------------------
INDEX_CSV = "index.csv"
ROOT_DIR = "/Users/abdelrahmanbaioumi/Downloads/archive-4"
IMAGE_DIRNAME = "background_images"

BATCH_SIZE = 8
EPOCHS = 20
LR = 3e-4

MAX_SAMPLES = 20000
SEED = 42
MAX_STEPS_PER_EPOCH = 300   # set None to disable


# -------------------------
# DEVICE
# -------------------------
if torch.backends.mps.is_available():
    DEVICE = "mps"
elif torch.cuda.is_available():
    DEVICE = "cuda"
else:
    DEVICE = "cpu"


def main():
    # reproducibility
    random.seed(SEED)
    torch.manual_seed(SEED)

    # 1) vocab
    char2idx, idx2char = build_char_vocab(INDEX_CSV)
    num_classes = len(idx2char)
    blank_id = 0  # must match vocab.py

    print(f"Vocab size: {num_classes} (includes BLANK+PAD)")
    print(f"Device: {DEVICE}")

    # 2) dataset
    ds = KaggleMathOCRDataset(
        index_csv=INDEX_CSV,
        root_dir=ROOT_DIR,
        char2id=char2idx,
        image_dirname=IMAGE_DIRNAME
    )

    # subset for faster experiments
    if MAX_SAMPLES is not None and len(ds) > MAX_SAMPLES:
        idxs = random.sample(range(len(ds)), k=MAX_SAMPLES)
        ds = Subset(ds, idxs)

    print(f"Dataset size: {len(ds)}")

    # validation split
    train_size = int(0.9 * len(ds))
    val_size = len(ds) - train_size

    train_ds, val_ds = random_split(
        ds,
        [train_size, val_size],
        generator=torch.Generator().manual_seed(SEED)
    )

    print(f"Train samples: {len(train_ds)}")
    print(f"Validation samples: {len(val_ds)}")

    # 3) dataloaders
    pin_memory = True if DEVICE == "cuda" else False

    train_loader = DataLoader(
        train_ds,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0,
        pin_memory=pin_memory,
        collate_fn=ctc_collate_fn,
    )

    val_loader = DataLoader(
        val_ds,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
        pin_memory=pin_memory,
        collate_fn=ctc_collate_fn,
    )

    # 4) model + loss + optimizer
    model = CRNN(num_classes=num_classes).to(DEVICE)
    criterion = torch.nn.CTCLoss(blank=blank_id, zero_infinity=True)
    optim = torch.optim.AdamW(model.parameters(), lr=LR)

    # best checkpoint tracker
    best_val_loss = float("inf")

    # 5) training loop
    for epoch in range(1, EPOCHS + 1):
        # -------- TRAIN --------
        model.train()
        pbar = tqdm(train_loader, desc=f"Epoch {epoch} [train]")
        total_loss = 0.0
        steps = 0

        for step, (images, targets, target_lengths) in enumerate(pbar, start=1):
            if MAX_STEPS_PER_EPOCH is not None and step > MAX_STEPS_PER_EPOCH:
                break

            images = images.to(DEVICE)
            targets = targets.to(DEVICE)
            target_lengths = target_lengths.to(DEVICE)

            optim.zero_grad(set_to_none=True)

            log_probs = model(images)
            T, B, C = log_probs.shape

            input_lengths = torch.full(
                size=(B,),
                fill_value=T,
                dtype=torch.long,
                device=DEVICE
            )

            loss = criterion(log_probs, targets, input_lengths, target_lengths)
            loss.backward()
            optim.step()

            total_loss += loss.item()
            steps += 1
            pbar.set_postfix(
                loss=f"{loss.item():.4f}",
                avg=f"{(total_loss / steps):.4f}"
            )

        # -------- VALIDATION --------
        model.eval()
        val_loss = 0.0
        val_steps = 0

        with torch.no_grad():
            for images, targets, target_lengths in val_loader:
                images = images.to(DEVICE)
                targets = targets.to(DEVICE)
                target_lengths = target_lengths.to(DEVICE)

                log_probs = model(images)
                T, B, C = log_probs.shape

                input_lengths = torch.full(
                    size=(B,),
                    fill_value=T,
                    dtype=torch.long,
                    device=DEVICE
                )

                loss = criterion(log_probs, targets, input_lengths, target_lengths)
                val_loss += loss.item()
                val_steps += 1

        avg_train = total_loss / max(steps, 1)
        avg_val_loss = val_loss / max(val_steps, 1)

        # -------- SAVE BEST MODEL --------
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss

            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optim.state_dict(),
                    "val_loss": avg_val_loss,
                    "char2idx": char2idx,
                    "idx2char": idx2char,
                },
                "best_model.pt"
            )

            print(f"✅ Saved new best model at epoch {epoch} with val loss {avg_val_loss:.4f}")

        print(f"Epoch {epoch} | train loss: {avg_train:.4f} | val loss: {avg_val_loss:.4f}")

    # optional: save final model too
    torch.save(
        {
            "epoch": EPOCHS,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optim.state_dict(),
            "val_loss": avg_val_loss,
            "char2idx": char2idx,
            "idx2char": idx2char,
        },
        "last_model.pt"
    )

    print("✅ Training finished.")


if __name__ == "__main__":
    main()
