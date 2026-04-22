# dataset.py
import os, csv
from PIL import Image
from torch.utils.data import Dataset
import torch
import torchvision.transforms as T

class KaggleMathOCRDataset(Dataset):
    def __init__(self, root_dir, char2id, index_csv=None, rows=None, image_dirname="background_images", transform=None):
        if rows is None and index_csv is None:
            raise ValueError("Either rows or index_csv must be provided")
        self.root_dir = root_dir
        self.image_dirname = image_dirname
        self.char2id = char2id

        if rows is not None:
            self.rows = rows
        else:
            with open(index_csv, newline="", encoding="utf-8") as f:
                self.rows = list(csv.DictReader(f))

        self.transform = transform or T.Compose([
            T.Grayscale(num_output_channels=1),
            T.Resize((128, 512)),
            T.ToTensor(),
            T.Normalize(mean=[0.5], std=[0.5]),  # [0,1] -> [-1,1]
        ])

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx):
        row = self.rows[idx]
        batch = row["batch"]
        filename = row["filename"]
        latex = row["latex"]

        img_path = os.path.join(self.root_dir, batch, self.image_dirname, filename)
        if not os.path.exists(img_path):
            raise FileNotFoundError(img_path)

        img = Image.open(img_path).convert("L")
        img = self.transform(img)  # [1, 128, 512]

        # encode label
        target = torch.tensor([self.char2id[ch] for ch in latex], dtype=torch.long)
        return img, target

def ctc_collate_fn(batch):
    """
    batch: list of (img, target_seq)
    Returns:
      images: [B, 1, H, W]
      targets_concat: [sum(target_lengths)]
      target_lengths: [B]
    """
    images, targets = zip(*batch)
    images = torch.stack(images, dim=0)

    target_lengths = torch.tensor([t.numel() for t in targets], dtype=torch.long)
    targets_concat = torch.cat(targets, dim=0)

    return images, targets_concat, target_lengths