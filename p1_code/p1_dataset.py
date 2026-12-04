import os
import pandas as pd
import random
from collections import defaultdict
from PIL import Image
import torch
from torch.utils.data import Dataset
from torchvision.transforms import transforms

SEED = 42
random.seed(SEED)
torch.manual_seed(SEED)

class DigitsDataset(Dataset):
    def __init__(self, mnistm_path, svhn_path, mnistm_csv, svhn_csv, transform=None):
        self.transform = transform
        self.data = []

        # --- Load CSVs ---
        mnistm_df = pd.read_csv(mnistm_csv)
        svhn_df = pd.read_csv(svhn_csv)

        # --- Add MNIST-M data (domain 0) ---
        for _, r in mnistm_df.iterrows():
            lab = int(r['label'])
            img_path = os.path.join(mnistm_path, r['image_name'])
            self.data.append((img_path, lab, 0))  # domain=0

        # --- Add SVHN data (domain 1) ---
        for _, r in svhn_df.iterrows():
            lab = int(r['label'])
            img_path = os.path.join(svhn_path, r['image_name'])
            self.data.append((img_path, lab, 1))  # domain=1

        # --- Group by label ---
        grouped = {}
        for path, label, domain in self.data:
            grouped.setdefault(label, []).append((path, domain))

        # --- Desired counts per label ---
        target_counts = {1: 5010}
        default_count = 5010

        # --- Resample to balance classes ---
        balanced_data = []
        for label, entries in grouped.items():
            count = target_counts.get(label, default_count)
            if len(entries) >= count:
                sampled_entries = random.sample(entries, count)
            else:
                # Oversample if not enough
                sampled_entries = entries * (count // len(entries)) + random.sample(entries, count % len(entries))
            for path, domain in sampled_entries:
                balanced_data.append((path, label, domain))

        self.data = balanced_data

        # --- Print dataset composition ---
        print("Final dataset composition:")
        for label in sorted(grouped.keys()):
            count = sum(1 for _, lab, _ in self.data if lab == label)
            print(f"Digit {label}: {count} images")
        print(f"Total images in dataset: {len(self.data)}")

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        path, label, domain = self.data[idx]
        img = Image.open(path).convert('RGB')
        if self.transform:
            img = self.transform(img)
        return img, label, domain   # <--- now returns domain too



# ========================
# Transform for 28x28 RGB images
# ========================
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize([0.5]*3, [0.5]*3)  # [-1,1] normalization
])
