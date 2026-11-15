from pathlib import Path
import random
import torch
from torch.utils.data import Dataset
from torchvision.io import read_image


class VimeoTriplet(Dataset):
    def __init__(self, root, split="train", crop=256, limit=None):
        self.root = Path(root)
        name = "tri_trainlist.txt" if split == "train" else "tri_testlist.txt"
        items = (self.root / name).read_text().split()
        if limit:
            items = random.Random(0).sample(items, limit)
        self.items = items
        self.train = split == "train"
        self.crop = crop

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        d = self.root / "sequences" / self.items[i]
        x = torch.stack(
            [read_image(str(d / f"im{k}.png")).float() / 255 for k in (1, 2, 3)]
        )
        if self.train:
            H, W = x.shape[-2:]
            top = random.randint(0, H - self.crop)
            left = random.randint(0, W - self.crop)
            x = x[..., top:top + self.crop, left:left + self.crop]
            if random.random() < 0.5:
                x = x.flip(-1)
            if random.random() < 0.5:
                x = x.flip(0)
        return x[0], x[1], x[2]
