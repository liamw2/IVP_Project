from pathlib import Path
import random
import torch
from torch.utils.data import Dataset
from torchvision.io import read_image

SPLIT_DIR = Path(__file__).parent / "splits"


def make_splits(root, n_val=500, seed=0):
    """Hold out n_val triplets from the official train list as a validation set."""
    items = (Path(root) / "tri_trainlist.txt").read_text().split()
    val = sorted(random.Random(seed).sample(items, n_val))
    val_set = set(val)
    train = [s for s in items if s not in val_set]
    SPLIT_DIR.mkdir(exist_ok=True)
    (SPLIT_DIR / "train.txt").write_text("\n".join(train) + "\n")
    (SPLIT_DIR / "val.txt").write_text("\n".join(val) + "\n")
    return len(train), len(val)


class VimeoTriplet(Dataset):
    """Returns (frame0, frame_mid, frame1), each a 3xHxW tensor in [0, 1].

    split: "train" or "val" read from splits/, "test" reads the official test list.
    Augmentation is applied only to "train".
    """

    def __init__(self, root, split="train", crop=256, limit=None):
        self.root = Path(root)
        if split == "test":
            list_path = self.root / "tri_testlist.txt"
        else:
            list_path = SPLIT_DIR / f"{split}.txt"
        items = list_path.read_text().split()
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