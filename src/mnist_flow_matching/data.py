import random
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset


# npyの保存先path
def latent_path(root, idx):
    return root / "latents" / f"{idx // 1000:04d}" / f"{idx:07d}.npy"


class LatentDataset(Dataset):
    def __init__(self, root):
        self.root = Path(root)
        self.labels = np.load(self.root / "labels.npy")

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        latents = np.load(latent_path(self.root, idx))
        # 元画像か左右反転かをランダムに選ぶ
        view = random.randrange(latents.shape[0])
        z = torch.from_numpy(latents[view]).float()
        return z, int(self.labels[idx])
