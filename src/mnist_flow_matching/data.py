import random

import numpy as np
import torch
from torch.utils.data import Dataset


class LatentDataset(Dataset):
    def __init__(self, root):
        self.latents = np.load(f"{root}/latents.npy", mmap_mode="r")
        self.labels = np.load(f"{root}/labels.npy")

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        # 元画像か左右反転かをランダムに選ぶ
        view = random.randrange(self.latents.shape[1])
        z = torch.tensor(self.latents[idx, view], dtype=torch.float32)
        return z, int(self.labels[idx])
