import numpy as np
import torch
from datasets import load_dataset
from torch.utils.data import DataLoader
from torchvision import transforms
from tqdm import tqdm

from mnist_flow_matching import config
from mnist_flow_matching.data import latent_path
from mnist_flow_matching.vae import VAECodec

# 短辺を揃えて中央を切り出し、[-1,1] に正規化
transform = transforms.Compose(
    [
        transforms.Resize(config.PIXEL_SIZE),
        transforms.CenterCrop(config.PIXEL_SIZE),
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
    ]
)


def preprocess(batch):
    batch["image"] = [transform(img.convert("RGB")) for img in batch["image"]]
    return batch


def encode():
    dataset = load_dataset(config.DATASET, split="train")
    dataset.set_transform(preprocess)
    dataloader = DataLoader(dataset, batch_size=config.BATCH_SIZE, num_workers=8, pin_memory=True)
    codec = VAECodec().to(config.DEVICE)

    labels = []
    pos = 0
    for batch in tqdm(dataloader, desc="Encoding"):
        images = batch["image"].to(config.DEVICE)
        # 元画像と左右反転の両方を保存
        z = torch.stack([codec.encode(images), codec.encode(images.flip(-1))], dim=1)
        z = z.to(torch.float16).cpu().numpy()
        for sample in z:
            path = latent_path(config.LATENTS_DIR, pos)
            path.parent.mkdir(parents=True, exist_ok=True)
            np.save(path, sample)
            pos += 1
        labels.append(batch["label"])

    np.save(config.LATENTS_DIR / "labels.npy", torch.cat(labels).numpy())


if __name__ == "__main__":
    encode()
