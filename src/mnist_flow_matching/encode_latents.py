import numpy as np
import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from tqdm import tqdm

from mnist_flow_matching.vae import VAECodec

SRC = "data/imagenette2/train"
DST = "data/latents/imagenette2/train"
IMAGE_SIZE = 256
BATCH_SIZE = 32
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def encode():
    # 短辺を揃えて中央を切り出し、[-1,1] に正規化
    transform = transforms.Compose(
        [
            transforms.Resize(IMAGE_SIZE),
            transforms.CenterCrop(IMAGE_SIZE),
            transforms.ToTensor(),
            transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
        ]
    )
    dataset = datasets.ImageFolder(SRC, transform=transform)
    dataloader = DataLoader(dataset, batch_size=BATCH_SIZE, num_workers=8, pin_memory=True)
    codec = VAECodec().to(DEVICE)

    # 出力ファイルを先に確保
    latent_size = IMAGE_SIZE // 8
    latents = np.lib.format.open_memmap(
        f"{DST}/latents.npy", mode="w+", dtype=np.float16, shape=(len(dataset), 2, 32, latent_size, latent_size)
    )
    labels = []
    pos = 0
    for batch_images, batch_labels in tqdm(dataloader, desc="Encoding"):
        batch_images = batch_images.to(DEVICE)
        # 元画像と左右反転の両方を保存
        z = torch.stack([codec.encode(batch_images), codec.encode(batch_images.flip(-1))], dim=1)
        # pos番目からバッチ分だけディスクに書き込む
        latents[pos : pos + len(z)] = z.cpu().numpy()
        pos += len(z)
        labels.append(batch_labels)

    latents.flush()
    np.save(f"{DST}/labels.npy", torch.cat(batch_labels).numpy())


if __name__ == "__main__":
    encode()
