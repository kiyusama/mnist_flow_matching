from pathlib import Path

import torch
from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn
from torchvision.utils import save_image

from mnist_flow_matching.main import CHANNELS, DEVICE, EMA_DECAY, IMAGE_SIZE, NUM_LABELS, PATCH_SIZE, generate_images
from mnist_flow_matching.model import DiT
from mnist_flow_matching.vae import VAECodec

CKPT = None  # runs/xxx/checkpoints/last.pt


def infer():

    output_dir = Path("samples")
    output_dir.mkdir(parents=True, exist_ok=True)

    codec = VAECodec().to(DEVICE)

    model = DiT(
        img_size=IMAGE_SIZE,
        patch_size=PATCH_SIZE,
        in_channels=CHANNELS,
        out_channels=CHANNELS,
        hidden_size=768,
        depth=12,
        num_heads=12,
        num_labels=NUM_LABELS + 1,
    ).to(DEVICE)
    ema_model = AveragedModel(model, multi_avg_fn=get_ema_multi_avg_fn(EMA_DECAY))

    ckpt = torch.load(CKPT, map_location=DEVICE, weights_only=True)
    ema_model.load_state_dict(ckpt["ema"])

    sample_labels = torch.randint(NUM_LABELS, (25,), device=DEVICE)
    imgs = codec.decode(generate_images(ema_model, 25, sample_labels)).cpu()
    # 画像を1枚にまとめて保存
    save_image(
        imgs,
        output_dir / "img_sample.png",
        nrow=5,
        normalize=True,
        value_range=(-1, 1),
    )


if __name__ == "__main__":
    infer()
