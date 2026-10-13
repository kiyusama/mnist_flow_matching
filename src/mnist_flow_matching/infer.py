from pathlib import Path

import torch
from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn
from torchvision.utils import save_image

from mnist_flow_matching import config
from mnist_flow_matching.model import DiT
from mnist_flow_matching.sampling import generate_images
from mnist_flow_matching.vae import VAECodec

CKPT = None  # runs/xxx/checkpoints/last.pt


def infer():

    output_dir = Path("samples")
    output_dir.mkdir(parents=True, exist_ok=True)

    codec = VAECodec().to(config.DEVICE)

    model = DiT(
        img_size=config.LATENT_SIZE,
        patch_size=config.PATCH_SIZE,
        in_channels=config.LATENT_CHANNELS,
        out_channels=config.LATENT_CHANNELS,
        hidden_size=config.HIDDEN_SIZE,
        depth=config.DEPTH,
        num_heads=config.NUM_HEADS,
        num_labels=config.NUM_LABELS + 1,
    ).to(config.DEVICE)
    ema_model = AveragedModel(model, multi_avg_fn=get_ema_multi_avg_fn(config.EMA_DECAY))

    ckpt = torch.load(CKPT, map_location=config.DEVICE, weights_only=True)
    ema_model.load_state_dict(ckpt["ema"])

    sample_labels = torch.randint(config.NUM_LABELS, (config.NUM_SAMPLES,), device=config.DEVICE)
    imgs = codec.decode(generate_images(ema_model, config.NUM_SAMPLES, sample_labels)).cpu()
    # 画像を1枚にまとめて保存
    save_image(
        imgs,
        output_dir / "img_sample.png",
        nrow=config.SAMPLE_NROW,
        normalize=True,
        value_range=(-1, 1),
    )


if __name__ == "__main__":
    infer()
