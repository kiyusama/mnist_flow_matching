from datetime import datetime
from pathlib import Path

import torch
from torch import nn
from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from torchvision.utils import save_image
from tqdm import tqdm

from mnist_flow_matching import config
from mnist_flow_matching.data import LatentDataset
from mnist_flow_matching.model import DiT
from mnist_flow_matching.vae import VAECodec

# 再開する場合は Path("runs/xxx/checkpoints/last.pt")
RESUME = None


@torch.no_grad()
def generate_images(model, num_images, labels):
    model.eval()  # 推論モードへ
    # 完全にランダムなノイズからスタート
    x = torch.randn((num_images, config.LATENT_CHANNELS, config.LATENT_SIZE, config.LATENT_SIZE), device=config.DEVICE)

    # 条件なしラベルも用意
    null_labels = torch.full_like(labels, config.NULL_LABEL_ID)

    dt = 1 / config.NUM_STEPS
    for i in tqdm(range(config.NUM_STEPS), desc="Sampling"):
        # 現在のtはなにか
        t = torch.full((num_images,), i * dt, device=config.DEVICE, dtype=torch.float32)

        # 条件あり用となし用をまとめる
        x_double = torch.cat([x, x], dim=0)
        t_double = torch.cat([t, t], dim=0)
        labels_double = torch.cat([labels, null_labels], dim=0)

        # 予測ベクトル
        with torch.amp.autocast(config.DEVICE, dtype=torch.bfloat16):
            predicted_vector_double = model(x_double, t_double, labels_double)

        # 条件付きと条件なしの結果を分割
        v_cond, v_uncond = predicted_vector_double.float().chunk(2, dim=0)

        # CFG込のベクトルを計算
        vector = v_uncond + config.CFG_SCALE * (v_cond - v_uncond)
        x = x + vector * dt

    model.train()
    return x


def train():

    # 結果保存用のdir名に日時を使用
    # 再開時は元のdirを使う
    run_name = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = RESUME.parent.parent if RESUME else Path("runs") / run_name

    checkpoint_dir = run_dir / "checkpoints"
    output_dir = run_dir / "outputs"
    log_dir = run_dir / "logs"

    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)

    # 事前にVAEで変換した潜在を読む
    dataset = LatentDataset(config.LATENTS_DIR)
    dataloader = DataLoader(
        dataset,
        batch_size=config.BATCH_SIZE,
        shuffle=True,
        num_workers=8,
        pin_memory=True,
        persistent_workers=True,
        drop_last=True,
    )

    model = DiT(
        img_size=config.LATENT_SIZE,
        patch_size=config.PATCH_SIZE,
        in_channels=config.LATENT_CHANNELS,
        out_channels=config.LATENT_CHANNELS,
        hidden_size=config.HIDDEN_SIZE,
        depth=config.DEPTH,
        num_heads=config.NUM_HEADS,
        num_labels=config.NUM_LABELS + 1,  # CFG用に+1
    ).to(config.DEVICE)

    # EMAモデル
    ema_model = AveragedModel(model, multi_avg_fn=get_ema_multi_avg_fn(config.EMA_DECAY))

    # 生成した潜在を画像に戻す用
    codec = VAECodec().to(config.DEVICE)

    optimizer = torch.optim.AdamW(model.parameters(), lr=config.LR, weight_decay=config.WEIGHT_DECAY)
    criterion = nn.MSELoss()

    start_epoch = 0
    if RESUME:
        ckpt = torch.load(RESUME, map_location=config.DEVICE, weights_only=True)
        model.load_state_dict(ckpt["model"])
        ema_model.load_state_dict(ckpt["ema"])
        optimizer.load_state_dict(ckpt["optimizer"])
        start_epoch = ckpt["epoch"]

    model.compile()
    ema_model.compile()

    # tensorboardの初期化
    writer = SummaryWriter(log_dir=log_dir, purge_step=start_epoch + 1)

    # ========================
    # 学習ループ
    # ========================

    for epoch in range(start_epoch, config.EPOCHS):
        model.train()
        epoch_loss = 0
        pbar = tqdm(dataloader, desc=f"Epoch {epoch + 1}/{config.EPOCHS}")

        for images, labels in pbar:
            # t=1の画像
            x_1 = images.to(config.DEVICE)
            labels = labels.to(config.DEVICE)

            # nullラベルを混入させる
            drop_mask = torch.rand(labels.shape[0], device=config.DEVICE) < config.CFG_DROP_PROB
            labels = labels.masked_fill(drop_mask, config.NULL_LABEL_ID)

            # t=0の画像(ノイズ)
            x_0 = torch.randn_like(x_1)

            # 目標ベクトル
            target_vector = x_1 - x_0

            # 各バッチにランダムなtを設定。範囲は[0,1]
            t = torch.rand((x_1.size(0),), device=config.DEVICE)
            # 重点サンプリングで0.5前後を中心に学習するようにする
            # z = torch.randn((x_1.size(0),), device=config.DEVICE)
            # t = torch.sigmoid(z)

            # x_t計算用に変形したものも用意
            t_expand = t.view(-1, 1, 1, 1)

            # 時点tでの画像
            x_t = t_expand * x_1 + (1 - t_expand) * x_0

            # AMP (cuda限定)
            with torch.amp.autocast(config.DEVICE, dtype=torch.bfloat16):
                # ベクトルを予測
                predicted_vector = model(x_t, t, labels)
                # 損失計算
                loss = criterion(predicted_vector, target_vector)

            optimizer.zero_grad()
            loss.backward()
            # 勾配のクリッピング
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            # EMAも更新
            ema_model.update_parameters(model)

            epoch_loss += loss.item()
            pbar.set_postfix({"loss": f"{loss.item():.4f}"})

        # 1エポックの平均LossをTensorBoardに記録
        avg_epoch_loss = epoch_loss / len(dataloader)
        writer.add_scalar("Loss/train", avg_epoch_loss, epoch + 1)

        if (epoch + 1) % config.SAVE_EVERY == 0:
            sample_labels = torch.arange(config.NUM_SAMPLES, device=config.DEVICE) % config.NUM_LABELS
            # 生成にはEMAモデルを使用
            # 潜在を画像にデコード
            imgs = codec.decode(generate_images(ema_model, config.NUM_SAMPLES, sample_labels)).cpu()
            # 画像を1枚にまとめて保存
            save_image(
                imgs,
                output_dir / f"img_{epoch + 1}.png",
                nrow=config.SAMPLE_NROW,
                normalize=True,
                value_range=(-1, 1),
            )

            # チェックポイント保存
            torch.save(
                {
                    "epoch": epoch + 1,
                    "model": model.state_dict(),
                    "ema": ema_model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                },
                checkpoint_dir / "last.pt",
            )


if __name__ == "__main__":
    train()
