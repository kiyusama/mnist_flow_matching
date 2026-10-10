from datetime import datetime
from pathlib import Path

import torch
from torch import nn
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR
from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from torchvision import datasets, transforms
from torchvision.utils import save_image
from tqdm import tqdm

from mnist_flow_matching.model import DiT

# ハイパーパラメータ
BATCH_SIZE = 128
EPOCHS = 2000
NUM_STEPS = 50
LR = 3e-4
IMAGE_SIZE = 32
CHANNELS = 3
PATCH_SIZE = 2
NUM_LABELS = 10
NULL_LABEL_ID = NUM_LABELS
CFG_DROP_PROB = 0.1
CFG_SCALE = 2.0
EMA_DECAY = 0.9999
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def generate_images(model, num_images, labels):
    with torch.no_grad():
        model.eval()  # 推論モードへ
        # 完全にランダムなノイズからスタート
        x = torch.randn((num_images, CHANNELS, IMAGE_SIZE, IMAGE_SIZE)).to(DEVICE)

        # 条件なしラベルも用意
        null_labels = torch.full_like(labels, NULL_LABEL_ID)

        dt = 1 / NUM_STEPS
        for i in tqdm(range(NUM_STEPS), desc="Sampling"):
            # 現在のtはなにか
            t = torch.full((num_images,), i * dt, device=DEVICE, dtype=torch.float32)

            # 条件あり用となし用をまとめる
            x_double = torch.cat([x, x], dim=0)
            t_double = torch.cat([t, t], dim=0)
            labels_double = torch.cat([labels, null_labels], dim=0)

            # 予測ベクトル
            predicted_vector_double = model(x_double, t_double, labels_double)

            # 条件付きと条件なしの結果を分割
            v_cond, v_uncond = predicted_vector_double.chunk(2, dim=0)

            # CFG込のベクトルを計算
            vector = v_uncond + CFG_SCALE * (v_cond - v_uncond)
            x = x + vector * dt

        # [-1,1]から[0,1]へ戻す
        x = (x.clamp(-1, 1) + 1) / 2

        model.train()
        return x.cpu()


def train():

    # 結果保存用のdir名に日時を使用
    run_name = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = Path("runs") / run_name

    checkpoint_dir = run_dir / "checkpoints"
    output_dir = run_dir / "outputs"
    log_dir = run_dir / "logs"

    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)

    # tensorboardの初期化
    writer = SummaryWriter(log_dir=log_dir)

    # [-1,1]に正規化
    transform = transforms.Compose(
        [
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
        ]
    )

    dataset = datasets.CIFAR10(root="./data", train=True, download=True, transform=transform)
    dataloader = DataLoader(
        dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=4, pin_memory=True, persistent_workers=True
    )

    model = DiT(
        img_size=IMAGE_SIZE,
        patch_size=PATCH_SIZE,
        in_channels=CHANNELS,
        out_channels=CHANNELS,
        hidden_size=384,
        depth=12,
        num_heads=6,
        num_labels=NUM_LABELS + 1,  # CFG用に+1
    ).to(DEVICE)

    # EMAモデル
    ema_model = AveragedModel(model, multi_avg_fn=get_ema_multi_avg_fn(EMA_DECAY))

    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
    criterion = nn.MSELoss()

    # ========================
    # 学習率スケジューラ
    # ========================

    total_steps = EPOCHS * len(dataloader)
    warmup_steps = int(total_steps * 0.05)

    # ウォームアップ
    warmup_scheduler = LinearLR(
        optimizer,
        start_factor=0.01,
        end_factor=1.0,
        total_iters=warmup_steps,
    )
    # コサイン減衰
    cosine_scheduler = CosineAnnealingLR(
        optimizer,
        T_max=(total_steps - warmup_steps),
        eta_min=1e-6,
    )
    # 2つのスケジューラを結合
    scheduler = SequentialLR(
        optimizer,
        schedulers=[warmup_scheduler, cosine_scheduler],
        milestones=[warmup_steps],
    )

    # ========================
    # 学習ループ
    # ========================

    for epoch in range(EPOCHS):
        model.train()
        epoch_loss = 0
        pbar = tqdm(dataloader, desc=f"Epoch {epoch + 1}/{EPOCHS}")

        for images, labels in pbar:
            # t=1の画像
            x_1 = images.to(DEVICE)
            labels = labels.to(DEVICE)

            # nullラベルを混入させる
            drop_mask = torch.rand(labels.shape[0], device=DEVICE) < CFG_DROP_PROB
            labels = torch.where(drop_mask, torch.full_like(labels, NULL_LABEL_ID), labels)

            # t=0の画像(ノイズ)
            x_0 = torch.randn_like(x_1)

            # 目標ベクトル
            target_vector = x_1 - x_0

            # 各バッチにランダムなtを設定。範囲は[0,1]
            t = torch.rand((x_1.size(0),), device=DEVICE)
            # 重点サンプリングで0.5前後を中心に学習するようにする
            # z = torch.randn((x_1.size(0),), device=DEVICE)
            # t = torch.sigmoid(z)

            # x_t計算用に変形したものも用意
            t_expand = t.view(-1, 1, 1, 1)

            # 時点tでの画像
            x_t = t_expand * x_1 + (1 - t_expand) * x_0

            # AMP (cuda限定)
            with torch.amp.autocast(DEVICE, dtype=torch.bfloat16):
                # ベクトルを予測
                predicted_vector = model(x_t, t, labels)
                # 損失計算
                loss = criterion(predicted_vector, target_vector)

            optimizer.zero_grad()
            loss.backward()
            # 勾配のクリッピング
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            # 学習率の減衰
            scheduler.step()
            # EMAも更新
            ema_model.update_parameters(model)

            epoch_loss += loss.item()
            pbar.set_postfix({"loss": f"{loss.item():.4f}"})

        # 1エポックの平均LossをTensorBoardに記録
        avg_epoch_loss = epoch_loss / len(dataloader)
        writer.add_scalar("Loss/train", avg_epoch_loss, epoch + 1)

        if (epoch + 1) % 10 == 0:
            sample_labels = torch.arange(25, device=DEVICE) % NUM_LABELS
            # 生成にはEMAモデルを使用
            imgs = generate_images(ema_model, 25, sample_labels)
            # 画像を1枚にまとめて保存
            save_image(
                imgs,
                output_dir / f"img_{epoch + 1}.png",
                nrow=5,
            )

            # 重みの保存
            torch.save(model.state_dict(), checkpoint_dir / f"model_{epoch + 1}.pth")
            torch.save(ema_model.module.state_dict(), checkpoint_dir / f"model_{epoch + 1}_ema.pth")


if __name__ == "__main__":
    train()
