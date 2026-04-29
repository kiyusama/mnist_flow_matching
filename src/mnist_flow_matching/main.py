import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from torchvision import datasets, transforms
from torchvision.utils import save_image
import os
from tqdm import tqdm
from mnist_flow_matching.model import DiT

# ハイパーパラメータ
BATCH_SIZE = 128
EPOCHS = 500
NUM_STEPS = 50
LR = 1e-4
IMAGE_SIZE = 32
CHANNELS = 3
PATCH_SIZE = 2
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


os.makedirs("./checkpoints", exist_ok=True)
os.makedirs("./outputs", exist_ok=True)


def generate_images(model, num_images, labels):
    with torch.no_grad():
        model.eval()  # 推論モードへ
        # 完全にランダムなノイズからスタート
        x = torch.randn((num_images, CHANNELS, IMAGE_SIZE, IMAGE_SIZE)).to(DEVICE)

        dt = 1 / NUM_STEPS
        for i in tqdm(range(NUM_STEPS), desc="Sampling", total=NUM_STEPS):
            # 現在のtはなにか
            t = torch.full((num_images,), i * dt, device=DEVICE, dtype=torch.float32)

            # 予測ベクトル
            predicted_vector = model(x, t, labels)

            # x_{t-1} を計算
            x = x + predicted_vector * dt

        # [-1,1]から[0,1]へ戻す
        x = (x.clamp(-1, 1) + 1) / 2
        return x.cpu()


def train():
    # tensorboardの初期化
    writer = SummaryWriter(log_dir="./logs")

    # [-1,1]に正規化
    transform = transforms.Compose(
        [
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
        ]
    )

    dataset = datasets.CIFAR10(root="./data", train=True, download=True, transform=transform)
    dataloader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True, drop_last=True)

    model = DiT(
        img_size=IMAGE_SIZE,
        patch_size=PATCH_SIZE,
        in_channels=CHANNELS,
        out_channels=CHANNELS,
        hidden_size=384,
        depth=12,
        num_heads=6,
        num_labels=10,
    ).to(DEVICE)
    model = torch.compile(model)

    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
    criterion = nn.MSELoss()

    # 学習ループ
    for epoch in range(EPOCHS):
        model.train()
        epoch_loss = 0
        pbar = tqdm(dataloader, desc=f"Epoch {epoch + 1}/{EPOCHS}")

        for images, labels in pbar:
            # t=1の画像
            x_1 = images.to(DEVICE)
            labels = labels.to(DEVICE)

            # t=0の画像(ノイズ)
            x_0 = torch.randn_like(x_1)

            # 目標ベクトル
            target_vector = x_1 - x_0

            # 各バッチにランダムなtを設定。範囲は[0,1]
            t = torch.rand((BATCH_SIZE,), device=DEVICE)
            # x_t計算用に変形したものも用意
            t_expand = t.view(-1, 1, 1, 1)

            # 時点tでの画像
            x_t = t_expand * x_1 + (1 - t_expand) * x_0

            # AMP (cuda限定)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                # ベクトルを予測
                predicted_vector = model(x_t, t, labels)
                # 損失計算
                loss = criterion(predicted_vector, target_vector)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            epoch_loss += loss.item()
            pbar.set_postfix({"loss": f"{loss.item():.4f}"})

        # 1エポックの平均LossをTensorBoardに記録
        avg_epoch_loss = epoch_loss / len(dataloader)
        writer.add_scalar("Loss/train", avg_epoch_loss, epoch + 1)

        if (epoch + 1) % 10 == 0:
            sample_labels = torch.tensor([i % 10 for i in range(16)], device=DEVICE)
            imgs = generate_images(model, 16, sample_labels)
            # 画像を1枚にまとめて保存
            save_image(
                imgs,
                f"./outputs/img_{epoch + 1}.png",
                nrow=4,
                normalize=True,
            )

            # 重みの保存
            torch.save(model.state_dict(), f"./checkpoints/model_{epoch + 1}.pth")


if __name__ == "__main__":
    train()
