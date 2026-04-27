import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from torchvision import datasets, transforms
from torchvision.utils import save_image
import os
from tqdm import tqdm
from mnist_flow_matching.model import UNet

# ハイパーパラメータ
BATCH_SIZE = 128
EPOCHS = 100
T = 1000
LR = 2e-4
BETA_START = 1e-4
BETA_END = 0.02
IMAGE_SIZE = 28
CHANNELS = 1
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

os.makedirs("./checkpoints", exist_ok=True)
os.makedirs("./outputs", exist_ok=True)

# ノイズのスケジュール
# ノイズを線形に増やしていく。ほかの増加手法でもok
beta = torch.linspace(BETA_START, BETA_END, T).to(DEVICE)
alpha = 1.0 - beta
# alphaの累積。元画像の要素がどのくらい残っているかを示す
alpha_hat = torch.cumprod(alpha, dim=0)


def add_noise(x_0, t, noise=None):
    if noise is None:
        noise = torch.randn_like(x_0)

    alpha_hat_t = alpha_hat[t].view(-1, 1, 1, 1)
    return torch.sqrt(alpha_hat_t) * x_0 + torch.sqrt(1 - alpha_hat_t) * noise


def generate_images(model, num_images, labels):
    with torch.no_grad():
        model.eval()  # 推論モードへ
        # 完全にランダムなノイズからスタート
        x = torch.randn((num_images, CHANNELS, IMAGE_SIZE, IMAGE_SIZE)).to(DEVICE)

        # 逆順にループ
        # 濃いノイズから減らしていくため
        for i in tqdm(reversed(range(T)), desc="Sampling", total=T):
            # 現在のtはなにか
            t = torch.full((num_images,), i, device=DEVICE, dtype=torch.long)

            # 予測ノイズ
            predicted_noise = model(x, t, labels)

            alpha_t = alpha[i]
            alpha_hat_t = alpha_hat[i]
            beta_t = beta[i]

            if i > 0:
                noise = torch.randn_like(x)
            else:
                noise = torch.zeros_like(x)  # 最後のステップではノイズを足さない

            # x_{t-1} を計算
            # これはあくまでx_{t-1}が存在するであろう平均値
            x = (1 / torch.sqrt(alpha_t)) * (x - ((1 - alpha_t) / torch.sqrt(1 - alpha_hat_t)) * predicted_noise)
            # そこに分散(ガウスノイズ)を加える
            x += torch.sqrt(beta_t) * noise

        # [-1,1]から[0,1]へ戻す
        x = (x.clamp(-1, 1) + 1) / 2
        return x.cpu()


def train():
    # tensorboardの初期化
    writer = SummaryWriter(log_dir="./logs")

    # [-1,1]に正規化
    transform = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize((0.5,), (0.5,)),
        ]
    )

    dataset = datasets.MNIST(root="./data", train=True, download=True, transform=transform)
    dataloader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True, drop_last=True)

    model = UNet(in_channels=CHANNELS, out_channels=CHANNELS).to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    criterion = nn.MSELoss()

    # 学習ループ
    for epoch in range(EPOCHS):
        model.train()
        epoch_loss = 0
        pbar = tqdm(dataloader, desc=f"Epoch {epoch + 1}/{EPOCHS}")

        for images, labels in pbar:
            images = images.to(DEVICE)
            labels = labels.to(DEVICE)

            # 各バッチにランダムなtを設定
            t = torch.randint(0, T, (BATCH_SIZE,), device=DEVICE).long()

            # ノイズを生成
            noise = torch.randn_like(images).to(DEVICE)
            noisy_images = add_noise(images, t, noise)

            # ノイズを予測
            predicted_noise = model(noisy_images, t, labels)

            # 損失計算と更新
            loss = criterion(predicted_noise, noise)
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
