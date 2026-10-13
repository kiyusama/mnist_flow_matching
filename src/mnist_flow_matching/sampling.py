import torch
from tqdm import tqdm

from mnist_flow_matching import config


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
