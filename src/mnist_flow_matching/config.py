from pathlib import Path

import torch

DATASET = "ILSVRC/imagenet-1k"
LATENTS_DIR = Path("data/latents/imagenet/train")
NUM_LABELS = 1000
NULL_LABEL_ID = NUM_LABELS  # CFG用の条件なしラベル

PIXEL_SIZE = 256
VAE_DOWNSAMPLE = 8  # VAEの圧縮率
LATENT_SIZE = PIXEL_SIZE // VAE_DOWNSAMPLE
LATENT_CHANNELS = 32

PATCH_SIZE = 2
HIDDEN_SIZE = 768
DEPTH = 12
NUM_HEADS = 12

BATCH_SIZE = 96
EPOCHS = 100
LR = 1e-4
WEIGHT_DECAY = 1e-4
CFG_DROP_PROB = 0.1
EMA_DECAY = 0.9999
SAVE_EVERY = 10  # 何エポックごとにサンプル生成と保存をするか

NUM_STEPS = 50
CFG_SCALE = 2.0
NUM_SAMPLES = 25
SAMPLE_NROW = 5

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
