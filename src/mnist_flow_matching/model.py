import torch
import torch.nn as nn
import torch.nn.functional as F
import math


# tを多次元のベクトルに変形
# 時間の大小を理解させるためにSinusoidal
class SinusoidalPositionEmbeddings(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, time):
        device = time.device
        half_dim = self.dim // 2
        embeddings = math.log(10000) / (half_dim - 1)
        embeddings = torch.exp(torch.arange(half_dim, device=device) * -embeddings)
        embeddings = time.unsqueeze(1) * embeddings.unsqueeze(0)
        embeddings = torch.cat((embeddings.sin(), embeddings.cos()), dim=-1)
        return embeddings


class ResNetBlock(nn.Module):
    def __init__(self, in_channels, out_channels, cond_emb_dim):
        super().__init__()

        # 時間+ラベル埋め込みを整形するブロック
        self.cond_mlp = nn.Sequential(
            nn.SiLU(),
            nn.Linear(cond_emb_dim, out_channels),
        )

        # 1つ目の畳み込みブロック
        self.block1 = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
            nn.GroupNorm(8, out_channels),
            nn.SiLU(),
        )

        # 2つ目の畳み込みブロック
        self.block2 = nn.Sequential(
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
            nn.GroupNorm(8, out_channels),
            nn.SiLU(),
        )

        # 入力と出力のチャネル数が異なる場合の調整用
        self.res_conv = (
            nn.Conv2d(in_channels, out_channels, kernel_size=1) if in_channels != out_channels else nn.Identity()
        )

    def forward(self, x, cond_emb):
        cond_emb = self.cond_mlp(cond_emb).unsqueeze(-1).unsqueeze(-1)
        h = self.block1(x)

        # 時間情報を足し合わせる
        h = h + cond_emb

        h = self.block2(h)
        return h + self.res_conv(x)  # 残差接続


class SelfAttentionBlock(nn.Module):
    def __init__(self, channels):
        super().__init__()
        # 事前正規化
        self.norm = nn.GroupNorm(8, channels)

        # Query, Key, Valueを1つのConvでまとめて計算
        self.qkv = nn.Conv2d(channels, channels * 3, kernel_size=1)

        # 出力用の畳み込み
        self.proj_out = nn.Conv2d(channels, channels, kernel_size=1)

    def forward(self, x):
        B, C, H, W = x.shape

        # 正規化
        h = self.norm(x)

        # Query, Key, Valueの生成
        qkv = self.qkv(h)
        # Q, K, Vに分割
        q, k, v = qkv.chunk(3, dim=1)

        # Attention計算用に整形
        # scaled_dot_product_attentionでは[バッチ数, データの長さ, 特徴量]という形が必要だから
        q = q.view(B, C, H * W).transpose(1, 2)
        k = k.view(B, C, H * W).transpose(1, 2)
        v = v.view(B, C, H * W).transpose(1, 2)

        # Scaled Dot-Product Attentionの計算
        # 内部で Attention(Q, K, V) = softmax(Q K^T / sqrt(d)) V を計算
        attn_output = F.scaled_dot_product_attention(q, k, v)

        # 元の画像の形状に戻す
        attn_output = attn_output.transpose(1, 2).contiguous().view(B, C, H, W)

        out = self.proj_out(attn_output)

        # 残差接続
        return x + out


class MLP(nn.Module):
    def __init__(self, in_features, hidden_features):
        super().__init__()
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden_features, in_features)

    def forward(self, x):
        x = self.fc1(x)
        x = self.act(x)
        x = self.fc2(x)
        return x


class DiTBlock(nn.Module):
    def __init__(self, hidden_size, num_heads, mlp_ratio=4.0, cond_emb_dim=256):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_heads = num_heads

        # Attention前の正規化 AdaLNで都度 γ, βを計算。学習はさせない
        self.norm1 = nn.LayerNorm(
            hidden_size,
            elementwise_affine=False,
            eps=1e-6,
        )

        # Query, Key, Valueを1つのLinearでまとめて計算
        self.qkv = nn.Linear(
            hidden_size,
            hidden_size * 3,
            bias=True,
        )
        # Attentionの出力用のLinear
        self.proj_out = nn.Linear(
            hidden_size,
            hidden_size,
            bias=True,
        )

        # MLP前の正規化
        self.norm2 = nn.LayerNorm(
            hidden_size,
            elementwise_affine=False,
            eps=1e-6,
        )

        # MLP層
        mlp_hidden_dim = int(hidden_size * mlp_ratio)
        self.mlp = MLP(
            in_features=hidden_size,
            hidden_features=mlp_hidden_dim,
        )

        # AdaLN-Zero
        # 6つのパラメータを予測する層
        # 正規化用 shift, scale,
        # 残渣接続用 gate
        # Multi-Head Self-Attention用と MLP用にそれぞれ２個
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(cond_emb_dim, 6 * hidden_size, bias=True),
        )

        # AdaLN-Zeroの初期化
        # [-1],つまりadaLN_modulation最後の層nn.Linearを0で初期化
        nn.init.zeros_(self.adaLN_modulation[-1].weight)
        nn.init.zeros_(self.adaLN_modulation[-1].bias)

    def forward(self, x, cond_emb):
        # [Batch Size, Num of Patches, Channels]
        B, N, C = x.shape

        # 6つの変調パラメータを生成、分割
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = self.adaLN_modulation(cond_emb).chunk(
            6, dim=1
        )

        # =============================
        # Attentionブロック
        # =============================

        # 正規化
        normed_x1 = self.norm1(x) * (1 + scale_msa.unsqueeze(1)) + shift_msa.unsqueeze(1)

        # Q, K, Vの計算と分割
        qkv = self.qkv(normed_x1)
        q, k, v = qkv.chunk(3, dim=-1)

        # Multi-Head Self-Attention用に形状を変更
        head_dim = C // self.num_heads
        q = q.view(B, N, self.num_heads, head_dim).transpose(1, 2)
        k = k.view(B, N, self.num_heads, head_dim).transpose(1, 2)
        v = v.view(B, N, self.num_heads, head_dim).transpose(1, 2)

        # Attention計算
        attn_out = F.scaled_dot_product_attention(q, k, v)

        # 元の形状に戻す
        attn_out = attn_out.transpose(1, 2).contiguous().view(B, N, C)
        attn_out = self.proj_out(attn_out)

        # 残差接続
        x = x + gate_msa.unsqueeze(1) * attn_out

        # =============================
        # MLP ブロック
        # =============================

        # 正規化
        normed_x2 = self.norm2(x) * (1 + scale_mlp.unsqueeze(1)) + shift_mlp.unsqueeze(1)

        # MLPの計算
        mlp_out = self.mlp(normed_x2)

        # 残差接続
        x = x + gate_mlp.unsqueeze(1) * mlp_out
        return x


class UNet(nn.Module):
    def __init__(
        self, in_channels, out_channels, time_emb_dim=256, num_labels=10, label_emb_dim=256, cond_emb_dim=256
    ):
        super().__init__()

        # 時間情報を埋め込みベクトルにするブロック
        self.time_embedder = nn.Sequential(
            SinusoidalPositionEmbeddings(128),
            nn.Linear(128, time_emb_dim),
            nn.SiLU(),
            nn.Linear(time_emb_dim, time_emb_dim),
        )

        # ラベル情報を埋め込みベクトルにするブロック
        self.label_embedder = nn.Sequential(
            nn.Embedding(num_labels, 128),
            nn.Linear(128, label_emb_dim),
            nn.SiLU(),
            nn.Linear(label_emb_dim, label_emb_dim),
        )

        # 時間とラベルのベクトルを融合する層
        self.time_label_fusion = nn.Sequential(
            nn.Linear(time_emb_dim + label_emb_dim, cond_emb_dim),
            nn.SiLU(),
            nn.Linear(cond_emb_dim, cond_emb_dim),
        )

        # 最初の畳み込み
        self.init_conv = nn.Conv2d(in_channels, 64, kernel_size=3, padding=1)

        # Encoderでダウンサンプリング
        self.down_res1 = ResNetBlock(64, 64, cond_emb_dim)
        self.down1 = nn.Conv2d(64, 64, kernel_size=4, stride=2, padding=1)

        self.down_res2 = ResNetBlock(64, 128, cond_emb_dim)
        self.down2 = nn.Conv2d(128, 128, kernel_size=4, stride=2, padding=1)

        #  ボトルネック
        self.mid1 = ResNetBlock(128, 256, cond_emb_dim)
        self.attn = SelfAttentionBlock(256)  # 注意機構
        self.mid2 = ResNetBlock(256, 256, cond_emb_dim)

        # Decoderでアップサンプリング
        self.up1 = nn.ConvTranspose2d(256, 128, kernel_size=4, stride=2, padding=1)
        # Skip connectionでdown2の出力と結合するため入力は 128+128=256
        self.up_res1 = ResNetBlock(256, 128, cond_emb_dim)

        self.up2 = nn.ConvTranspose2d(128, 64, kernel_size=4, stride=2, padding=1)
        # Skip connectionでdown1の出力と結合するため入力は 64+64=128
        self.up_res2 = ResNetBlock(128, 64, cond_emb_dim)

        # 出力層
        self.out_conv = nn.Sequential(
            nn.GroupNorm(8, 64), nn.SiLU(), nn.Conv2d(64, out_channels, kernel_size=3, padding=1)
        )

    def forward(self, x, t, label):
        # 時間の埋め込みベクトルを計算
        t_emb = self.time_embedder(t)

        # ラベルの埋め込みベクトルを計算
        label_emb = self.label_embedder(label)

        # 時間とラベルを融合
        cond_emb = torch.cat([t_emb, label_emb], dim=-1)
        cond_emb = self.time_label_fusion(cond_emb)

        # 初期処理
        x = self.init_conv(x)

        # ダウンサンプリング
        d1 = self.down_res1(x, cond_emb)  # Skip Connection用に保持
        x = self.down1(d1)

        d2 = self.down_res2(x, cond_emb)  # Skip Connection用に保持
        x = self.down2(d2)

        # ボトルネック
        x = self.mid1(x, cond_emb)
        x = self.attn(x)
        x = self.mid2(x, cond_emb)

        # アップサンプリング
        x = self.up1(x)
        x = torch.cat([x, d2], dim=1)  # Skip Connection
        x = self.up_res1(x, cond_emb)

        x = self.up2(x)
        x = torch.cat([x, d1], dim=1)  # Skip Connection
        x = self.up_res2(x, cond_emb)

        # ノイズの予測を出力
        return self.out_conv(x)
