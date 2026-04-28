import torch
import torch.nn as nn
import torch.nn.functional as F
import math


def get_2d_sinusoidal_pos_emb(emb_dim, grid_size):

    # Y座標用とX座標用に分ける
    half_dim = emb_dim // 2

    # グリッドを作成
    rows = torch.arange(grid_size, dtype=torch.float32)
    cols = torch.arange(grid_size, dtype=torch.float32)

    # メッシュグリッドを作成
    y_grid, x_grid = torch.meshgrid(rows, cols, indexing="ij")

    # 平坦化
    y_grid = y_grid.flatten()
    x_grid = x_grid.flatten()

    # 角周波数の計算
    # Y, Xそれぞれさらにsin, cosで分割
    omega_dim = half_dim // 2
    omega = math.log(10000.0) / (omega_dim - 1)
    omega = torch.exp(torch.arange(omega_dim, dtype=torch.float32) * -omega)

    # sin cosをまとめる
    y_out = y_grid.unsqueeze(1) * omega.unsqueeze(0)
    y_emb = torch.cat([torch.sin(y_out), torch.cos(y_out)], dim=-1)
    # sin cosをまとめる
    x_out = x_grid.unsqueeze(1) * omega.unsqueeze(0)
    x_emb = torch.cat([torch.sin(x_out), torch.cos(x_out)], dim=-1)
    # YとXをまとめる
    pos_emb = torch.cat([y_emb, x_emb], dim=-1)

    return pos_emb.unsqueeze(0)


# 画像のパッチ化
class PatchEmb(nn.Module):
    def __init__(self, img_size, in_channels, patch_size=4, hidden_size=256):
        super().__init__()
        self.img_size = img_size
        self.patch_size = patch_size
        # パッチの総数
        self.num_patches = (img_size // patch_size) ** 2
        # 重ならないように、カーネルサイズとストライドをパッチサイズと同じにする
        self.proj = nn.Conv2d(in_channels, hidden_size, kernel_size=patch_size, stride=patch_size)

    def forward(self, x):
        x = self.proj(x)
        # 平坦化
        x = x.flatten(2)
        # Transformerののために入れ替え
        x = x.transpose(1, 2)
        return x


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
