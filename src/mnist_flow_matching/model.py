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
        # timeは[0,1]から[0,1000]へ
        time = time * 1000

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

        # QK-Normで正規化
        head_dim = hidden_size // num_heads
        self.q_norm = nn.LayerNorm(head_dim)
        self.k_norm = nn.LayerNorm(head_dim)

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

        # QK-Norm
        q = self.q_norm(q)
        k = self.k_norm(k)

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


# 最後の正規化と線形投影
class FinalLayer(nn.Module):
    def __init__(self, hidden_size, patch_size, out_channels, cond_emb_dim):
        super().__init__()

        self.norm = nn.LayerNorm(
            hidden_size,
            elementwise_affine=False,
            eps=1e-6,
        )

        # AdaLN用の変調パラメータ（shift, scale）を生成
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(cond_emb_dim, 2 * hidden_size, bias=True),
        )

        # パッチ１つにつき1次元配列になるよう整形
        out_dim = (patch_size**2) * out_channels
        self.linear = nn.Linear(hidden_size, out_dim, bias=True)

        # AdaLN-Zeroの初期化
        nn.init.zeros_(self.adaLN_modulation[-1].weight)
        nn.init.zeros_(self.adaLN_modulation[-1].bias)
        nn.init.zeros_(self.linear.weight)
        nn.init.zeros_(self.linear.bias)

    def forward(self, x, cond_emb):
        shift, scale = self.adaLN_modulation(cond_emb).chunk(2, dim=-1)
        x = self.norm(x) * (1 + scale.unsqueeze(1)) + shift.unsqueeze(1)
        x = self.linear(x)
        return x


class DiT(nn.Module):
    def __init__(
        self,
        img_size,
        patch_size,
        in_channels,
        out_channels,
        hidden_size=256,
        depth=6,
        num_heads=8,
        mlp_ratio=4.0,
        num_labels=10,
        cond_emb_dim=256,
    ):
        super().__init__()
        self.img_size = img_size
        self.patch_size = patch_size
        self.out_channels = out_channels
        self.grid_size = img_size // patch_size

        # 画像のパッチ分割
        self.patch_emb = PatchEmb(img_size, in_channels, patch_size, hidden_size)

        pos_emb = get_2d_sinusoidal_pos_emb(hidden_size, self.grid_size)
        # modelと一緒にGPUへ送るため
        self.register_buffer("pos_emb", pos_emb, persistent=False)

        # 時間の埋め込み
        self.time_embedder = nn.Sequential(
            SinusoidalPositionEmbeddings(hidden_size),
            nn.Linear(hidden_size, cond_emb_dim),
            nn.SiLU(),
            nn.Linear(cond_emb_dim, cond_emb_dim),
        )

        # ラベルの埋め込み
        self.label_embedder = nn.Sequential(
            nn.Embedding(num_labels, cond_emb_dim),
            nn.Linear(cond_emb_dim, cond_emb_dim),
            nn.SiLU(),
            nn.Linear(cond_emb_dim, cond_emb_dim),
        )

        # DiTブロックのリスト
        self.blocks = nn.ModuleList(
            [
                DiTBlock(hidden_size=hidden_size, num_heads=num_heads, mlp_ratio=mlp_ratio, cond_emb_dim=cond_emb_dim)
                for _ in range(depth)
            ]
        )

        # 出力層
        self.final_layer = FinalLayer(hidden_size, patch_size, out_channels, cond_emb_dim)

    # パッチを結合して１枚の画像に戻す
    def reshape(self, x):
        B = x.shape[0]
        p = self.patch_size
        h = w = self.grid_size
        c = self.out_channels

        x = x.view(B, h, w, p, p, c)
        # 並べ替え
        x = x.permute(0, 5, 1, 3, 2, 4)
        # 隣り合うパッチを結合
        x = x.contiguous().view(B, c, h * p, w * p)

        return x

    def forward(self, x, t, label):
        # パッチ化
        x = self.patch_emb(x)
        x = x + self.pos_emb

        # 時間とラベルの情報を融合
        t_emb = self.time_embedder(t)
        label_emb = self.label_embedder(label)
        cond_emb = t_emb + label_emb

        # DiTブロックを順番に通す
        for block in self.blocks:
            x = block(x, cond_emb)

        # 正規化と線形投影
        x = self.final_layer(x, cond_emb)

        # パッチを結合
        x = self.reshape(x)

        return x
