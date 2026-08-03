import torch
import torch.nn as nn
import math


class PositionalEncoding(nn.Module):
    """正弦-余弦位置编码优点：能够通过相似度识别远近"""

    def __init__(self, d_model, max_len=5000):
        super().__init__()
        pe = torch.zeros(max_len, d_model) # 存储位置编码的矩阵
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1) # 创建位置索引张量
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)  # [1, max_len, d_model]
        self.register_buffer('pe', pe)

    def forward(self, x):
        # x: [batch_size, seq_len, d_model]
        return x + self.pe[:, :x.size(1), :]


class TransformerModel(nn.Module):
    """
    轻量级Transformer Encoder（符合论文3.3.4节设计）

    Architecture:
    - Linear embedding: 7-dim → d_model=192
    - Sine-cosine positional encoding
    - 3-layer Transformer Encoder, single-head attention
    - dim_feedforward=128
    - Sequence average pooling (instead of last time-step)
    - Dropout=0.2, LayerNorm after each sub-layer
    """

    def __init__(self, feature_size, d_model=192, num_heads=1, num_layers=3, dropout=0.2):
        super().__init__()

        self.d_model = d_model
        self.num_heads = num_heads

        # 输入特征投影层
        self.feature_proj = nn.Linear(feature_size, d_model)

        # 正弦-余弦位置编码
        self.pos_encoder = PositionalEncoding(d_model)

        # Transformer编码器层（单头注意力 + 128维前馈网络）
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, # 输入/输出维度
            nhead=num_heads, # 注意力头数
            dim_feedforward=128,  # 128维前馈网络
            dropout=dropout,
            batch_first=True
        )
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

        # 序列平均池化 → 输出层
        self.fc = nn.Linear(d_model, 1)

        # Dropout正则化
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        # x: [batch_size, seq_len, feature_size]
        x = self.feature_proj(x)  # [batch, seq_len, d_model]
        x = self.dropout(x)
        x = self.pos_encoder(x)  # 添加位置编码

        x = self.transformer_encoder(x)  # [batch, seq_len, d_model]

        # 序列平均池化（替代取最后一个时间步）
        x = x.mean(dim=1)  # [batch, d_model]

        x = self.fc(x)  # [batch, 1]
        return x