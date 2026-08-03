import torch
import torch.nn as nn

class LSTMModel(nn.Module): # Input gate, output gate, forget gate
    """
    LSTM二分类器：预测"明天涨"的概率

    """
    def __init__(self, input_size, hidden_size=128, num_layers=2, dropout=0.2):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout,
            bidirectional=False
        )
        self.fc = nn.Sequential(
            nn.Linear(hidden_size, 128),# 特征变成128维
            nn.ReLU(), # 学习非线性规律
            nn.Dropout(0.2), # 防止过拟合
            nn.Linear(128, 64), # 压缩特征
            nn.ReLU(),
            nn.Linear(64, 1),
            nn.Sigmoid()  # 输出涨的概率 (0, 1)
        )

    def forward(self, x):  # 前向传播
        out, _ = self.lstm(x)
        out = out[:, -1, :]
        out = self.fc(out)
        return out