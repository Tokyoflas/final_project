import torch
import torch.nn as nn

class LSTMModel(nn.Module):
    """
    LSTM二分类器：预测"明天涨"的概率

    核心设计：
    - 单向LSTM（避免信息泄漏）
    - 输出层Sigmoid：输出涨的概率 0~1
    - 彻底解决均值回归陷阱：BCE损失不允许模型输出0.5逃避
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
            nn.Linear(hidden_size, 128),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
            nn.Sigmoid()  # 输出涨的概率 (0, 1)
        )

    def forward(self, x):
        out, _ = self.lstm(x)
        out = out[:, -1, :]
        out = self.fc(out)
        return out