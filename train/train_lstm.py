import torch
import torch.optim as optim
import logging
from models.lstm_model import LSTMModel
from config.config import Config
from sklearn.model_selection import train_test_split
import numpy as np

cfg = Config()
logger = logging.getLogger(__name__)


def focal_loss(y_pred, y_true, alpha=0.25, gamma=2.0):
    """
定义 Focal Loss 函数，这是针对类别不平衡问题的损失函数改进。在股票涨跌预测中，涨跌样本可能不均衡，且模型倾向于输出接近 0.5 的'懒惰'预测。
    """
    # 计算BCE损失
    bce = torch.nn.functional.binary_cross_entropy(y_pred, y_true, reduction='none')

    # p_t：当y_true=1时取y_pred，当y_true=0时取(1-y_pred)
    p_t = y_true * y_pred + (1 - y_true) * (1 - y_pred)

    # Focal weight：(1-p_t)^gamma
    # 当p_t接近1（容易分类）时，权重接近0 → 降低损失贡献
    # 当p_t接近0（困难分类）时，权重接近1 → 保持正常损失
    weight = (1 - p_t) ** gamma

    # alpha权重
    alpha_t = y_true * alpha + (1 - y_true) * (1 - alpha)

    loss = torch.mean(alpha_t * weight * bce) # 综合了类别平衡和难易样本加权
    return loss


def train_lstm(X_train, y_train, X_test=None, y_test=None,
               hidden_size=None, num_layers=None, dropout=0.2, lr=0.0003):
    """LSTM二分类训练：Focal Loss"""
    X_train, X_val, y_train, y_val = train_test_split(
        X_train, y_train, test_size=0.2, shuffle=False
    )

    model = LSTMModel(
        input_size=X_train.shape[2],
        hidden_size=hidden_size if hidden_size else cfg.hidden_size,
        num_layers=num_layers if num_layers else cfg.num_layers,
        dropout=dropout
    )

    optimizer = optim.Adam(model.parameters(), lr=lr)

    model.train()
    best_val_loss = float("inf")
    patience = 20
    patience_counter = 0
    train_losses = []
    val_losses = []
    test_losses = []

    for epoch in range(150):
        optimizer.zero_grad() # Adam优化器
        output = model(X_train)  # [batch, 1], 范围(0,1)

        # 使用Focal Loss
        train_loss = focal_loss(output.squeeze(), y_train, alpha=0.25, gamma=2.0)

        train_loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        train_losses.append(train_loss.item())

        model.eval()
        with torch.no_grad():
            val_output = model(X_val)
            val_loss = focal_loss(val_output.squeeze(), y_val, alpha=0.25, gamma=2.0)
        val_losses.append(val_loss.item())
        model.train()

        if X_test is not None and y_test is not None:
            model.eval()
            with torch.no_grad():
                test_output = model(X_test)
                test_loss = focal_loss(test_output.squeeze(), y_test, alpha=0.25, gamma=2.0)
            test_losses.append(test_loss.item())
            model.train()

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_counter = 0
            torch.save(model.state_dict(), "best_lstm_model.pth")
        else:
            patience_counter += 1
            if patience_counter >= patience:
                logger.info(f"验证损失连续{patience}轮未下降，提前停止训练")
                break

    model.load_state_dict(torch.load("best_lstm_model.pth"))
    if len(test_losses) < len(train_losses):
        test_losses += [test_losses[-1]] * (len(train_losses) - len(test_losses))
    return model, train_losses, val_losses, test_losses