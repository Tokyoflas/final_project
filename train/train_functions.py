import torch
import numpy as np
from config.config import Config

cfg = Config()


def init_loss_recorder():
    """初始化损失记录器"""
    return {}


def record_loss(loss_recorder, model_name, lr, loss_type, loss_value):
    """记录单个损失值"""
    if model_name not in loss_recorder:
        loss_recorder[model_name] = {}
    if lr not in loss_recorder[model_name]:
        loss_recorder[model_name][lr] = {'train': [], 'test': []}
    loss_recorder[model_name][lr][loss_type].append(loss_value)


def directional_loss(y_pred, y_true, alpha=1.0):
    """
    方向感知损失V2：Sigmoid+BCE方向损失（解决均值回归陷阱）

    核心改进：
    - 将方向判断视为二分类问题（涨 vs 跌）
    - 使用BCE损失：输出0（不判断方向）时受到强惩罚（bce=0.693）
    - 模型被迫做出非零预测，判断涨或跌

    :param y_pred: 模型预测值（标准化空间）
    :param y_true: 真实标签（标准化空间）
    :param alpha: 方向损失权重
    """
    # 1) 数值精度损失 —— MSE
    mse = torch.mean((y_pred - y_true) ** 2)

    # 2) 方向分类损失 —— BCE（关键改进）
    #    上涨=1, 下跌=0
    direction_target = (y_true > 0).float()

    # 将预测值映射到概率：sigmoid(y_pred * scale)
    # scale=20使0附近更陡峭，小预测值也能产生明显概率差异
    direction_prob = torch.sigmoid(y_pred * 20.0)

    # BCE损失：当direction_prob=0.5（y_pred=0）时，损失最大=0.693
    #         当direction_prob→1且target=1时，损失→0
    #         当direction_prob→0且target=0时，损失→0
    bce = torch.nn.functional.binary_cross_entropy(
        direction_prob, direction_target, reduction='mean'
    )

    return mse + alpha * bce


def train_single_model(model, model_name, lr, X_train, y_train, X_test, y_test, loss_recorder):
    """单模型单步长训练"""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    X_train = torch.tensor(X_train, dtype=torch.float32).to(device)
    y_train = torch.tensor(y_train, dtype=torch.float32).to(device)
    X_test = torch.tensor(X_test, dtype=torch.float32).to(device)
    y_test = torch.tensor(y_test, dtype=torch.float32).to(device)

    for epoch in range(cfg.epochs):
        model.train()
        optimizer.zero_grad()
        y_pred_train = model(X_train)
        train_loss = directional_loss(y_pred_train.squeeze(), y_train)
        train_loss.backward()
        optimizer.step()

        model.eval()
        with torch.no_grad():
            y_pred_test = model(X_test)
            test_loss = directional_loss(y_pred_test.squeeze(), y_test)

        record_loss(loss_recorder, model_name, lr, "train", train_loss.item())
        record_loss(loss_recorder, model_name, lr, "test", test_loss.item())

        if (epoch + 1) % 5 == 0:
            print(f"Model: {model_name}, LR: {lr}, Epoch: {epoch + 1}/{cfg.epochs}, "
                  f"Train Loss: {train_loss.item():.4f}, Test Loss: {test_loss.item():.4f}")

    return model