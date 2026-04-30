import numpy as np
from config.config import Config

cfg = Config()


def generate_signal(pred_return):
    """
    无阈值方向信号：直接用预测值的正负号

    pred_return > 0  → 买入 (+1)
    pred_return < 0  → 卖出/空仓 (-1)
    pred_return == 0 → 持有 (0)
    """
    if pred_return > 0:
        return 1
    elif pred_return < 0:
        return -1
    else:
        return 0


def generate_combined_signal(lstm_pred, transformer_pred, arima_pred):
    """三模型投票融合信号"""
    signals = [generate_signal(p) for p in [lstm_pred, transformer_pred, arima_pred]]
    if signals.count(1) > 1:
        return 1
    elif signals.count(-1) > 1:
        return -1
    else:
        return 0