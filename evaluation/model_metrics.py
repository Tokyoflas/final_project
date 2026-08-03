import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error


def calculate_metrics(y_true, y_pred):
    """
    计算误差指标（MAE、RMSE、MAPE）
    :param y_true: 实际值
    :param y_pred: 预测值
    :return: dict，包含各指标结果
    """
    # 确保为numpy数组并展平
    y_true = np.array(y_true).ravel()
    y_pred = np.array(y_pred).ravel()

    # 误差指标
    mae = mean_absolute_error(y_true, y_pred) # 平均绝对误差
    rmse = np.sqrt(mean_squared_error(y_true, y_pred)) # 均方根误差

    # MAPE：平均绝对百分比误差（处理零值）
    with np.errstate(divide='ignore', invalid='ignore'):
        mape = np.mean(np.abs((y_true - y_pred) / np.where(np.abs(y_true) < 1e-8, np.nan, y_true))) * 100
    if np.isnan(mape):
        mape = np.inf  # 若全零则返回inf，防止崩溃

    return {
        'MAE': mae,
        'RMSE': rmse,
        'MAPE': mape
    }


def calculate_directional_accuracy(y_true, y_pred):
    """
    计算方向准确率 (Directional Accuracy, DA)
    :param y_true: 实际收益率序列
    :param y_pred: 预测收益率序列
    :return: DA (0-1之间)
    """
    y_true = np.array(y_true).ravel()
    y_pred = np.array(y_pred).ravel()

    # 计算实际方向（上涨=1，下跌/持平=0）
    true_direction = (y_true > 0).astype(int)
    # 计算预测方向
    pred_direction = (y_pred > 0).astype(int)

    # 方向一致的数量 / 总数量
    correct = np.sum(true_direction == pred_direction)
    total = len(y_true)

    da = correct / total if total > 0 else 0
    return da


def calculate_precision_metrics(y_true, y_pred):
    """
    计算涨跌方向预测精度
    :param y_true: 实际收益率序列
    :param y_pred: 预测收益率序列
    :return: dict，包含Upward Precision和Downward Precision
    """
    y_true = np.array(y_true).ravel()
    y_pred = np.array(y_pred).ravel()

    # 上涨预测精度：预测上涨且实际上涨 / 预测上涨总数
    pred_up = y_pred > 0
    true_up = y_true > 0

    upward_precision = np.sum(pred_up & true_up) / np.sum(pred_up) if np.sum(pred_up) > 0 else 0

    # 下跌预测精度：预测下跌且实际下跌 / 预测下跌总数
    pred_down = y_pred <= 0
    true_down = y_true <= 0

    downward_precision = np.sum(pred_down & true_down) / np.sum(pred_down) if np.sum(pred_down) > 0 else 0

    return {
        'Upward Precision': upward_precision,
        'Downward Precision': downward_precision
    }


def calculate_all_metrics(y_true, y_pred):
    """
    计算全部评估指标（误差指标 + 方向指标）
    :param y_true: 实际值
    :param y_pred: 预测值
    :return: dict，包含所有指标
    """
    error_metrics = calculate_metrics(y_true, y_pred)
    da = calculate_directional_accuracy(y_true, y_pred)
    precision_metrics = calculate_precision_metrics(y_true, y_pred)

    return {
        **error_metrics,
        'DA': da,
        **precision_metrics
    }