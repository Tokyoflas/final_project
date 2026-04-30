import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from config.config import Config

cfg = Config()


def create_dataset(data, future_step=1, raw_returns=None):
    """
    构建时序数据集（改进版：y标签标准化，避免输入-输出尺度不匹配）

    核心修复：
    - X输入保持标准化（StandardScaler已在main.py中完成）
    - y标签也做标准化，让模型在统一尺度上学习方向判断
    - 返回y_scaler用于反标准化
    """
    window_size = cfg.sequence_length
    X, y = [], []

    return_series = raw_returns if raw_returns is not None else data[:, 1]

    for i in range(len(data) - window_size - future_step + 1):
        X.append(data[i:i + window_size])

        if future_step == 1:
            y.append(return_series[i + window_size])
        else:
            future_rets = return_series[i + window_size: i + window_size + future_step]
            cum_ret = np.prod(1 + future_rets) - 1
            y.append(cum_ret)

    X = np.array(X)
    y = np.array(y)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=cfg.test_size, shuffle=False
    )

    # 对y标签标准化（关键修复）
    y_scaler = StandardScaler()
    y_train_scaled = y_scaler.fit_transform(y_train.reshape(-1, 1)).flatten()
    y_test_scaled = y_scaler.transform(y_test.reshape(-1, 1)).flatten()

    return X_train, X_test, y_train_scaled, y_test_scaled, y_scaler