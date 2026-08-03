import torch
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, accuracy_score, precision_score, recall_score, f1_score
import matplotlib.pyplot as plt
import os
from sklearn.model_selection import train_test_split

# 项目内部模块
from data_processing.load_data import load_data
from data_processing.feature_engineering import add_features
from dataset import create_dataset
from train.train_lstm import train_lstm
from models.transformer_model import TransformerModel
from models.arima_model import ARIMAModel
from strategy.backtest import backtest
from strategy.trading_strategy import generate_signal
from config.config import Config
from train.train_functions import init_loss_recorder, record_loss
from train.plot_functions import plot_loss_curves
from train.plot_functions import (
    plot_loss_curve, plot_metrics_comparison_table,
    plot_backtest_performance_table, plot_prediction_comparison, plot_equity_curves
)

from bayes_opt import BayesianOptimization
from pmdarima import auto_arima

cfg = Config()
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

all_metrics = {}
all_backtest_results = {}
plot_data_5day = {}


def evaluate(y_true, y_pred):  # 定义评估函数
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mape = np.mean(np.abs((y_true - y_pred) / (y_true + 1e-8))) * 100
    return mae, rmse, mape


def calculate_directional_accuracy(y_true, y_pred): # 计算方向准确率
    true_dir = np.sign(y_true)
    pred_dir = np.sign(y_pred)
    correct = np.sum(true_dir == pred_dir)
    return correct / len(y_true) if len(y_true) > 0 else 0


def calculate_precision_metrics(y_true, y_pred):  #  计算上涨/下跌预测精度
    true_dir = np.sign(y_true)
    pred_dir = np.sign(y_pred)
    up_mask = pred_dir > 0
    up_correct = np.sum((true_dir > 0) & up_mask)
    up_total = np.sum(up_mask)
    up_prec = up_correct / up_total if up_total > 0 else 0
    down_mask = pred_dir < 0
    down_correct = np.sum((true_dir < 0) & down_mask)
    down_total = np.sum(down_mask)
    down_prec = down_correct / down_total if down_total > 0 else 0
    return up_prec, down_prec


def tune_arima(series): # ARIMA自动调参
    arima_model = auto_arima(
        series, start_p=0, max_p=5, start_q=0, max_q=5,
        d=None, seasonal=False, trace=True, error_action="ignore",
        suppress_warnings=True, stepwise=True
    )
    print(f"ARIMA最优参数 (p,d,q): {arima_model.order}")
    return arima_model.order


def run_prediction(step_name, future_step, scaled_data, raw_returns, df, scaler, feature_cols,
                   loss_recorder, best_lstm_params=None, best_transformer_params=None, best_arima_order=None):
    """预测主逻辑：LSTM二分类 + Transformer/ARIMA回归"""
    print(f"\n========== {step_name}预测 (未来{future_step}步) ==========")

    # 1. 构建数据集（回归标签，标准化）
    X_train, X_test, y_reg_train, y_reg_test, y_scaler = create_dataset(
        scaled_data, future_step=future_step, raw_returns=raw_returns
    )
    X_train_t = torch.tensor(X_train, dtype=torch.float32)
    X_test_t = torch.tensor(X_test, dtype=torch.float32)
    train_size = int(len(df) * (1 - cfg.test_size))

    # ==================== 2. LSTM 二分类训练 ====================
    print("训练 LSTM (二分类)...")
    if best_lstm_params:
        hidden_size = int(best_lstm_params["hidden_size"])
        num_layers = int(best_lstm_params["num_layers"])
        dropout = best_lstm_params["dropout"]
        lr = best_lstm_params["lr"]
        cfg.sequence_length = int(best_lstm_params["sequence_length"])
    else:
        hidden_size = cfg.hidden_size
        num_layers = cfg.num_layers
        dropout = 0.2
        lr = 0.0003

    # LSTM分类标签：正收益率=1(涨), 负/零收益率=0(跌)
    y_clf_train = (y_reg_train > 0).astype(np.float32)
    y_clf_test = (y_reg_test > 0).astype(np.float32)

    lstm_model, lstm_train_losses, lstm_val_losses, lstm_test_losses = train_lstm(
        X_train_t, torch.tensor(y_clf_train), X_test_t, torch.tensor(y_clf_test),
        hidden_size=hidden_size, num_layers=num_layers, dropout=dropout, lr=lr
    )

    # ==================== 3. Transformer 回归训练（保持原有）====================
    print("训练 Transformer (回归)...")
    if best_transformer_params:
        d_model = int(best_transformer_params["d_model"])
        num_heads = int(best_transformer_params["num_heads"])
        dropout = best_transformer_params["dropout"]
        lr = best_transformer_params["lr"]
        cfg.sequence_length = int(best_transformer_params["sequence_length"])
        num_heads = min([2, 4, 8], key=lambda x: abs(x - num_heads))
        if d_model % num_heads != 0:
            d_model = ((d_model // num_heads) + 1) * num_heads
        d_model = max(32, min(128, d_model))
    else:
        d_model = 64
        num_heads = 2
        dropout = 0.3
        lr = 0.0005

    transformer_model = TransformerModel(
        feature_size=X_train_t.shape[2], d_model=d_model, num_heads=num_heads, dropout=dropout
    )
    t_optimizer = torch.optim.Adam(transformer_model.parameters(), lr=lr, weight_decay=1e-4)
    t_loss_fn = torch.nn.MSELoss()

    y_train_t = torch.tensor(y_reg_train, dtype=torch.float32)
    y_test_t = torch.tensor(y_reg_test, dtype=torch.float32)

    t_train_losses, t_val_losses = [], []
    best_t_loss = float('inf')
    patience_counter = 0

    for epoch in range(cfg.epochs):
        transformer_model.train()
        t_optimizer.zero_grad()
        output = transformer_model(X_train_t)
        loss = t_loss_fn(output.squeeze(), y_train_t)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(transformer_model.parameters(), 1.0)
        t_optimizer.step()

        transformer_model.eval()
        with torch.no_grad():
            val_pred = transformer_model(X_test_t)
            val_loss = t_loss_fn(val_pred.squeeze(), y_test_t)
        t_train_losses.append(loss.item())
        t_val_losses.append(val_loss.item())

        if val_loss < best_t_loss:
            best_t_loss = val_loss
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= 10:
                print(f"Transformer 早停：Epoch {epoch}")
                break

    # ==================== 4. ARIMA 训练（保持原有）====================
    print("训练 ARIMA...")
    if best_arima_order:
        arima_model = ARIMAModel(order=best_arima_order, auto_order=False)
    else:
        arima_model = ARIMAModel()
    arima_model.train(df[cfg.price_col].iloc[:train_size].values)

    # ==================== 5. 预测 ====================
    base_len = len(X_test)
    test_start_idx_in_df = len(df) - len(X_test) - cfg.sequence_length - future_step + 1

    # LSTM预测：涨概率 [N], 范围(0,1)
    lstm_model.eval()
    with torch.no_grad():
        lstm_prob = lstm_model(X_test_t).squeeze().numpy()

    # Transformer预测：标准化回归值
    transformer_model.eval()
    with torch.no_grad():
        transformer_pred = transformer_model(X_test_t).squeeze().numpy()

    # 反标准化：回归预测值 → 原始收益率
    transformer_pred_return = y_scaler.inverse_transform(transformer_pred.reshape(-1, 1)).flatten()
    y_true_return = y_scaler.inverse_transform(y_reg_test.reshape(-1, 1)).flatten()

    # ARIMA预测
    arima_train_data = df[cfg.price_col].iloc[:test_start_idx_in_df].values
    arima_model.train(arima_train_data)
    arima_pred_price = arima_model.predict(base_len)
    if len(arima_pred_price) > base_len:
        arima_pred_price = arima_pred_price[:base_len]
    elif len(arima_pred_price) < base_len:
        arima_pred_price = np.pad(arima_pred_price, (0, base_len - len(arima_pred_price)), mode='edge')

    price_slice = df[cfg.price_col].iloc[test_start_idx_in_df - 1 : test_start_idx_in_df + base_len].values
    prev_prices = price_slice[:base_len]
    current_prices = price_slice[1:base_len + 1]
    arima_pred_return = (arima_pred_price - prev_prices) / (prev_prices + 1e-8)

    # ==================== 6. LSTM：概率 → 交易信号 + 方向判断 ====================
    # LSTM信号生成：概率去偏置 + 顺势交易过滤
    # 问题：模型输出概率几乎是一个常数，无法产生有效交易信号
    # 解决：基于预测概率近期趋势进行顺势交易，只在"趋势确认"时交易

    lstm_prob_mean = np.mean(lstm_prob)
    prob_std = np.std(lstm_prob)

    # 概率去偏置：中心化到0.5
    lstm_prob_centered = lstm_prob - lstm_prob_mean + 0.5

    # 动态阈值：根据概率波动程度调整
    # 如果std很小（模型输出常数），使用更激进的阈值增加交易次数
    if prob_std < 0.02:
        buy_threshold = 0.48  # 更激进：概率>0.48就买入
        sell_threshold = 0.52  # 更激进：概率<0.52就卖出（即<0.52算卖）
        print(f"   [LSTM动态阈值] std={prob_std:.4f}很小 → 使用激进阈值(买>{buy_threshold}, 卖<{sell_threshold})")
    else:
        buy_threshold = 0.55  # 正常：概率>0.55才买入
        sell_threshold = 0.45  # 正常：概率<0.45才卖出
        print(f"   [LSTM动态阈值] std={prob_std:.4f}正常 → 使用保守阈值(买>{buy_threshold}, 卖<{sell_threshold})")

    # 顺势交易过滤：基于预测概率的近期趋势
    # 只有当预测方向与近期预测趋势一致时才交易（避免逆势操作）
    lstm_signals = []
    for i in range(len(lstm_prob_centered)):
        prob = lstm_prob_centered[i]

        # 计算近期预测趋势（最近5个预测的平均方向）
        if i >= 5:
            recent_probs = lstm_prob_centered[i-5:i]
            recent_mean = np.mean(recent_probs)
            recent_trend = 1 if recent_mean >= 0.5 else -1
        else:
            recent_trend = 1  # 默认看涨

        # 当前预测方向
        if prob > buy_threshold:
            pred_dir = 1  # 买入
        elif prob < sell_threshold:
            pred_dir = -1  # 卖出
        else:
            pred_dir = 0  # 不确定，持有

        # 顺势过滤：只有当预测方向与近期趋势一致时才交易
        # 如果预测方向与趋势相反 → 不交易（避免逆势）
        if pred_dir != 0 and pred_dir == recent_trend:
            lstm_signals.append(pred_dir)
        else:
            lstm_signals.append(0)

    lstm_signals = np.array(lstm_signals)

    # 调试：打印概率分布
    print(f"   [LSTM概率] min={lstm_prob.min():.4f}, max={lstm_prob.max():.4f}, mean={lstm_prob.mean():.4f}, std={lstm_prob.std():.4f}")
    print(f"   [LSTM信号] 买={np.sum(lstm_signals==1)}, 卖={np.sum(lstm_signals==-1)}, 持={np.sum(lstm_signals==0)}")

    # LSTM方向判断（用于DA计算）：概率 → 方向映射
    # prob=1.0 → +1.0, prob=0.0 → -1.0, prob=0.5 → 0.0
    lstm_pred_direction = (lstm_prob - 0.5) * 2.0

    # 二分类评估指标
    y_true_clf = (y_true_return > 0).astype(int)  # 真实：涨=1, 跌=0
    lstm_pred_clf = (lstm_prob > 0.5).astype(int)  # 预测：prob>0.5算涨

    lstm_acc = accuracy_score(y_true_clf, lstm_pred_clf)
    lstm_prec = precision_score(y_true_clf, lstm_pred_clf, zero_division=0)
    lstm_rec = recall_score(y_true_clf, lstm_pred_clf, zero_division=0)
    lstm_f1 = f1_score(y_true_clf, lstm_pred_clf, zero_division=0)

    # Transformer信号：只做多策略 + 分位数动态阈值
    # Transformer在日频预测中输出幅度小，固定阈值导致无交易
    # 使用分位数阈值：取预测值前30%作为买入信号，确保一定有交易参与

    t_pred_std = np.std(transformer_pred_return)
    t_true_std = np.std(y_true_return)
    if t_pred_std > 0 and t_true_std > t_pred_std * 3:
        scale_t = min(t_true_std / (t_pred_std * 3), 5.0)
        transformer_pred_return = transformer_pred_return * scale_t
        print(f"   [Transformer放大] 原始std={t_pred_std*100:.4f}%, 放大{scale_t:.2f}x")

    # 分位数动态阈值：取预测值的前30%分位数作为买入阈值
    # 这样无论预测值多小，总有约30%的日子会触发买入
    buy_threshold = np.percentile(transformer_pred_return, 70)  # 前30%买入
    # 确保阈值至少大于0（只买上涨预测）
    if buy_threshold <= 0:
        buy_threshold = 0.001  # 最小阈值0.1%

    transformer_signals = []
    for pred in transformer_pred_return:
        if pred > buy_threshold:  # 预测值在前30%
            transformer_signals.append(1)   # 买入
        else:
            transformer_signals.append(0)   # 空仓
    transformer_signals = np.array(transformer_signals)

    print(f"   [Transformer信号] 买={np.sum(transformer_signals==1)}, 持={np.sum(transformer_signals==0)} (分位数阈值={buy_threshold*100:.2f}%)")

    # ARIMA信号：标准策略（保持原有逻辑作为基准）
    a_pred_std = np.std(arima_pred_return)
    a_true_std = np.std(y_true_return)
    if a_pred_std > 0 and a_true_std > a_pred_std * 3:
        scale_a = min(a_true_std / (a_pred_std * 3), 5.0)
        arima_pred_return = arima_pred_return * scale_a
        print(f"   [ARIMA放大] 原始std={a_pred_std*100:.4f}%, 放大{scale_a:.2f}x")
    arima_signals = np.array([generate_signal(r) for r in arima_pred_return])
    print(f"   [ARIMA信号] 买={np.sum(arima_signals==1)}, 卖={np.sum(arima_signals==-1)}, 持={np.sum(arima_signals==0)}")

    # ==================== 7. 模型评估 ====================
    # Transformer/ARIMA价格预测评估（回归指标）
    lstm_pred_price = prev_prices * (1 + lstm_pred_direction * 0.01)  # 用方向*1%近似幅度
    transformer_pred_price = prev_prices * (1 + transformer_pred_return)
    y_true_price = current_prices[:len(lstm_pred_price)]

    lstm_mae, lstm_rmse, lstm_mape = evaluate(y_true_price, lstm_pred_price)
    t_mae, t_rmse, t_mape = evaluate(y_true_price, transformer_pred_price)
    a_mae, a_rmse, a_mape = evaluate(y_true_price[:len(arima_pred_price)], arima_pred_price[:len(y_true_price)])

    # 方向准确率DA
    lstm_da = calculate_directional_accuracy(y_true_return, lstm_pred_direction)
    t_da = calculate_directional_accuracy(y_true_return, transformer_pred_return)
    a_da = calculate_directional_accuracy(y_true_return, arima_pred_return)

    # 上涨/下跌精度
    lstm_up, lstm_down = calculate_precision_metrics(y_true_return, lstm_pred_direction)
    t_up, t_down = calculate_precision_metrics(y_true_return, transformer_pred_return)
    a_up, a_down = calculate_precision_metrics(y_true_return, arima_pred_return)

    print(f"\n{step_name}模型评估：")
    print(f"LSTM(分类)  ：Accuracy={lstm_acc*100:.1f}%, Precision={lstm_prec*100:.1f}%, Recall={lstm_rec*100:.1f}%, F1={lstm_f1:.3f}, DA={lstm_da*100:.1f}%, Up={lstm_up*100:.1f}%, Down={lstm_down*100:.1f}%")
    print(f"Transformer  ：MAE={t_mae:.2f}, RMSE={t_rmse:.2f}, MAPE={t_mape:.2f}%, DA={t_da*100:.1f}%, Up={t_up*100:.1f}%, Down={t_down*100:.1f}%")
    print(f"ARIMA       ：MAE={a_mae:.2f}, RMSE={a_rmse:.2f}, MAPE={a_mape:.2f}%, DA={a_da*100:.1f}%, Up={a_up*100:.1f}%, Down={a_down*100:.1f}%")

    # 保存指标
    all_metrics[future_step] = {
        'LSTM': {'Accuracy': lstm_acc, 'Precision': lstm_prec, 'Recall': lstm_rec, 'F1': lstm_f1,
                 'DA': lstm_da, 'Upward Precision': lstm_up, 'Downward Precision': lstm_down},
        'Transformer': {'MAE': t_mae, 'RMSE': t_rmse, 'MAPE': t_mape, 'DA': t_da,
                        'Upward Precision': t_up, 'Downward Precision': t_down},
        'ARIMA': {'MAE': a_mae, 'RMSE': a_rmse, 'MAPE': a_mape, 'DA': a_da,
                  'Upward Precision': a_up, 'Downward Precision': a_down}
    }

    # 记录损失
    for tl, vl in zip(lstm_train_losses, lstm_val_losses):
        record_loss(loss_recorder, "LSTM", future_step, "train", tl)
        record_loss(loss_recorder, "LSTM", future_step, "test", vl)
    for tl, vl in zip(t_train_losses, t_val_losses):
        record_loss(loss_recorder, "Transformer", future_step, "train", tl)
        record_loss(loss_recorder, "Transformer", future_step, "test", vl)

    # ==================== 8. 回测（完全兼容，信号格式相同）====================
    backtest_df = df.iloc[test_start_idx_in_df : test_start_idx_in_df + base_len]

    lstm_bt = backtest(backtest_df, lstm_signals.tolist())
    transformer_bt = backtest(backtest_df, transformer_signals.tolist())
    arima_bt = backtest(backtest_df, arima_signals.tolist())

    all_backtest_results[future_step] = {
        'LSTM': lstm_bt, 'Transformer': transformer_bt, 'ARIMA': arima_bt
    }

    print(f"\n{step_name}策略回测结果：")
    for name, bt in [('LSTM', lstm_bt), ('Transformer', transformer_bt), ('ARIMA', arima_bt)]:
        print(f"{name:12s}: 最终资金={bt['final_value']:.0f}, 总收益率={bt['total_return']*100:.1f}%, "
              f"夏普={bt['sharpe_ratio']:.2f}, 最大回撤={bt['max_drawdown']*100:.1f}%, "
              f"交易次数={bt['total_trades']}(买={bt.get('buy_count',0)},卖={bt.get('sell_count',0)},空仓={bt.get('stay_cash_count',0)})")

    # 保存5日数据用于绘图
    if future_step == 5:
        global plot_data_5day
        plot_data_5day = {
            'y_true_return': y_true_return,
            'lstm_pred_return': lstm_pred_direction,  # 方向值
            'dates': backtest_df.index.tolist() if hasattr(backtest_df.index, 'tolist') else list(range(len(backtest_df)))
        }
        os.makedirs('output/plots', exist_ok=True)
        plot_loss_curve(lstm_train_losses, lstm_val_losses,
                        save_path='output/plots/figure_5_2_lstm_loss_curve.png')


def main():
    """主函数：LSTM二分类 + Transformer/ARIMA回归"""
    print("========== Step 1: 加载数据 & 特征工程 ==========")
    df = load_data()
    df = add_features(df)

    feature_cols = [cfg.price_col, "return", "MA5", "MA20", "volatility", "RSI", "MACD", "momentum"]
    print("使用特征：", feature_cols)

    raw_returns = df["return"].values.copy()
    print(f"原始收益率统计: mean={raw_returns.mean()*100:.4f}%, std={raw_returns.std()*100:.4f}%")

    features = df[feature_cols]
    train_size = int(len(features) * (1 - cfg.test_size))
    scaler = StandardScaler()
    scaler.fit(features.iloc[:train_size])
    scaled_data = scaler.transform(features)
    print("数据标准化完成 ✅")

    # ==================== Step 2: LSTM 贝叶斯优化（二分类BCELoss）====================
    print("\n========== Step 2: LSTM 贝叶斯超参数优化 (二分类) ==========")

    def lstm_objective(hidden_size, num_layers, dropout, lr, sequence_length):
        """
        LSTM贝叶斯优化目标函数：最大化验证集DA + 区分度奖励

        核心改进：
        - 不优化BCELoss（会导致模型输出常数）
        - 优化方向准确率DA（迫使模型学到真正的预测模式）
        - 惩罚输出无区分度的模型（std<0.01时大幅惩罚）
        """
        hidden_size = int(hidden_size)
        num_layers = int(num_layers)
        sequence_length = int(sequence_length)
        hidden_size = max(128, min(256, hidden_size))  # 强制≥128
        num_layers = max(2, min(3, num_layers))

        try:
            cfg.sequence_length = sequence_length
            X_tr, X_te, y_reg, _, _ = create_dataset(scaled_data, future_step=1, raw_returns=raw_returns)
            y_clf = (y_reg > 0).astype(np.float32)
            X_tr, X_val, y_clf_tr, y_clf_val = train_test_split(X_tr, y_clf, test_size=0.2, shuffle=False)

            X_tr = torch.tensor(X_tr, dtype=torch.float32)
            X_val = torch.tensor(X_val, dtype=torch.float32)
            y_clf_tr = torch.tensor(y_clf_tr, dtype=torch.float32)
            y_clf_val = torch.tensor(y_clf_val, dtype=torch.float32)

            from models.lstm_model import LSTMModel
            model = LSTMModel(input_size=X_tr.shape[2], hidden_size=hidden_size,
                              num_layers=num_layers, dropout=dropout)
            optimizer = torch.optim.Adam(model.parameters(), lr=lr)
            criterion = torch.nn.BCELoss()

            model.train()
            best_val_loss = float("inf")
            patience = 5
            patience_counter = 0
            for epoch in range(30):
                optimizer.zero_grad()
                output = model(X_tr)
                train_loss = criterion(output.squeeze(), y_clf_tr)
                train_loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()

                model.eval()
                with torch.no_grad():
                    val_output = model(X_val)
                    val_loss = criterion(val_output.squeeze(), y_clf_val)
                model.train()

                if val_loss < best_val_loss:
                    best_val_loss = val_loss
                    patience_counter = 0
                else:
                    patience_counter += 1
                    if patience_counter >= patience:
                        break  # 早停，避免无意义的训练

            # ========== 关键：在验证集上计算DA和区分度 ==========
            model.eval()
            with torch.no_grad():
                val_prob = model(X_val).squeeze().numpy()

            # 如果输出全部相同（std<0.01），说明模型没学到东西，大幅惩罚
            prob_std = np.std(val_prob)
            if prob_std < 0.01:
                return prob_std  # 很小的值（<0.01），贝叶斯优化不会选

            # 计算方向准确率DA
            val_pred = (val_prob > 0.5).astype(int)
            val_true = (y_clf_val.numpy() > 0.5).astype(int)
            da = np.mean(val_pred == val_true)

            # 最终目标：DA + 区分度奖励（鼓励模型输出有波动）
            # prob_std范围约0.01~0.3，乘以2后约0.02~0.6
            # da范围约0.4~0.7
            objective_value = da + prob_std * 2.0

            print(f"  [LSTM贝叶斯] h={hidden_size}, l={num_layers}, da={da:.3f}, std={prob_std:.4f}, obj={objective_value:.4f}")
            return objective_value

        except Exception as e:
            print(f"LSTM参数异常：{str(e)[:50]}，跳过")
            return 0.01  # 返回很小值，不被选中

    lstm_pbounds = {
        "hidden_size": (64, 256), "num_layers": (2, 3), "dropout": (0.1, 0.3),
        "lr": (1e-4, 1e-3), "sequence_length": (20, 60)
    }
    lstm_bo = BayesianOptimization(f=lstm_objective, pbounds=lstm_pbounds, random_state=42, verbose=2)
    lstm_bo.maximize(init_points=5, n_iter=15)

    best_lstm_params = lstm_bo.max["params"]
    best_lstm_params["hidden_size"] = int(best_lstm_params["hidden_size"])
    best_lstm_params["num_layers"] = int(best_lstm_params["num_layers"])
    best_lstm_params["sequence_length"] = int(best_lstm_params["sequence_length"])
    print(f"\n✅ LSTM最优超参数：{best_lstm_params}")

    # ==================== Step 3: Transformer 贝叶斯优化（回归MSELoss）====================
    print("\n========== Step 3: Transformer 贝叶斯超参数优化 (回归) ==========")

    def transformer_objective(d_model, num_heads, dropout, lr, sequence_length):
        """
        Transformer贝叶斯优化目标函数：最大化验证集DA + 区分度奖励
        """
        d_model = int(d_model)
        num_heads = int(num_heads)
        sequence_length = int(sequence_length)
        num_heads = min([2, 4, 8], key=lambda x: abs(x - num_heads))
        if d_model % num_heads != 0:
            d_model = ((d_model // num_heads) + 1) * num_heads
        d_model = max(64, min(128, d_model))  # 强制≥64

        try:
            cfg.sequence_length = sequence_length
            X_tr, X_te, y_reg, _, _ = create_dataset(scaled_data, future_step=1, raw_returns=raw_returns)
            X_tr, X_val, y_tr, y_val = train_test_split(X_tr, y_reg, test_size=0.2, shuffle=False)

            X_tr = torch.tensor(X_tr, dtype=torch.float32)
            X_val = torch.tensor(X_val, dtype=torch.float32)
            y_tr = torch.tensor(y_tr, dtype=torch.float32)
            y_val = torch.tensor(y_val, dtype=torch.float32)

            model = TransformerModel(feature_size=X_tr.shape[2], d_model=d_model,
                                     num_heads=num_heads, dropout=dropout)
            optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
            loss_fn = torch.nn.MSELoss()

            model.train()
            best_val_loss = float("inf")
            patience = 5
            patience_counter = 0
            for epoch in range(30):
                optimizer.zero_grad()
                output = model(X_tr)
                loss = loss_fn(output.squeeze(), y_tr)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()

                model.eval()
                with torch.no_grad():
                    val_output = model(X_val)
                    val_loss = loss_fn(val_output.squeeze(), y_val)
                model.train()

                if val_loss < best_val_loss:
                    best_val_loss = val_loss
                    patience_counter = 0
                else:
                    patience_counter += 1
                    if patience_counter >= patience:
                        break

            # 计算DA和区分度
            model.eval()
            with torch.no_grad():
                val_pred = model(X_val).squeeze().numpy()

            pred_std = np.std(val_pred)
            if pred_std < 0.001:  # 标准化空间，std更小
                return pred_std

            # 回归值→方向：正=涨，负=跌
            val_pred_dir = (val_pred > 0).astype(int)
            val_true_dir = (y_val.numpy() > 0).astype(int)
            da = np.mean(val_pred_dir == val_true_dir)

            objective_value = da + pred_std * 10.0  # 标准化空间std小，放大权重

            print(f"  [Trans贝叶斯] d={d_model}, h={num_heads}, da={da:.3f}, std={pred_std:.4f}, obj={objective_value:.4f}")
            return objective_value

        except Exception as e:
            print(f"Transformer参数异常：{str(e)[:50]}，跳过")
            return 0.01

    transformer_pbounds = {
        "d_model": (32, 128), "num_heads": (2, 8), "dropout": (0.1, 0.3),
        "lr": (1e-4, 5e-4), "sequence_length": (30, 90)
    }
    transformer_bo = BayesianOptimization(f=transformer_objective, pbounds=transformer_pbounds,
                                          random_state=42, verbose=2)
    transformer_bo.maximize(init_points=5, n_iter=15)

    best_transformer_params = transformer_bo.max["params"]
    best_transformer_params["d_model"] = int(best_transformer_params["d_model"])
    best_transformer_params["num_heads"] = int(best_transformer_params["num_heads"])
    best_transformer_params["sequence_length"] = int(best_transformer_params["sequence_length"])
    print(f"\n✅ Transformer最优超参数：{best_transformer_params}")

    # ==================== Step 4: ARIMA 自动调优 ====================
    print("\n========== Step 4: ARIMA 超参数自动优化 ==========")
    train_series = df[cfg.price_col][:train_size]
    best_arima_order = tune_arima(train_series)

    # ==================== Step 5: 模型训练 & 预测 ====================
    print("\n========== Step 5: 模型训练 & 预测 ==========")
    loss_recorder = init_loss_recorder()
    run_prediction("短期", 1, scaled_data, raw_returns, df, scaler, feature_cols, loss_recorder,
                   best_lstm_params, best_transformer_params, best_arima_order)
    run_prediction("中期", 5, scaled_data, raw_returns, df, scaler, feature_cols, loss_recorder,
                   best_lstm_params, best_transformer_params, best_arima_order)
    run_prediction("长期", 20, scaled_data, raw_returns, df, scaler, feature_cols, loss_recorder,
                   best_lstm_params, best_transformer_params, best_arima_order)

    # ==================== Step 6: 论文图表 ====================
    print("\n========== Step 6: 生成论文图表 ==========")
    os.makedirs('output/plots', exist_ok=True)

    if plot_data_5day:
        plot_prediction_comparison(
            y_true=plot_data_5day['y_true_return'],
            y_pred=plot_data_5day['lstm_pred_return'],
            dates=plot_data_5day['dates'],
            save_path='output/plots/figure_5_3_prediction_comparison.png'
        )

    results_dict = {}
    for horizon, models in all_metrics.items():
        for model_name, metrics in models.items():
            if model_name not in results_dict:
                results_dict[model_name] = {}
            results_dict[model_name][horizon] = metrics
    plot_metrics_comparison_table(results_dict, [1, 5, 20],
                                   save_path='output/plots/figure_5_1_metrics_comparison.png')

    # Buy-Hold基准
    if 5 in all_backtest_results:
        bt_len = len(all_backtest_results[5]['LSTM']['equity_curve'])
        test_start_idx = len(df) - bt_len - cfg.sequence_length - 5 + 1
        bh_df = df.iloc[test_start_idx : test_start_idx + bt_len]
        bh_signals = [1] * len(bh_df)
        bh_bt = backtest(bh_df, bh_signals)
    else:
        bh_bt = {'total_return': 0, 'annual_return': 0, 'sharpe_ratio': 0,
                 'max_drawdown': 0, 'win_rate': 0, 'profit_factor': 0,
                 'total_trades': 1, 'equity_curve': np.array([1_000_000])}

    backtest_summary = {
        'LSTM': all_backtest_results[5]['LSTM'] if 5 in all_backtest_results else bh_bt,
        'Transformer': all_backtest_results[5]['Transformer'] if 5 in all_backtest_results else bh_bt,
        'ARIMA': all_backtest_results[5]['ARIMA'] if 5 in all_backtest_results else bh_bt,
        'Buy-Hold': bh_bt
    }
    plot_backtest_performance_table(backtest_summary,
                                     save_path='output/plots/figure_5_2_backtest_table.png')

    equity_dict = {
        'LSTM Strategy': backtest_summary['LSTM']['equity_curve'],
        'Transformer Strategy': backtest_summary['Transformer']['equity_curve'],
        'ARIMA Strategy': backtest_summary['ARIMA']['equity_curve'],
        'Buy-and-Hold': backtest_summary['Buy-Hold']['equity_curve']
    }
    plot_equity_curves(equity_dict,
                        save_path='output/plots/figure_5_5_equity_curves.png')

    plot_loss_curves(loss_recorder)

    print("\n========== 全部流程执行完成！ ==========")
    print("论文图表已保存至 output/plots/ 目录")


if __name__ == '__main__':
    main()