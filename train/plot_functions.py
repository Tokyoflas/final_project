import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['figure.dpi'] = 150
plt.rcParams['savefig.dpi'] = 300


# ========== 原有函数（完全保留，兼容旧代码）==========
def plot_loss_curves(loss_recorder):
    """
    绘制训练过程中训练损失和验证损失随Epoch变化的曲线
    原有函数，保持复数形式名称以兼容旧代码
    loss_recorder 格式: {model_name: {step: {'train': [...], 'test': [...]}}}
    """
    for model_name in loss_recorder:
        for step in loss_recorder[model_name]:
            if "train" in loss_recorder[model_name][step] and "test" in loss_recorder[model_name][step]:
                train_losses = loss_recorder[model_name][step]["train"]
                test_losses = loss_recorder[model_name][step]["test"]
                plt.figure(figsize=(10, 6))
                plt.plot(range(1, len(train_losses) + 1), train_losses, label='Training Loss', color='#1f77b4', linewidth=1.5)
                plt.plot(range(1, len(test_losses) + 1), test_losses, label='Test Loss', color='#ff7f0e', linewidth=1.5)
                plt.title(f'{model_name} Model: Training and Test Loss Curve (Step={step})', fontsize=14, fontweight='bold')
                plt.xlabel('Epoch', fontsize=12)
                plt.ylabel('Loss (MSE)', fontsize=12)
                plt.legend(fontsize=11)
                plt.grid(True, alpha=0.3)
                plt.tight_layout()
                plt.savefig(f'output/plots/{model_name}_step{step}_loss.png', dpi=300, bbox_inches='tight')
                plt.close()
    print("[Saved] All loss curves -> output/plots/")


# ========== 新增：论文图表绘制函数 ==========

def plot_loss_curve(train_losses, val_losses, save_path='output/plots/figure_5_2_loss_curve.png'):
    """
    绘制训练过程中训练损失和验证损失随Epoch变化的曲线
    对应论文 Figure 5-2：双向LSTM模型训练过程中训练损失和验证损失随Epoch变化的曲线
    """
    plt.figure(figsize=(10, 6))
    plt.plot(range(1, len(train_losses) + 1), train_losses, label='Training Loss', color='#1f77b4', linewidth=1.5)
    plt.plot(range(1, len(val_losses) + 1), val_losses, label='Validation Loss', color='#ff7f0e', linewidth=1.5)
    plt.title('Bidirectional LSTM Model: Training and Validation Loss Curve', fontsize=14, fontweight='bold')
    plt.xlabel('Epoch', fontsize=12)
    plt.ylabel('Loss (MSE)', fontsize=12)
    plt.legend(fontsize=11)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"[Saved] Loss curve -> {save_path}")


def plot_metrics_comparison_table(results_dict, horizons, save_path='output/plots/figure_5_1_metrics_comparison.png'):
    """
    绘制评估指标对比表（论文 Figure 5-1 / Table 8 扩展版）
    results_dict: {'ARIMA': {1: {...}, 5: {...}, 20: {...}}, 'LSTM': ..., 'Transformer': ...}
    包含：MAE, RMSE, MAPE, DA, Upward Precision, Downward Precision
    """
    fig, ax = plt.subplots(figsize=(16, 10))
    ax.axis('off')

    headers = ['Model', 'Horizon', 'MAE', 'RMSE', 'MAPE(%)', 'DA(%)', 'Up Precision(%)', 'Down Precision(%)']
    rows = []

    for model_name, horizon_results in results_dict.items():
        for horizon, metrics in horizon_results.items():
            rows.append([
                model_name,
                f'{horizon}-day',
                f"{metrics.get('MAE', 0):.2f}",
                f"{metrics.get('RMSE', 0):.2f}",
                f"{metrics.get('MAPE', 0):.2f}",
                f"{metrics.get('DA', 0)*100:.1f}",
                f"{metrics.get('Upward Precision', 0)*100:.1f}",
                f"{metrics.get('Downward Precision', 0)*100:.1f}",
            ])

    table = ax.table(
        cellText=rows,
        colLabels=headers,
        loc='center',
        cellLoc='center',
        colColours=['#4472C4'] * len(headers)
    )

    for j, key in enumerate(headers):
        cell = table[(0, j)]
        cell.set_text_props(color='white', fontweight='bold', fontsize=10)
        cell.set_facecolor('#4472C4')

    model_colors = {
        'ARIMA': '#E7E6E6',
        'LSTM': '#D9E1F2',
        'Transformer': '#FCE4D6'
    }

    for i, row in enumerate(rows, start=1):
        model_name = row[0]
        color = model_colors.get(model_name, '#FFFFFF')
        for j in range(len(headers)):
            table[(i, j)].set_facecolor(color)
            table[(i, j)].set_text_props(fontsize=9)

    table.auto_set_font_size(False)
    table.set_fontsize(9)
    table.scale(1.2, 1.8)

    plt.title('Table: Model Performance Comparison Across Prediction Horizons',
              fontsize=14, fontweight='bold', pad=20)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"[Saved] Metrics comparison table -> {save_path}")


def plot_backtest_performance_table(backtest_results, save_path='output/plots/figure_5_2_backtest_table.png'):
    """
    绘制四个策略回测绩效指标表（论文 Table 5.6 / Figure 5-2）
    backtest_results: {'LSTM': {...}, 'Transformer': ..., 'ARIMA': ..., 'Buy-Hold': ...}
    """
    fig, ax = plt.subplots(figsize=(14, 6))
    ax.axis('off')

    headers = ['Metric', 'LSTM Strategy', 'Transformer Strategy', 'ARIMA Strategy', 'Buy-and-Hold']
    rows = [
        ['Cumulative Return(%)',
         f"{backtest_results.get('LSTM', {}).get('total_return', 0)*100:.1f}",
         f"{backtest_results.get('Transformer', {}).get('total_return', 0)*100:.1f}",
         f"{backtest_results.get('ARIMA', {}).get('total_return', 0)*100:.1f}",
         f"{backtest_results.get('Buy-Hold', {}).get('total_return', 0)*100:.1f}"],
        ['Annualized Return(%)',
         f"{backtest_results.get('LSTM', {}).get('annual_return', 0)*100:.1f}",
         f"{backtest_results.get('Transformer', {}).get('annual_return', 0)*100:.1f}",
         f"{backtest_results.get('ARIMA', {}).get('annual_return', 0)*100:.1f}",
         f"{backtest_results.get('Buy-Hold', {}).get('annual_return', 0)*100:.1f}"],
        ['Sharpe Ratio',
         f"{backtest_results.get('LSTM', {}).get('sharpe_ratio', 0):.2f}",
         f"{backtest_results.get('Transformer', {}).get('sharpe_ratio', 0):.2f}",
         f"{backtest_results.get('ARIMA', {}).get('sharpe_ratio', 0):.2f}",
         f"{backtest_results.get('Buy-Hold', {}).get('sharpe_ratio', 0):.2f}"],
        ['Maximum Drawdown(%)',
         f"{backtest_results.get('LSTM', {}).get('max_drawdown', 0)*100:.1f}",
         f"{backtest_results.get('Transformer', {}).get('max_drawdown', 0)*100:.1f}",
         f"{backtest_results.get('ARIMA', {}).get('max_drawdown', 0)*100:.1f}",
         f"{backtest_results.get('Buy-Hold', {}).get('max_drawdown', 0)*100:.1f}"],
        ['Win Rate(%)',
         f"{backtest_results.get('LSTM', {}).get('win_rate', 0)*100:.1f}",
         f"{backtest_results.get('Transformer', {}).get('win_rate', 0)*100:.1f}",
         f"{backtest_results.get('ARIMA', {}).get('win_rate', 0)*100:.1f}",
         '—'],
        ['Profit Factor',
         f"{backtest_results.get('LSTM', {}).get('profit_factor', 0):.2f}",
         f"{backtest_results.get('Transformer', {}).get('profit_factor', 0):.2f}",
         f"{backtest_results.get('ARIMA', {}).get('profit_factor', 0):.2f}",
         '—'],
        ['Total Trades',
         f"{backtest_results.get('LSTM', {}).get('total_trades', 0)}",
         f"{backtest_results.get('Transformer', {}).get('total_trades', 0)}",
         f"{backtest_results.get('ARIMA', {}).get('total_trades', 0)}",
         '1'],
    ]

    table = ax.table(
        cellText=rows,
        colLabels=headers,
        loc='center',
        cellLoc='center',
        colColours=['#4472C4'] * len(headers)
    )

    for j in range(len(headers)):
        cell = table[(0, j)]
        cell.set_text_props(color='white', fontweight='bold', fontsize=11)
        cell.set_facecolor('#4472C4')

    for i in range(1, len(rows) + 1):
        for j in range(len(headers)):
            table[(i, j)].set_text_props(fontsize=10)
            if i % 2 == 0:
                table[(i, j)].set_facecolor('#F2F2F2')

    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1.2, 2)

    plt.title('Table 5.6: Backtesting Performance Summary (2020.09 – 2025.09)',
              fontsize=14, fontweight='bold', pad=20)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"[Saved] Backtest performance table -> {save_path}")


def plot_prediction_comparison(y_true, y_pred, dates=None, save_path='output/plots/figure_5_3_prediction_comparison.png'):
    """
    绘制测试集范围内，双向LSTM模型5日预测的收益率预测值和沪深300实际收益率的时序对比折线图
    对应论文 Figure 5-3
    """
    plt.figure(figsize=(14, 6))

    x = range(len(y_true)) if dates is None else dates

    plt.plot(x, y_true, label='CSI 300 Actual Return', color='#1f77b4', linewidth=1.2, alpha=0.9)
    plt.plot(x, y_pred, label='Bi-LSTM 5-Day Predicted Return', color='#ff7f0e', linewidth=1.2, linestyle='--', alpha=0.9)

    plt.title('Bi-LSTM 5-Day Return Prediction vs. CSI 300 Actual Return (Test Set)',
              fontsize=14, fontweight='bold')
    plt.xlabel('Trading Days', fontsize=12)
    plt.ylabel('Return Rate', fontsize=12)
    plt.legend(fontsize=11, loc='best')
    plt.grid(True, alpha=0.3)
    plt.axhline(y=0, color='gray', linestyle='-', linewidth=0.5)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"[Saved] Prediction comparison -> {save_path}")


def plot_equity_curves(equity_dict, save_path='output/plots/figure_5_5_equity_curves.png'):
    """
    绘制回测周期内，四个策略的累计净值时序曲线
    对应论文 Figure 5-5
    equity_dict: {'LSTM Strategy': array, 'Transformer Strategy': array, 'ARIMA Strategy': array, 'Buy-Hold': array}
    """
    plt.figure(figsize=(14, 7))

    colors = {
        'LSTM Strategy': '#2E86AB',
        'Transformer Strategy': '#A23B72',
        'ARIMA Strategy': '#F18F01',
        'Buy-and-Hold': '#C73E1D'
    }

    for name, equity in equity_dict.items():
        color = colors.get(name, '#333333')
        plt.plot(equity / equity[0], label=name, color=color, linewidth=1.5)

    plt.title('Cumulative Net Value Curves of Four Strategies (2020.09 – 2025.09)',
              fontsize=14, fontweight='bold')
    plt.xlabel('Trading Days', fontsize=12)
    plt.ylabel('Normalized Net Value (Initial = 1.0)', fontsize=12)
    plt.legend(fontsize=11, loc='best')
    plt.grid(True, alpha=0.3)
    plt.axhline(y=1.0, color='gray', linestyle='--', linewidth=0.8)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"[Saved] Equity curves -> {save_path}")