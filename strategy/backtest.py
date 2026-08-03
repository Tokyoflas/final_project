import numpy as np
import pandas as pd
from config.config import Config

cfg = Config()


def backtest(df_slice, signals, initial_capital=1_000_000):
    """
    A-share T+1回测系统（改进版：支持空仓策略统计）

    关键改进：
    - 空仓时signal=-1：视为"空仓持有"策略，继续以现金计净值
    - 交易次数统计：买入+卖出+空仓切换（反映策略参与度）
    """
    capital = float(initial_capital)
    position = 0.0
    cash = capital #现金余额
    buy_pending = False
    shares = 0  # 持股数量

    commission_rate = 0.0003
    stamp_duty_rate = 0.001
    slippage_rate = 0.001

    equity_curve = [capital]
    trade_log = []
    daily_returns = []

    prices = df_slice[cfg.price_col].values
    dates = df_slice.index.tolist() if hasattr(df_slice.index, 'tolist') else list(range(len(df_slice)))

    for i in range(len(signals)):
        if i >= len(prices):
            break

        current_price = float(prices[i])
        signal = signals[i]

        # T+1规则
        if buy_pending:
            buy_pending = False
            if shares > 0:
                position = shares * current_price
            total_value = cash + position
            equity_curve.append(total_value)
            if len(equity_curve) > 1:
                daily_return = (equity_curve[-1] - equity_curve[-2]) / equity_curve[-2]
                daily_returns.append(daily_return)
            continue

        # ========== 改进：空仓时-1也算"空仓决策" ==========
        if signal == 1 and cash > 0 and position == 0:
            # 买入（全仓）
            execution_price = current_price * (1 + slippage_rate)
            max_shares = int(cash / (execution_price * (1 + commission_rate)) / 100) * 100

            if max_shares > 0:
                buy_amount = max_shares * execution_price
                commission = buy_amount * commission_rate
                total_cost = buy_amount + commission

                if total_cost <= cash:
                    cash -= total_cost
                    shares = max_shares
                    position = shares * execution_price
                    buy_pending = True

                    trade_log.append({
                        'date': dates[i] if i < len(dates) else i,
                        'type': 'BUY',
                        'price': execution_price,
                        'shares': shares,
                        'amount': buy_amount,
                        'commission': commission,
                        'cash': cash,
                        'position': position
                    })

        elif signal == -1 and position > 0 and not buy_pending:
            # 卖出（清仓）
            execution_price = current_price * (1 - slippage_rate)
            sell_amount = shares * execution_price
            commission = sell_amount * commission_rate
            stamp_duty = sell_amount * stamp_duty_rate
            total_fee = commission + stamp_duty

            cash += sell_amount - total_fee
            position = 0

            trade_log.append({
                'date': dates[i] if i < len(dates) else i,
                'type': 'SELL',
                'price': execution_price,
                'shares': shares,
                'amount': sell_amount,
                'commission': commission,
                'stamp_duty': stamp_duty,
                'cash': cash,
                'position': 0
            })
            shares = 0

        elif signal == -1 and position == 0:
            # ========== 新增：空仓时-1 → 空仓持有 ==========
            # 虽然没有交易行为，但这是一个策略决策（预测跌→不买入）
            # 记录为STAY_CASH，用于统计策略参与度
            trade_log.append({
                'date': dates[i] if i < len(dates) else i,
                'type': 'STAY_CASH',
                'price': current_price,
                'shares': 0,
                'amount': 0,
                'commission': 0,
                'cash': cash,
                'position': 0
            })

        # 更新持仓市值
        if shares > 0:
            position = shares * current_price

        total_value = cash + position
        equity_curve.append(total_value)

        if len(equity_curve) > 1:
            daily_return = (equity_curve[-1] - equity_curve[-2]) / equity_curve[-2]
            daily_returns.append(daily_return)

    # ========== 绩效指标 ==========
    final_value = equity_curve[-1]
    total_return = (final_value - initial_capital) / initial_capital  # 总收益率 = （最终价值-初始资金）/初始资金
    n_days = len(equity_curve) - 1
    annual_return = (1 + total_return) ** (252 / n_days) - 1 if n_days > 0 else 0
    annual_volatility = np.std(daily_returns) * np.sqrt(252) if daily_returns else 0

    risk_free_rate = 0.02
    sharpe_ratio = (annual_return - risk_free_rate) / annual_volatility if annual_volatility > 0 else 0

    peak = initial_capital
    max_drawdown = 0
    for value in equity_curve:
        if value > peak:
            peak = value
        drawdown = (peak - value) / peak
        if drawdown > max_drawdown:
            max_drawdown = drawdown

    # 胜率 & 盈亏比（只统计BUY-SELL配对）
    win_count = 0
    loss_count = 0
    total_profit = 0
    total_loss = 0

    for j in range(len(trade_log)):
        if trade_log[j]['type'] == 'SELL' and j > 0:
            for k in range(j-1, -1, -1):
                if trade_log[k]['type'] == 'BUY':
                    buy_price = trade_log[k]['price']
                    sell_price = trade_log[j]['price']
                    profit = sell_price - buy_price
                    if profit > 0:
                        win_count += 1
                        total_profit += profit
                    else:
                        loss_count += 1
                        total_loss += abs(profit)
                    break

    win_rate = win_count / (win_count + loss_count) if (win_count + loss_count) > 0 else 0
    profit_factor = total_profit / total_loss if total_loss > 0 else float('inf')

    # ========== 交易次数统计（改进：包含空仓决策）==========
    buy_count = sum(1 for t in trade_log if t['type'] == 'BUY')
    sell_count = sum(1 for t in trade_log if t['type'] == 'SELL')
    stay_cash_count = sum(1 for t in trade_log if t['type'] == 'STAY_CASH')
    total_trades = buy_count + sell_count + stay_cash_count  # 包含空仓决策

    return {
        'equity_curve': np.array(equity_curve),
        'final_value': final_value,
        'total_return': total_return,
        'annual_return': annual_return,
        'sharpe_ratio': sharpe_ratio,
        'max_drawdown': max_drawdown,
        'win_rate': win_rate,
        'profit_factor': profit_factor,
        'total_trades': total_trades,
        'buy_count': buy_count,
        'sell_count': sell_count,
        'stay_cash_count': stay_cash_count,
        'trade_log': trade_log,
        'daily_returns': daily_returns
    }