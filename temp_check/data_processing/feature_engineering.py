import logging
import os

logger = logging.getLogger(__name__)


def add_features(df):
    """
    特征工程：构建7个技术指标（6大类）
    符合论文3.2.3节描述
    """
    close = df["收盘Close"]

    # 1. 日收益率（Return）
    df["return"] = close.pct_change()

    # 2. 移动平均线（MA5, MA20）- 趋势类
    df["MA5"] = close.rolling(5).mean()
    df["MA20"] = close.rolling(20).mean()

    # 3. 10日滚动波动率（Volatility）- 波动类
    df["volatility"] = df["return"].rolling(10).std()

    # 4. 14日RSI（Relative Strength Index）- 超买/超卖类
    # RSI正确计算：区分上涨日和下跌日
    delta = close.diff()
    gain = delta.clip(lower=0)  # 上涨幅度
    loss = (-delta).clip(lower=0)  # 下跌幅度（取正值）
    avg_gain = gain.rolling(window=14, min_periods=1).mean()
    avg_loss = loss.rolling(window=14, min_periods=1).mean()
    # 避免除以0
    rs = avg_gain / (avg_loss + 1e-10)
    df["RSI"] = 100 - (100 / (1 + rs))

    # 5. MACD（趋势反转类）
    ema12 = close.ewm(span=12, adjust=False).mean()
    ema26 = close.ewm(span=26, adjust=False).mean()
    df["MACD"] = ema12 - ema26

    # 6. 10日动量指标（Momentum）- 动量类
    df["momentum"] = close - close.shift(10)

    # 缺失值处理：前向填充 + 后向填充
    df = df.bfill().ffill()

    # 删除开头因rolling产生的剩余NaN行
    df = df.dropna()

    logger.info(f"特征工程完成，有效数据量：{len(df)} 行")
    return df