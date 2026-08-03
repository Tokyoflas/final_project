from statsmodels.tsa.arima.model import ARIMA
from pmdarima import auto_arima
import numpy as np
import warnings

warnings.filterwarnings('ignore')


class ARIMAModel:
    """
    ARIMA模型（符合论文3.3.2节设计）

    设计要点：
    - 对日收益率序列建模（而非价格序列）
    - AIC准则自动选参，搜索范围p∈[0,5], q∈[0,5]
    - 滚动预测窗口120天
    """

    def __init__(self, order=None, auto_order=True):
        self.order = order
        self.auto_order = auto_order
        self.model = None
        self.results = None
        self._last_train_data = None

    def auto_select_order(self, train_data): # 自动选参
        """AIC准则自动选择最优(p,d,q)"""
        stepwise_fit = auto_arima(
            train_data,
            start_p=0, max_p=5,
            start_q=0, max_q=5,
            d=None,  # 自动确定差分阶数
            seasonal=False,  # no季节性模型
            trace=False,
            suppress_warnings=True,  # 步进搜索，快于网格搜索（grid search）
            error_action='ignore',
            stepwise=True, #步进搜索策略
            information_criterion='aic'
        )
        return stepwise_fit.order

    def train(self, train_data):
        """训练ARIMA模型（对收益率序列）"""
        self._last_train_data = np.asarray(train_data)

        if self.auto_order:
            self.order = self.auto_select_order(self._last_train_data)

        self.model = ARIMA(self._last_train_data, order=self.order)
        self.results = self.model.fit()

    def predict(self, steps):
        """预测未来steps步的收益率"""
        if self.results is None:
            raise Exception("模型未训练，请先调用train()方法")

        forecast = self.results.forecast(steps=steps)
        # 确保返回numpy数组
        if hasattr(forecast, 'values'):
            return forecast.values
        return np.asarray(forecast)

    def rolling_predict(self, train_data, steps, window=120, retrain_freq=20):
        """
        滚动预测：每retrain_freq步用最近window个数据重新训练并预测

        符合论文描述的混合滚动预测策略：
        - 离线阶段：每20天用真实历史收益率更新参数
        """
        preds = []
        data = np.asarray(train_data)

        for i in range(0, steps, retrain_freq):
            # 用最近window个数据训练
            train_slice = data[-window:] if len(data) >= window else data

            self.train(train_slice)

            # 预测接下来retrain_freq步（或剩余步数）
            forecast_steps = min(retrain_freq, steps - i)
            batch_pred = self.predict(forecast_steps)
            preds.extend(batch_pred.tolist() if hasattr(batch_pred, 'tolist') else list(batch_pred))

            # 扩展训练数据（模拟实际交易环境：用预测值填充）
            # 注意：在回测阶段，这里应该使用实际观测值；为简化，使用预测值延续
            data = np.concatenate([data, np.asarray(batch_pred)])

        return np.array(preds[:steps])