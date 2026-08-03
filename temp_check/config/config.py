import os # 帮助导入文件的库

class Config:
    # 项目根目录
    BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  #找到项目的根目录
    data_path = os.path.join(BASE_DIR, "data", "000300perf (1).xlsx") #将项目根目录与文件进行拼接

    # 数据列名（根据你的数据）
    date_col = "日期Date"
    price_col = "收盘Close"
    open_col = "开盘Open"
    high_col = "最高High"
    low_col = "最低Low"
    volume_col = "成交量（万手）Volume(M Shares)"

    # LSTM参数（后面训练会用）
    sequence_length = 120  # 120个时间点的价格来预测下一个价格（sliding window）
    test_size = 0.2  # 训练集测试集8/2分
    batch_size = 64   #  模型批次大小，一批次64条
    hidden_size = 192   #  隐藏层神经元数量
    num_layers = 2   #  LSTM层数
    epochs = 120  #  训练轮数
    learning_rate = 0.003  #  学习率（步长）
    transformer_lr = 0.001  #  transformer的学习率

    learning_rates = [0.001, 0.01, 0.1]  # 要测试的步长（学习率）
    epochs = 50  # 训练轮数
    loss_curve_save_path = "evaluation/loss_curves.png"  # 损失曲线保存路径（放到evaluation目录）

    # 交易策略阈值
    buy_threshold = 0.0001    # 预测收益率>0.01%时买入（降低阈值确保模型输出能触发交易）
    sell_threshold = -0.0001  # 预测收益率<-0.01%时卖出