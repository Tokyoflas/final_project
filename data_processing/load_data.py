import pandas as pd
import os
import logging  # 新增：引入日志模块
from config.config import Config

# 新增：配置日志
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def load_data():
    cfg = Config()
    logger.info(f"读取数据路径: {cfg.data_path}")  # 替换print为日志
    try:
        df = pd.read_excel(cfg.data_path)
    except FileNotFoundError:
        logger.error(f"数据文件不存在！路径：{cfg.data_path}")
        raise  # 抛出异常，让程序终止（文件不存在无法继续）
    except Exception as e:
        logger.error(f"读取Excel失败！错误原因：{str(e)}")
        raise

    df[cfg.date_col] = df[cfg.date_col].astype(str) # 数据转换：日期列转换成字符串
    df[cfg.date_col] = pd.to_datetime(df[cfg.date_col], format="%Y%m%d") # 再将字符串转换为datetime格式来进行排序等操作
    df = df.sort_values(cfg.date_col) # 排序，保证数据有序
    df.set_index(cfg.date_col, inplace=True) # 将日期设为dataframe的索引，方便后续各种处理

    logger.info(f"数据加载完成，数据量：{len(df)} 行")
    return df