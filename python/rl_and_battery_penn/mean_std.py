import os
import glob
import numpy as np
import pandas as pd
import tensorflow as tf
from read_battery_data import *

# 假设你已经有这个函数和常量
# from your_module import read_battery_data, TRAIN_DATA_FOLDER

TRAIN_DATA_FOLDER =r'/home/work/taozhenyi/workspace/taomodel/taomodel/taotrain/train'  # 根据你的实际路径修改


def compute_train_mean_std():
    """
    遍历 TRAIN_DATA_FOLDER 里的所有 csv，
    仿照测试时的预处理方式，计算所有训练样本的特征均值和标准差。
    """
    # 与训练/测试时一致的特征列顺序
    required_columns = [
        'PackCurrent', 'PackVoltage', 'PackT', 'PackSOC',
        'PackInlet', 'PackOutlet', 'PumpFlow', 'VehicleSpeed', 'Tamb'
    ]

    # 1. 找到所有训练文件
    train_files = glob.glob(os.path.join(TRAIN_DATA_FOLDER, '*.csv'))
    if len(train_files) == 0:
        print(f"未在 {TRAIN_DATA_FOLDER} 找到训练文件（.csv）")
        return None, None

    print(f"找到 {len(train_files)} 个训练文件，开始统计均值和标准差...")

    # 用于累积所有样本的 sum、sum of squares 和样本数
    feature_sum = None          # 特征和
    feature_sq_sum = None       # 特征平方和
    total_count = 0             # 所有样本行数

    for idx, file_path in enumerate(train_files, 1):
        file_name = os.path.basename(file_path)
        print(f"处理训练文件 {idx}/{len(train_files)}: {file_name}")

        try:
            # a. 读取并预处理数据（与训练/测试时一致）
            df = read_battery_data(file_path)
            if df.empty:
                print(f"⚠️ 文件 {file_name} 为空，跳过")
                continue

            # 只保留所需列，并做前向/后向填充
            df_processed = df[required_columns].ffill().bfill()

            if df_processed.isnull().values.any():
                print(f"⚠️ 文件 {file_name} 填充后仍有缺失值，跳过")
                continue

            # 转成 float32 的 numpy
            data = df_processed.to_numpy(dtype=np.float32)  # shape: (n_samples_i, n_features)
            n_i, n_features = data.shape

            if n_i == 0:
                print(f"⚠️ 文件 {file_name} 无有效数据行，跳过")
                continue

            # 初始化累积变量
            if feature_sum is None:
                feature_sum = np.zeros(n_features, dtype=np.float64)
                feature_sq_sum = np.zeros(n_features, dtype=np.float64)

            # 累加和、平方和和样本数
            feature_sum += np.sum(data, axis=0)
            feature_sq_sum += np.sum(data ** 2, axis=0)
            total_count += n_i

        except Exception as e:
            print(f"❌ 处理文件 {file_name} 时出错: {e}")
            continue

    if total_count == 0:
        print("❌ 没有有效训练数据，无法计算均值和标准差")
        return None, None

    # 2. 依据累积结果计算均值和标准差
    # mean = sum / N
    feature_mean = feature_sum / total_count

    # var = E[x^2] - (E[x])^2  = (sq_sum / N) - mean^2
    feature_var = feature_sq_sum / total_count - feature_mean ** 2
    # 数值上可能出现极小负数，clip 到 0
    feature_var = np.clip(feature_var, a_min=0.0, a_max=None)
    feature_std = np.sqrt(feature_var)

    print("\n===== 训练集特征均值 =====")
    for col, m in zip(required_columns, feature_mean):
        print(f"{col}: {m:.6f}")

    print("\n===== 训练集特征标准差 =====")
    for col, s in zip(required_columns, feature_std):
        print(f"{col}: {s:.6f}")

    return feature_mean, feature_std

if __name__ == "__main__":
    mean, std = compute_train_mean_std()
    if mean is not None:
        print("\n可以放到归一化层中的常量写法：\n")
        print("self.mean = tf.constant([", ", ".join(f"{m:.6f}" for m in mean), "], dtype=tf.float32)")
        print("self.std  = tf.constant([", ", ".join(f"{s:.6f}" for s in std), "], dtype=tf.float32)")