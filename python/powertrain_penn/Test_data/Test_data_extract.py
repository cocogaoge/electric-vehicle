## 该代码用于将数据文件夹里的训练数据copy10%的文件放进test_data文件夹里
import os
import pandas as pd
import numpy as np
import shutil

# 定义路径
train_data_path = r'D:\Data\0_Modena_L_powertrainData\Train_data'
test_data_path = r'/Test_data'

# 创建测试集目录，如果不存在
if not os.path.exists(test_data_path):
    os.makedirs(test_data_path)

# 获取训练数据中所有的 CSV 文件
csv_files = [f for f in os.listdir(train_data_path) if f.endswith('.csv')]

# 计算需要抽取的测试集文件数
num_test_files = int(len(csv_files) * 0.1)

# 随机选择文件
np.random.seed(42)  # 设置随机种子，以便结果可复现
test_files = np.random.choice(csv_files, num_test_files, replace=False)

# 移动文件到测试集目录
for file in test_files:
    shutil.copy(os.path.join(train_data_path, file), os.path.join(test_data_path, file))

print(f"抽取了 {num_test_files} 个文件作为测试集，并已移动到 {test_data_path}。")