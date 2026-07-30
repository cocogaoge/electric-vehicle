# 本代码用于powertrain模型的PINN化，即利用训练神经网络来实现powertrain模型的输出矫正
# powertrain模型的输出为动力系统的总功率输出、前电机功率输出、后电机功率输出、前电机冷却液输出温度、后电机冷却液输出温度
# 矫正量：电机产热到冷却液的传导系数beta
# 实车数据：
import os
# 强制 TensorFlow 使用 CPU
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
# 之后再导入 tensorflow
import random
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.keras import layers, Model, optimizers, regularizers
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from tqdm import tqdm

from read_eta_map_rpm import read_eta_map_rpm
from read_data import read_data
from powertrain import powertrain_step
# 获取当前脚本所在目录
current_dir = os.path.dirname(os.path.abspath(__file__))
# 构建指向目标子文件夹的相对路径
MAP_path = os.path.join(current_dir, 'MAP')
NNmodel_path = os.path.join(current_dir, 'NNmodel')
#Train_data_path = r"/home/work/liuhuimin5/workspace/powertrain_model/Train_data"
Train_data_path =os.path.join(current_dir, 'Train_data')

def set_seed(seed=42):
    """
    设置所有相关的随机种子，以确保实验的可复现性。
    """
    # 设置 Python 内置的随机种子
    random.seed(seed)
    # 设置 NumPy 的随机种子
    np.random.seed(seed)
    # 设置 TensorFlow 的随机种子
    tf.random.set_seed(seed)
    # 强制 TensorFlow 使用确定性的操作
    # 这可能会对性能产生轻微影响，但对于可复现性至关重要
    os.environ['TF_DETERMINISTIC_OPS'] = '1'
    # (可选) 设置 Python 哈希种子
    os.environ['PYTHONHASHSEED'] = str(seed)
    print(f"所有随机种子已固定为: {seed}")
# --- 在所有其他代码执行之前调用此函数 ---
SEED_VALUE = 40
set_seed(SEED_VALUE)

# 创建学习率调度器和早停法
reduce_lr = ReduceLROnPlateau(
    monitor='val_loss',  # 监控验证损失
    factor=0.5,          # Learning rate 降低的因子
    patience=5,          # 如果在 5 个 epoch 中没有改善
    min_lr=1e-6          # 最小学习率
)

early_stopping = EarlyStopping(
    monitor='val_loss',  # 监控验证损失
    patience=10,         # 在 10 个 epoch 内没有改善则停止训练
    restore_best_weights=True  # 返回最佳模型权重
)

def normalize(inputs, min_vals, max_vals):
    inputs = tf.convert_to_tensor(inputs)
    min_vals = tf.cast(min_vals, inputs.dtype)
    max_vals = tf.cast(max_vals, inputs.dtype)
    return (inputs - min_vals) / (max_vals - min_vals + 1e-8)

def prepare_data_and_get_min_max(dataframe):
    """返回各组特征的 min 和 max 值"""
    # 为每个输入组定义特征列
    features_F_in = ['v_tgt', 'Slope', 'SOC', 'P_Fmotor', 'Trq_Fmotor', 'Spd_Fmotor']  # 6个特征
    features_R_in = ['v_tgt', 'Slope', 'SOC', 'P_Rmotor', 'Trq_Rmotor', 'Spd_Rmotor']  # 6个特征
    features_Machine_EFF_in = ['v_tgt', 'Slope', 'SOC', 'Trq_Fmotor', 'Spd_Fmotor', 'Trq_Rmotor', 'Spd_Rmotor']  # 7个特征
    features_beta_in = ['v_tgt', 'SOC', 'ags_open', 'Tin_front', 'Tout_front', 'Tin_rear', 'Tout_rear']  # 7个特征
    features_Cp_F_in = ['v_tgt', 'Slope', 'Tin_front', 'Tout_front', 'T_Fmotor', 'mdot_front']  # 6个特征
    features_Cp_R_in = ['v_tgt', 'Slope', 'Tin_rear', 'Tout_rear', 'T_Rmotor', 'mdot_rear']  # 6个特征
    features_Aux_in = ['v_tgt', 'Ubat', 'Slope', 'SOC', 'ags_open', 'P_elec_tot', 'P_Fmotor', 'P_Rmotor']  # 8个特征


    # 计算最小值和最大值
    min_vals_F_in = dataframe[features_F_in].min(axis=0).to_numpy()
    max_vals_F_in = dataframe[features_F_in].max(axis=0).to_numpy()

    min_vals_R_in = dataframe[features_R_in].min(axis=0).to_numpy()
    max_vals_R_in = dataframe[features_R_in].max(axis=0).to_numpy()

    min_vals_Machine_EFF_in = dataframe[features_Machine_EFF_in].min(axis=0).to_numpy()
    max_vals_Machine_EFF_in = dataframe[features_Machine_EFF_in].max(axis=0).to_numpy()

    min_vals_beta_in = dataframe[features_beta_in].min(axis=0).to_numpy()
    max_vals_beta_in = dataframe[features_beta_in].max(axis=0).to_numpy()

    min_vals_Cp_F_in = dataframe[features_Cp_F_in].min(axis=0).to_numpy()
    max_vals_Cp_F_in = dataframe[features_Cp_F_in].max(axis=0).to_numpy()

    min_vals_Cp_R_in = dataframe[features_Cp_R_in].min(axis=0).to_numpy()
    max_vals_Cp_R_in = dataframe[features_Cp_R_in].max(axis=0).to_numpy()

    min_vals_Aux_in = dataframe[features_Aux_in].min(axis=0).to_numpy()
    max_vals_Aux_in = dataframe[features_Aux_in].max(axis=0).to_numpy()

    return (min_vals_F_in, max_vals_F_in,
            min_vals_R_in, max_vals_R_in,
            min_vals_Machine_EFF_in, max_vals_Machine_EFF_in,
            min_vals_beta_in, max_vals_beta_in,
            min_vals_Cp_F_in, max_vals_Cp_F_in,
            min_vals_Cp_R_in, max_vals_Cp_R_in,
            min_vals_Aux_in, max_vals_Aux_in)

class AuxTanhScale(layers.Layer):
    def __init__(self, pmax_kW=10.0, **kwargs):
        super().__init__(**kwargs)
        self.pmax_kW = pmax_kW

    def call(self, inputs):
        return self.pmax_kW * tf.math.tanh(inputs)

    def get_config(self):
        config = super().get_config()
        config.update({"pmax_kW": self.pmax_kW})
        return config

def load_file_list(list_path, root_dir):
    """
    从 txt 读取相对路径列表，并拼成绝对路径返回。
    txt 每行形如：long_win_300_step_100/xxx.csv
    """
    files = []
    with open(list_path, "r", encoding="utf-8") as f:
        for line in f:
            rel = line.strip()
            if not rel:
                continue
            abs_path = os.path.join(root_dir, rel)
            files.append(abs_path)
    return files

#构建多头的神经网络，依据相关性，来估计不同的参数
def build_powertrain_parameter_nn_multihead():
    # 前电机效率修正输入：V
    F_in = layers.Input(shape=(6,), name='FD_in')
    # 后电机效率修正输入：V
    R_in = layers.Input(shape=(6,), name='RD_in')
    # 机械效率修正输入：
    Machine_EFF_in = layers.Input(shape=(7,), name='Machine_EFF_in')
    # 电机导热系数：
    beta_in = layers.Input(shape=(7,), name='beta_in')
    # 前电机冷却液比热容输入：
    Cp_F_in = layers.Input(shape=(6,), name='Cp_F_in')
    # 后电机冷却液比热容输入：
    Cp_R_in = layers.Input(shape=(6,), name='Cp_R_in')
    # Aux 输入（聚合逆变器/附属负载）：复用 Machine_EFF_in 的特征或自行设计
    Aux_in = layers.Input(shape=(8,), name='Aux_in')

    # 头1：FD（小网络 + L2 正则）
    x1 = layers.Dense(128, activation='relu',
                      kernel_regularizer=regularizers.l2(1e-4))(F_in)
    x1 = layers.Dropout(0.3)(x1)  # Dropout生成层，降低过拟合
    x1 = layers.Dense(64, activation='relu',
                      kernel_regularizer=regularizers.l2(1e-4))(x1)
    x1 = layers.Dropout(0.3)(x1)  # 添加新的 Dropout 层以防止过拟合
    x1 = layers.Dense(32, activation='relu',
                      kernel_regularizer=regularizers.l2(1e-4))(x1)  # 新增的层
    raw_F = layers.Dense(1, activation=None, name='raw_F')(x1)

    # 头2：RD（网络 + L2 正则）
    x2 = layers.Dense(128, activation='relu',
                      kernel_regularizer=regularizers.l2(1e-4))(R_in)
    x2 = layers.Dropout(0.3)(x2)  # Dropout生成层，降低过拟合
    x2 = layers.Dense(64, activation='relu',
                      kernel_regularizer=regularizers.l2(1e-4))(x2)
    x2 = layers.Dropout(0.3)(x2)  # Dropout生成层，降低过拟合
    x2 = layers.Dense(32, activation='relu',
                      kernel_regularizer=regularizers.l2(1e-4))(x2)
    raw_R = layers.Dense(1, activation=None, name='raw_R')(x2)

    # 头3：Machine_EFF_in（小网络 + L2 正则）
    x3 = layers.Dense(128, activation='relu',
                      kernel_regularizer=regularizers.l2(1e-4))(Machine_EFF_in)
    x3 = layers.Dropout(0.3)(x3)  # Dropout生成层，降低过拟合
    x3 = layers.Dense(64, activation='relu',
                      kernel_regularizer=regularizers.l2(1e-4))(x3)
    x3 = layers.Dropout(0.3)(x3)  # Dropout生成层，降低过拟合
    x3 = layers.Dense(32, activation='relu',
                      kernel_regularizer=regularizers.l2(1e-4))(x3)
    raw_Machine_EFF = layers.Dense(1, activation=None, name='raw_Machine_EFF')(x3)

    # 头4：beta_in（小网络 + L2 正则）
    x4 = layers.Dense(128, activation='relu',
                      kernel_regularizer=regularizers.l2(1e-4))(beta_in)
    x4 = layers.Dropout(0.3)(x4)  # Dropout生成层，降低过拟合
    x4 = layers.Dense(64, activation='relu',
                      kernel_regularizer=regularizers.l2(1e-4))(x4)
    x4 = layers.Dropout(0.3)(x4)  # Dropout生成层，降低过拟合
    x4 = layers.Dense(32, activation='relu',
                      kernel_regularizer=regularizers.l2(1e-4))(x4)
    raw_beta = layers.Dense(1, activation=None, name='raw_beta')(x4)

    # 头5：Cp_F_in（小网络 + L2 正则）
    x5 = layers.Dense(128, activation='relu',
                      kernel_regularizer=regularizers.l2(1e-4))(Cp_F_in)
    x5 = layers.Dropout(0.3)(x5)  # Dropout生成层，降低过拟合
    x5 = layers.Dense(64, activation='relu',
                      kernel_regularizer=regularizers.l2(1e-4))(x5)
    x5 = layers.Dropout(0.3)(x5)  # Dropout生成层，降低过拟合
    x5 = layers.Dense(32, activation='relu',
                      kernel_regularizer=regularizers.l2(1e-4))(x5)
    raw_Cp_F = layers.Dense(1, activation=None, name='raw_Cp_F')(x5)

    # 头6：Cp_R_in（小网络 + L2 正则）
    x6 = layers.Dense(128, activation='relu',
                      kernel_regularizer=regularizers.l2(1e-4))(Cp_R_in)
    x6 = layers.Dropout(0.3)(x6)  # Dropout生成层，降低过拟合
    x6 = layers.Dense(64, activation='relu',
                      kernel_regularizer=regularizers.l2(1e-4))(x6)
    x6 = layers.Dropout(0.3)(x6)  # Dropout生成层，降低过拟合
    x6 = layers.Dense(32, activation='relu',
                      kernel_regularizer=regularizers.l2(1e-4))(x6)
    raw_Cp_R = layers.Dense(1, activation=None, name='raw_Cp_R')(x6)

    # 头7：Aux（聚合逆变器/附属负载），tanh 映射到 [-Pmax_kW, +Pmax_kW]
    Pmax_kW = 50.0
    x7 = layers.Dense(128, activation='relu', kernel_regularizer=regularizers.l2(1e-4))(Aux_in)
    x7 = layers.Dropout(0.3)(x7)  # Dropout生成层，降低过拟合
    x7 = layers.Dense(64, activation='relu', kernel_regularizer=regularizers.l2(1e-4))(x7)
    x7 = layers.Dropout(0.3)(x7)  # Dropout生成层，降低过拟合
    x7 = layers.Dense(32, activation='relu', kernel_regularizer=regularizers.l2(1e-4))(x7)
    raw_Aux = layers.Dense(1, activation=None, name='raw_Aux')(x7)
    # 原来是 Lambda(lambda r: Pmax_kW * tf.tanh(r))
    # 现在改为可序列化的自定义层
    Aux_Pack_extra_kW = AuxTanhScale(Pmax_kW, name='Aux_Pack_extra_kW')(raw_Aux)


    # 映射到物理范围
    s_raw_F = tf.math.sigmoid(raw_F)
    s_raw_R = tf.math.sigmoid(raw_R)
    s_raw_Machine_EFF = tf.math.sigmoid(raw_Machine_EFF)
    s_raw_beta = tf.math.sigmoid(raw_beta)
    s_raw_Cp_F = tf.math.sigmoid(raw_Cp_F)
    s_raw_Cp_R = tf.math.sigmoid(raw_Cp_R)

    # 参数范围（按需修改）
    Eff_Correct_F_l, Eff_Correct_F_u = 0.01, 1.03  # 前驱效率修正 系数相乘
    Eff_Correct_R_l, Eff_Correct_R_u = 0.01, 1.03  # 后驱效率修正 系数相乘
    Machine_EFF_l, Machine_EFF_u = 0.2, 1.036  # 机械传动效率 系数相乘
    beta_l, beta_u = 0.1, 0.99  # 电机冷却液回收废热效率beta 直接代替原本的固定值beta
    Cp_Correct_F_l, Cp_Correct_F_u = 0.1, 1.05  # 前电机冷却介质比热容的修正系数 系数相乘
    Cp_Correct_R_l, Cp_Correct_R_u = 0.1, 1.05  # 后电机冷却介质比热容的修正系数 系数相乘
    # 线性映射
    Eff_Correct_F = Eff_Correct_F_l + (Eff_Correct_F_u - Eff_Correct_F_l) * s_raw_F
    Eff_Correct_R = Eff_Correct_R_l + (Eff_Correct_R_u - Eff_Correct_R_l) * s_raw_R
    Machine_EFF = Machine_EFF_l + (Machine_EFF_u - Machine_EFF_l) * s_raw_Machine_EFF
    beta = beta_l + (beta_u - beta_l) * s_raw_beta
    Cp_Correct_F = Cp_Correct_F_l + (Cp_Correct_F_u - Cp_Correct_F_l) * s_raw_Cp_F
    Cp_Correct_R = Cp_Correct_R_l + (Cp_Correct_R_u - Cp_Correct_R_l) * s_raw_Cp_R


    params = layers.Concatenate(axis=-1)([
    Eff_Correct_F,
    Eff_Correct_R,
    Machine_EFF,
    beta,
    Cp_Correct_F,
    Cp_Correct_R,
    Aux_Pack_extra_kW  # (...,1)
    ])
    model = Model(
        inputs=[F_in, R_in, Machine_EFF_in, beta_in, Cp_F_in, Cp_R_in, Aux_in],
        outputs=params,
        name='powertrain_nn_model'
    )
    return model

# --- 构造神经网络 ---
# 构建多头神经网络
powertrain_nn_model = build_powertrain_parameter_nn_multihead()
#读取预训练好的网络继续训练
#powertrain_nn_model =  load_model(os.path.join(NNmodel_path, 'physics_informed_powertrain_model.h5'), compile=False)
#optimizer = optimizers.Adam(learning_rate=0.0001)
optimizer = optimizers.Adam(learning_rate=3e-4)
# ========= 准备车辆参数 ==============
# --------- 读取 map CSV 数据 -----------
front_drive_map = read_eta_map_rpm(os.path.join(MAP_path, 'Fmotor_Drveff.csv'))
front_brake_map = read_eta_map_rpm(os.path.join(MAP_path,'Fmotor_Brkeff.csv'))
rear_drive_map = read_eta_map_rpm(os.path.join(MAP_path,'Rmotor_Drveff.csv'))
rear_brake_map = read_eta_map_rpm(os.path.join(MAP_path,'Rmotor_Brkeff.csv'))
# --------- 动力总成参数 -----------
params = {
    'dt': 1.0,       # 步长 s
    'mass': 2483.0,       # 整车质量 kg
    'wheel_radius': 0.34,    # 车辆轮胎半径 m
    'Cd': 0.20,   # 基线Cd（AGS关小/闭合时）风阻系数
    'frontal_area': 2.47, # 迎风面积 m2
    'Coe_Energy_recovery' : 0.3,  # 制动能量回收系数
    'Crr': 0.010, # 滚动阻力系数
    'k_v': 0.6,
    "motors": [
        {
            "name": "Front",
            "i_fd": 9.913,
            "eta_gb": 0.965,
            "T_max": 338.0,    # 兜底硬限
            "T_min": -338.0,   # 兜底硬限（再生）
            "eta_map_drive": front_drive_map,  # 驱动效率
            "eta_map_brake": front_brake_map,  # 制动效率
            "share": 0.45,
            # === 外特性（示例：统一到电机轴侧，单位一致） ===
            "outer": {
                "w_grid":     np.array([0, 300, 650, 800, 1200, 1600, 2000, 2200]),        # rad/s
                "T_max_pos":  np.array([338, 338, 338, 275, 183, 137.5, 110, 100]),          # Nm（正扭矩上界）
                "T_max_neg":  -np.array([338, 338, 338, 275, 183, 137.5, 110, 100]),        # Nm（负扭矩下界）
            },
            "P_max_mech": 212e3,   # 机械功率上限，W（恒功率/弱磁区统一处理）
        },
        {
            "name": "Rear",
            "i_fd": 11.146,
            "eta_gb": 0.965,
            "T_max": 528.0,
            "T_min": -528.0,
            "eta_map_drive": rear_drive_map,  # 驱动效率
            "eta_map_brake": rear_brake_map,  # 制动效率
            "share": 0.55,
            "beta_cool": 0.8,
            "outer": {
                "w_grid":     np.array([0, 300, 545, 800, 1200, 1600, 2000, 2304]),
                "T_max_pos":  np.array([528, 528, 528, 360, 240, 180, 144, 125.0]),
                "T_max_neg":  -np.array([528, 528, 528, 360, 240, 180, 144, 125.0]),
            },
            "P_max_mech": 277e3,
        }
    ],
    'cp_cool': 3600.0,  # 冷却液比热容 J/(kg·K) 50%乙二醇-水
    'cp_front': 3600,   # 前轴冷却液比热容
    'cp_rear':  3600,   # 后轴冷却液比热容
    # AGS→ΔCd 插值表及限幅配置 ===
    # 说明：下面表 y 是 ΔCd（增量），单位为绝对Cd增量（示例值）。如果你的表给的是“绝对Cd”，把 is_delta 改为 False。
    'ags_table': {
        'x': [0, 6, 12, 18, 24, 36, 48, 60, 78, 90],                 # 开度刻度
        'y': [0, 0.001, 0.002, 0.004, 0.006, 0.009, 0.012, 0.017, 0.018, 0.018],  # 对应ΔCd
        'is_delta': True
        # 'is_delta': False
    },
    'cd_min': 0.05,
    'cd_max': 0.9,
}

# ========= 初始化状态表 =========
# sim_state = pd.DataFrame([{
#     'Ubat',
#     'v_tgt',
#     'Slope',
#     'Tin_front',
#     'Tin_rear' ,
#     'mdot_front' ,
#     'mdot_rear'  ,
#     'ags_open'  ,
#     'P_elec_tot',
#     'P_elec_f',
#     'P_elec_r',
#     'Tout_front',
#     'Tout_rear',
#     'Spd_Fmotor',
#     'Trq_Fmotor',
#     'Spd_Rmotor',
#     'Trq_Rmotor',
# }])
# 单个工况数据的训练函数
@tf.function
def train_on_single_sequence(sequence_tensor,
                             min_vals_F_in, max_vals_F_in,
                             min_vals_R_in, max_vals_R_in,
                             min_vals_Machine_EFF_in, max_vals_Machine_EFF_in,
                             min_vals_beta_in, max_vals_beta_in,
                             min_vals_Cp_F_in, max_vals_Cp_F_in,
                             min_vals_Cp_R_in, max_vals_Cp_R_in,
                             min_vals_Aux_in, max_vals_Aux_in):
    """
        对一个完整的序列（来自一个CSV文件）进行前向模拟和梯度更新。
        Args:
            sequence_tensor: 一个形状为 (T, F) 的张量，T是序列长度，F是特征数。
        """
    sequence_length = tf.shape(sequence_tensor)[0]
    with tf.GradientTape() as tape:
        # --- a. 初始化状态 ---
        # 从真实数据的第一步获取初始状态
        initial_real_data = sequence_tensor[0]
        Ubat = initial_real_data[3]  # 电池包的时变电压
        v_tgt = initial_real_data[1]  # 目标车速
        Slope = initial_real_data[2]  # 真实道路坡度
        Tin_front = initial_real_data[18]  # 前轴电机的冷却液输入温度
        Tin_rear = initial_real_data[20]  # 后轴电机的冷却液输入温度
        mdot_front = initial_real_data[24]  # 前回路质量流量（kg/s），直接控制变量
        mdot_rear = initial_real_data[25]  # 后回路质量流量（kg/s），直接控制变量
        ags_open = initial_real_data[17]   # 主动进气格栅开度
        P_elec_tot = initial_real_data[16]   #仿真的总功率
        P_elec_f = initial_real_data[10]    #仿真的前电机功率
        P_elec_r = initial_real_data[15]    #仿真的后电机功率
        Tout_front = initial_real_data[19]
        Tout_rear = initial_real_data[21]
        Spd_Fmotor = initial_real_data[6]
        Trq_Fmotor = initial_real_data[7]
        Spd_Rmotor = initial_real_data[11]
        Trq_Rmotor = initial_real_data[12]

        # 初始模拟状态元组
        sim_state = (Ubat, v_tgt, Slope, Tin_front, Tin_rear, mdot_front, mdot_rear, ags_open,P_elec_tot,P_elec_f,P_elec_r,Tout_front,Tout_rear,Spd_Fmotor,Trq_Fmotor,Spd_Rmotor,Trq_Rmotor)

        # 用于存储每一步仿真模拟结果的容器，总功率、前轴功率、后轴功率、前轴冷却液输出温度、后轴冷却液输出温度
        Sim_P_total = tf.TensorArray(tf.float32, size=sequence_length - 1)
        Sim_P_f = tf.TensorArray(tf.float32, size=sequence_length - 1)
        Sim_P_r = tf.TensorArray(tf.float32, size=sequence_length - 1)
        Sim_Tout_f = tf.TensorArray(tf.float32, size=sequence_length - 1)
        Sim_Tout_r = tf.TensorArray(tf.float32, size=sequence_length - 1)
        Sim_V = tf.TensorArray(tf.float32, size=sequence_length - 1)
        Sim_T_Fmotor = tf.TensorArray(tf.float32, size=sequence_length - 1)
        Sim_T_Rmotor = tf.TensorArray(tf.float32, size=sequence_length - 1)
        # --- b. 循环模拟整个序列 ---
        for t in tf.range(sequence_length - 1):
            # 获取外部提供的控制量（驱动量） Ubat v_tgt Tin_front Tin_rear mdot_front mdot_rear ags_open
            Ubat = sequence_tensor[t, 3]
            v_tgt = sequence_tensor[t, 1]
            v_next_true = sequence_tensor[t + 1, 1]  # 下一个时刻速度
            Slope = sequence_tensor[t, 2]
            Tin_front = sequence_tensor[t, 18]
            Tin_rear = sequence_tensor[t, 20]
            mdot_front = sequence_tensor[t, 24]
            mdot_rear = sequence_tensor[t, 25]
            ags_open = sequence_tensor[t, 17]
            Brk_masterCylinder_pressure = sequence_tensor[t, 27]  # 制动主缸压力
            Brk_Cylinder_pressure = sequence_tensor[t, 28]  # 制动气缸压力
            Tout_front = sequence_tensor[t, 19]
            Tout_rear = sequence_tensor[t, 21]
            P_total = sequence_tensor[t, 16]
            P_f = sequence_tensor[t, 10]
            T_f = sequence_tensor[t, 7]
            N_f = sequence_tensor[t, 6]
            P_r = sequence_tensor[t, 15]
            T_r = sequence_tensor[t, 12]
            N_r = sequence_tensor[t, 11]
            SOC= sequence_tensor[t, 5]
            T_Fmotor= sequence_tensor[t, 22]
            T_Rmotor= sequence_tensor[t, 23]



            # # 神经网络预测修正系数
            # F_in = normalize(tf.stack([v_tgt, Slope, SOC, P_f, T_f, N_f])[None, ...],min_vals_F_in, max_vals_F_in) # 6
            # # 电机效率修正输入：
            # #R_in = tf.stack([v_tgt, Slope, SOC, P_r, T_r, N_r])[None, ...]  # 6
            # R_in = normalize(tf.stack([v_tgt, Slope, SOC, P_r, T_r, N_f]), min_vals_R_in, max_vals_R_in)
            # # 机械效率修正输入：
            # #Machine_EFF_in = tf.stack([v_tgt, Slope, SOC, T_f, N_f, T_r, N_r])[None, ...]  # 7
            # Machine_EFF_in = normalize(tf.stack([v_tgt, Slope, SOC, T_f, N_f, T_r, N_f]), min_vals_Machine_EFF_in, max_vals_Machine_EFF_in)
            # # 电机导热系数：
            # #beta_in = tf.stack([v_tgt, SOC, ags_open,  Tin_front, Tout_front, Tin_rear, Tout_rear])[ None, ...]  # 7
            # beta_in = normalize(tf.stack([v_tgt, SOC, ags_open, Tin_front, Tout_front, Tin_rear, Tout_rear]), min_vals_beta_in, max_vals_beta_in)
            # # 前电机冷却液比热容输入：
            # #Cp_F_in = tf.stack([v_tgt, Slope, Tin_front, Tout_front, T_Fmotor, mdot_front])[None, ...]  # 6
            # Cp_F_in = normalize(tf.stack([v_tgt, Slope, Tin_front, Tout_front, T_f, mdot_front]), min_vals_Cp_F_in, max_vals_Cp_F_in)
            # # 后电机冷却液比热容输入：
            # #Cp_R_in = tf.stack([v_tgt, Slope, Tin_rear, Tout_rear, T_Rmotor, mdot_rear])[None, ...]  # 6
            # Cp_R_in = normalize(tf.stack([v_tgt, Slope, Tin_rear, Tout_rear, T_r, mdot_rear]), min_vals_Cp_R_in, max_vals_Cp_R_in)
            # # Aux_in（可以复用 Machine_EFF_in 的特征）
            # #Aux_in = tf.stack([v_tgt, Ubat, Slope, SOC, ags_open, P_total, P_f, P_r])[None, ...]  # 8
            # Aux_in = normalize(tf.stack([v_tgt, Ubat, Slope, SOC, ags_open, P_total, P_f, P_r]), min_vals_Aux_in, max_vals_Aux_in)
            # 数据归一化，并确保是正确的形状
            F_in = normalize(tf.expand_dims(tf.stack([v_tgt, Slope, SOC, P_f, T_f, N_f]), axis=0),
                             min_vals_F_in, max_vals_F_in)

            R_in = normalize(tf.expand_dims(tf.stack([v_tgt, Slope, SOC, P_r, T_r, N_r]), axis=0),
                             min_vals_R_in, max_vals_R_in)

            Machine_EFF_in = normalize(tf.expand_dims(tf.stack([v_tgt, Slope, SOC, T_f, N_f, T_r, N_r]), axis=0),
                                       min_vals_Machine_EFF_in, max_vals_Machine_EFF_in)

            beta_in = normalize(
                tf.expand_dims(tf.stack([v_tgt, SOC, ags_open, Tin_front, Tout_front, Tin_rear, Tout_rear]), axis=0),
                min_vals_beta_in, max_vals_beta_in)

            Cp_F_in = normalize(
                tf.expand_dims(tf.stack([v_tgt, Slope, Tin_front, Tout_front, T_f, mdot_front]), axis=0),
                min_vals_Cp_F_in, max_vals_Cp_F_in)

            Cp_R_in = normalize(tf.expand_dims(tf.stack([v_tgt, Slope, Tin_rear, Tout_rear, T_r, mdot_rear]), axis=0),
                                min_vals_Cp_R_in, max_vals_Cp_R_in)

            Aux_in = normalize(tf.expand_dims(tf.stack([v_tgt, Ubat, Slope, SOC, ags_open, P_total, P_f, P_r]), axis=0),
                               min_vals_Aux_in, max_vals_Aux_in)
            params_correct = powertrain_nn_model([F_in, R_in, Machine_EFF_in, beta_in, Cp_F_in, Cp_R_in, Aux_in])

            drivers = (Ubat, v_tgt, Slope, Tin_front, Tin_rear, mdot_front, mdot_rear, ags_open, Brk_masterCylinder_pressure, Brk_Cylinder_pressure, T_f, N_f, T_r, N_r, v_next_true)
            # 运行可微分物理模型，预测下一步状态
            sim_state = powertrain_step(sim_state, drivers, params_correct, params)
            # 记录模型计算出来的功率和温度
            Sim_P_total = Sim_P_total.write(t, sim_state[8])
            Sim_P_f = Sim_P_f.write(t, sim_state[9])
            Sim_P_r = Sim_P_r.write(t, sim_state[10])
            Sim_Tout_f = Sim_Tout_f.write(t, sim_state[11])
            Sim_Tout_r = Sim_Tout_r.write(t, sim_state[12])
            Sim_V = Sim_V.write(t, sim_state[1])
            Sim_T_Fmotor = Sim_T_Fmotor.write(t, sim_state[14])
            Sim_T_Rmotor = Sim_T_Rmotor.write(t, sim_state[16])
        # --- c. 计算总损失 ---
        # 将TensorArray转换为普通Tensor
        S_P_total = 0.001*(Sim_P_total.stack())
        S_P_f = 0.001*(Sim_P_f.stack())
        S_P_r = 0.001*(Sim_P_r.stack())
        S_Tout_f = Sim_Tout_f.stack()
        S_Tout_r = Sim_Tout_r.stack()
        S_P_V = Sim_V.stack()
        S_T_Fmotor = Sim_T_Fmotor.stack()
        S_T_Rmotor = Sim_T_Rmotor.stack()
        # 获取真实值（从时间步1开始，因为我们预测的是t+1的状态）
        ture_P_total = sequence_tensor[:-1, 16]
        ture_P_f = sequence_tensor[:-1, 10]
        ture_P_r = sequence_tensor[:-1, 15]
        ture_Tout_f = sequence_tensor[:-1, 19]
        ture_Tout_r = sequence_tensor[:-1, 21]
        ture_V = sequence_tensor[:-1, 1]
        ture_T_Fmotor = sequence_tensor[:-1,7]
        ture_T_Rmotor = sequence_tensor[:-1,12]
        # ture_P_total = sequence_tensor[1:, 16]
        # ture_P_f = sequence_tensor[1:, 10]
        # ture_P_r = sequence_tensor[1:, 15]
        # ture_Tout_f = sequence_tensor[1:, 19]
        # ture_Tout_r = sequence_tensor[1:, 21]
        # ture_V = sequence_tensor[1:, 1]
        # ture_T_Fmotor = sequence_tensor[:-1,7]
        # ture_T_Rmotor = sequence_tensor[:-1,12]
        # # 计算均方误差
        # loss_P_total = tf.reduce_mean(tf.square(S_P_total - ture_P_total))
        # loss_P_f = tf.reduce_mean(tf.square(S_P_f - ture_P_f))
        # loss_P_r = tf.reduce_mean(tf.square(S_P_r - ture_P_r))
        # loss_Tout_f = tf.reduce_mean(tf.square(S_Tout_f - ture_Tout_f))
        # loss_Tout_r = tf.reduce_mean(tf.square(S_Tout_r - ture_Tout_r))
        # # 加权总损失 (电压和温度的量级不同，需要加权)
        # loss_total = loss_P_total + loss_P_f + loss_P_r + loss_Tout_f + loss_Tout_r

        # 计算均方误差并取平方根
        loss_V = tf.sqrt(tf.reduce_mean(tf.square(S_P_V - ture_V)))
        loss_P_total = tf.sqrt(tf.reduce_mean(tf.square(S_P_total - ture_P_total)))
        loss_P_f = tf.sqrt(tf.reduce_mean(tf.square(S_P_f - ture_P_f)))
        loss_P_r = tf.sqrt(tf.reduce_mean(tf.square(S_P_r - ture_P_r)))
        loss_Tout_f = tf.sqrt(tf.reduce_mean(tf.square(S_Tout_f - ture_Tout_f)))
        loss_Tout_r = tf.sqrt(tf.reduce_mean(tf.square(S_Tout_r - ture_Tout_r)))
        loss_Trq_Fmotor = tf.sqrt(tf.reduce_mean(tf.square(S_T_Fmotor - ture_T_Fmotor)))
        loss_Trq_Rmotor = tf.sqrt(tf.reduce_mean(tf.square(S_T_Rmotor - ture_T_Rmotor)))
        # 加权总损失 (电压和温度的量级不同，需要加权)
        #loss_total = loss_V + loss_P_total + loss_P_f + loss_P_r + loss_Tout_f + loss_Tout_r + loss_Trq_Fmotor + loss_Trq_Rmotor
        loss_total = loss_P_total + loss_P_f + loss_P_r + 0.1*loss_Tout_f + 0.1*loss_Tout_r
    # --- d. 执行一次梯度更新 ---
    gradients = tape.gradient(loss_total, powertrain_nn_model.trainable_variables)
    # 梯度裁剪，防止梯度爆炸，这对于RNN和长序列模拟很有帮助
    gradients, _ = tf.clip_by_global_norm(gradients, 1.0)
    optimizer.apply_gradients(zip(gradients, powertrain_nn_model.trainable_variables))
    return loss_total, loss_V, loss_P_total, loss_P_f, loss_P_r, loss_Tout_f, loss_Tout_r, loss_Trq_Fmotor, loss_Trq_Rmotor

@tf.function
def eval_on_single_sequence(sequence_tensor,
                            min_vals_F_in, max_vals_F_in,
                            min_vals_R_in, max_vals_R_in,
                            min_vals_Machine_EFF_in, max_vals_Machine_EFF_in,
                            min_vals_beta_in, max_vals_beta_in,
                            min_vals_Cp_F_in, max_vals_Cp_F_in,
                            min_vals_Cp_R_in, max_vals_Cp_R_in,
                            min_vals_Aux_in, max_vals_Aux_in):
    """
    验证用：对一个完整序列做前向推理，计算各项 loss，但不更新参数。
    返回同 train_on_single_sequence 一样的各项 loss。
    """
    sequence_length = tf.shape(sequence_tensor)[0]

    # --- a. 初始化状态 ---
    initial_real_data = sequence_tensor[0]
    Ubat = initial_real_data[3]  # 电池包电压
    v_tgt = initial_real_data[1]  # 目标车速
    Slope = initial_real_data[2]  # 道路坡度
    Tin_front = initial_real_data[18]  # 前轴冷却液入口温度
    Tin_rear = initial_real_data[20]   # 后轴冷却液入口温度
    mdot_front = initial_real_data[24]  # 前回路质量流量
    mdot_rear = initial_real_data[25]   # 后回路质量流量
    ags_open = initial_real_data[17]    # AGS 开度
    P_elec_tot = initial_real_data[16]  # 总功率
    P_elec_f = initial_real_data[10]    # 前电机功率
    P_elec_r = initial_real_data[15]    # 后电机功率
    Tout_front = initial_real_data[19]
    Tout_rear = initial_real_data[21]
    Spd_Fmotor = initial_real_data[6]
    Trq_Fmotor = initial_real_data[7]
    Spd_Rmotor = initial_real_data[11]
    Trq_Rmotor = initial_real_data[12]

    sim_state = (Ubat, v_tgt, Slope,
                 Tin_front, Tin_rear,
                 mdot_front, mdot_rear,
                 ags_open,
                 P_elec_tot, P_elec_f, P_elec_r,
                 Tout_front, Tout_rear,
                 Spd_Fmotor, Trq_Fmotor,
                 Spd_Rmotor, Trq_Rmotor)

    # 结果缓冲区
    Sim_P_total = tf.TensorArray(tf.float32, size=sequence_length - 1)
    Sim_P_f = tf.TensorArray(tf.float32, size=sequence_length - 1)
    Sim_P_r = tf.TensorArray(tf.float32, size=sequence_length - 1)
    Sim_Tout_f = tf.TensorArray(tf.float32, size=sequence_length - 1)
    Sim_Tout_r = tf.TensorArray(tf.float32, size=sequence_length - 1)
    Sim_V = tf.TensorArray(tf.float32, size=sequence_length - 1)
    Sim_T_Fmotor = tf.TensorArray(tf.float32, size=sequence_length - 1)
    Sim_T_Rmotor = tf.TensorArray(tf.float32, size=sequence_length - 1)

    # --- b. 循环模拟整个序列 ---
    for t in tf.range(sequence_length - 1):
        # 外部控制量
        Ubat = sequence_tensor[t, 3]
        v_tgt = sequence_tensor[t, 1]
        v_next_true = sequence_tensor[t + 1, 1]  # 下一个时刻速度
        Slope = sequence_tensor[t, 2]
        Tin_front = sequence_tensor[t, 18]
        Tin_rear = sequence_tensor[t, 20]
        mdot_front = sequence_tensor[t, 24]
        mdot_rear = sequence_tensor[t, 25]
        ags_open = sequence_tensor[t, 17]
        Brk_masterCylinder_pressure = sequence_tensor[t, 27]
        Brk_Cylinder_pressure = sequence_tensor[t, 28]
        # 神经网络输入相关量
        Tout_front = sequence_tensor[t, 19]
        Tout_rear = sequence_tensor[t, 21]
        P_total = sequence_tensor[t, 16]
        P_f = sequence_tensor[t, 10]
        T_f = sequence_tensor[t, 7]
        N_f = sequence_tensor[t, 6]
        P_r = sequence_tensor[t, 15]
        T_r = sequence_tensor[t, 12]
        N_r = sequence_tensor[t, 11]
        SOC = sequence_tensor[t, 5]
        T_Fmotor = sequence_tensor[t, 22]
        T_Rmotor = sequence_tensor[t, 23]

        # # 神经网络预测修正系数
        # #F_in = tf.stack([v_tgt, Slope, SOC, P_f, T_f, N_f])[None, ...]  # 6
        # F_in = normalize(tf.stack([v_tgt, Slope, SOC, P_f, T_f, N_f]), min_vals_F_in, max_vals_F_in)
        # # 电机效率修正输入：
        # #R_in = tf.stack([v_tgt, Slope, SOC, P_r, T_r, N_r])[None, ...]  # 6
        # R_in = normalize(tf.stack([v_tgt, Slope, SOC, P_r, T_r, N_f]), min_vals_R_in, max_vals_R_in)
        # # 机械效率修正输入：
        # #Machine_EFF_in = tf.stack([v_tgt, Slope, SOC, T_f, N_f, T_r, N_r])[None, ...]  # 7
        # Machine_EFF_in = normalize(tf.stack([v_tgt, Slope, SOC, T_f, N_f, T_r, N_f]), min_vals_Machine_EFF_in, max_vals_Machine_EFF_in)
        # # 电机导热系数：
        # #beta_in = tf.stack([v_tgt, SOC, ags_open,  Tin_front, Tout_front, Tin_rear, Tout_rear])[ None, ...]  # 7
        # beta_in = normalize(tf.stack([v_tgt, SOC, ags_open, Tin_front, Tout_front, Tin_rear, Tout_rear]), min_vals_beta_in, max_vals_beta_in)
        # # 前电机冷却液比热容输入：
        # #Cp_F_in = tf.stack([v_tgt, Slope, Tin_front, Tout_front, T_Fmotor, mdot_front])[None, ...]  # 6
        # Cp_F_in = normalize(tf.stack([v_tgt, Slope, Tin_front, Tout_front, T_f, mdot_front]), min_vals_Cp_F_in, max_vals_Cp_F_in)
        # # 后电机冷却液比热容输入：
        # #Cp_R_in = tf.stack([v_tgt, Slope, Tin_rear, Tout_rear, T_Rmotor, mdot_rear])[None, ...]  # 6
        # Cp_R_in = normalize(tf.stack([v_tgt, Slope, Tin_rear, Tout_rear, T_r, mdot_rear]), min_vals_Cp_R_in, max_vals_Cp_R_in)
        # # Aux_in（可以复用 Machine_EFF_in 的特征）
        # #Aux_in = tf.stack([v_tgt, Ubat, Slope, SOC, ags_open, P_total, P_f, P_r])[None, ...]  # 8
        # Aux_in = normalize(tf.stack([v_tgt, Ubat, Slope, SOC, ags_open, P_total, P_f, P_r]), min_vals_Aux_in, max_vals_Aux_in)

        # 数据归一化，并确保是正确的形状
        F_in = normalize(tf.expand_dims(tf.stack([v_tgt, Slope, SOC, P_f, T_f, N_f]), axis=0),
                         min_vals_F_in, max_vals_F_in)

        R_in = normalize(tf.expand_dims(tf.stack([v_tgt, Slope, SOC, P_r, T_r, N_r]), axis=0),
                         min_vals_R_in, max_vals_R_in)

        Machine_EFF_in = normalize(tf.expand_dims(tf.stack([v_tgt, Slope, SOC, T_f, N_f, T_r, N_r]), axis=0),
                                   min_vals_Machine_EFF_in, max_vals_Machine_EFF_in)

        beta_in = normalize(
            tf.expand_dims(tf.stack([v_tgt, SOC, ags_open, Tin_front, Tout_front, Tin_rear, Tout_rear]), axis=0),
            min_vals_beta_in, max_vals_beta_in)

        Cp_F_in = normalize(tf.expand_dims(tf.stack([v_tgt, Slope, Tin_front, Tout_front, T_f, mdot_front]), axis=0),
                            min_vals_Cp_F_in, max_vals_Cp_F_in)

        Cp_R_in = normalize(tf.expand_dims(tf.stack([v_tgt, Slope, Tin_rear, Tout_rear, T_r, mdot_rear]), axis=0),
                            min_vals_Cp_R_in, max_vals_Cp_R_in)

        Aux_in = normalize(tf.expand_dims(tf.stack([v_tgt, Ubat, Slope, SOC, ags_open, P_total, P_f, P_r]), axis=0),
                           min_vals_Aux_in, max_vals_Aux_in)

        params_correct = powertrain_nn_model([F_in, R_in, Machine_EFF_in, beta_in, Cp_F_in, Cp_R_in, Aux_in])
        drivers = (Ubat, v_tgt, Slope,
                   Tin_front, Tin_rear,
                   mdot_front, mdot_rear,
                   ags_open,
                   Brk_masterCylinder_pressure, Brk_Cylinder_pressure,
                   T_f, N_f, T_r, N_r,
                   v_next_true)

        # 物理模型一步
        sim_state = powertrain_step(sim_state, drivers, params_correct, params)

        Sim_P_total = Sim_P_total.write(t, sim_state[8])
        Sim_P_f = Sim_P_f.write(t, sim_state[9])
        Sim_P_r = Sim_P_r.write(t, sim_state[10])
        Sim_Tout_f = Sim_Tout_f.write(t, sim_state[11])
        Sim_Tout_r = Sim_Tout_r.write(t, sim_state[12])
        Sim_V = Sim_V.write(t, sim_state[1])
        Sim_T_Fmotor = Sim_T_Fmotor.write(t, sim_state[14])
        Sim_T_Rmotor = Sim_T_Rmotor.write(t, sim_state[16])

    # --- c. 计算损失 ---
    S_P_total = 0.001 * (Sim_P_total.stack())
    S_P_f = 0.001 * (Sim_P_f.stack())
    S_P_r = 0.001 * (Sim_P_r.stack())
    S_Tout_f = Sim_Tout_f.stack()
    S_Tout_r = Sim_Tout_r.stack()
    S_P_V = Sim_V.stack()
    S_T_Fmotor = Sim_T_Fmotor.stack()
    S_T_Rmotor = Sim_T_Rmotor.stack()

    ture_P_total = sequence_tensor[1:, 16]
    ture_P_f = sequence_tensor[1:, 10]
    ture_P_r = sequence_tensor[1:, 15]
    ture_Tout_f = sequence_tensor[1:, 19]
    ture_Tout_r = sequence_tensor[1:, 21]
    ture_V = sequence_tensor[1:, 1]
    ture_T_Fmotor = sequence_tensor[1:, 7]
    ture_T_Rmotor = sequence_tensor[1:, 12]

    loss_V = tf.sqrt(tf.reduce_mean(tf.square(S_P_V - ture_V)))
    loss_P_total = tf.sqrt(tf.reduce_mean(tf.square(S_P_total - ture_P_total)))
    loss_P_f = tf.sqrt(tf.reduce_mean(tf.square(S_P_f - ture_P_f)))
    loss_P_r = tf.sqrt(tf.reduce_mean(tf.square(S_P_r - ture_P_r)))
    loss_Tout_f = tf.sqrt(tf.reduce_mean(tf.square(S_Tout_f - ture_Tout_f)))
    loss_Tout_r = tf.sqrt(tf.reduce_mean(tf.square(S_Tout_r - ture_Tout_r)))
    loss_Trq_Fmotor = tf.sqrt(tf.reduce_mean(tf.square(S_T_Fmotor - ture_T_Fmotor)))
    loss_Trq_Rmotor = tf.sqrt(tf.reduce_mean(tf.square(S_T_Rmotor - ture_T_Rmotor)))

    loss_total = loss_P_total + loss_P_f + loss_P_r + 0.1*loss_Tout_f + 0.1*loss_Tout_r

    return (loss_total, loss_V, loss_P_total, loss_P_f, loss_P_r,
            loss_Tout_f, loss_Tout_r, loss_Trq_Fmotor, loss_Trq_Rmotor)


# ————————————————主训练循环，从所有数据样本中抽样进行神经网络的训练————————————————
EPOCHS = 10   # 是指将整个文件夹内的所有csv文件都训练2遍
debug_data_to_plot = None
stop_training_flag = False
# 根据 txt 文件加载训练/验证样本列表（相对路径 -> 绝对路径）
train_list_path = os.path.join(Train_data_path, "train_files.txt")
val_list_path = os.path.join(Train_data_path, "val_files.txt")

train_files = load_file_list(train_list_path, Train_data_path)
val_files = load_file_list(val_list_path, Train_data_path)

print("训练样本数:", len(train_files))
print("验证样本数:", len(val_files))

# 读取所有训练数据并准备最小值和最大值
all_train_data = []
for file in train_files:
    df = read_data(file)
    all_train_data.append(df)
all_train_data = pd.concat(all_train_data)
# 计算最小值和最大值
min_vals_F_in, max_vals_F_in, min_vals_R_in, max_vals_R_in, \
min_vals_Machine_EFF_in, max_vals_Machine_EFF_in, min_vals_beta_in, max_vals_beta_in, \
min_vals_Cp_F_in, max_vals_Cp_F_in, min_vals_Cp_R_in, max_vals_Cp_R_in, \
min_vals_Aux_in, max_vals_Aux_in = prepare_data_and_get_min_max(all_train_data)
# 创建字典用于存储每个损失和分量损失
loss_history = {
    'train_total_loss': [],
    'train_V_loss': [],
    'train_P_total_loss': [],
    'train_P_f_loss': [],
    'train_P_r_loss': [],
    'train_Tout_f_loss': [],
    'train_Tout_r_loss': [],
    'val_total_loss': [],
    'val_V_loss': [],
    'val_P_total_loss': [],
    'val_P_f_loss': [],
    'val_P_r_loss': [],
    'val_Tout_f_loss': [],
    'val_Tout_r_loss': [],
    # 记录每个 epoch 的平均损失，便于学习率调度与早停判断
    'epoch_train_avg_loss': [],
    'epoch_val_avg_loss': [],
    'epoch_lr': [],
}
# 学习率调度与早停相关参数与状态
best_val_loss = float('inf')      # 监控的指标：验证平均损失的最优值
epochs_since_improve = 0          # 自上次改善以来经历的 epoch 数（用于 ReduceLROnPlateau 和 EarlyStopping）
min_delta = 1e-4                  # 判定改善的最小变化（防止浮点微小变化干扰判断）
# ReduceLROnPlateau 参数
lr_factor = 0.5                   # 学习率降低因子
lr_patience = 3                   # 学习率降低的耐心值（多少个 epoch 未改善就降 lr）
min_lr = 1e-6                     # 学习率下限
# EarlyStopping 参数
es_patience = 3                   # 早停的耐心值（多少个 epoch 未改善就早停）
best_model_path = os.path.join(NNmodel_path, 'best_model_for_es.keras')  # [新增] 保存最优模型的路径
# 打印初始学习率（你之前已定义 optimizer = optimizers.Adam(learning_rate=0.0001)）
try:
    current_lr = float(optimizer.learning_rate.numpy())
except Exception:
    # 某些版本是 schedule 或不是 tf.Variable
    current_lr = float(tf.keras.backend.get_value(optimizer.learning_rate))
print(f"初始学习率: {current_lr:.6f}")

for epoch in range(EPOCHS):
    print(f"\n{'=' * 20} Epoch {epoch + 1}/{EPOCHS} {'=' * 20}")
    # ================= 训练阶段 =================
    random.shuffle(train_files)
    pbar = tqdm(train_files, desc=f"Epoch {epoch + 1} 训练中")

    epoch_total_loss = 0.0
    epoch_loss_V = 0.0
    epoch_P_total_loss = 0.0
    epoch_P_f_loss = 0.0
    epoch_P_r_loss = 0.0
    epoch_Tout_f_loss = 0.0
    epoch_Tout_r_loss = 0.0
    epoch_Trq_Fmotor_loss = 0.0
    epoch_Trq_Rmotor_loss = 0.0

    # 初始化 x_train 和 y_train 列表
    x_train = []
    y_train = []

    # 注意：required_columns 在训练和验证都一样，用同一份
    required_columns = ['ts', 'v_tgt', 'Slope', 'Ubat', 'Ibat', 'SOC',
                        'Spd_Fmotor', 'Trq_Fmotor', 'Cur_Fmotor','U_Fmotor','P_Fmotor',
                        'Spd_Rmotor', 'Trq_Rmotor', 'Cur_Rmotor', 'U_Rmotor',
                        'P_Rmotor','P_elec_tot', 'ags_open',
                        'Tin_front', 'Tout_front', 'Tin_rear', 'Tout_rear',
                        'T_Fmotor', 'T_Rmotor',
                        'mdot_front', 'mdot_rear',
                        'Tout_Batt',
                        'Brk_masterCylinder_pressure','Brk_Cylinder_pressure']

    for i, file_path in enumerate(pbar):
        try:
            real_data_df = read_data(file_path)

            if real_data_df.empty:
                continue

            processed_df = real_data_df[required_columns]

            processed_df = processed_df.ffill().bfill()
            if processed_df.isnull().values.any():
                print(f"文件 {os.path.basename(file_path)} 填充后仍有缺失值，已跳过。")
                continue

            sequence_tensor = tf.convert_to_tensor(processed_df.to_numpy(dtype=np.float32))
            loss_total, loss_V, loss_P_total, loss_P_f, loss_P_r, \
            loss_Tout_f, loss_Tout_r, loss_Trq_Fmotor, loss_Trq_Rmotor = \
                train_on_single_sequence(sequence_tensor,
                                         min_vals_F_in, max_vals_F_in,
                                         min_vals_R_in, max_vals_R_in,
                                         min_vals_Machine_EFF_in, max_vals_Machine_EFF_in,
                                         min_vals_beta_in, max_vals_beta_in,
                                         min_vals_Cp_F_in, max_vals_Cp_F_in,
                                         min_vals_Cp_R_in, max_vals_Cp_R_in,
                                         min_vals_Aux_in, max_vals_Aux_in)

            cur_total_loss = float(loss_total.numpy())
            cur_loss_V = float(loss_V.numpy())
            cur_P_total_loss = float(loss_P_total.numpy())
            cur_P_f_loss = float(loss_P_f.numpy())
            cur_P_r_loss = float(loss_P_r.numpy())
            cur_Tout_f_loss = float(loss_Tout_f.numpy())
            cur_Tout_r_loss = float(loss_Tout_r.numpy())
            cur_Trq_Fmotor_loss = float(loss_Trq_Fmotor.numpy())
            cur_Trq_Rmotor_loss = float(loss_Trq_Rmotor.numpy())

            epoch_total_loss += float(loss_total.numpy())
            epoch_loss_V += float(loss_V.numpy())
            epoch_P_total_loss += float(loss_P_total.numpy())
            epoch_P_f_loss += float(loss_P_f.numpy())
            epoch_P_r_loss += float(loss_P_r.numpy())
            epoch_Tout_f_loss += float(loss_Tout_f.numpy())
            epoch_Tout_r_loss += float(loss_Tout_r.numpy())
            epoch_Trq_Fmotor_loss += float(loss_Trq_Fmotor.numpy())
            epoch_Trq_Rmotor_loss += float(loss_Trq_Rmotor.numpy())

            # 记录分量损失
            loss_history['train_total_loss'].append(float(loss_total.numpy()))
            loss_history['train_V_loss'].append(float(loss_V.numpy()))
            loss_history['train_P_total_loss'].append(float(loss_P_total.numpy()))
            loss_history['train_P_f_loss'].append(float(loss_P_f.numpy()))
            loss_history['train_P_r_loss'].append(float(loss_P_r.numpy()))
            loss_history['train_Tout_f_loss'].append(float(loss_Tout_f.numpy()))
            loss_history['train_Tout_r_loss'].append(float(loss_Tout_r.numpy()))

            pbar.set_postfix({
                'CLoss': f'{cur_total_loss:.4f}',
                'Cv': f'{cur_loss_V:.4f}',
                'CP_total': f'{cur_P_total_loss:.4f}',
                'CPf': f'{cur_P_f_loss:.4f}',
                'CPr': f'{cur_P_r_loss:.4f}',
                'CTout_f': f'{cur_Tout_f_loss:.4f}',
                'CTout_r': f'{cur_Tout_r_loss:.4f}',
                'CTrq_F': f'{cur_Trq_Fmotor_loss:.4f}',
                'CTrq_R': f'{cur_Trq_Rmotor_loss:.4f}',
                'ALoss': f'{epoch_total_loss / (i + 1):.4f}',
                'Av': f'{epoch_loss_V / (i + 1):.4f}',
                #'APtot': f'{epoch_P_total_loss / (i + 1):.4f}',
                'AP_f': f'{epoch_P_f_loss / (i + 1):.4f}',
                'AP_r': f'{epoch_P_r_loss / (i + 1):.4f}',
                'ATout_f': f'{epoch_Tout_f_loss / (i + 1):.4f}',
                'ATout_r': f'{epoch_Tout_r_loss / (i + 1):.4f}',
                #'ATrq_F': f'{epoch_Trq_Fmotor_loss / (i + 1):.4f}',
                #'ATrq_R': f'{epoch_Trq_Rmotor_loss / (i + 1):.4f}',
            })

        except Exception as e:
            print(f"\n处理训练文件 {os.path.basename(file_path)} 时发生错误: {e}")

    # ================= 验证阶段 =================
    val_total_loss = 0.0
    val_loss_V = 0.0
    val_P_total_loss = 0.0
    val_P_f_loss = 0.0
    val_P_r_loss = 0.0
    val_Tout_f_loss = 0.0
    val_Tout_r_loss = 0.0
    val_Trq_Fmotor_loss = 0.0
    val_Trq_Rmotor_loss = 0.0
    val_count = 0

    for file_path in val_files:
        try:
            real_data_df = read_data(file_path)
            if real_data_df.empty:
                continue

            processed_df = real_data_df[required_columns]
            processed_df = processed_df.ffill().bfill()
            if processed_df.isnull().values.any():
                # 有缺失值就跳过这条验证样本
                continue

            sequence_tensor = tf.convert_to_tensor(processed_df.to_numpy(dtype=np.float32))

            loss_total, loss_V, loss_P_total, loss_P_f, loss_P_r, \
            loss_Tout_f, loss_Tout_r, loss_Trq_Fmotor, loss_Trq_Rmotor = \
                eval_on_single_sequence(sequence_tensor,
                                         min_vals_F_in, max_vals_F_in,
                                         min_vals_R_in, max_vals_R_in,
                                         min_vals_Machine_EFF_in, max_vals_Machine_EFF_in,
                                         min_vals_beta_in, max_vals_beta_in,
                                         min_vals_Cp_F_in, max_vals_Cp_F_in,
                                         min_vals_Cp_R_in, max_vals_Cp_R_in,
                                         min_vals_Aux_in, max_vals_Aux_in)


            val_total_loss += float(loss_total.numpy())
            val_loss_V += float(loss_V.numpy())
            val_P_total_loss += float(loss_P_total.numpy())
            val_P_f_loss += float(loss_P_f.numpy())
            val_P_r_loss += float(loss_P_r.numpy())
            val_Tout_f_loss += float(loss_Tout_f.numpy())
            val_Tout_r_loss += float(loss_Tout_r.numpy())
            val_Trq_Fmotor_loss += float(loss_Trq_Fmotor.numpy())
            val_Trq_Rmotor_loss += float(loss_Trq_Rmotor.numpy())
            val_count += 1

            # 记录验证损失
            loss_history['val_total_loss'].append(float(loss_total.numpy()))
            loss_history['val_V_loss'].append(float(loss_V.numpy()))
            loss_history['val_P_total_loss'].append(float(loss_P_total.numpy()))
            loss_history['val_P_f_loss'].append(float(loss_P_f.numpy()))
            loss_history['val_P_r_loss'].append(float(loss_P_r.numpy()))
            loss_history['val_Tout_f_loss'].append(float(loss_Tout_f.numpy()))
            loss_history['val_Tout_r_loss'].append(float(loss_Tout_r.numpy()))


        except Exception as e:
            print(f"\n处理验证文件 {os.path.basename(file_path)} 时发生错误: {e}")

    # ================= 打印 epoch 总结 =================
    train_avg_loss = epoch_total_loss / max(1, len(train_files))
    if val_count > 0:
        val_avg_loss = val_total_loss / val_count
        print(f"Epoch {epoch + 1} 结束: "
              f"Train Avg Loss={train_avg_loss:.4f}, "
              f"Val Avg Loss={val_avg_loss:.4f}")
    else:
        # 如果没有有效的验证样本记录损失
        val_avg_loss = None
        print(f"Epoch {epoch + 1} 结束: "
              f"Train Avg Loss={train_avg_loss:.4f}, "
              f"Val: 无有效样本")

    # 记录 epoch 级别的平均损失与学习率
    loss_history['epoch_train_avg_loss'].append(train_avg_loss)
    loss_history['epoch_val_avg_loss'].append(val_avg_loss)
    try:
        current_lr = float(optimizer.learning_rate.numpy())
    except Exception:
        current_lr = float(tf.keras.backend.get_value(optimizer.learning_rate))
    loss_history['epoch_lr'].append(current_lr)

    # 记录 epoch 级别的平均损失与学习率
    loss_history['epoch_train_avg_loss'].append(train_avg_loss)
    loss_history['epoch_val_avg_loss'].append(val_avg_loss)
    try:
        current_lr = float(optimizer.learning_rate.numpy())
    except Exception:
        current_lr = float(tf.keras.backend.get_value(optimizer.learning_rate))
    loss_history['epoch_lr'].append(current_lr)

    # 学习率调度：ReduceLROnPlateau
    improved = (best_val_loss - val_avg_loss) > min_delta
    if val_count > 0:
        if improved:
            best_val_loss = val_avg_loss
            epochs_since_improve = 0
            # 保存当前最佳模型，用于早停后恢复
            try:
                powertrain_nn_model.save(best_model_path)
                print(f"[LR/ES] 验证损失改善，保存最佳模型到: {best_model_path}")
            except Exception as e:
                print(f"[LR/ES] 保存最佳模型失败: {e}")
        else:
            epochs_since_improve += 1
            # [新增] 如果长时间未改善，降低学习率
            if epochs_since_improve >= lr_patience:
                try:
                    current_lr = float(optimizer.learning_rate.numpy())
                except Exception:
                    current_lr = float(tf.keras.backend.get_value(optimizer.learning_rate))
                new_lr = max(current_lr * lr_factor, min_lr)
                if new_lr < current_lr - 1e-12:
                    try:
                        optimizer.learning_rate.assign(new_lr)
                    except Exception:
                        tf.keras.backend.set_value(optimizer.learning_rate, new_lr)
                    print(f"[LR] 验证损失未改善 {epochs_since_improve} 个 epoch，学习率由 {current_lr:.6f} 降至 {new_lr:.6f}")
                epochs_since_improve = 0  # 重置耐心计数（常见实现也可不重置，根据需求）

            # 早停法：若超过 es_patience 未改善，停止训练并恢复最佳权重
            if epochs_since_improve >= es_patience:
                stop_training_flag = True
                print(f"[EarlyStopping] 验证损失在 {es_patience} 个 epoch 内未改善，提前停止训练。")
                # 尝试恢复最佳模型权重
                try:
                    restored_model = tf.keras.models.load_model(best_model_path, compile=False)
                    # 将权重拷贝回当前模型（保持对象与优化器不变）
                    powertrain_nn_model.set_weights(restored_model.get_weights())
                    print(f"[EarlyStopping] 已恢复最佳权重自 {best_model_path}")
                except Exception as e:
                    print(f"[EarlyStopping] 恢复最佳权重失败: {e}")
                break  # 退出 epoch 循环
# --- 训练结束后 ---
if not stop_training_flag:
    print("\n训练完成！")
    powertrain_nn_model.save('physics_informed_powertrain_model_11.keras')
    print("模型已保存。")
else:
    print("\n训练因触发条件而提前终止。")

# 在写入CSV之前，确保所有列表的长度一致
max_length = max(len(loss_history['train_total_loss']), len(loss_history['val_total_loss']))
for key in loss_history.keys():
    while len(loss_history[key]) < max_length:
        loss_history[key].append(None)  # 填充 None 以保持长度一致
# 将损失历史数据写入CSV
pd.DataFrame(loss_history).to_csv('loss_history_11.csv', index=False)
print("已写入 loss_history_11.csv")

