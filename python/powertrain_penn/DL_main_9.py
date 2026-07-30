# 本代码用于powertrain模型的PINN化：在原有端到端训练基础上，加入物理先验与时间平滑正则
# 输出：动力系统总功率、前后电机功率、前后冷却出水温度
# 矫正参数：Eff_Correct_F, Eff_Correct_R, Machine_EFF, beta, Cp_Correct_F, Cp_Correct_R, Aux_Pack_extra_kW

import os
# 强制 TensorFlow 使用 CPU（如需GPU请注释掉下一行）
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

import tensorflow as tf
import numpy as np
import pandas as pd
from tensorflow.keras import layers, Model, optimizers, regularizers
from tensorflow.keras.models import load_model
import glob
import random
from tqdm import tqdm
import matplotlib
from read_eta_map_rpm import read_eta_map_rpm
from read_data import read_data
from powertrain import powertrain_step
from tensorflow import keras
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau

# 获取当前脚本所在目录
current_dir = os.path.dirname(os.path.abspath(__file__))
MAP_path = os.path.join(current_dir, 'MAP')
NNmodel_path = os.path.join(current_dir, 'NNmodel')
Train_data_path = os.path.join(current_dir, 'Train_data')

def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)
    os.environ['TF_DETERMINISTIC_OPS'] = '1'
    os.environ['PYTHONHASHSEED'] = str(seed)
    print(f"所有随机种子已固定为: {seed}")

SEED_VALUE = 40
set_seed(SEED_VALUE)

# 学习率调度和早停
reduce_lr = ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=5, min_lr=1e-6)
early_stopping = EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True)

def normalize(inputs, min_vals, max_vals):
    return (inputs - min_vals) / (max_vals - min_vals + 1e-8)

def prepare_data_and_get_min_max(dataframe):
    features_F_in = ['v_tgt', 'Slope', 'SOC', 'P_Fmotor', 'Trq_Fmotor', 'Spd_Fmotor']
    features_R_in = ['v_tgt', 'Slope', 'SOC', 'P_Rmotor', 'Trq_Rmotor', 'Spd_Rmotor']
    features_Machine_EFF_in = ['v_tgt', 'Slope', 'SOC', 'Trq_Fmotor', 'Spd_Fmotor', 'Trq_Rmotor', 'Spd_Rmotor']
    features_beta_in = ['v_tgt', 'SOC', 'ags_open', 'Tin_front', 'Tout_front', 'Tin_rear', 'Tout_rear']
    features_Cp_F_in = ['v_tgt', 'Slope', 'Tin_front', 'Tout_front', 'T_Fmotor', 'mdot_front']
    features_Cp_R_in = ['v_tgt', 'Slope', 'Tin_rear', 'Tout_rear', 'T_Rmotor', 'mdot_rear']
    features_Aux_in = ['v_tgt', 'Ubat', 'Slope', 'SOC', 'ags_open', 'P_elec_tot', 'P_Fmotor', 'P_Rmotor']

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
    files = []
    with open(list_path, "r", encoding="utf-8") as f:
        for line in f:
            rel = line.strip()
            if not rel:
                continue
            files.append(os.path.join(root_dir, rel))
    return files

# 构建多头网络
def build_powertrain_parameter_nn_multihead():
    F_in = layers.Input(shape=(6,), name='FD_in')
    R_in = layers.Input(shape=(6,), name='RD_in')
    Machine_EFF_in = layers.Input(shape=(7,), name='Machine_EFF_in')
    beta_in = layers.Input(shape=(7,), name='beta_in')
    Cp_F_in = layers.Input(shape=(6,), name='Cp_F_in')
    Cp_R_in = layers.Input(shape=(6,), name='Cp_R_in')
    Aux_in = layers.Input(shape=(8,), name='Aux_in')

    # 头1
    x1 = layers.Dense(128, activation='relu', kernel_regularizer=regularizers.l2(1e-4))(F_in)
    x1 = layers.Dropout(0.3)(x1)
    x1 = layers.Dense(64, activation='relu', kernel_regularizer=regularizers.l2(1e-4))(x1)
    x1 = layers.Dropout(0.3)(x1)
    x1 = layers.Dense(32, activation='relu', kernel_regularizer=regularizers.l2(1e-4))(x1)
    raw_F = layers.Dense(1, activation=None, name='raw_F')(x1)

    # 头2
    x2 = layers.Dense(128, activation='relu', kernel_regularizer=regularizers.l2(1e-4))(R_in)
    x2 = layers.Dropout(0.3)(x2)
    x2 = layers.Dense(64, activation='relu', kernel_regularizer=regularizers.l2(1e-4))(x2)
    x2 = layers.Dropout(0.3)(x2)
    x2 = layers.Dense(32, activation='relu', kernel_regularizer=regularizers.l2(1e-4))(x2)
    raw_R = layers.Dense(1, activation=None, name='raw_R')(x2)

    # 头3
    x3 = layers.Dense(128, activation='relu', kernel_regularizer=regularizers.l2(1e-4))(Machine_EFF_in)
    x3 = layers.Dropout(0.3)(x3)
    x3 = layers.Dense(64, activation='relu', kernel_regularizer=regularizers.l2(1e-4))(x3)
    x3 = layers.Dropout(0.3)(x3)
    x3 = layers.Dense(32, activation='relu', kernel_regularizer=regularizers.l2(1e-4))(x3)
    raw_Machine_EFF = layers.Dense(1, activation=None, name='raw_Machine_EFF')(x3)

    # 头4
    x4 = layers.Dense(128, activation='relu', kernel_regularizer=regularizers.l2(1e-4))(beta_in)
    x4 = layers.Dropout(0.3)(x4)
    x4 = layers.Dense(64, activation='relu', kernel_regularizer=regularizers.l2(1e-4))(x4)
    x4 = layers.Dropout(0.3)(x4)
    x4 = layers.Dense(32, activation='relu', kernel_regularizer=regularizers.l2(1e-4))(x4)
    raw_beta = layers.Dense(1, activation=None, name='raw_beta')(x4)

    # 头5
    x5 = layers.Dense(128, activation='relu', kernel_regularizer=regularizers.l2(1e-4))(Cp_F_in)
    x5 = layers.Dropout(0.3)(x5)
    x5 = layers.Dense(64, activation='relu', kernel_regularizer=regularizers.l2(1e-4))(x5)
    x5 = layers.Dropout(0.3)(x5)
    x5 = layers.Dense(32, activation='relu', kernel_regularizer=regularizers.l2(1e-4))(x5)
    raw_Cp_F = layers.Dense(1, activation=None, name='raw_Cp_F')(x5)

    # 头6
    x6 = layers.Dense(128, activation='relu', kernel_regularizer=regularizers.l2(1e-4))(Cp_R_in)
    x6 = layers.Dropout(0.3)(x6)
    x6 = layers.Dense(64, activation='relu', kernel_regularizer=regularizers.l2(1e-4))(x6)
    x6 = layers.Dropout(0.3)(x6)
    x6 = layers.Dense(32, activation='relu', kernel_regularizer=regularizers.l2(1e-4))(x6)
    raw_Cp_R = layers.Dense(1, activation=None, name='raw_Cp_R')(x6)

    # 头7 Aux
    Pmax_kW = 50.0
    x7 = layers.Dense(128, activation='relu', kernel_regularizer=regularizers.l2(1e-4))(Aux_in)
    x7 = layers.Dropout(0.3)(x7)
    x7 = layers.Dense(64, activation='relu', kernel_regularizer=regularizers.l2(1e-4))(x7)
    x7 = layers.Dropout(0.3)(x7)
    x7 = layers.Dense(32, activation='relu', kernel_regularizer=regularizers.l2(1e-4))(x7)
    raw_Aux = layers.Dense(1, activation=None, name='raw_Aux')(x7)
    Aux_Pack_extra_kW = AuxTanhScale(Pmax_kW, name='Aux_Pack_extra_kW')(raw_Aux)

    # 映射到物理范围
    s_raw_F = keras.ops.sigmoid(raw_F)
    s_raw_R = keras.ops.sigmoid(raw_R)
    s_raw_Machine_EFF = keras.ops.sigmoid(raw_Machine_EFF)
    s_raw_beta = keras.ops.sigmoid(raw_beta)
    s_raw_Cp_F = keras.ops.sigmoid(raw_Cp_F)
    s_raw_Cp_R = keras.ops.sigmoid(raw_Cp_R)

    Eff_Correct_F_l, Eff_Correct_F_u = 0.10, 1.03
    Eff_Correct_R_l, Eff_Correct_R_u = 0.10, 1.03
    Machine_EFF_l, Machine_EFF_u = 0.5, 1.036
    beta_l, beta_u = 0.1, 0.99
    Cp_Correct_F_l, Cp_Correct_F_u = 0.1, 1.05
    Cp_Correct_R_l, Cp_Correct_R_u = 0.1, 1.05

    Eff_Correct_F = Eff_Correct_F_l + (Eff_Correct_F_u - Eff_Correct_F_l) * s_raw_F
    Eff_Correct_R = Eff_Correct_R_l + (Eff_Correct_R_u - Eff_Correct_R_l) * s_raw_R
    Machine_EFF = Machine_EFF_l + (Machine_EFF_u - Machine_EFF_l) * s_raw_Machine_EFF
    beta = beta_l + (beta_u - beta_l) * s_raw_beta
    Cp_Correct_F = Cp_Correct_F_l + (Cp_Correct_F_u - Cp_Correct_F_l) * s_raw_Cp_F
    Cp_Correct_R = Cp_Correct_R_l + (Cp_Correct_R_u - Cp_Correct_R_l) * s_raw_Cp_R

    params = layers.Concatenate(axis=-1)([
        Eff_Correct_F, Eff_Correct_R, Machine_EFF, beta,
        Cp_Correct_F, Cp_Correct_R, Aux_Pack_extra_kW
    ])

    model = Model(
        inputs=[F_in, R_in, Machine_EFF_in, beta_in, Cp_F_in, Cp_R_in, Aux_in],
        outputs=params,
        name='powertrain_nn_model'
    )
    return model

# --- 构造神经网络 & 优化器 ---
powertrain_nn_model = build_powertrain_parameter_nn_multihead()
optimizer = optimizers.Adam(learning_rate=3e-4)

# ========= 车辆参数 ==========
front_drive_map = read_eta_map_rpm(os.path.join(MAP_path, 'Fmotor_Drveff.csv'))
front_brake_map = read_eta_map_rpm(os.path.join(MAP_path, 'Fmotor_Brkeff.csv'))
rear_drive_map = read_eta_map_rpm(os.path.join(MAP_path, 'Rmotor_Drveff.csv'))
rear_brake_map = read_eta_map_rpm(os.path.join(MAP_path, 'Rmotor_Brkeff.csv'))

params = {
    'dt': 1.0,
    'mass': 2483.0,
    'wheel_radius': 0.34,
    'Cd': 0.20,
    'frontal_area': 2.47,
    'Coe_Energy_recovery': 0.3,
    'Crr': 0.010,
    'k_v': 0.6,
    "motors": [
        {
            "name": "Front",
            "i_fd": 9.913,
            "eta_gb": 0.965,
            "T_max": 338.0,
            "T_min": -338.0,
            "eta_map_drive": front_drive_map,
            "eta_map_brake": front_brake_map,
            "share": 0.45,
            "outer": {
                "w_grid":     np.array([0, 300, 650, 800, 1200, 1600, 2000, 2200]),
                "T_max_pos":  np.array([338, 338, 338, 275, 183, 137.5, 110, 100]),
                "T_max_neg":  -np.array([338, 338, 338, 275, 183, 137.5, 110, 100]),
            },
            "P_max_mech": 212e3,
        },
        {
            "name": "Rear",
            "i_fd": 11.146,
            "eta_gb": 0.965,
            "T_max": 528.0,
            "T_min": -528.0,
            "eta_map_drive": rear_drive_map,
            "eta_map_brake": rear_brake_map,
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
    'cp_cool': 3600.0,
    'cp_front': 3600,
    'cp_rear':  3600,
    'ags_table': {
        'x': [0, 6, 12, 18, 24, 36, 48, 60, 78, 90],
        'y': [0, 0.001, 0.002, 0.004, 0.006, 0.009, 0.012, 0.017, 0.018, 0.018],
        'is_delta': True
    },
    'cd_min': 0.05,
    'cd_max': 0.9,
}

# ---------- PINN 超参与工具函数 ----------
LAMBDA_PRIOR = 1e-3    # 参数先验权重
LAMBDA_SMOOTH = 1e-3   # 时间平滑权重

try:
    BETA_BASELINE = float(params["motors"][1].get("beta_cool", 0.8))
except Exception:
    BETA_BASELINE = 0.8

def set_dt_from_ts(df, params_dict):
    try:
        ts = df['ts'].to_numpy(dtype=np.float64)
        if len(ts) >= 2:
            dt_file = float(np.clip(np.median(np.diff(ts)), 1e-3, 10.0))
            params_dict['dt'] = dt_file
        else:
            params_dict['dt'] = 1.0
    except Exception:
        params_dict['dt'] = 1.0

def compute_pinn_prior_and_smooth(param_seq, beta_baseline=BETA_BASELINE):
    # param_seq: [T-1, 7]
    Eff_F   = param_seq[:, 0]
    Eff_R   = param_seq[:, 1]
    MachEFF = param_seq[:, 2]
    beta    = param_seq[:, 3]
    CpF     = param_seq[:, 4]
    CpR     = param_seq[:, 5]
    Aux     = param_seq[:, 6]  # kW

    prior_eff  = tf.reduce_mean(tf.square(Eff_F - 1.0) + tf.square(Eff_R - 1.0))
    prior_mech = tf.reduce_mean(tf.square(MachEFF - 1.0))
    prior_cp   = tf.reduce_mean(0.5*tf.square(CpF - 1.0) + 0.5*tf.square(CpR - 1.0))
    prior_beta = tf.reduce_mean(0.5*tf.square(beta - beta_baseline))
    prior_aux  = tf.reduce_mean(0.1*tf.square(Aux))
    prior_loss = prior_eff + prior_mech + prior_cp + prior_beta + prior_aux

    diff = param_seq[1:, :] - param_seq[:-1, :]
    smooth_loss = tf.reduce_mean(tf.reduce_sum(tf.square(diff), axis=-1))
    return prior_loss, smooth_loss

# ========= 训练与验证步骤（加入 PINN 项） =========
@tf.function
def train_on_single_sequence(sequence_tensor,
                             min_vals_F_in, max_vals_F_in,
                             min_vals_R_in, max_vals_R_in,
                             min_vals_Machine_EFF_in, max_vals_Machine_EFF_in,
                             min_vals_beta_in, max_vals_beta_in,
                             min_vals_Cp_F_in, max_vals_Cp_F_in,
                             min_vals_Cp_R_in, max_vals_Cp_R_in,
                             min_vals_Aux_in, max_vals_Aux_in):
    sequence_length = tf.shape(sequence_tensor)[0]
    with tf.GradientTape() as tape:
        initial_real_data = sequence_tensor[0]
        Ubat = initial_real_data[3]
        v_tgt = initial_real_data[1]
        Slope = initial_real_data[2]
        Tin_front = initial_real_data[18]
        Tin_rear = initial_real_data[20]
        mdot_front = initial_real_data[24]
        mdot_rear = initial_real_data[25]
        ags_open = initial_real_data[17]
        P_elec_tot = initial_real_data[16]
        P_elec_f = initial_real_data[10]
        P_elec_r = initial_real_data[15]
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

        Sim_P_total = tf.TensorArray(tf.float32, size=sequence_length - 1)
        Sim_P_f     = tf.TensorArray(tf.float32, size=sequence_length - 1)
        Sim_P_r     = tf.TensorArray(tf.float32, size=sequence_length - 1)
        Sim_Tout_f  = tf.TensorArray(tf.float32, size=sequence_length - 1)
        Sim_Tout_r  = tf.TensorArray(tf.float32, size=sequence_length - 1)
        Sim_V       = tf.TensorArray(tf.float32, size=sequence_length - 1)
        Sim_T_Fmotor= tf.TensorArray(tf.float32, size=sequence_length - 1)
        Sim_T_Rmotor= tf.TensorArray(tf.float32, size=sequence_length - 1)
        Param_seq   = tf.TensorArray(tf.float32, size=sequence_length - 1)

        for t in tf.range(sequence_length - 1):
            Ubat = sequence_tensor[t, 3]
            v_tgt = sequence_tensor[t, 1]
            v_next_true = sequence_tensor[t + 1, 1]
            Slope = sequence_tensor[t, 2]
            Tin_front = sequence_tensor[t, 18]
            Tin_rear = sequence_tensor[t, 20]
            mdot_front = sequence_tensor[t, 24]
            mdot_rear = sequence_tensor[t, 25]
            ags_open = sequence_tensor[t, 17]
            Brk_masterCylinder_pressure = sequence_tensor[t, 27]
            Brk_Cylinder_pressure = sequence_tensor[t, 28]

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

            F_in = normalize(tf.expand_dims(tf.stack([v_tgt, Slope, SOC, P_f, T_f, N_f]), axis=0),
                             min_vals_F_in, max_vals_F_in)
            R_in = normalize(tf.expand_dims(tf.stack([v_tgt, Slope, SOC, P_r, T_r, N_f]), axis=0),
                             min_vals_R_in, max_vals_R_in)
            Machine_EFF_in = normalize(tf.expand_dims(tf.stack([v_tgt, Slope, SOC, T_f, N_f, T_r, N_f]), axis=0),
                                       min_vals_Machine_EFF_in, max_vals_Machine_EFF_in)
            beta_in = normalize(tf.expand_dims(tf.stack([v_tgt, SOC, ags_open, Tin_front, Tout_front, Tin_rear, Tout_rear]), axis=0),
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

            sim_state = powertrain_step(sim_state, drivers, params_correct, params)

            Sim_P_total = Sim_P_total.write(t, sim_state[8])
            Sim_P_f     = Sim_P_f.write(t, sim_state[9])
            Sim_P_r     = Sim_P_r.write(t, sim_state[10])
            Sim_Tout_f  = Sim_Tout_f.write(t, sim_state[11])
            Sim_Tout_r  = Sim_Tout_r.write(t, sim_state[12])
            Sim_V       = Sim_V.write(t, sim_state[1])
            Sim_T_Fmotor= Sim_T_Fmotor.write(t, sim_state[14])
            Sim_T_Rmotor= Sim_T_Rmotor.write(t, sim_state[16])

            Param_seq = Param_seq.write(t, tf.squeeze(params_correct, axis=0))  # (7,)

        S_P_total = 0.001 * (Sim_P_total.stack())
        S_P_f     = 0.001 * (Sim_P_f.stack())
        S_P_r     = 0.001 * (Sim_P_r.stack())
        S_Tout_f  = Sim_Tout_f.stack()
        S_Tout_r  = Sim_Tout_r.stack()
        S_P_V     = Sim_V.stack()
        S_T_Fmotor= Sim_T_Fmotor.stack()
        S_T_Rmotor= Sim_T_Rmotor.stack()
        Param_seq_stacked = Param_seq.stack()  # [T-1, 7]

        ture_P_total = sequence_tensor[:-1, 16]
        ture_P_f     = sequence_tensor[:-1, 10]
        ture_P_r     = sequence_tensor[:-1, 15]
        ture_Tout_f  = sequence_tensor[:-1, 19]
        ture_Tout_r  = sequence_tensor[:-1, 21]
        ture_V       = sequence_tensor[:-1, 1]
        ture_T_Fmotor= sequence_tensor[:-1, 7]
        ture_T_Rmotor= sequence_tensor[:-1, 12]

        loss_V        = tf.sqrt(tf.reduce_mean(tf.square(S_P_V     - ture_V)))
        loss_P_total  = tf.sqrt(tf.reduce_mean(tf.square(S_P_total - ture_P_total)))
        loss_P_f      = tf.sqrt(tf.reduce_mean(tf.square(S_P_f     - ture_P_f)))
        loss_P_r      = tf.sqrt(tf.reduce_mean(tf.square(S_P_r     - ture_P_r)))
        loss_Tout_f   = tf.sqrt(tf.reduce_mean(tf.square(S_Tout_f  - ture_Tout_f)))
        loss_Tout_r   = tf.sqrt(tf.reduce_mean(tf.square(S_Tout_r  - ture_Tout_r)))
        loss_Trq_Fmotor = tf.sqrt(tf.reduce_mean(tf.square(S_T_Fmotor - ture_T_Fmotor)))
        loss_Trq_Rmotor = tf.sqrt(tf.reduce_mean(tf.square(S_T_Rmotor - ture_T_Rmotor)))

        data_loss = loss_P_total + loss_P_f + loss_P_r + 0.1*loss_Tout_f + 0.1*loss_Tout_r

        prior_loss, smooth_loss = compute_pinn_prior_and_smooth(Param_seq_stacked, beta_baseline=BETA_BASELINE)
        loss_total = data_loss + LAMBDA_PRIOR * prior_loss + LAMBDA_SMOOTH * smooth_loss

    gradients = tape.gradient(loss_total, powertrain_nn_model.trainable_variables)
    gradients, _ = tf.clip_by_global_norm(gradients, 1.0)
    optimizer.apply_gradients(zip(gradients, powertrain_nn_model.trainable_variables))
    return loss_total, loss_V, loss_P_total, loss_P_f, loss_P_r, loss_Tout_f, loss_Tout_r, prior_loss, smooth_loss

@tf.function
def eval_on_single_sequence(sequence_tensor,
                            min_vals_F_in, max_vals_F_in,
                            min_vals_R_in, max_vals_R_in,
                            min_vals_Machine_EFF_in, max_vals_Machine_EFF_in,
                            min_vals_beta_in, max_vals_beta_in,
                            min_vals_Cp_F_in, max_vals_Cp_F_in,
                            min_vals_Cp_R_in, max_vals_Cp_R_in,
                            min_vals_Aux_in, max_vals_Aux_in):
    sequence_length = tf.shape(sequence_tensor)[0]

    initial_real_data = sequence_tensor[0]
    Ubat = initial_real_data[3]
    v_tgt = initial_real_data[1]
    Slope = initial_real_data[2]
    Tin_front = initial_real_data[18]
    Tin_rear = initial_real_data[20]
    mdot_front = initial_real_data[24]
    mdot_rear = initial_real_data[25]
    ags_open = initial_real_data[17]
    P_elec_tot = initial_real_data[16]
    P_elec_f = initial_real_data[10]
    P_elec_r = initial_real_data[15]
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

    Sim_P_total = tf.TensorArray(tf.float32, size=sequence_length - 1)
    Sim_P_f     = tf.TensorArray(tf.float32, size=sequence_length - 1)
    Sim_P_r     = tf.TensorArray(tf.float32, size=sequence_length - 1)
    Sim_Tout_f  = tf.TensorArray(tf.float32, size=sequence_length - 1)
    Sim_Tout_r  = tf.TensorArray(tf.float32, size=sequence_length - 1)
    Sim_V       = tf.TensorArray(tf.float32, size=sequence_length - 1)
    Sim_T_Fmotor= tf.TensorArray(tf.float32, size=sequence_length - 1)
    Sim_T_Rmotor= tf.TensorArray(tf.float32, size=sequence_length - 1)
    Param_seq   = tf.TensorArray(tf.float32, size=sequence_length - 1)

    for t in tf.range(sequence_length - 1):
        Ubat = sequence_tensor[t, 3]
        v_tgt = sequence_tensor[t, 1]
        v_next_true = sequence_tensor[t + 1, 1]
        Slope = sequence_tensor[t, 2]
        Tin_front = sequence_tensor[t, 18]
        Tin_rear = sequence_tensor[t, 20]
        mdot_front = sequence_tensor[t, 24]
        mdot_rear = sequence_tensor[t, 25]
        ags_open = sequence_tensor[t, 17]
        Brk_masterCylinder_pressure = sequence_tensor[t, 27]
        Brk_Cylinder_pressure = sequence_tensor[t, 28]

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

        F_in = normalize(tf.expand_dims(tf.stack([v_tgt, Slope, SOC, P_f, T_f, N_f]), axis=0),
                         min_vals_F_in, max_vals_F_in)
        R_in = normalize(tf.expand_dims(tf.stack([v_tgt, Slope, SOC, P_r, T_r, N_f]), axis=0),
                         min_vals_R_in, max_vals_R_in)
        Machine_EFF_in = normalize(tf.expand_dims(tf.stack([v_tgt, Slope, SOC, T_f, N_f, T_r, N_f]), axis=0),
                                   min_vals_Machine_EFF_in, max_vals_Machine_EFF_in)
        beta_in = normalize(tf.expand_dims(tf.stack([v_tgt, SOC, ags_open, Tin_front, Tout_front, Tin_rear, Tout_rear]), axis=0),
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

        sim_state = powertrain_step(sim_state, drivers, params_correct, params)

        Sim_P_total = Sim_P_total.write(t, sim_state[8])
        Sim_P_f     = Sim_P_f.write(t, sim_state[9])
        Sim_P_r     = Sim_P_r.write(t, sim_state[10])
        Sim_Tout_f  = Sim_Tout_f.write(t, sim_state[11])
        Sim_Tout_r  = Sim_Tout_r.write(t, sim_state[12])
        Sim_V       = Sim_V.write(t, sim_state[1])
        Sim_T_Fmotor= Sim_T_Fmotor.write(t, sim_state[14])
        Sim_T_Rmotor= Sim_T_Rmotor.write(t, sim_state[16])

        Param_seq = Param_seq.write(t, tf.squeeze(params_correct, axis=0))

    S_P_total = 0.001 * (Sim_P_total.stack())
    S_P_f     = 0.001 * (Sim_P_f.stack())
    S_P_r     = 0.001 * (Sim_P_r.stack())
    S_Tout_f  = Sim_Tout_f.stack()
    S_Tout_r  = Sim_Tout_r.stack()
    S_P_V     = Sim_V.stack()
    S_T_Fmotor= Sim_T_Fmotor.stack()
    S_T_Rmotor= Sim_T_Rmotor.stack()
    Param_seq_stacked = Param_seq.stack()

    ture_P_total = sequence_tensor[1:, 16]
    ture_P_f     = sequence_tensor[1:, 10]
    ture_P_r     = sequence_tensor[1:, 15]
    ture_Tout_f  = sequence_tensor[1:, 19]
    ture_Tout_r  = sequence_tensor[1:, 21]
    ture_V       = sequence_tensor[1:, 1]
    ture_T_Fmotor= sequence_tensor[1:, 7]
    ture_T_Rmotor= sequence_tensor[1:, 12]

    loss_V        = tf.sqrt(tf.reduce_mean(tf.square(S_P_V     - ture_V)))
    loss_P_total  = tf.sqrt(tf.reduce_mean(tf.square(S_P_total - ture_P_total)))
    loss_P_f      = tf.sqrt(tf.reduce_mean(tf.square(S_P_f     - ture_P_f)))
    loss_P_r      = tf.sqrt(tf.reduce_mean(tf.square(S_P_r     - ture_P_r)))
    loss_Tout_f   = tf.sqrt(tf.reduce_mean(tf.square(S_Tout_f  - ture_Tout_f)))
    loss_Tout_r   = tf.sqrt(tf.reduce_mean(tf.square(S_Tout_r  - ture_Tout_r)))
    loss_Trq_Fmotor = tf.sqrt(tf.reduce_mean(tf.square(S_T_Fmotor - ture_T_Fmotor)))
    loss_Trq_Rmotor = tf.sqrt(tf.reduce_mean(tf.square(S_T_Rmotor - ture_T_Rmotor)))

    data_loss = loss_P_total + loss_P_f + loss_P_r + 0.1*loss_Tout_f + 0.1*loss_Tout_r
    prior_loss, smooth_loss = compute_pinn_prior_and_smooth(Param_seq_stacked, beta_baseline=BETA_BASELINE)
    loss_total = data_loss + LAMBDA_PRIOR * prior_loss + LAMBDA_SMOOTH * smooth_loss

    return loss_total, loss_V, loss_P_total, loss_P_f, loss_P_r, loss_Tout_f, loss_Tout_r, prior_loss, smooth_loss

# ———————————————— 主训练循环 —————————————————
EPOCHS = 15
debug_data_to_plot = None
stop_training_flag = False

train_list_path = os.path.join(Train_data_path, "train_files.txt")
val_list_path = os.path.join(Train_data_path, "val_files.txt")

train_files = load_file_list(train_list_path, Train_data_path)
val_files = load_file_list(val_list_path, Train_data_path)

print("训练样本数:", len(train_files))
print("验证样本数:", len(val_files))

# 读取所有训练数据并准备 min/max
all_train_data = []
required_columns = ['ts', 'v_tgt', 'Slope', 'Ubat', 'Ibat', 'SOC',
                    'Spd_Fmotor', 'Trq_Fmotor', 'Cur_Fmotor','U_Fmotor','P_Fmotor',
                    'Spd_Rmotor', 'Trq_Rmotor', 'Cur_Rmotor', 'U_Rmotor',
                    'P_Rmotor','P_elec_tot', 'ags_open',
                    'Tin_front', 'Tout_front', 'Tin_rear', 'Tout_rear',
                    'T_Fmotor', 'T_Rmotor',
                    'mdot_front', 'mdot_rear',
                    'Tout_Batt',
                    'Brk_masterCylinder_pressure','Brk_Cylinder_pressure']

for file in train_files:
    df = read_data(file)
    if not df.empty:
        all_train_data.append(df)
all_train_data = pd.concat(all_train_data, ignore_index=True)

(min_vals_F_in, max_vals_F_in,
 min_vals_R_in, max_vals_R_in,
 min_vals_Machine_EFF_in, max_vals_Machine_EFF_in,
 min_vals_beta_in, max_vals_beta_in,
 min_vals_Cp_F_in, max_vals_Cp_F_in,
 min_vals_Cp_R_in, max_vals_Cp_R_in,
 min_vals_Aux_in, max_vals_Aux_in) = prepare_data_and_get_min_max(all_train_data)

loss_history = {
    'train_total_loss': [], 'train_V_loss': [], 'train_P_total_loss': [],
    'train_P_f_loss': [], 'train_P_r_loss': [], 'train_Tout_f_loss': [], 'train_Tout_r_loss': [],
    'val_total_loss': [], 'val_V_loss': [], 'val_P_total_loss': [],
    'val_P_f_loss': [], 'val_P_r_loss': [], 'val_Tout_f_loss': [], 'val_Tout_r_loss': [],
    'epoch_train_avg_loss': [], 'epoch_val_avg_loss': [], 'epoch_lr': [],
}

best_val_loss = float('inf')
epochs_since_improve = 0
min_delta = 1e-4
lr_factor = 0.5
lr_patience = 3
min_lr = 1e-6
es_patience = 3
best_model_path = os.path.join(NNmodel_path, 'best_model_for_es.keras')

try:
    current_lr = float(optimizer.learning_rate.numpy())
except Exception:
    current_lr = float(tf.keras.backend.get_value(optimizer.learning_rate))
print(f"初始学习率: {current_lr:.6f}")

for epoch in range(EPOCHS):
    print(f"\n{'=' * 20} Epoch {epoch + 1}/{EPOCHS} {'=' * 20}")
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

    for i, file_path in enumerate(pbar):
        try:
            real_data_df = read_data(file_path)
            if real_data_df.empty:
                continue

            processed_df = real_data_df[required_columns].ffill().bfill()
            if processed_df.isnull().values.any():
                print(f"文件 {os.path.basename(file_path)} 填充后仍有缺失值，已跳过。")
                continue

            # 基于当前文件 ts 自动设置 dt
            set_dt_from_ts(processed_df, params)

            sequence_tensor = tf.convert_to_tensor(processed_df.to_numpy(dtype=np.float32))
            loss_total, loss_V, loss_P_total, loss_P_f, loss_P_r, loss_Tout_f, loss_Tout_r, prior_loss, smooth_loss = train_on_single_sequence(
                sequence_tensor,
                min_vals_F_in, max_vals_F_in,
                min_vals_R_in, max_vals_R_in,
                min_vals_Machine_EFF_in, max_vals_Machine_EFF_in,
                min_vals_beta_in, max_vals_beta_in,
                min_vals_Cp_F_in, max_vals_Cp_F_in,
                min_vals_Cp_R_in, max_vals_Cp_R_in,
                min_vals_Aux_in, max_vals_Aux_in
            )

            cur_total_loss = float(loss_total.numpy())
            cur_loss_V = float(loss_V.numpy())
            cur_P_total_loss = float(loss_P_total.numpy())
            cur_P_f_loss = float(loss_P_f.numpy())
            cur_P_r_loss = float(loss_P_r.numpy())
            cur_Tout_f_loss = float(loss_Tout_f.numpy())
            cur_Tout_r_loss = float(loss_Tout_r.numpy())

            epoch_total_loss += cur_total_loss
            epoch_loss_V += cur_loss_V
            epoch_P_total_loss += cur_P_total_loss
            epoch_P_f_loss += cur_P_f_loss
            epoch_P_r_loss += cur_P_r_loss
            epoch_Tout_f_loss += cur_Tout_f_loss
            epoch_Tout_r_loss += cur_Tout_r_loss

            loss_history['train_total_loss'].append(cur_total_loss)
            loss_history['train_V_loss'].append(cur_loss_V)
            loss_history['train_P_total_loss'].append(cur_P_total_loss)
            loss_history['train_P_f_loss'].append(cur_P_f_loss)
            loss_history['train_P_r_loss'].append(cur_P_r_loss)
            loss_history['train_Tout_f_loss'].append(cur_Tout_f_loss)
            loss_history['train_Tout_r_loss'].append(cur_Tout_r_loss)

            pbar.set_postfix({
                'CLoss': f'{cur_total_loss:.4f}',
                'Cv': f'{cur_loss_V:.4f}',
                'CP_total': f'{cur_P_total_loss:.4f}',
                'CPf': f'{cur_P_f_loss:.4f}',
                'CPr': f'{cur_P_r_loss:.4f}',
                'CTout_f': f'{cur_Tout_f_loss:.4f}',
                'CTout_r': f'{cur_Tout_r_loss:.4f}',
                'ALoss': f'{epoch_total_loss / (i + 1):.4f}',
                'Av': f'{epoch_loss_V / (i + 1):.4f}',
                'AP_f': f'{epoch_P_f_loss / (i + 1):.4f}',
                'AP_r': f'{epoch_P_r_loss / (i + 1):.4f}',
                'ATout_f': f'{epoch_Tout_f_loss / (i + 1):.4f}',
                'ATout_r': f'{epoch_Tout_r_loss / (i + 1):.4f}',
            })

        except Exception as e:
            print(f"\n处理训练文件 {os.path.basename(file_path)} 时发生错误: {e}")

    # 验证阶段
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
            processed_df = real_data_df[required_columns].ffill().bfill()
            if processed_df.isnull().values.any():
                continue

            # 验证也按 ts 设置 dt
            set_dt_from_ts(processed_df, params)

            sequence_tensor = tf.convert_to_tensor(processed_df.to_numpy(dtype=np.float32))
            loss_total, loss_V, loss_P_total, loss_P_f, loss_P_r, loss_Tout_f, loss_Tout_r, prior_loss, smooth_loss = eval_on_single_sequence(
                sequence_tensor,
                min_vals_F_in, max_vals_F_in,
                min_vals_R_in, max_vals_R_in,
                min_vals_Machine_EFF_in, max_vals_Machine_EFF_in,
                min_vals_beta_in, max_vals_beta_in,
                min_vals_Cp_F_in, max_vals_Cp_F_in,
                min_vals_Cp_R_in, max_vals_Cp_R_in,
                min_vals_Aux_in, max_vals_Aux_in
            )

            val_total_loss += float(loss_total.numpy())
            val_loss_V += float(loss_V.numpy())
            val_P_total_loss += float(loss_P_total.numpy())
            val_P_f_loss += float(loss_P_f.numpy())
            val_P_r_loss += float(loss_P_r.numpy())
            val_Tout_f_loss += float(loss_Tout_f.numpy())
            val_Tout_r_loss += float(loss_Tout_r.numpy())

            val_count += 1

            loss_history['val_total_loss'].append(float(loss_total.numpy()))
            loss_history['val_V_loss'].append(float(loss_V.numpy()))
            loss_history['val_P_total_loss'].append(float(loss_P_total.numpy()))
            loss_history['val_P_f_loss'].append(float(loss_P_f.numpy()))
            loss_history['val_P_r_loss'].append(float(loss_P_r.numpy()))
            loss_history['val_Tout_f_loss'].append(float(loss_Tout_f.numpy()))
            loss_history['val_Tout_r_loss'].append(float(loss_Tout_r.numpy()))

        except Exception as e:
            print(f"\n处理验证文件 {os.path.basename(file_path)} 时发生错误: {e}")

    # 打印 epoch 总结
    train_avg_loss = epoch_total_loss / max(1, len(train_files))
    if val_count > 0:
        val_avg_loss = val_total_loss / val_count
        print(f"Epoch {epoch + 1} 结束: Train Avg Loss={train_avg_loss:.4f}, Val Avg Loss={val_avg_loss:.4f}")
    else:
        val_avg_loss = None
        print(f"Epoch {epoch + 1} 结束: Train Avg Loss={train_avg_loss:.4f}, Val: 无有效样本")

    loss_history['epoch_train_avg_loss'].append(train_avg_loss)
    loss_history['epoch_val_avg_loss'].append(val_avg_loss)
    try:
        current_lr = float(optimizer.learning_rate.numpy())
    except Exception:
        current_lr = float(tf.keras.backend.get_value(optimizer.learning_rate))
    loss_history['epoch_lr'].append(current_lr)

    # 学习率调度与早停
    if val_count > 0:
        improved = (best_val_loss - val_avg_loss) > min_delta
        if improved:
            best_val_loss = val_avg_loss
            epochs_since_improve = 0
            try:
                os.makedirs(NNmodel_path, exist_ok=True)
                powertrain_nn_model.save(best_model_path)
                print(f"[LR/ES] 验证损失改善，保存最佳模型到: {best_model_path}")
            except Exception as e:
                print(f"[LR/ES] 保存最佳模型失败: {e}")
        else:
            epochs_since_improve += 1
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
                epochs_since_improve = 0

            if epochs_since_improve >= es_patience:
                stop_training_flag = True
                print(f"[EarlyStopping] 验证损失在 {es_patience} 个 epoch 内未改善，提前停止训练。")
                try:
                    restored_model = tf.keras.models.load_model(best_model_path, compile=False,
                                                                custom_objects={'AuxTanhScale': AuxTanhScale})
                    powertrain_nn_model.set_weights(restored_model.get_weights())
                    print(f"[EarlyStopping] 已恢复最佳权重自 {best_model_path}")
                except Exception as e:
                    print(f"[EarlyStopping] 恢复最佳权重失败: {e}")
                break

# --- 训练结束 ---
save_path = os.path.join(NNmodel_path, 'physics_informed_powertrain_model_9.keras')
if not stop_training_flag:
    print("\n训练完成！")
    try:
        os.makedirs(NNmodel_path, exist_ok=True)
        powertrain_nn_model.save(save_path)
        print(f"模型已保存：{save_path}")
    except Exception as e:
        print("保存模型失败：", e)
else:
    print("\n训练因触发条件而提前终止。")

# 写入 loss_history.csv
try:
    max_length = max(len(loss_history['train_total_loss']), len(loss_history['val_total_loss']))
    for key in loss_history.keys():
        while len(loss_history[key]) < max_length:
            loss_history[key].append(None)
    pd.DataFrame(loss_history).to_csv('loss_history_9.csv', index=False)
    print("已写入 loss_history.csv")
except Exception as e:
    print("写入 loss_history.csv 失败：", e)