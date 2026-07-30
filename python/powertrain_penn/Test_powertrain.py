## 该代码用于细致测试1个PENN模型
import os
import glob
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras.models import load_model

from read_data import read_data
from read_eta_map_rpm import read_eta_map_rpm
from powertrain import powertrain_step   # 注意这里要与训练脚本一致
from powertrain import powertrain_step_np   # 注意这里要与训练脚本一致
import keras
import csv
keras.config.enable_unsafe_deserialization()

# ------------------ 路径设置 ------------------
current_dir = os.path.dirname(os.path.abspath(__file__))
MAP_path = os.path.join(current_dir, 'MAP')
NNmodel_path = os.path.join(current_dir, 'NNmodel')
Train_data_path = os.path.join(current_dir, 'Train_data')   # 用于计算 min/max
TEST_DATA_FOLDER = os.path.join(current_dir, 'Test_data')
RESULT_SAVE_FOLDER = os.path.join(current_dir, 'Results_pic\Pic_6')
MODEL_PATH = os.path.join(NNmodel_path, 'physics_informed_powertrain_model_6.keras')
print("模型路径:", MODEL_PATH)

os.makedirs(RESULT_SAVE_FOLDER, exist_ok=True)

# ------------------ 工具函数：与训练脚本完全一致 ------------------
# def normalize(inputs, min_vals, max_vals):
#     """对输入进行归一化处理"""
#     return (inputs - min_vals) / (max_vals - min_vals)

def normalize(inputs, min_vals, max_vals):
    """inputs: tf.Tensor, min/max: tf.Tensor(float32)"""
    inputs = tf.cast(inputs, tf.float32)
    min_vals = tf.cast(min_vals, tf.float32)
    max_vals = tf.cast(max_vals, tf.float32)
    # 避免除零
    denom = tf.maximum(max_vals - min_vals, 1e-8)
    return (inputs - min_vals) / denom

def prepare_data_and_get_min_max(dataframe):
    """返回各组特征的 min 和 max 值（与训练脚本相同）"""
    features_F_in = ['v_tgt', 'Slope', 'SOC', 'P_Fmotor', 'Trq_Fmotor', 'Spd_Fmotor']
    features_R_in = ['v_tgt', 'Slope', 'SOC', 'P_Rmotor', 'Trq_Rmotor', 'Spd_Rmotor']
    features_Machine_EFF_in = ['v_tgt', 'Slope', 'SOC',
                               'Trq_Fmotor', 'Spd_Fmotor', 'Trq_Rmotor', 'Spd_Rmotor']
    features_beta_in = ['v_tgt', 'SOC', 'ags_open',
                        'Tin_front', 'Tout_front', 'Tin_rear', 'Tout_rear']
    features_Cp_F_in = ['v_tgt', 'Slope', 'Tin_front', 'Tout_front', 'T_Fmotor', 'mdot_front']
    features_Cp_R_in = ['v_tgt', 'Slope', 'Tin_rear', 'Tout_rear', 'T_Rmotor', 'mdot_rear']
    features_Aux_in = ['v_tgt', 'Ubat', 'Slope', 'SOC', 'ags_open',
                       'P_elec_tot', 'P_Fmotor', 'P_Rmotor']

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

    def to_tf32(x):
        return tf.convert_to_tensor(x, dtype=tf.float32)

    return (to_tf32(min_vals_F_in), to_tf32(max_vals_F_in),
            to_tf32(min_vals_R_in), to_tf32(max_vals_R_in),
            to_tf32(min_vals_Machine_EFF_in), to_tf32(max_vals_Machine_EFF_in),
            to_tf32(min_vals_beta_in), to_tf32(max_vals_beta_in),
            to_tf32(min_vals_Cp_F_in), to_tf32(max_vals_Cp_F_in),
            to_tf32(min_vals_Cp_R_in), to_tf32(max_vals_Cp_R_in),
            to_tf32(min_vals_Aux_in), to_tf32(max_vals_Aux_in))

from tensorflow.keras import layers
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
            abs_path = os.path.join(root_dir, rel)
            files.append(abs_path)
    return files

# ------------------ 车辆参数（与训练时一致） ------------------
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
    'cp_rear': 3600,
    'ags_table': {
        'x': [0, 6, 12, 18, 24, 36, 48, 60, 78, 90],
        'y': [0, 0.001, 0.002, 0.004, 0.006, 0.009, 0.012, 0.017, 0.018, 0.018],
        'is_delta': True
    },
    'cd_min': 0.05,
    'cd_max': 0.9,
}

# ------------------ 加载模型 ------------------
# def load_trained_model(model_path):
#     custom_objects = {"AuxTanhScale": AuxTanhScale}
#     try:
#         model = load_model(model_path, compile=False, custom_objects=custom_objects)
#         print("模型加载成功:", model_path)
#         try:
#             model.summary()
#         except Exception:
#             pass
#         return model
#     except Exception as e:
#         print("模型加载失败:", e)
#         raise
def load_trained_model(model_path):
    custom_objects = {"AuxTanhScale": AuxTanhScale}

    # 全局默认 dtype 设置为 float32
    tf.keras.backend.set_floatx('float32')

    try:
        model = load_model(model_path, compile=False, custom_objects=custom_objects)
        print("模型加载成功:", model_path)

        # 打印一次所有变量的 dtype
        print("【加载后】模型变量 dtype 列表:")
        for v in model.variables:
            print("  ", v.name, v.dtype)

        # 把所有 float64 变量强制转换为 float32
        for v in model.variables:
            if v.dtype == tf.float64:
                print("  转换变量为 float32:", v.name)
                v.assign(tf.cast(v, tf.float32))

        # 再打印一次确认
        print("【转换后】模型变量 dtype 列表:")
        for v in model.variables:
            print("  ", v.name, v.dtype)

        try:
            model.summary()
        except Exception:
            pass
        return model
    except Exception as e:
        print("模型加载失败:", e)
        raise
# ------------------ 准备 min/max（使用训练集） ------------------
def prepare_min_max_from_train():
    train_list_path = os.path.join(Train_data_path, "train_files.txt")
    train_files = load_file_list(train_list_path, Train_data_path)

    print("用于计算 min/max 的训练样本数:", len(train_files))
    all_train_data = []
    required_cols_for_minmax = [
        'ts', 'v_tgt', 'Slope', 'Ubat', 'Ibat', 'SOC',
        'Spd_Fmotor', 'Trq_Fmotor', 'Cur_Fmotor', 'U_Fmotor', 'P_Fmotor',
        'Spd_Rmotor', 'Trq_Rmotor', 'Cur_Rmotor', 'U_Rmotor',
        'P_Rmotor', 'P_elec_tot', 'ags_open',
        'Tin_front', 'Tout_front', 'Tin_rear', 'Tout_rear',
        'T_Fmotor', 'T_Rmotor',
        'mdot_front', 'mdot_rear',
        'Tout_Batt',
        'Brk_masterCylinder_pressure', 'Brk_Cylinder_pressure'
    ]

    for f in train_files:
        df = read_data(f)
        if df.empty:
            continue
        df = df[required_cols_for_minmax].ffill().bfill()
        all_train_data.append(df)

    if len(all_train_data) == 0:
        raise RuntimeError("没有有效的训练数据用于计算 min/max")

    all_train_data = pd.concat(all_train_data, ignore_index=True)

    return prepare_data_and_get_min_max(all_train_data)

# ------------------ 仿真 + 绘图 ------------------
def simulate_and_plot(model,
                      file_path,
                      save_folder,
                      min_vals_F_in, max_vals_F_in,
                      min_vals_R_in, max_vals_R_in,
                      min_vals_Machine_EFF_in, max_vals_Machine_EFF_in,
                      min_vals_beta_in, max_vals_beta_in,
                      min_vals_Cp_F_in, max_vals_Cp_F_in,
                      min_vals_Cp_R_in, max_vals_Cp_R_in,
                      min_vals_Aux_in, max_vals_Aux_in):

    print("\nProcessing:", os.path.basename(file_path))
    df = read_data(file_path)
    if df.empty:
        print("文件为空，跳过。")
        return

    required_columns = ['ts', 'v_tgt', 'Slope', 'Ubat', 'Ibat', 'SOC',
                        'Spd_Fmotor', 'Trq_Fmotor', 'Cur_Fmotor', 'U_Fmotor', 'P_Fmotor',
                        'Spd_Rmotor', 'Trq_Rmotor', 'Cur_Rmotor', 'U_Rmotor',
                        'P_Rmotor', 'P_elec_tot', 'ags_open',
                        'Tin_front', 'Tout_front', 'Tin_rear', 'Tout_rear',
                        'T_Fmotor', 'T_Rmotor',
                        'mdot_front', 'mdot_rear',
                        'Tout_Batt',
                        'Brk_masterCylinder_pressure', 'Brk_Cylinder_pressure']
    try:
        proc = df[required_columns].copy()
    except Exception as e:
        print("列选择失败，请检查 CSV 格式:", e)
        return

    proc = proc.ffill().bfill()
    if proc.isnull().values.any():
        print("填充后仍有缺失值，跳过。")
        return

    seq = proc.to_numpy(dtype=np.float32)
    T = seq.shape[0]
    if T < 2:
        print("样本长度 < 2，跳过。")
        return

    # 初始化状态（与训练函数一致）
    initial = seq[0]
    Ubat = initial[3]
    v_tgt = initial[1]
    Slope = initial[2]
    Tin_front = initial[18]
    Tin_rear = initial[20]
    mdot_front = initial[24]
    mdot_rear = initial[25]
    ags_open = initial[17]
    P_elec_tot = initial[16]
    P_elec_f = initial[10]
    P_elec_r = initial[15]
    Tout_front = initial[19]
    Tout_rear = initial[21]
    Spd_Fmotor = initial[6]
    Trq_Fmotor = initial[7]
    Spd_Rmotor = initial[11]
    Trq_Rmotor = initial[12]

    sim_state_nn = (Ubat, v_tgt, Slope,
                    Tin_front, Tin_rear,
                    mdot_front, mdot_rear,
                    ags_open,
                    P_elec_tot, P_elec_f, P_elec_r,
                    Tout_front, Tout_rear,
                    Spd_Fmotor, Trq_Fmotor,
                    Spd_Rmotor, Trq_Rmotor)

    sim_state_base = sim_state_nn

    pred_P_total_nn, pred_P_f_nn, pred_P_r_nn = [], [], []
    pred_Tout_f_nn, pred_Tout_r_nn = [], []
    pred_T_Fmotor_nn, pred_N_Fmotor_nn = [], []
    pred_T_Rmotor_nn, pred_N_Rmotor_nn = [], []
    pred_V_nn = []

    pred_P_total_base, pred_P_f_base, pred_P_r_base = [], [], []
    pred_Tout_f_base, pred_Tout_r_base = [], []
    pred_T_Fmotor_base, pred_N_Fmotor_base = [], []
    pred_T_Rmotor_base, pred_N_Rmotor_base = [], []
    pred_V_base = []

    for t in range(T - 1):
        Ubat = seq[t, 3]
        v_tgt = seq[t, 1]
        v_next_true = seq[t + 1, 1]
        Slope = seq[t, 2]
        Tin_front = seq[t, 18]
        Tin_rear = seq[t, 20]
        mdot_front = seq[t, 24]
        mdot_rear = seq[t, 25]
        ags_open = seq[t, 17]
        Brk_masterCylinder_pressure = seq[t, 27]
        Brk_Cylinder_pressure = seq[t, 28]

        Tout_front = seq[t, 19]
        Tout_rear = seq[t, 21]
        P_total = seq[t, 16]
        P_f = seq[t, 10]
        T_f = seq[t, 7]
        N_f = seq[t, 6]
        P_r = seq[t, 15]
        T_r = seq[t, 12]
        N_r = seq[t, 11]
        SOC = seq[t, 5]
        T_Fmotor = seq[t, 22]
        T_Rmotor = seq[t, 23]

        # 与 train_on_single_sequence 中完全一致的归一化输入
        # F_in = normalize(tf.expand_dims(tf.stack([v_tgt, Slope, SOC, P_f, T_f, N_f]), axis=0),
        #                  min_vals_F_in, max_vals_F_in)
        # R_in = normalize(tf.expand_dims(tf.stack([v_tgt, Slope, SOC, P_r, T_r, N_f]), axis=0),
        #                  min_vals_R_in, max_vals_R_in)
        # Machine_EFF_in = normalize(tf.expand_dims(tf.stack([v_tgt, Slope, SOC, T_f, N_f, T_r, N_f]), axis=0),
        #                            min_vals_Machine_EFF_in, max_vals_Machine_EFF_in)
        # beta_in = normalize(
        #     tf.expand_dims(tf.stack([v_tgt, SOC, ags_open, Tin_front, Tout_front, Tin_rear, Tout_rear]), axis=0),
        #     min_vals_beta_in, max_vals_beta_in)
        # Cp_F_in = normalize(
        #     tf.expand_dims(tf.stack([v_tgt, Slope, Tin_front, Tout_front, T_f, mdot_front]), axis=0),
        #     min_vals_Cp_F_in, max_vals_Cp_F_in)
        # Cp_R_in = normalize(
        #     tf.expand_dims(tf.stack([v_tgt, Slope, Tin_rear, Tout_rear, T_r, mdot_rear]), axis=0),
        #     min_vals_Cp_R_in, max_vals_Cp_R_in)
        # Aux_in = normalize(
        #     tf.expand_dims(tf.stack([v_tgt, Ubat, Slope, SOC, ags_open, P_total, P_f, P_r]), axis=0),
        #     min_vals_Aux_in, max_vals_Aux_in)
        # 构造 1D float32 tensor
        # F_vec = tf.constant([v_tgt, Slope, SOC, P_f, T_f, N_f], dtype=tf.float32)
        # F_in = normalize(tf.expand_dims(F_vec, axis=0), min_vals_F_in, max_vals_F_in)
        #
        # R_vec = tf.constant([v_tgt, Slope, SOC, P_r, T_r, N_r], dtype=tf.float32)
        # R_in = normalize(tf.expand_dims(R_vec, axis=0), min_vals_R_in, max_vals_R_in)
        #
        # Machine_vec = tf.constant([v_tgt, Slope, SOC, T_f, N_f, T_r, N_r], dtype=tf.float32)
        # Machine_EFF_in = normalize(tf.expand_dims(Machine_vec, axis=0),
        #                            min_vals_Machine_EFF_in, max_vals_Machine_EFF_in)
        #
        # beta_vec = tf.constant([v_tgt, SOC, ags_open, Tin_front, Tout_front, Tin_rear, Tout_rear],
        #                        dtype=tf.float32)
        # beta_in = normalize(tf.expand_dims(beta_vec, axis=0),
        #                     min_vals_beta_in, max_vals_beta_in)
        #
        # CpF_vec = tf.constant([v_tgt, Slope, Tin_front, Tout_front, T_f, mdot_front],
        #                       dtype=tf.float32)
        # Cp_F_in = normalize(tf.expand_dims(CpF_vec, axis=0),
        #                     min_vals_Cp_F_in, max_vals_Cp_F_in)
        #
        # CpR_vec = tf.constant([v_tgt, Slope, Tin_rear, Tout_rear, T_r, mdot_rear],
        #                       dtype=tf.float32)
        # Cp_R_in = normalize(tf.expand_dims(CpR_vec, axis=0),
        #                     min_vals_Cp_R_in, max_vals_Cp_R_in)
        #
        # Aux_vec = tf.constant([v_tgt, Ubat, Slope, SOC, ags_open, P_total, P_f, P_r],
        #                       dtype=tf.float32)
        # Aux_in = normalize(tf.expand_dims(Aux_vec, axis=0),
        #                    min_vals_Aux_in, max_vals_Aux_in)
        #
        # # ... 上面构造 F_in, R_in, Machine_EFF_in, beta_in, Cp_F_in, Cp_R_in, Aux_in 之后
        # print("Dtypes before model call:")
        # print("  F_in:", F_in.dtype, "min/max:", min_vals_F_in.dtype, max_vals_F_in.dtype)
        # print("  R_in:", R_in.dtype, "min/max:", min_vals_R_in.dtype, max_vals_R_in.dtype)
        # print("  Machine_EFF_in:", Machine_EFF_in.dtype, "min/max:", min_vals_Machine_EFF_in.dtype, max_vals_Machine_EFF_in.dtype)
        # print("  beta_in:", beta_in.dtype, "min/max:", min_vals_beta_in.dtype, max_vals_beta_in.dtype)
        # print("  Cp_F_in:", Cp_F_in.dtype, "min/max:", min_vals_Cp_F_in.dtype, max_vals_Cp_F_in.dtype)
        # print("  Cp_R_in:", Cp_R_in.dtype, "min/max:", min_vals_Cp_R_in.dtype, max_vals_Cp_R_in.dtype)
        # print("  Aux_in:", Aux_in.dtype, "min/max:", min_vals_Aux_in.dtype, max_vals_Aux_in.dtype)
        #
        #
        # # 用加载的 model 得到校正参数
        # # params_correct = model([F_in, R_in, Machine_EFF_in, beta_in, Cp_F_in, Cp_R_in, Aux_in])
        # # 用加载的 model 得到校正参数（带调试信息）
        # try:
        #     params_correct = model([F_in, R_in, Machine_EFF_in, beta_in, Cp_F_in, Cp_R_in, Aux_in])
        # except Exception as e:
        #     import traceback
        #     print("模型前向传播出错:", e)
        #     traceback.print_exc()
        #     break  # 或 return，先只看一条，方便调试

        # ==== 构造一帧特征（先用 numpy.float32） ====
        F_np = np.array([v_tgt, Slope, SOC, P_f, T_f, N_f], dtype=np.float32)[None, :]  # shape (1,6)
        R_np = np.array([v_tgt, Slope, SOC, P_r, T_r, N_r], dtype=np.float32)[None, :]
        M_np = np.array([v_tgt, Slope, SOC, T_f, N_f, T_r, N_r], dtype=np.float32)[None, :]
        beta_np = np.array([v_tgt, SOC, ags_open, Tin_front, Tout_front, Tin_rear, Tout_rear],
                           dtype=np.float32)[None, :]
        CpF_np = np.array([v_tgt, Slope, Tin_front, Tout_front, T_f, mdot_front],
                          dtype=np.float32)[None, :]
        CpR_np = np.array([v_tgt, Slope, Tin_rear, Tout_rear, T_r, mdot_rear],
                          dtype=np.float32)[None, :]
        Aux_np = np.array([v_tgt, Ubat, Slope, SOC, ags_open, P_total, P_f, P_r],
                          dtype=np.float32)[None, :]

        # ==== normalize 用 numpy 版本 ====
        def normalize_np(x, min_vals, max_vals):
            # min/max 是从 prepare_min_max_from_train 返回的 numpy 数组或 tensor，先转 numpy
            mv = np.array(min_vals, dtype=np.float32)
            Mv = np.array(max_vals, dtype=np.float32)
            denom = np.maximum(Mv - mv, 1e-8)
            return (x - mv) / denom

        F_in_np = normalize_np(F_np, min_vals_F_in, max_vals_F_in)
        R_in_np = normalize_np(R_np, min_vals_R_in, max_vals_R_in)
        M_in_np = normalize_np(M_np, min_vals_Machine_EFF_in, max_vals_Machine_EFF_in)
        beta_in_np = normalize_np(beta_np, min_vals_beta_in, max_vals_beta_in)
        CpF_in_np = normalize_np(CpF_np, min_vals_Cp_F_in, max_vals_Cp_F_in)
        CpR_in_np = normalize_np(CpR_np, min_vals_Cp_R_in, max_vals_Cp_R_in)
        Aux_in_np = normalize_np(Aux_np, min_vals_Aux_in, max_vals_Aux_in)

        # 再统一转成 float32 的 Tensor
        F_in = tf.convert_to_tensor(F_in_np, dtype=tf.float32)
        R_in = tf.convert_to_tensor(R_in_np, dtype=tf.float32)
        Machine_EFF_in = tf.convert_to_tensor(M_in_np, dtype=tf.float32)
        beta_in = tf.convert_to_tensor(beta_in_np, dtype=tf.float32)
        Cp_F_in = tf.convert_to_tensor(CpF_in_np, dtype=tf.float32)
        Cp_R_in = tf.convert_to_tensor(CpR_in_np, dtype=tf.float32)
        Aux_in = tf.convert_to_tensor(Aux_in_np, dtype=tf.float32)


        try:
            params_correct = model([F_in, R_in, Machine_EFF_in, beta_in, Cp_F_in, Cp_R_in, Aux_in])
        except Exception as e:
            import traceback
            print("模型前向传播出错:", e)
            traceback.print_exc()
            break

        # 物理 drivers（与训练一致）
        drivers = (Ubat, v_tgt, Slope,
                   Tin_front, Tin_rear,
                   mdot_front, mdot_rear,
                   ags_open,
                   Brk_masterCylinder_pressure, Brk_Cylinder_pressure,
                   T_f, N_f, T_r, N_r,
                   v_next_true)

        # NN 修正版本仿真
        #sim_state_nn = powertrain_step(sim_state_nn, drivers, params_correct, params)
        params_correct_np = params_correct.numpy().astype(np.float32)
        sim_state_nn = powertrain_step_np(sim_state_nn, drivers, params_correct_np, params)

        # 基线版本：用固定参数
        baseline_beta = 0.8
        try:
            if isinstance(params.get('motors'), list) and len(params['motors']) > 1:
                baseline_beta = float(params['motors'][1].get('beta_cool', baseline_beta))
        except Exception:
            pass

        # params_correct_base = np.array([[1.0, 1.0, 1.0,
        #                                  baseline_beta,
        #                                  1.0, 1.0,
        #                                  0.0]],  # Aux_Pack_extra_kW = 0
        #                                dtype=np.float32)   # shape (1,7)
        #
        # # 调用基线物理模型
        # sim_state_base = powertrain_step(sim_state_base, drivers, params_correct_base, params)
        params_correct_base = np.array([[1.0, 1.0, 1.0,
                                         baseline_beta,
                                         1.0, 1.0,
                                         0.0]], dtype=np.float32)
        sim_state_base = powertrain_step_np(sim_state_base, drivers, params_correct_base, params)


        # 按训练中的 state 索引记录输出
        pred_P_total_nn.append(sim_state_nn[8])
        pred_P_f_nn.append(sim_state_nn[9])
        pred_P_r_nn.append(sim_state_nn[10])
        pred_Tout_f_nn.append(sim_state_nn[11])
        pred_Tout_r_nn.append(sim_state_nn[12])
        pred_V_nn.append(sim_state_nn[1])
        pred_T_Fmotor_nn.append(sim_state_nn[14])
        pred_N_Fmotor_nn.append(sim_state_nn[13])
        pred_T_Rmotor_nn.append(sim_state_nn[16])
        pred_N_Rmotor_nn.append(sim_state_nn[15])

        pred_P_total_base.append(sim_state_base[8])
        pred_P_f_base.append(sim_state_base[9])
        pred_P_r_base.append(sim_state_base[10])
        pred_Tout_f_base.append(sim_state_base[11])
        pred_Tout_r_base.append(sim_state_base[12])
        pred_V_base.append(sim_state_base[1])
        pred_T_Fmotor_base.append(sim_state_base[14])
        pred_N_Fmotor_base.append(sim_state_base[13])
        pred_T_Rmotor_base.append(sim_state_base[16])
        pred_N_Rmotor_base.append(sim_state_base[15])

    # 真值（与训练 loss 中对齐：预测 t 对应真实 t）
    true_P_total = seq[:-1, 16]
    true_P_f = seq[:-1, 10]
    true_P_r = seq[:-1, 15]
    true_Tout_f = seq[:-1, 19]
    true_Tout_r = seq[:-1, 21]
    true_T_Fmotor = seq[:-1, 7]
    true_N_Fmotor = seq[:-1, 6]
    true_T_Rmotor = seq[:-1, 12]
    true_N_Rmotor = seq[:-1, 11]
    true_V = seq[:-1, 1]

    # 转为 numpy，功率乘 0.001 变 kW，保持和训练中一致
    pred_P_total_nn = 0.001*np.array(pred_P_total_nn, dtype=np.float32)
    pred_P_f_nn = 0.001*np.array(pred_P_f_nn, dtype=np.float32)
    pred_P_r_nn = 0.001*np.array(pred_P_r_nn, dtype=np.float32)
    pred_Tout_f_nn = np.array(pred_Tout_f_nn, dtype=np.float32)
    pred_Tout_r_nn = np.array(pred_Tout_r_nn, dtype=np.float32)
    pred_T_Fmotor_nn = np.array(pred_T_Fmotor_nn, dtype=np.float32)
    pred_N_Fmotor_nn = np.array(pred_N_Fmotor_nn, dtype=np.float32)
    pred_T_Rmotor_nn = np.array(pred_T_Rmotor_nn, dtype=np.float32)
    pred_N_Rmotor_nn = np.array(pred_N_Rmotor_nn, dtype=np.float32)
    pred_V_nn = np.array(pred_V_nn, dtype=np.float32)

    pred_P_total_base = 0.001*np.array(pred_P_total_base, dtype=np.float32)
    pred_P_f_base = 0.001*np.array(pred_P_f_base, dtype=np.float32)
    pred_P_r_base = 0.001*np.array(pred_P_r_base, dtype=np.float32)
    pred_Tout_f_base = np.array(pred_Tout_f_base, dtype=np.float32)
    pred_Tout_r_base = np.array(pred_Tout_r_base, dtype=np.float32)
    pred_T_Fmotor_base = np.array(pred_T_Fmotor_base, dtype=np.float32)
    pred_N_Fmotor_base = np.array(pred_N_Fmotor_base, dtype=np.float32)
    pred_T_Rmotor_base = np.array(pred_T_Rmotor_base, dtype=np.float32)
    pred_N_Rmotor_base = np.array(pred_N_Rmotor_base, dtype=np.float32)
    pred_V_base = np.array(pred_V_base, dtype=np.float32)

    def rmse(a, b):
        return np.sqrt(np.mean((a - b) ** 2))

    metrics_nn = {
        'P_total_rmse': rmse(pred_P_total_nn, true_P_total),
        'P_f_rmse': rmse(pred_P_f_nn, true_P_f),
        'P_r_rmse': rmse(pred_P_r_nn, true_P_r),
        'Tout_f_rmse': rmse(pred_Tout_f_nn, true_Tout_f),
        'Tout_r_rmse': rmse(pred_Tout_r_nn, true_Tout_r),
        'V_rmse': rmse(pred_V_nn, true_V),
    }
    print("NN 修正 RMSE:", metrics_nn)

    metrics_base = {
        'P_total_rmse': rmse(pred_P_total_base, true_P_total),
        'P_f_rmse': rmse(pred_P_f_base, true_P_f),
        'P_r_rmse': rmse(pred_P_r_base, true_P_r),
        'Tout_f_rmse': rmse(pred_Tout_f_base, true_Tout_f),
        'Tout_r_rmse': rmse(pred_Tout_r_base, true_Tout_r),
        'V_rmse': rmse(pred_V_base, true_V),
    }
    print("XX 基线 RMSE:", metrics_base)

    # ------------------ 绘图 ------------------
    t_axis = np.arange(len(pred_P_total_nn))
    fig, axs = plt.subplots(10, 1, figsize=(10, 16), sharex=True)

    axs[0].plot(t_axis, true_P_total, label='True P_total', color='C0')
    axs[0].plot(t_axis, pred_P_total_nn, label='NN P_total', color='C1', linestyle='--')
    axs[0].plot(t_axis, pred_P_total_base, label='Base P_total', color='C2', linestyle=':')
    axs[0].legend(); axs[0].set_ylabel('P_total (kW)')

    axs[1].plot(t_axis, true_P_f, label='True P_f', color='C0')
    axs[1].plot(t_axis, pred_P_f_nn, label='NN P_f', color='C1', linestyle='--')
    axs[1].plot(t_axis, pred_P_f_base, label='Base P_f', color='C2', linestyle=':')
    axs[1].legend(); axs[1].set_ylabel('P_f (kW)')

    axs[2].plot(t_axis, true_P_r, label='True P_r', color='C0')
    axs[2].plot(t_axis, pred_P_r_nn, label='NN P_r', color='C1', linestyle='--')
    axs[2].plot(t_axis, pred_P_r_base, label='Base P_r', color='C2', linestyle=':')
    axs[2].legend(); axs[2].set_ylabel('P_r (kW)')

    axs[3].plot(t_axis, true_Tout_f, label='True Tout_front', color='C0')
    axs[3].plot(t_axis, pred_Tout_f_nn, label='NN Tout_front', color='C1', linestyle='--')
    axs[3].plot(t_axis, pred_Tout_f_base, label='Base Tout_front', color='C2', linestyle=':')
    axs[3].legend(); axs[3].set_ylabel('Tout_front')

    axs[4].plot(t_axis, true_Tout_r, label='True Tout_rear', color='C0')
    axs[4].plot(t_axis, pred_Tout_r_nn, label='NN Tout_rear', color='C1', linestyle='--')
    axs[4].plot(t_axis, pred_Tout_r_base, label='Base Tout_rear', color='C2', linestyle=':')
    axs[4].legend(); axs[4].set_ylabel('Tout_rear')

    axs[5].plot(t_axis, true_T_Fmotor, label='True T_Fmotor', color='C0')
    axs[5].plot(t_axis, pred_T_Fmotor_nn, label='NN T_Fmotor', color='C1', linestyle='--')
    axs[5].plot(t_axis, pred_T_Fmotor_base, label='Base T_Fmotor', color='C2', linestyle=':')
    axs[5].legend(); axs[5].set_ylabel('T_Fmotor')

    axs[6].plot(t_axis, true_T_Rmotor, label='True T_Rmotor', color='C0')
    axs[6].plot(t_axis, pred_T_Rmotor_nn, label='NN T_Rmotor', color='C1', linestyle='--')
    axs[6].plot(t_axis, pred_T_Rmotor_base, label='Base T_Rmotor', color='C2', linestyle=':')
    axs[6].legend(); axs[6].set_ylabel('T_Rmotor')

    axs[7].plot(t_axis, true_N_Fmotor, label='True N_Fmotor', color='C0')
    axs[7].plot(t_axis, pred_N_Fmotor_nn, label='NN N_Fmotor', color='C1', linestyle='--')
    axs[7].plot(t_axis, pred_N_Fmotor_base, label='Base N_Fmotor', color='C2', linestyle=':')
    axs[7].legend(); axs[7].set_ylabel('N_Fmotor')

    axs[8].plot(t_axis, true_N_Rmotor, label='True N_Rmotor', color='C0')
    axs[8].plot(t_axis, pred_N_Rmotor_nn, label='NN N_Rmotor', color='C1', linestyle='--')
    axs[8].plot(t_axis, pred_N_Rmotor_base, label='Base N_Rmotor', color='C2', linestyle=':')
    axs[8].legend(); axs[8].set_ylabel('N_Rmotor')

    axs[9].plot(t_axis, true_V, label='True V', color='C0')
    axs[9].plot(t_axis, pred_V_nn, label='NN V', color='C1', linestyle='--')
    axs[9].plot(t_axis, pred_V_base, label='Base V', color='C2', linestyle=':')
    axs[9].legend(); axs[9].set_ylabel('v_tgt'); axs[9].set_xlabel('time step')

    plt.suptitle(os.path.basename(file_path))
    plt.tight_layout(rect=[0, 0.03, 1, 0.97])

    save_path = os.path.join(save_folder, os.path.splitext(os.path.basename(file_path))[0] + '_compare.png')
    fig.savefig(save_path)
    plt.close(fig)
    print("图已保存到:", save_path)
    # ---------- 将本文件的 RMSE 写入汇总 CSV ----------
    summary_file = os.path.join(save_folder, "summary_rmse.csv")
    header = ["file", "model",
              "P_total_rmse", "P_f_rmse", "P_r_rmse",
              "Tout_f_rmse", "Tout_r_rmse", "V_rmse"]

    # 如果文件不存在，先写表头
    if not os.path.exists(summary_file):
        with open(summary_file, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(header)

    # 追加写入当前文件的 NN 和 BASE RMSE
    with open(summary_file, "a", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([os.path.basename(file_path), "NN",
                         metrics_nn["P_total_rmse"], metrics_nn["P_f_rmse"], metrics_nn["P_r_rmse"],
                         metrics_nn["Tout_f_rmse"], metrics_nn["Tout_r_rmse"], metrics_nn["V_rmse"]])
        writer.writerow([os.path.basename(file_path), "BASE",
                         metrics_base["P_total_rmse"], metrics_base["P_f_rmse"], metrics_base["P_r_rmse"],
                         metrics_base["Tout_f_rmse"], metrics_base["Tout_r_rmse"], metrics_base["V_rmse"]])

# ------------------ 主流程 ------------------
if __name__ == "__main__":
    print("开始加载模型...")
    model = load_trained_model(MODEL_PATH)

    # === 2. dummy 前向传播测试 ===
    print("测试模型前向传播 dtype ...")
    dummy_F = tf.zeros((1, 6), dtype=tf.float32)
    dummy_R = tf.zeros((1, 6), dtype=tf.float32)
    dummy_M = tf.zeros((1, 7), dtype=tf.float32)
    dummy_b = tf.zeros((1, 7), dtype=tf.float32)
    dummy_Cf = tf.zeros((1, 6), dtype=tf.float32)
    dummy_Cr = tf.zeros((1, 6), dtype=tf.float32)
    dummy_Aux = tf.zeros((1, 8), dtype=tf.float32)
    try:
        out = model([dummy_F, dummy_R, dummy_M, dummy_b, dummy_Cf, dummy_Cr, dummy_Aux])
        print("dummy forward ok, out dtype:", out.dtype)
    except Exception as e:
        import traceback

        print("dummy 前向传播出错:", e)
        traceback.print_exc()
        raise SystemExit("模型内部仍有 dtype 问题，先修这个再继续。")

    # 计算训练集的 min/max，用于测试归一化
    (min_vals_F_in, max_vals_F_in,
     min_vals_R_in, max_vals_R_in,
     min_vals_Machine_EFF_in, max_vals_Machine_EFF_in,
     min_vals_beta_in, max_vals_beta_in,
     min_vals_Cp_F_in, max_vals_Cp_F_in,
     min_vals_Cp_R_in, max_vals_Cp_R_in,
     min_vals_Aux_in, max_vals_Aux_in) = prepare_min_max_from_train()

    test_files = sorted(glob.glob(os.path.join(TEST_DATA_FOLDER, '*.csv')))
    if len(test_files) == 0:
        print("测试集目录中没有 csv 文件：", TEST_DATA_FOLDER)
    else:
        import traceback

        for f in test_files:
            try:
                simulate_and_plot(model, f, RESULT_SAVE_FOLDER,
                                  min_vals_F_in, max_vals_F_in,
                                  min_vals_R_in, max_vals_R_in,
                                  min_vals_Machine_EFF_in, max_vals_Machine_EFF_in,
                                  min_vals_beta_in, max_vals_beta_in,
                                  min_vals_Cp_F_in, max_vals_Cp_F_in,
                                  min_vals_Cp_R_in, max_vals_Cp_R_in,
                                  min_vals_Aux_in, max_vals_Aux_in)
            except Exception as e:
                print("处理文件出错:", f, e)
                traceback.print_exc()  # 关键：打印完整堆栈
                break  # 为了看清楚，先报一次就停

    print("全部完成。")
