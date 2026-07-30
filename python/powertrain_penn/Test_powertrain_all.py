## 该代码用于测试所有PENN训练得到的模型
import os
import glob
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import tensorflow as tf
import keras
from keras.saving import load_model
from read_data import read_data
from read_eta_map_rpm import read_eta_map_rpm
from powertrain import powertrain_step_np
import csv

keras.config.enable_unsafe_deserialization()

# ------------------ 路径设置 ------------------
current_dir = os.path.dirname(os.path.abspath(__file__))
MAP_path = os.path.join(current_dir, 'MAP')
NNmodel_path = os.path.join(current_dir, 'NNmodel')
Train_data_path = os.path.join(current_dir, 'Train_data')   # 用于计算 min/max
TEST_DATA_FOLDER = os.path.join(current_dir, 'Test_data')
RESULT_SAVE_FOLDER = os.path.join(current_dir, 'Results_pic', 'Pic_all_260105')
os.makedirs(RESULT_SAVE_FOLDER, exist_ok=True)

# 指定要调用的模型文件名
#MODEL_FILENAMES = [f'physics_informed_powertrain_model_{i}.keras' for i in range(1, 9)]
MODEL_FILENAMES = [
    'physics_informed_powertrain_model_3_1.keras',
    'physics_informed_powertrain_model_4_1.keras',
    'physics_informed_powertrain_model_6_1.keras',
    'physics_informed_powertrain_model_7_1.keras',
    #'physics_informed_powertrain_model_11.keras',
    'physics_informed_powertrain_model_6.keras'
]
# ------------------ 工具函数：与训练脚本完全一致 ------------------
def normalize(inputs, min_vals, max_vals):
    inputs = tf.cast(inputs, tf.float32)
    min_vals = tf.cast(min_vals, tf.float32)
    max_vals = tf.cast(max_vals, tf.float32)
    denom = tf.maximum(max_vals - min_vals, 1e-8)
    return (inputs - min_vals) / denom

def prepare_data_and_get_min_max(dataframe):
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

from keras import layers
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
    'Cd': 0.18,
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
def load_trained_model(model_path):
    custom_objects = {"AuxTanhScale": AuxTanhScale}
    tf.keras.backend.set_floatx('float32')
    try:
        model = load_model(model_path, compile=False, custom_objects=custom_objects)
        for v in model.variables:
            if v.dtype == tf.float64:
                v.assign(tf.cast(v, tf.float32))
        return model
    except Exception as e:
        print("模型加载失败:", model_path, e)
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

# ------------------ 每个文件：对比多模型 + 基线 并绘图 ------------------
def simulate_and_plot_multi(models_dict,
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

    # 真值（预测 t 对齐真实 t）
    true_P_total = seq[:-1, 16]   # kW
    true_Tout_f  = seq[:-1, 19]
    true_Tout_r  = seq[:-1, 21]
    true_V       = seq[1:, 1]

    # 归一化的 numpy 版本
    def normalize_np(x, min_vals, max_vals):
        mv = np.array(min_vals, dtype=np.float32)
        Mv = np.array(max_vals, dtype=np.float32)
        denom = np.maximum(Mv - mv, 1e-8)
        return (x - mv) / denom

    predictions = {}  # name -> dict of arrays
    metrics = {}      # name -> dict of rmse

    # ------------------ 基线（无 NN 修正） ------------------
    # 初始化状态（用首帧）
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

    sim_state_base = (Ubat, v_tgt, Slope,
                      Tin_front, Tin_rear,
                      mdot_front, mdot_rear,
                      ags_open,
                      P_elec_tot, P_elec_f, P_elec_r,
                      Tout_front, Tout_rear,
                      Spd_Fmotor, Trq_Fmotor,
                      Spd_Rmotor, Trq_Rmotor)

    # baseline beta 从参数中读取（后电机设置），默认 0.8
    baseline_beta = 0.8
    try:
        if isinstance(params.get('motors'), list) and len(params['motors']) > 1:
            baseline_beta = float(params['motors'][1].get('beta_cool', baseline_beta))
    except Exception:
        pass

    params_correct_base = np.array([[1.0, 1.0, 1.0,
                                     baseline_beta,
                                     1.0, 1.0,
                                     0.0]], dtype=np.float32)  # (1,7)

    pred_P_total_base, pred_Tout_f_base, pred_Tout_r_base, pred_V_base = [], [], [], []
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
        T_f = seq[t, 7]
        N_f = seq[t, 6]
        T_r = seq[t, 12]
        N_r = seq[t, 11]

        drivers = (Ubat, v_tgt, Slope,
                   Tin_front, Tin_rear,
                   mdot_front, mdot_rear,
                   ags_open,
                   Brk_masterCylinder_pressure, Brk_Cylinder_pressure,
                   T_f, N_f, T_r, N_r,
                   v_next_true)

        sim_state_base = powertrain_step_np(sim_state_base, drivers, params_correct_base, params)

        pred_P_total_base.append(sim_state_base[8] * 0.001)
        pred_Tout_f_base.append(sim_state_base[11])
        pred_Tout_r_base.append(sim_state_base[12])
        pred_V_base.append(sim_state_base[1])

    pred_P_total_base = np.array(pred_P_total_base, dtype=np.float32)
    pred_Tout_f_base  = np.array(pred_Tout_f_base,  dtype=np.float32)
    pred_Tout_r_base  = np.array(pred_Tout_r_base,  dtype=np.float32)
    pred_V_base       = np.array(pred_V_base,       dtype=np.float32)

    def rmse(a, b):
        return np.sqrt(np.mean((a - b) ** 2))

    metrics["BASE"] = {
        'P_total_rmse': rmse(pred_P_total_base, true_P_total),
        'Tout_f_rmse':  rmse(pred_Tout_f_base,  true_Tout_f),
        'Tout_r_rmse':  rmse(pred_Tout_r_base,  true_Tout_r),
        'V_rmse':       rmse(pred_V_base,       true_V)
    }
    predictions["BASE"] = {
        'P_total': pred_P_total_base,
        'Tout_f':  pred_Tout_f_base,
        'Tout_r':  pred_Tout_r_base,
        'V':       pred_V_base
    }

    # ------------------ 8 个 NN 模型 ------------------
    for model_name, model in models_dict.items():
        # 初始化状态（用首帧）
        sim_state = (initial[3], initial[1], initial[2],
                     initial[18], initial[20],
                     initial[24], initial[25],
                     initial[17],
                     initial[16], initial[10], initial[15],
                     initial[19], initial[21],
                     initial[6], initial[7],
                     initial[11], initial[12])

        pred_P_total, pred_Tout_f, pred_Tout_r, pred_V = [], [], [], []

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

            # 构造单帧输入（numpy）
            F_np   = np.array([v_tgt, Slope, SOC, P_f, T_f, N_f], dtype=np.float32)[None, :]
            R_np   = np.array([v_tgt, Slope, SOC, P_r, T_r, N_r], dtype=np.float32)[None, :]
            M_np   = np.array([v_tgt, Slope, SOC, T_f, N_f, T_r, N_r], dtype=np.float32)[None, :]
            beta_np= np.array([v_tgt, SOC, ags_open, Tin_front, Tout_front, Tin_rear, Tout_rear],
                              dtype=np.float32)[None, :]
            CpF_np = np.array([v_tgt, Slope, Tin_front, Tout_front, T_f, mdot_front],
                              dtype=np.float32)[None, :]
            CpR_np = np.array([v_tgt, Slope, Tin_rear, Tout_rear, T_r, mdot_rear],
                              dtype=np.float32)[None, :]
            Aux_np = np.array([v_tgt, Ubat, Slope, SOC, ags_open, P_total, P_f, P_r],
                              dtype=np.float32)[None, :]

            # 归一化并转 TF
            F_in   = tf.convert_to_tensor(normalize_np(F_np,   min_vals_F_in,             max_vals_F_in),             dtype=tf.float32)
            R_in   = tf.convert_to_tensor(normalize_np(R_np,   min_vals_R_in,             max_vals_R_in),             dtype=tf.float32)
            M_in   = tf.convert_to_tensor(normalize_np(M_np,   min_vals_Machine_EFF_in,   max_vals_Machine_EFF_in),   dtype=tf.float32)
            b_in   = tf.convert_to_tensor(normalize_np(beta_np,min_vals_beta_in,          max_vals_beta_in),          dtype=tf.float32)
            CpF_in = tf.convert_to_tensor(normalize_np(CpF_np, min_vals_Cp_F_in,          max_vals_Cp_F_in),          dtype=tf.float32)
            CpR_in = tf.convert_to_tensor(normalize_np(CpR_np, min_vals_Cp_R_in,          max_vals_Cp_R_in),          dtype=tf.float32)
            Aux_in = tf.convert_to_tensor(normalize_np(Aux_np, min_vals_Aux_in,           max_vals_Aux_in),           dtype=tf.float32)

            # 模型推理
            try:
                params_correct = model([F_in, R_in, M_in, b_in, CpF_in, CpR_in, Aux_in])
            except Exception as e:
                print(f"模型 {model_name} 前向传播出错:", e)
                raise

            params_correct_np = params_correct.numpy().astype(np.float32)

            # 物理 drivers
            drivers = (Ubat, v_tgt, Slope,
                       Tin_front, Tin_rear,
                       mdot_front, mdot_rear,
                       ags_open,
                       Brk_masterCylinder_pressure, Brk_Cylinder_pressure,
                       T_f, N_f, T_r, N_r,
                       v_next_true)

            # 仿真一步
            sim_state = powertrain_step_np(sim_state, drivers, params_correct_np, params)

            # 记录必要输出（功率转 kW）
            pred_P_total.append(sim_state[8] * 0.001)
            pred_Tout_f.append(sim_state[11])
            pred_Tout_r.append(sim_state[12])
            pred_V.append(sim_state[1])

        pred_P_total = np.array(pred_P_total, dtype=np.float32)
        pred_Tout_f  = np.array(pred_Tout_f,  dtype=np.float32)
        pred_Tout_r  = np.array(pred_Tout_r,  dtype=np.float32)
        pred_V       = np.array(pred_V,       dtype=np.float32)

        metrics[model_name] = {
            'P_total_rmse': rmse(pred_P_total, true_P_total),
            'Tout_f_rmse':  rmse(pred_Tout_f,  true_Tout_f),
            'Tout_r_rmse':  rmse(pred_Tout_r,  true_Tout_r),
            'V_rmse':       rmse(pred_V,       true_V)
        }

        predictions[model_name] = {
            'P_total': pred_P_total,
            'Tout_f':  pred_Tout_f,
            'Tout_r':  pred_Tout_r,
            'V':       pred_V
        }

    # ------------------ 绘图（只画 4 个） ------------------
    t_axis = np.arange(len(true_P_total))
    fig, axs = plt.subplots(4, 1, figsize=(11, 11), sharex=True)

    # 1) P_total
    axs[0].plot(t_axis, true_P_total, label='True P_total', color='k', linewidth=2)
    axs[0].plot(t_axis, predictions["BASE"]['P_total'], label='BASE P_total', linestyle=':', linewidth=2)
    for name, pred in predictions.items():
        if name == "BASE":
            continue
        axs[0].plot(t_axis, pred['P_total'], label=f'{name} P_total', linestyle='--')
    axs[0].legend(ncol=3, fontsize=8)
    axs[0].set_ylabel('P_total (kW)')

    # 4) Tout_front
    axs[1].plot(t_axis, true_Tout_f, label='True Tout_front', color='k', linewidth=2)
    axs[1].plot(t_axis, predictions["BASE"]['Tout_f'], label='BASE Tout_front', linestyle=':', linewidth=2)
    for name, pred in predictions.items():
        if name == "BASE":
            continue
        axs[1].plot(t_axis, pred['Tout_f'], label=f'{name} Tout_front', linestyle='--')
    axs[1].legend(ncol=3, fontsize=8)
    axs[1].set_ylabel('Tout_front')

    # 5) Tout_rear
    axs[2].plot(t_axis, true_Tout_r, label='True Tout_rear', color='k', linewidth=2)
    axs[2].plot(t_axis, predictions["BASE"]['Tout_r'], label='BASE Tout_rear', linestyle=':', linewidth=2)
    for name, pred in predictions.items():
        if name == "BASE":
            continue
        axs[2].plot(t_axis, pred['Tout_r'], label=f'{name} Tout_rear', linestyle='--')
    axs[2].legend(ncol=3, fontsize=8)
    axs[2].set_ylabel('Tout_rear')

    # 10) V
    axs[3].plot(t_axis, true_V, label='True V', color='k', linewidth=2)
    axs[3].plot(t_axis, predictions["BASE"]['V'], label='BASE V', linestyle=':', linewidth=2)
    for name, pred in predictions.items():
        if name == "BASE":
            continue
        axs[3].plot(t_axis, pred['V'], label=f'{name} V', linestyle='--')
    axs[3].legend(ncol=3, fontsize=8)
    axs[3].set_ylabel('v_tgt')
    axs[3].set_xlabel('time step')

    plt.suptitle(os.path.basename(file_path))
    plt.tight_layout(rect=[0, 0.03, 1, 0.97])

    save_path = os.path.join(save_folder, os.path.splitext(os.path.basename(file_path))[0] + '_compare_8models_plus_base.png')
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
    print("图已保存到:", save_path)

    # ------------------ 写入汇总 CSV（BASE + 每个模型一行） ------------------
    summary_file = os.path.join(save_folder, "summary_rmse.csv")
    header = ["file", "model", "P_total_rmse", "Tout_f_rmse", "Tout_r_rmse", "V_rmse"]

    file_exists = os.path.exists(summary_file)
    with open(summary_file, "a", newline="") as f:
        writer = csv.writer(f)
        if not file_exists:
            writer.writerow(header)
        for name, m in metrics.items():
            writer.writerow([
                os.path.basename(file_path), name,
                m["P_total_rmse"], m["Tout_f_rmse"], m["Tout_r_rmse"], m["V_rmse"]
            ])

    print("各模型 RMSE（含基线）:")
    for name, m in metrics.items():
        print(f"  {name}: P_total={m['P_total_rmse']:.4f}, Tout_f={m['Tout_f_rmse']:.4f}, Tout_r={m['Tout_r_rmse']:.4f}, V={m['V_rmse']:.4f}")

# ------------------ 主流程 ------------------
if __name__ == "__main__":
    # 1) 加载 8 个模型
    models_dict = {}
    for fname in MODEL_FILENAMES:
        model_path = os.path.join(NNmodel_path, fname)
        if not os.path.exists(model_path):
            print("模型文件不存在，跳过：", model_path)
            continue
        model = load_trained_model(model_path)
        models_dict[os.path.splitext(fname)[0]] = model

    if not models_dict:
        raise SystemExit("没有可用模型，检查 NNmodel 路径和文件名。")

    # 2) 对每个模型做一次 dummy 前向检查 dtype/形状
    print("测试模型前向传播 dtype ...")
    dummy_F = tf.zeros((1, 6), dtype=tf.float32)
    dummy_R = tf.zeros((1, 6), dtype=tf.float32)
    dummy_M = tf.zeros((1, 7), dtype=tf.float32)
    dummy_b = tf.zeros((1, 7), dtype=tf.float32)
    dummy_Cf = tf.zeros((1, 6), dtype=tf.float32)
    dummy_Cr = tf.zeros((1, 6), dtype=tf.float32)
    dummy_Aux = tf.zeros((1, 8), dtype=tf.float32)

    for name, model in models_dict.items():
        try:
            out = model([dummy_F, dummy_R, dummy_M, dummy_b, dummy_Cf, dummy_Cr, dummy_Aux])
            print(f"  {name} dummy forward ok, out dtype: {out.dtype}")
        except Exception as e:
            import traceback
            print(f"  {name} dummy 前向传播出错:", e)
            traceback.print_exc()
            raise SystemExit("模型内部 dtype/结构问题，先修复再继续。")

    # 3) 计算训练集的 min/max，用于测试归一化
    (min_vals_F_in, max_vals_F_in,
     min_vals_R_in, max_vals_R_in,
     min_vals_Machine_EFF_in, max_vals_Machine_EFF_in,
     min_vals_beta_in, max_vals_beta_in,
     min_vals_Cp_F_in, max_vals_Cp_F_in,
     min_vals_Cp_R_in, max_vals_Cp_R_in,
     min_vals_Aux_in, max_vals_Aux_in) = prepare_min_max_from_train()

    # 4) 遍历测试文件，逐个对比 8 模型 + 基线
    test_files = sorted(glob.glob(os.path.join(TEST_DATA_FOLDER, '*.csv')))
    if len(test_files) == 0:
        print("测试集目录中没有 csv 文件：", TEST_DATA_FOLDER)
    else:
        import traceback
        for f in test_files:
            try:
                simulate_and_plot_multi(models_dict, f, RESULT_SAVE_FOLDER,
                                        min_vals_F_in, max_vals_F_in,
                                        min_vals_R_in, max_vals_R_in,
                                        min_vals_Machine_EFF_in, max_vals_Machine_EFF_in,
                                        min_vals_beta_in, max_vals_beta_in,
                                        min_vals_Cp_F_in, max_vals_Cp_F_in,
                                        min_vals_Cp_R_in, max_vals_Cp_R_in,
                                        min_vals_Aux_in, max_vals_Aux_in)
            except Exception as e:
                print("处理文件出错:", f, e)
                traceback.print_exc()
                break

    print("全部完成。")