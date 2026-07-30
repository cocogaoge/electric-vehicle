from tensorflow import keras
from tensorflow.keras.models import load_model
import tensorflow as tf
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from read_battery_data import *
import glob
import os
from tf_battery import differentiable_battery_step  # 复用训练时的物理模型步骤

# -------------------------- 1. 导入自定义层（与训练时完全一致） --------------------------
# 必须与训练代码中的自定义层定义完全相同，否则加载模型会失败
class ElecNormalizationLayer1(keras.layers.Layer):
    """电学输入归一化层1（可序列化）"""
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        # 定义归一化参数（作为层属性，支持序列化）
        self.mean = tf.constant([0., 10., 0.], dtype=tf.float32)
        self.std = tf.constant([100., 35., 200.], dtype=tf.float32)
    
    def call(self, inputs):
        return (inputs - self.mean) / self.std
    
    def get_config(self):
        # 必须实现 get_config，确保层可以被序列化
        config = super().get_config()
        return config

class ElecNormalizationLayer2(keras.layers.Layer):
    """电学输入归一化层2（可序列化）"""
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        # 定义归一化参数（作为层属性，支持序列化）
        self.mean = tf.constant([0., 10.], dtype=tf.float32)
        self.std = tf.constant([100., 35.], dtype=tf.float32)
    
    def call(self, inputs):
        return (inputs - self.mean) / self.std
    
    def get_config(self):
        # 必须实现 get_config，确保层可以被序列化
        config = super().get_config()
        return config

class ThermNormalizationLayer1(keras.layers.Layer):
    """热力学输入1归一化层（车速，可序列化）"""
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.scale = tf.constant(150.0, dtype=tf.float32)
    
    def call(self, inputs):
        return inputs / self.scale
    
    def get_config(self):
        config = super().get_config()
        return config

class ThermNormalizationLayer2(keras.layers.Layer):
    """热力学输入2归一化层（流量，可序列化）"""
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.scale = tf.constant(10.0, dtype=tf.float32)
    
    def call(self, inputs):
        return inputs / self.scale
    
    def get_config(self):
        config = super().get_config()
        return config
# -------------------------- 2. 配置参数（与训练时完全一致） --------------------------
# 模型路径（训练后保存的模型）
MODEL_PATH = '/home/work/taozhenyi/workspace/taomodel/taomodel/all_physics_informed_battery_model_sequential12.keras'
# 测试数据路径（单独的测试集文件夹，避免与训练集混用）
TEST_DATA_FOLDER = '/home/work/taozhenyi/workspace/taomodel/taomodel/taotrain/test1'  # 请修改为你的测试集路径
# 结果保存路径
RESULT_SAVE_FOLDER = '/home/work/taozhenyi/workspace/taomodel/taomodel/results1'
os.makedirs(RESULT_SAVE_FOLDER, exist_ok=True)

# 物理常数（与训练时完全一致，必须复制过来，避免版本差异）
constants = {
    'S': 2.0, 'mass': 500.0, 'Vc': 0.02,
    'specific_heat': 1200.0, 'batt_cap': 138, 'dt': 1.0, 'num_cell': 204.0,
    'soc_keys': tf.constant([0, 3, 5, 10, 15, 20, 25, 30, 35, 40, 45, 50, 55, 60, 65, 70, 75, 80, 85, 90, 95, 97, 100], dtype=tf.float32),
    'temp_discharge_keys': tf.constant([-20, 25, 45], dtype=tf.float32),
    'temp_charge_keys': tf.constant([-20, 25, 45], dtype=tf.float32),
    'ocv_discharge': tf.constant(np.array([
        [3.228, 3.226, 3.136], [3.361, 3.354, 3.306], [3.449, 3.439, 3.419], [3.486, 3.475, 3.468],
        [3.537, 3.519, 3.509], [3.581, 3.562, 3.553], [3.616, 3.593, 3.585], [3.635, 3.625, 3.617],
        [3.652, 3.646, 3.645], [3.672, 3.665, 3.664], [3.698, 3.690, 3.688], [3.735, 3.726, 3.722],
        [3.786, 3.775, 3.769], [3.852, 3.842, 3.833], [3.929, 3.921, 3.910], [3.990, 3.981, 3.980],
        [4.050, 4.043, 4.031], [4.109, 4.104, 4.093], [4.160, 4.157, 4.147], [4.201, 4.200, 4.190],
        [4.255, 4.255, 4.240], [4.296, 4.294, 4.280], [4.357, 4.352, 4.340]
    ]), dtype=tf.float32),
    'ocv_charge': tf.constant(np.array([
        [3.228, 3.226, 3.136], [3.354, 3.363, 3.312], [3.438, 3.454, 3.429], [3.474, 3.489, 3.479],
        [3.520, 3.538, 3.525], [3.563, 3.572, 3.583], [3.595, 3.618, 3.610], [3.625, 3.638, 3.635],
        [3.645, 3.655, 3.653], [3.665, 3.675, 3.673], [3.690, 3.701, 3.698], [3.726, 3.738, 3.733],
        [3.775, 3.788, 3.781], [3.844, 3.852, 3.841], [3.922, 3.930, 3.918], [3.982, 3.990, 3.978],
        [4.044, 4.051, 4.038], [4.105, 4.111, 4.098], [4.157, 4.162, 4.151], [4.199, 4.204, 4.192],
        [4.253, 4.257, 4.236], [4.295, 4.295, 4.278], [4.357, 4.352, 4.340]
    ]), dtype=tf.float32)
}

# -------------------------- 3. 加载模型 --------------------------
def load_trained_model():
    """加载训练好的模型，注册自定义层"""
    custom_objects = {
        "ElecNormalizationLayer1": ElecNormalizationLayer1,
        "ElecNormalizationLayer2": ElecNormalizationLayer2,
        "ThermNormalizationLayer1": ThermNormalizationLayer1,
        "ThermNormalizationLayer2": ThermNormalizationLayer2
    }
    try:
        model = load_model(MODEL_PATH, custom_objects=custom_objects, compile=False)
        print("✅ 模型加载成功！")
        #model.summary()  # 可选：查看模型结构，确认加载正确
        return model
    except Exception as e:
        print(f"❌ 模型加载失败：{e}")
        raise SystemExit(1)  # 加载失败则退出

# -------------------------- 4. 测试单个文件的预测逻辑 --------------------------
@tf.function  # 加速推理（内部不使用 .numpy()）
def predict_single_sequence(model, sequence_tensor):
    """
    对单个测试序列（单个CSV文件）进行预测
    Args:
        model: 加载好的模型
        sequence_tensor: 形状为 (T, F) 的测试数据张量（T=序列长度，F=特征数）
    Returns:
        预测结果（电压、温度、出口温度、SOC）和真实值（均为 Tensor）
    """
    sequence_length = tf.shape(sequence_tensor)[0]
    
    # 初始化状态（与训练时一致）
    initial_real_data = sequence_tensor[0]
    Ut0 = initial_real_data[1]      # 初始电压
    Tb0 = initial_real_data[2]      # 初始电池温度
    Tout0 = initial_real_data[5]    # 初始出口温度
    SOC0 = initial_real_data[3]     # 初始SOC
    Up0 = tf.constant(0.0, dtype=tf.float32)  # 隐状态
    sim_state = (Ut0, Tb0, Tout0, SOC0, Up0)

    # 存储预测结果
    pred_V = tf.TensorArray(tf.float32, size=sequence_length - 1)
    pred_T = tf.TensorArray(tf.float32, size=sequence_length - 1)
    pred_Tout = tf.TensorArray(tf.float32, size=sequence_length - 1)
    pred_SOC = tf.TensorArray(tf.float32, size=sequence_length - 1)
    params_array = tf.TensorArray(tf.float32, size=sequence_length - 1)
    # 循环预测整个序列
    for t in tf.range(sequence_length - 1):
        _, current_Tb, _, current_SOC, _ = sim_state
        # 获取当前驱动信号
        current_I = sequence_tensor[t, 0]
        future_I = sequence_tensor[t + 1, 0]
        control_Tin = sequence_tensor[t, 4]
        control_flow = sequence_tensor[t, 6]
        vehspeed = sequence_tensor[t, 7]
        current_Tamb = sequence_tensor[t, 8]

        drivers = (future_I, control_Tin, control_flow, current_Tamb)
        
        # 构建模型输入
        elec_input1 = tf.stack([current_SOC, current_Tb, current_I])[None, ...]  # [1, 3]
        elec_input2 = tf.stack([current_SOC, current_Tb])[None, ...]  # [1, 3]
        therm_input1 = tf.stack([vehspeed])[None, ...]  # [1, 1]
        therm_input2 = tf.stack([control_flow])[None, ...]  # [1, 1]
        
        # 模型预测参数
        params_pred = model([elec_input1, elec_input2, therm_input1, therm_input2])[0]
        params_array = params_array.write(t, params_pred)
        # 物理模型推理下一步状态
        sim_state = differentiable_battery_step(sim_state, drivers, params_pred, constants)

        # 记录预测结果
        pred_V = pred_V.write(t, sim_state[0])
        pred_T = pred_T.write(t, sim_state[1])
        pred_Tout = pred_Tout.write(t, sim_state[2])
        pred_SOC = pred_SOC.write(t, sim_state[3])

    # 转换为 Tensor（不调用 .numpy()）
    pred_V = pred_V.stack()
    pred_T = pred_T.stack()
    pred_Tout = pred_Tout.stack()
    pred_SOC = pred_SOC.stack()
    params_seq = params_array.stack()
    # 获取真实值（不调用 .numpy()）
    true_V = sequence_tensor[1:, 1]
    true_T = sequence_tensor[1:, 2]
    true_Tout = sequence_tensor[1:, 5]
    true_SOC = sequence_tensor[1:, 3]

    return {
        "pred": (pred_V, pred_T, pred_Tout, pred_SOC),
        "true": (true_V, true_T, true_Tout, true_SOC),
        "params": params_seq,
    }

# -------------------------- 5. 计算预测误差 --------------------------
def calculate_metrics(pred_values, true_values):
    """
    计算关键指标：MAE（平均绝对误差）、RMSE（均方根误差）、MAPE（平均绝对百分比误差）
    Args:
        pred_values: 预测值数组
        true_values: 真实值数组
    Returns:
        字典形式的指标结果
    """
    # 避免除零（MAPE计算时）
    mask = true_values != 0
    if not np.any(mask):
        mask = np.ones_like(true_values, dtype=bool)  # 极端情况：所有真实值为0
    
    mae = np.mean(np.abs(pred_values - true_values))
    rmse = np.sqrt(np.mean(np.square(pred_values - true_values)))
    mape = np.mean(np.abs((pred_values[mask] - true_values[mask]) / true_values[mask])) * 100  # 百分比

    return {
        "MAE": round(mae, 4),
        "RMSE": round(rmse, 4),
        "MAPE(%)": round(mape, 2)
    }

# -------------------------- 6. 可视化预测结果 --------------------------
import numpy as np
import matplotlib.pyplot as plt

def plot_results(pred_dict, true_dict, file_name, save_path):
    """
    可视化电压、温度、SOC的预测结果与真实值对比，
    并在右轴上绘制误差（真实值 - 模型值，绿色曲线）。
    Args:
        pred_dict: 预测结果（V, T, Tout, SOC）
        true_dict: 真实值（V, T, Tout, SOC）
        file_name: 测试文件名（用于图标题）
        save_path: 图片保存路径
    """
    pred_V, pred_T, pred_Tout, pred_SOC = pred_dict
    true_V, true_T, true_Tout, true_SOC = true_dict

    # 创建子图（2行2列）
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    fig.suptitle(f"test - {file_name}", fontsize=16)

    # 时间轴（序列长度）
    time_steps = np.arange(len(pred_V))

    # 误差（真实 - 预测）
    err_V = true_V - pred_V
    err_T = true_T - pred_T
    err_SOC = true_SOC - pred_SOC
    err_Tout = true_Tout - pred_Tout

    # 1. 电压对比 + 误差
    ax = axes[0, 0]
    ax.plot(time_steps, true_V, label="Real voltage", color="blue", linewidth=1.5)
    ax.plot(time_steps, pred_V, label="Model voltage", color="red",
            linewidth=1.2, linestyle="--")
    ax.set_title("Battery voltage (V)")
    ax.set_xlabel("Time")
    ax.set_ylabel("Voltage")
    ax.grid(alpha=0.3)

    # 右轴：误差
    ax_err = ax.twinx()
    ax_err.plot(time_steps, err_V, label="Error (real - model)",
                color="green", linewidth=1.0)
    ax_err.set_ylabel("Error")

    # 合并左右图例
    lines_left, labels_left = ax.get_legend_handles_labels()
    lines_right, labels_right = ax_err.get_legend_handles_labels()
    ax.legend(lines_left + lines_right, labels_left + labels_right,
              loc="upper right")

    # 2. 温度对比 + 误差
    ax = axes[0, 1]
    ax.plot(time_steps, true_T, label="Real temperature", color="blue", linewidth=1.5)
    ax.plot(time_steps, pred_T, label="Model temperature", color="red",
            linewidth=1.2, linestyle="--")
    ax.set_title("Battery temperature (°C)")
    ax.set_xlabel("Time")
    ax.set_ylabel("Temperature")
    ax.grid(alpha=0.3)

    ax_err = ax.twinx()
    ax_err.plot(time_steps, err_T, label="Error (real - model)",
                color="green", linewidth=1.0)
    ax_err.set_ylabel("Error")

    lines_left, labels_left = ax.get_legend_handles_labels()
    lines_right, labels_right = ax_err.get_legend_handles_labels()
    ax.legend(lines_left + lines_right, labels_left + labels_right,
              loc="upper right")

    # 3. SOC对比 + 误差
    ax = axes[1, 0]
    ax.plot(time_steps, true_SOC, label="Real SOC", color="blue", linewidth=1.5)
    ax.plot(time_steps, pred_SOC, label="Model SOC", color="red",
            linewidth=1.2, linestyle="--")
    ax.set_title("Battery SOC (%)")
    ax.set_xlabel("Time")
    ax.set_ylabel("SOC")
    ax.grid(alpha=0.3)

    ax_err = ax.twinx()
    ax_err.plot(time_steps, err_SOC, label="Error (real - model)",
                color="green", linewidth=1.0)
    ax_err.set_ylabel("Error")

    lines_left, labels_left = ax.get_legend_handles_labels()
    lines_right, labels_right = ax_err.get_legend_handles_labels()
    ax.legend(lines_left + lines_right, labels_left + labels_right,
              loc="upper right")

    # 4. 出口温度对比 + 误差
    ax = axes[1, 1]
    ax.plot(time_steps, true_Tout, label="Real coolantout temperature",
            color="blue", linewidth=1.5)
    ax.plot(time_steps, pred_Tout, label="Model coolantout temperature",
            color="red", linewidth=1.2, linestyle="--")
    ax.set_title("Coolant temperature (°C)")
    ax.set_xlabel("Time")
    ax.set_ylabel("Temperature")
    ax.grid(alpha=0.3)

    ax_err = ax.twinx()
    ax_err.plot(time_steps, err_Tout, label="Error (real - model)",
                color="green", linewidth=1.0)
    ax_err.set_ylabel("Error")

    lines_left, labels_left = ax.get_legend_handles_labels()
    lines_right, labels_right = ax_err.get_legend_handles_labels()
    ax.legend(lines_left + lines_right, labels_left + labels_right,
              loc="upper right")

    # 调整布局，保存图片
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()

def main():
    # 1. 加载模型
    model = load_trained_model()

    # 2. 查找所有测试文件
    test_files = glob.glob(os.path.join(TEST_DATA_FOLDER, '*.csv'))
    if len(test_files) == 0:
        print(f"❌ 未在 {TEST_DATA_FOLDER} 找到测试文件（.csv）")
        return

    print(f"\n✅ 找到 {len(test_files)} 个测试文件，开始预测...")

    # 3. 记录所有文件的指标（用于最终汇总）
    all_metrics = []
    
    # ---------- 新增：全测试集的误差累积 ----------
    total_se_V = 0.0      # voltage squared error
    total_se_T = 0.0
    total_se_Tout = 0.0
    total_se_SOC = 0.0
    total_count = 0       # 所有预测点个数
    # ----------------------------------------

    # 4. 逐个文件测试
    for idx, file_path in enumerate(test_files, 1):
        file_name = os.path.basename(file_path)
        print(f"\n--- 处理测试文件 {idx}/{len(test_files)}: {file_name} ---")

        try:
            # a. 读取并预处理测试数据（与训练时完全一致）
            df = read_battery_data(file_path)
            if df.empty:
                print(f"⚠️ 文件 {file_name} 为空，跳过")
                continue

            # 选择与训练时一致的列（顺序不能变！）
            required_columns = ['PackCurrent', 'PackVoltage', 'PackT', 'PackSOC', 'PackInlet', 'PackOutlet', 'PumpFlow', 'VehicleSpeed', 'Tamb']
            df_processed = df[required_columns].ffill().bfill()

            if df_processed.isnull().values.any():
                print(f"⚠️ 文件 {file_name} 填充后仍有缺失值，跳过")
                continue

            # 转换为Tensor（与训练时一致）
            sequence_tensor = tf.convert_to_tensor(df_processed.to_numpy(dtype=np.float32))

            # b. 模型预测（返回 Tensor）
            results = predict_single_sequence(model, sequence_tensor)
            
            # 在函数外部转换为 numpy 数组（eager 模式下）
            pred_V = results["pred"][0].numpy()
            pred_T = results["pred"][1].numpy()
            pred_Tout = results["pred"][2].numpy()
            pred_SOC = results["pred"][3].numpy()
            
            true_V = results["true"][0].numpy()
            true_T = results["true"][1].numpy()
            true_Tout = results["true"][2].numpy()
            true_SOC = results["true"][3].numpy()

            params_seq = results["params"].numpy()
            num_params = params_seq.shape[1]

            # ---------- 新增：累计该文件的平方误差 ----------
            n = len(pred_V)  # 当前文件的时间步数（预测点个数）
            total_se_V    += np.sum((pred_V    - true_V   ) ** 2)
            total_se_T    += np.sum((pred_T    - true_T   ) ** 2)
            total_se_Tout += np.sum((pred_Tout - true_Tout) ** 2)
            total_se_SOC  += np.sum((pred_SOC  - true_SOC ) ** 2)
            total_count   += n
            # c. 计算指标
            metrics_V = calculate_metrics(pred_V, true_V)
            metrics_T = calculate_metrics(pred_T, true_T)
            metrics_Tout = calculate_metrics(pred_Tout, true_Tout)
            metrics_SOC = calculate_metrics(pred_SOC, true_SOC)

            # 打印当前文件的指标
            print(f"电压指标: {metrics_V}")
            print(f"温度指标: {metrics_T}")
            print(f"出口温度指标: {metrics_Tout}")
            print(f"SOC指标: {metrics_SOC}")

            # d. 保存预测结果数据（Excel）
            result_df = pd.DataFrame({
                "时间步": np.arange(len(pred_V)),
                "真实电压(V)": true_V,
                "预测电压(V)": pred_V,
                "电压误差(V)": np.abs(pred_V - true_V),
                "真实温度(°C)": true_T,
                "预测温度(°C)": pred_T,
                "温度误差(°C)": np.abs(pred_T - true_T),
                "真实出口温度(°C)": true_Tout,
                "预测出口温度(°C)": pred_Tout,
                "出口温度误差(°C)": np.abs(pred_Tout - true_Tout),
                "真实SOC(%)": true_SOC,
                "预测SOC(%)": pred_SOC,
                "SOC误差(%)": np.abs(pred_SOC - true_SOC)
            })
            param_names = ["Rom", "Rp", "Cp", "ocv_bias", "h","hac", "Rca"]  # 长度需等于 num_params
            for p in range(num_params):
                result_df[param_names[p]] = params_seq[:, p]
            
            excel_save_path = os.path.join(RESULT_SAVE_FOLDER, f"{os.path.splitext(file_name)[0]}_预测结果.xlsx")
            result_df.to_excel(excel_save_path, index=False)
            print(f"📊 预测数据已保存到: {excel_save_path}")

            # e. 可视化结果（保存图片）
            plot_save_path = os.path.join(RESULT_SAVE_FOLDER, f"{os.path.splitext(file_name)[0]}_预测对比图.png")
            plot_results((pred_V, pred_T, pred_Tout, pred_SOC), 
                        (true_V, true_T, true_Tout, true_SOC), 
                        file_name, plot_save_path)
            print(f"📈 可视化图表已保存到: {plot_save_path}")
            metrics_record = {
                "文件名": file_name,
                "电压_MAE": metrics_V["MAE"],
                "电压_RMSE": metrics_V["RMSE"],
                "电压_MAPE(%)": metrics_V["MAPE(%)"],
                "温度_MAE": metrics_T["MAE"],
                "温度_RMSE": metrics_T["RMSE"],
                "温度_MAPE(%)": metrics_T["MAPE(%)"],
                "出口温度_MAE": metrics_Tout["MAE"],
                "出口温度_RMSE": metrics_Tout["RMSE"],
                "出口温度_MAPE(%)": metrics_Tout["MAPE(%)"],
                "SOC_MAE": metrics_SOC["MAE"],
                "SOC_RMSE": metrics_SOC["RMSE"],
                "SOC_MAPE(%)": metrics_SOC["MAPE(%)"]
                }
            all_metrics.append(metrics_record)
        except Exception as e:
            print(f"❌ 处理文件 {file_name} 时出错: {e}")
            continue

    # 5. 汇总所有文件的指标并保存
    if all_metrics:
        metrics_summary_df = pd.DataFrame(all_metrics)
        # 计算所有文件的平均指标
        avg_metrics = {
            "文件名": "所有文件平均值",
            "电压_MAE": metrics_summary_df["电压_MAE"].mean(),
            "电压_RMSE": metrics_summary_df["电压_RMSE"].mean(),
            "电压_MAPE(%)": metrics_summary_df["电压_MAPE(%)"].mean(),
            "温度_MAE": metrics_summary_df["温度_MAE"].mean(),
            "温度_RMSE": metrics_summary_df["温度_RMSE"].mean(),
            "温度_MAPE(%)": metrics_summary_df["温度_MAPE(%)"].mean(),
            "出口温度_MAE": metrics_summary_df["出口温度_MAE"].mean(),
            "出口温度_RMSE": metrics_summary_df["出口温度_RMSE"].mean(),
            "出口温度_MAPE(%)": metrics_summary_df["出口温度_MAPE(%)"].mean(),
            "SOC_MAE": metrics_summary_df["SOC_MAE"].mean(),
            "SOC_RMSE": metrics_summary_df["SOC_RMSE"].mean(),
            "SOC_MAPE(%)": metrics_summary_df["SOC_MAPE(%)"].mean()
        }
        # 保留4位小数
        for key, value in avg_metrics.items():
            if key != "文件名":
                avg_metrics[key] = round(value, 4)
        metrics_summary_df = pd.concat([metrics_summary_df, pd.DataFrame([avg_metrics])], ignore_index=True)

        # 保存汇总指标
        metrics_save_path = os.path.join(RESULT_SAVE_FOLDER, "所有文件指标汇总.xlsx")
        metrics_summary_df.to_excel(metrics_save_path, index=False)
        print(f"\n📋 所有文件的指标汇总已保存到: {metrics_save_path}")
        
    if total_count > 0:
        mse_V    = total_se_V    / total_count
        mse_T    = total_se_T    / total_count
        mse_Tout = total_se_Tout / total_count
        mse_SOC  = total_se_SOC  / total_count   
        rmse_V    = np.sqrt(mse_V)
        rmse_T    = np.sqrt(mse_T)
        rmse_Tout = np.sqrt(mse_Tout)
        rmse_SOC  = np.sqrt(mse_SOC)
        print("\n====== 整个测试集总体 MSE / RMSE ======")
        print(f"电压:   MSE = {mse_V:.6f},   RMSE = {rmse_V:.6f}")
        print(f"温度:   MSE = {mse_T:.6f},   RMSE = {rmse_T:.6f}")
        print(f"出口温: MSE = {mse_Tout:.6f}, RMSE = {rmse_Tout:.6f}")
        print(f"SOC:    MSE = {mse_SOC:.6f},  RMSE = {rmse_SOC:.6f}")
    # --------------------------------------------

    print("\n🎉 测试完成！所有结果已保存到: ", RESULT_SAVE_FOLDER)

if __name__ == "__main__":
    main()
