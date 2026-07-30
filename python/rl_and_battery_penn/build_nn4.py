import os
import tensorflow as tf

# 可选：指定用哪几张卡，例如只用 0 号卡
# os.environ["CUDA_VISIBLE_DEVICES"] = "0"

gpus = tf.config.list_physical_devices('GPU')
for gpu in gpus:
    tf.config.experimental.set_memory_growth(gpu, True)
from tensorflow import keras
from tensorflow.keras import layers, Model, optimizers, regularizers
import numpy as np
from read_battery_data import *
import glob
import random
from tqdm import tqdm
from tf_battery import *
import pandas as pd
from test2 import load_trained_model




print("GPUs:", tf.config.list_physical_devices('GPU'))
# -------------------------- 关键：自定义可序列化归一化层（替换 Lambda 层） --------------------------
class ElecNormalizationLayer1(layers.Layer):
    """电学输入归一化层1（可序列化）"""
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        # 定义归一化参数（作为层属性，支持序列化）
        self.mean = tf.constant([0., 10., 0.], dtype=tf.float32)#SOC,电池温度，电流
        self.std = tf.constant([100., 35., 200.], dtype=tf.float32)
        #self.mean = tf.constant([60.0, 37.0, -27.7], dtype=tf.float32)#SOC,电池温度，电流
        #self.std = tf.constant([20.3, 8.5, 58.7], dtype=tf.float32)
    
    def call(self, inputs):
        return (inputs - self.mean) / self.std
    
    def get_config(self):
        # 必须实现 get_config，确保层可以被序列化
        config = super().get_config()
        return config

class ElecNormalizationLayer2(layers.Layer):
    """电学输入归一化层2（可序列化）"""
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        # 定义归一化参数（作为层属性，支持序列化）
        self.mean = tf.constant([0., 10.], dtype=tf.float32)#soc，电池温度
        self.std = tf.constant([100., 35.], dtype=tf.float32)
        #self.mean = tf.constant([60.0, 37.0], dtype=tf.float32)#soc，电池温度
        #self.std = tf.constant([20.3, 8.5], dtype=tf.float32)
    
    def call(self, inputs):
        return (inputs - self.mean) / self.std
    
    def get_config(self):
        # 必须实现 get_config，确保层可以被序列化
        config = super().get_config()
        return config

class ThermNormalizationLayer1(layers.Layer):
    """热力学输入1归一化层（车速，可序列化）"""
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.scale = tf.constant(150.0, dtype=tf.float32)#车速
        #self.mean = tf.constant([96.7], dtype=tf.float32)
        #self.std = tf.constant([24.7], dtype=tf.float32)
    def call(self, inputs):
        return inputs / self.scale#(inputs - self.mean) / self.std#
    
    def get_config(self):
        config = super().get_config()
        return config

class ThermNormalizationLayer2(layers.Layer):
    """热力学输入2归一化层（流量，可序列化）"""
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.scale = tf.constant(10.0, dtype=tf.float32)#流量
        #self.mean = tf.constant([1.6], dtype=tf.float32)
        #self.std = tf.constant([2.8], dtype=tf.float32)

    def call(self, inputs):
        return inputs / self.scale#(inputs - self.mean) / self.std#
    
    def get_config(self):
        config = super().get_config()
        return config

# -------------------------- 构建模型（使用 Keras ops，移除 tf 原生函数） --------------------------
def build_parameter_nn_multihead2():
    # ===== 输入 =====
    elec_in1 = layers.Input(shape=(3,), name='elec_inputs1')  # SOC, Tb, I
    elec_in2 = layers.Input(shape=(2,), name='elec_inputs2')  # SOC, Tb
    therm_in1 = layers.Input(shape=(1,), name='therm_inputs1')  # speed -> h, hca
    therm_in2 = layers.Input(shape=(1,), name='therm_inputs2')  # flow -> Rc

    # ===== 归一化（使用自定义可序列化层） =====
    elec_norm1 = ElecNormalizationLayer1(name="elec_norm1")(elec_in1)
    elec_norm2 = ElecNormalizationLayer2(name="elec_norm2")(elec_in2)
    therm_norm1 = ThermNormalizationLayer1(name='therm_norm1')(therm_in1)
    therm_norm2 = ThermNormalizationLayer2(name='therm_norm2')(therm_in2)

    # ===== 头1：电学参数（Rom, Rp, Cp） =====
    x1 = layers.Dense(32, activation='swish',
                      kernel_regularizer=regularizers.l2(1e-4), name="elec_head1_dense1")(elec_norm1)
    x1 = layers.Dense(32, activation='swish',
                      kernel_regularizer=regularizers.l2(1e-4), name="elec_head1_dense2")(x1)
    x1 = layers.Dropout(0.2, name="elec_head1_dropout")(x1)
    raw_elec1 = layers.Dense(3, name='raw_elec1')(x1)
    # ===== 头2：电学参数（OCV_bias） =====
    x2 = layers.Dense(16, activation='swish',
                      kernel_regularizer=regularizers.l2(1e-4), name="elec_head2_dense1")(elec_norm2)
    x2 = layers.Dense(8, activation='swish',
                      kernel_regularizer=regularizers.l2(1e-4), name="elec_head2_dense2")(x2)
    x2 = layers.Dropout(0.2, name="elec_head2_dropout")(x2)
    raw_elec2 = layers.Dense(1, name='raw_elec2')(x2)
    # ===== 头3：h, hca =====
    x3 = layers.Dense(32, activation='swish',
                      kernel_regularizer=regularizers.l2(1e-4))(therm_norm1)
    x3 = layers.Dense(16, activation='swish',
                      kernel_regularizer=regularizers.l2(1e-4))(x3)
    x3 = layers.Dropout(0.2)(x3)
    raw_therm1 = layers.Dense(2, name='raw_therm1')(x3)

    # ===== 头4：Rc =====
    x4 = layers.Dense(16, activation='swish',
                      kernel_regularizer=regularizers.l2(1e-4))(therm_norm2)
    x4 = layers.Dense(8, activation='swish',
                      kernel_regularizer=regularizers.l2(1e-4))(x4)
    x4 = layers.Dropout(0.2)(x4)
    raw_therm2 = layers.Dense(1, name='raw_therm2')(x4)

    # ===== Sigmoid 映射（使用 keras.ops，兼容 KerasTensor） =====
    s_e1 = keras.ops.sigmoid(raw_elec1)
    s_e2 = keras.ops.sigmoid(raw_elec2)
    s_t1 = keras.ops.sigmoid(raw_therm1)
    s_t2 = keras.ops.sigmoid(raw_therm2)

    # ===== 物理范围 =====
    rom_l, rom_u = 1e-4, 2.0
    rp_l, rp_u = 1e-4, 2.0
    cp_l, cp_u = 1e-4, 1e5
    ocv_bias_l, ocv_bias_u = -1, 1
    h_l, h_u = 0.1, 100.0
    hca_l, hca_u = 0.1, 1000.0
    rc_l, rc_u = 1e-4, 100.0

    dtype = raw_elec1.dtype

    # log 映射（使用 keras.ops，兼容 KerasTensor）
    log_cp_l = keras.ops.log(keras.ops.cast(cp_l, dtype))
    log_cp_u = keras.ops.log(keras.ops.cast(cp_u, dtype))
    log_rc_l = keras.ops.log(keras.ops.cast(rc_l, dtype))
    log_rc_u = keras.ops.log(keras.ops.cast(rc_u, dtype))

    # 线性映射
    rom = rom_l + (rom_u - rom_l) * s_e1[..., 0:1]
    rp = rp_l + (rp_u - rp_l) * s_e1[..., 1:2]
    ocv_bias = ocv_bias_l + (ocv_bias_u - ocv_bias_l) * s_e2[..., 0:1]
    h = h_l + (h_u - h_l) * s_t1[..., 0:1]
    hca = hca_l + (hca_u - hca_l) * s_t1[..., 1:2]
    
    # 对数映射（使用 keras.ops）
    cp = keras.ops.exp(log_cp_l + (log_cp_u - log_cp_l) * s_e1[..., 2:3])
    rc = keras.ops.exp(log_rc_l + (log_rc_u - log_rc_l) * s_t2[..., 0:1])

    # ===== 拼接输出 =====
    params = layers.Concatenate(axis=-1, name='params_concat')(
        [rom, rp, cp, ocv_bias, h, hca, rc]
    )

    model = Model(
        inputs=[elec_in1, elec_in2, therm_in1, therm_in2],
        outputs=params,
        name='parameter_nn_multihead'
    )
    return model

def freeze_elec_heads(model):
    freeze_names = (
        "elec_norm1", "elec_norm2",                # 可选：归一化层其实无参数，冻不冻都行
        "elec_head1_dense1", "elec_head1_dense2", "elec_head1_dropout", "raw_elec1",
        "elec_head2_dense1", "elec_head2_dense2", "elec_head2_dropout", "raw_elec2",
    )
    for layer in model.layers:
        if layer.name in freeze_names:
            layer.trainable = False

def freeze_upstream_of(model, target_layer_names):
    """
    冻结所有会影响 target_layer_names 这些层输出的上游层（含 target 层自身）。
    适用于 Functional/Graph 模型（你的就是）。
    """
    targets = [model.get_layer(n) for n in target_layer_names]
    visited = set()
    stack = [t.output for t in targets]  # 从目标层的输出张量开始往上追
    while stack:
        t = stack.pop()
        if t is None:
            continue
        # KerasTensor 上会记录来源 layer
        layer = getattr(t, "_keras_history", None)
        if layer is None:
            continue
        layer = layer[0]  # (layer, node_index, tensor_index)
        if layer.name in visited:
            continue
        visited.add(layer.name)
        # 把该 layer 冻结
        layer.trainable = False
        # 继续追溯它的输入张量
        ins = layer.input
        if isinstance(ins, (list, tuple)):
            stack.extend(list(ins))
        else:
            stack.append(ins)
    return visited  # 返回被冻结的 layer.name 集合，便于检查


# -------------------------- 训练配置 --------------------------
print("Num GPUs Available: ", len(tf.config.experimental.list_physical_devices('GPU')))
nn_model = build_parameter_nn_multihead2()
#MODEL_PATH = '/home/work/taozhenyi/workspace/taomodel/taomodel/all_physics_informed_battery_model_sequential8.keras'
#nn_model = load_trained_model()
#frozen = freeze_upstream_of(nn_model, ["raw_elec1", "raw_elec2"])
#print("Frozen layers:", sorted(frozen))
optimizer = optimizers.Adam(learning_rate=0.001)
nn_model.summary()  # 查看模型结构，确认自定义层已正确加入

# --- 准备常数 ---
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

# -------------------------- 训练步骤（保持不变） --------------------------
@tf.function(
    reduce_retracing=True,
    input_signature=[tf.TensorSpec(shape=[None, 9], dtype=tf.float32)]
)
def train_on_single_sequence(sequence_tensor):
    sequence_length = tf.shape(sequence_tensor)[0]
    with tf.GradientTape() as tape:
        # --- 初始化状态 ---
        initial_real_data = sequence_tensor[0]
        Ut0 = initial_real_data[1]      # PackVoltage
        Tb0 = initial_real_data[2]      # PackT
        Tout0 = initial_real_data[5]    # PackOutlet
        SOC0 = initial_real_data[3]     # PackSOC
        Up0 = tf.constant(0.0, dtype=tf.float32)
        sim_state = (Ut0, Tb0, Tout0, SOC0, Up0)

        # 存储预测结果
        predicted_voltages = tf.TensorArray(tf.float32, size=sequence_length - 1)
        predicted_temps = tf.TensorArray(tf.float32, size=sequence_length - 1)
        predicted_Toutlet = tf.TensorArray(tf.float32, size=sequence_length - 1)
        predicted_SOC = tf.TensorArray(tf.float32, size=sequence_length - 1)

        # --- 循环模拟 ---
        for t in tf.range(sequence_length - 1):
            _, current_Tb, _, current_SOC, _ = sim_state
            current_I = sequence_tensor[t, 0]
            future_I = sequence_tensor[t + 1, 0]
            control_Tin = sequence_tensor[t, 4]
            control_flow = sequence_tensor[t, 6]
            vehspeed = sequence_tensor[t, 7]
            current_Tamb = sequence_tensor[t, 8]

            drivers = (future_I, control_Tin, control_flow, current_Tamb)
            
            # 构建模型输入
            elec_input1 = tf.stack([current_SOC, current_Tb, current_I])[None, ...]  # [1,3]
            elec_input2 = tf.stack([current_SOC, current_Tb])[None, ...]  # [1,2]
            therm_input1 = tf.stack([vehspeed])[None, ...]  # [1,1]
            therm_input2 = tf.stack([control_flow])[None, ...]  # [1,1]
            
            # 预测参数
            params_pred = nn_model([elec_input1, elec_input2, therm_input1, therm_input2])[0]

            # 物理模型步骤
            sim_state = differentiable_battery_step(sim_state, drivers, params_pred, constants)

            # 记录结果
            predicted_voltages = predicted_voltages.write(t, sim_state[0])
            predicted_temps = predicted_temps.write(t, sim_state[1])
            predicted_Toutlet = predicted_Toutlet.write(t, sim_state[2])
            predicted_SOC = predicted_SOC.write(t, sim_state[3])

        # --- 计算损失 ---
        pred_V = predicted_voltages.stack()
        pred_T = predicted_temps.stack()
        pred_Tout = predicted_Toutlet.stack()
        pred_SOC = predicted_SOC.stack()

        true_V = sequence_tensor[1:, 1]
        true_T = sequence_tensor[1:, 2]
        true_Tout = sequence_tensor[1:, 5]
        true_SOC = sequence_tensor[1:, 3]

        loss_V = tf.reduce_mean(tf.square(pred_V - true_V))
        loss_T = tf.reduce_mean(tf.square(pred_T - true_T))
        loss_Tout = tf.reduce_mean(tf.square(pred_Tout - true_Tout))
        loss_SOC = tf.reduce_mean(tf.square(pred_SOC - true_SOC))
        total_loss = 0.1*loss_V + 2*loss_T + 3*loss_Tout #+ loss_SOC
        #测试代码
        #grads = tape.gradient(loss_Tout, nn_model.trainable_variables)
        #optimizer.apply_gradients(zip(grads, nn_model.trainable_variables))
        #tf.print([tf.norm(g) if g is not None else None for g in grads])
        #tf.print("Tout mean pred/true/diff:",
        # tf.reduce_mean(pred_Tout),
        # tf.reduce_mean(true_Tout),
        # tf.reduce_mean(pred_Tout-true_Tout))
        #tf.print("Tout min/max pred:", tf.reduce_min(pred_Tout), tf.reduce_max(pred_Tout))
        #tf.print("Tout min/max true:", tf.reduce_min(true_Tout), tf.reduce_max(true_Tout))

    # --- 梯度更新 ---
    gradients = tape.gradient(total_loss, nn_model.trainable_variables)
    gradients, _ = tf.clip_by_global_norm(gradients, 1.0)
    optimizer.apply_gradients(zip(gradients, nn_model.trainable_variables))
    
    return total_loss, loss_V, loss_T, loss_Tout, loss_SOC, true_V, pred_V

# -------------------------- 主训练循环（保持不变） --------------------------
EPOCHS = 50
folder_path = r'/home/work/taozhenyi/workspace/taomodel/taomodel/taotrain/trainlong'

# 查看设备
print("\n当前使用的设备:")
for device in tf.config.experimental.list_physical_devices():
    print(device)

debug_data_to_plot = None
stop_training_flag = False
csv_file_pattern = os.path.join(folder_path, '*.csv')
csv_files = glob.glob(csv_file_pattern)
loss_history = []  # 用来存每一代的平均loss

for epoch in range(EPOCHS):
    print(f"\n{'=' * 20} Epoch {epoch + 1}/{EPOCHS} {'=' * 20}")
    random.shuffle(csv_files)
    pbar = tqdm(csv_files, desc=f"Epoch {epoch + 1} 训练中")
    epoch_total_loss = 0
    epoch_v_loss = 0
    epoch_t_loss = 0
    epoch_tout_loss = 0
    epoch_SOC_loss = 0
    success_steps = 0

    for i, file_path in enumerate(pbar):
        try:
            # 读取并预处理数据
            real_data_df = read_battery_data(file_path)
            if real_data_df.empty:
                continue

            required_columns = ['PackCurrent', 'PackVoltage', 'PackT', 'PackSOC', 'PackInlet', 'PackOutlet', 'PumpFlow', 'VehicleSpeed', 'Tamb']
            processed_df = real_data_df[required_columns].ffill().bfill()
            
            if processed_df.isnull().values.any():
                print(f"文件 {os.path.basename(file_path)} 填充后仍有缺失值，已跳过。")
                continue

            # 转换为Tensor
            sequence_tensor = tf.convert_to_tensor(processed_df.to_numpy(dtype=np.float32))
            
            # 训练一步
            total_loss, loss_V, loss_T, loss_Tout, loss_SOC, true_V, pred_V = train_on_single_sequence(sequence_tensor)
            success_steps += 1

            # 高损失检查
            if loss_SOC.numpy() > 10000.0:
                print("\n" + "=" * 50)
                print(f"!!!!!! 触发高SOC损失条件: loss_SOC > 10.0 !!!!!!")
                print(f"文件名: {os.path.basename(file_path)}")
                print(f"当前损失值: loss_T = {loss_T.numpy():.4f}, loss_V = {loss_V.numpy():.4f}, loss_Tout = {loss_Tout.numpy():.4f}, loss_SOC = {loss_SOC.numpy():.4f}")
                
                debug_data_to_plot = {
                    "true_v": true_V.numpy(),
                    "pred_v": pred_V.numpy(),
                    "file_name": os.path.basename(file_path)
                }
                stop_training_flag = True
                break

            # 累加损失
            epoch_total_loss += total_loss.numpy()
            epoch_v_loss += loss_V.numpy()
            epoch_t_loss += loss_T.numpy()
            epoch_tout_loss += loss_Tout.numpy()
            epoch_SOC_loss += loss_SOC.numpy()

            # 更新进度条
            pbar.set_postfix({
                'Avg Loss': f'{epoch_total_loss / (i + 1):.4f}',
                'Avg V_Loss': f'{epoch_v_loss / (i + 1):.4f}',
                'Avg T_Loss': f'{epoch_t_loss / (i + 1):.4f}',
                'Avg Tout_Loss': f'{epoch_tout_loss / (i + 1):.4f}',
                'Avg SOC_Loss': f'{epoch_SOC_loss / (i + 1):.4f}',
            })
        except Exception as e:
            print(f"\n处理文件 {os.path.basename(file_path)} 时发生错误: {e}")
            continue


    pbar.close()

    loss_history.append({
    "epoch": epoch + 1,
    "steps": success_steps,
    "avg_total_loss": epoch_total_loss/success_steps,
    "avg_loss_V": epoch_v_loss/success_steps,
    "avg_loss_T": epoch_t_loss/success_steps,
    "avg_loss_Tout": epoch_tout_loss/success_steps,
    "avg_loss_SOC": epoch_SOC_loss/success_steps,
    })

    if stop_training_flag:
        break

# -------------------------- 训练后处理（保持不变） --------------------------
if not stop_training_flag:
    print("\n训练完成！")
    # 保存模型（无需特殊配置，自定义层可正常序列化）
    nn_model.save('/home/work/taozhenyi/workspace/taomodel/taomodel/all_physics_informed_battery_model_sequential12.keras')
    print("模型已保存。")
    loss_df = pd.DataFrame(loss_history)
    save_path = "/home/work/taozhenyi/workspace/taomodel/taomodel/train_loss_history12.xlsx"
    loss_df.to_excel(save_path, index=False)
    print(f"每代loss已保存到: {save_path}")
else:
    print("\n训练因触发条件而提前终止。")

# 调试绘图
if debug_data_to_plot:
    print("\n正在处理触发高损失条件的数据...")
    true_v = debug_data_to_plot["true_v"]
    pred_v = debug_data_to_plot["pred_v"]
    original_csv_name = debug_data_to_plot["file_name"]

    # 保存到Excel
    data_for_excel = {
        'True_Voltage': true_v,
        'Predicted_Voltage': pred_v
    }
    df = pd.DataFrame(data_for_excel)
    
    output_dir = 'plot_results'
    os.makedirs(output_dir, exist_ok=True)
    base_name = os.path.splitext(original_csv_name)[0]
    excel_save_path = os.path.join(output_dir, f"{base_name}_data.xlsx")
    df.to_excel(excel_save_path, index=False)
    print(f"数据已保存到: {excel_save_path}")
