from read_battery_data import *
import glob
import os
from tf_battery import differentiable_battery_step
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import load_model
from tensorflow.keras import Model  # 单独导入 Model
from tensorflow.keras.layers import Activation, Lambda, Concatenate, Dense
from tensorflow.keras import layers
from tensorflow.keras import regularizers  # 单独导入 regularizers
from tensorflow.keras.layers import Layer
import pandas as pd


# 自定义 Sigmoid 层
class Sigmoid(Layer):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)

    def call(self, inputs):
        return tf.nn.sigmoid(inputs)

    @classmethod
    def from_config(cls, config):
        return cls(**config)

# 定义 Lambda 层函数（与模型构建时完全一致）
def elec_norm_func(x):
    return (x - ops.convert_to_tensor([0., 10., 0.], dtype=x.dtype)) / ops.convert_to_tensor([100., 35., 200.], dtype=x.dtype)

def therm_norm1_func(x):
    return x / 150.0

def therm_norm2_func(x):
    return x / 10.0

# 关键修复：自定义 Lambda 层类，显式指定 output_shape
class ElecNormLambda(Lambda):
    def __init__(self, **kwargs):
        super().__init__(elec_norm_func, output_shape=self.output_shape, **kwargs)
    
    @staticmethod
    def output_shape(input_shape):
        return input_shape
    
    @classmethod
    def from_config(cls, config):
        # 移除父类的 function 和 output_shape 配置，使用自定义的
        config.pop('function', None)
        config.pop('output_shape', None)
        return cls(**config)

class ThermNorm1Lambda(Lambda):
    def __init__(self, **kwargs):
        super().__init__(therm_norm1_func, output_shape=self.output_shape, **kwargs)
    
    @staticmethod
    def output_shape(input_shape):
        return input_shape
    
    @classmethod
    def from_config(cls, config):
        config.pop('function', None)
        config.pop('output_shape', None)
        return cls(**config)

class ThermNorm2Lambda(Lambda):
    def __init__(self, **kwargs):
        super().__init__(therm_norm2_func, output_shape=self.output_shape, **kwargs)
    
    @staticmethod
    def output_shape(input_shape):
        return input_shape
    
    @classmethod
    def from_config(cls, config):
        config.pop('function', None)
        config.pop('output_shape', None)
        return cls(**config)

# 自定义对象字典（注册自定义 Lambda 层）
custom_objects = {
    "Model": Model,
    "Dense": Dense,
    "Concatenate": Concatenate,
    "Lambda": Lambda,
    "regularizers": regularizers,
    "Sigmoid": Sigmoid,
    # 注册自定义 Lambda 层（对应模型中的三个 Lambda 层）
    "ElecNormLambda": ElecNormLambda,
    "ThermNorm1Lambda": ThermNorm1Lambda,
    "ThermNorm2Lambda": ThermNorm2Lambda,
    # 注册 Lambda 层使用的函数（备用）
    "elec_norm_func": elec_norm_func,
    "therm_norm1_func": therm_norm1_func,
    "therm_norm2_func": therm_norm2_func
}



#读数据存起来，准备后续对比
file_path =r'/home/work/taozhenyi/workspace/taomodel/taomodel/taotrain/train/20250206_HXMQBWFNUEZTVU2W5_0.csv'
save_path = r'/home/work/taozhenyi/workspace/taomodel/taomodel/tao_20250206_HXMQBWFNUEZTVU2W5_0.xlsx'
#读取文件数据
df = read_battery_data(file_path)
required_columns = ['PackCurrent', 'PackVoltage', 'PackT', 'PackSOC', 'PackInlet', 'PackOutlet', 'PumpFlow', 'VehicleSpeed', 'Tamb']
df = df[required_columns].ffill().bfill()
data = df.to_numpy(dtype=np.float32)
#加载训练好的模型
nn_model = load_model('/home/work/taozhenyi/workspace/taomodel/taomodel/all_physics_informed_battery_model_sequential.keras',
                      custom_objects=custom_objects, compile=False, safe_mode=False)
#常数定义
constants = {
     'S': 2.0, 'mass': 500.0, 'Vc': 0.02,
    'specific_heat': 1200.0, 'batt_cap': 138, 'dt': 1.0, 'num_cell': 204.0,
    'soc_keys': tf.constant([0, 3, 5, 10, 15, 20, 25, 30, 35, 40, 45, 50, 55, 60, 65, 70, 75, 80, 85, 90, 95, 97, 100], dtype=tf.float32),
    'temp_discharge_keys': tf.constant([-20, 25, 45], dtype=tf.float32),'temp_charge_keys': tf.constant([-20, 25, 45], dtype=tf.float32),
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
#定义初始状态
T = data.shape[0] #序列长度
Ut0 = data[0, 1]      # PackVoltage
Tb0 = data[0, 2]      # PackT
Tout0 = data[0, 5]    # PackOutlet
SOC0 = data[0, 3]     # PackSOC
Up0 = 0.0             # 隐状态
sim_state = (tf.constant(Ut0, tf.float32),
             tf.constant(Tb0, tf.float32),
             tf.constant(Tout0, tf.float32),
             tf.constant(SOC0, tf.float32),
             tf.constant(Up0, tf.float32))
pred_V, pred_Tb, pred_Tout, pred_SOC = [], [], [], []
#循环迭代模型
for t in range(T - 1):
    current_I = tf.constant(data[t, 0], tf.float32)
    future_I  = tf.constant(data[t + 1, 0], tf.float32)
    control_Tin   = tf.constant(data[t, 4], tf.float32)
    control_flow  = tf.constant(data[t, 6], tf.float32)
    vehspeed      = tf.constant(data[t, 7], tf.float32)
    current_Tamb  = tf.constant(data[t, 8], tf.float32)

    _, current_Tb, _, current_SOC, _ = sim_state
    #nn_input = tf.stack([current_SOC, current_Tb, current_I, control_flow, vehspeed])[None, ...]  # [1,5]
    #params_pred = nn_model(nn_input)[0]  # [R_o, R_p, C_p, h, Rc]
    elec_input = tf.stack([current_SOC, current_Tb, current_I])[None, ...]  # [1,3]
    therm_input1 = tf.stack([vehspeed])[None, ...]  # [1,5]
    therm_input2 = tf.stack([control_flow])[None, ...]  # [1,5]
    params_pred = nn_model([elec_input, therm_input1, therm_input2])[0]


    drivers = (future_I, control_Tin, control_flow, current_Tamb)
    sim_state = differentiable_battery_step(sim_state, drivers, params_pred, constants)

    pred_V.append(float(sim_state[0].numpy()))
    pred_Tb.append(float(sim_state[1].numpy()))
    pred_Tout.append(float(sim_state[2].numpy()))
    pred_SOC.append(float(sim_state[3].numpy()))
pred_V = np.array(pred_V)
pred_Tb = np.array(pred_Tb)
pred_Tout = np.array(pred_Tout)
pred_SOC = np.array(pred_SOC)
true_V = data[1:, 1]
true_Tb = data[1:, 2]
true_Tout = data[1:, 5]
true_SOC = data[1:, 3]
loss_V = np.mean(np.square(pred_V - true_V))
loss_T = np.mean(np.square(pred_Tb - true_Tb))
loss_Tout = np.mean(np.square(pred_Tout - true_Tout))
loss_SOC = np.mean(np.square(pred_SOC - true_SOC))
# 加权总损失 (电压和温度的量级不同，需要加权)
total_loss = loss_V + loss_T + loss_Tout + loss_SOC
#保存数据
savedf = pd.DataFrame({
'Pred_V': pred_V,
'True_V': true_V,
'Pred_Tb': pred_Tb,
'True_Tb': true_Tb,
'Pred_Tout': pred_Tout,
'True_Tout': true_Tout,
'Pred_SOC': pred_SOC,
'True_SOC': true_SOC,
    'total_loss': total_loss,
    'loss_V': loss_V,
    'loss_T': loss_T,
    'loss_Tout': loss_Tout,
    'loss_SOC': loss_SOC,
})
savedf.to_excel(save_path, index=False)
for current_SOC in range(0, 100, 10):
    #nn_input = tf.stack([current_SOC, 25, -100, 0, 0])[None, ...]  # [1,5]
    #params_pred = nn_model(nn_input)[0]

    elec_input = tf.stack([current_SOC, 25, -100,])[None, ...]  # [1,3]
    therm_input1 = tf.stack([0])[None, ...]  # [1,5]
    therm_input2 = tf.stack([0])[None, ...]  # [1,5]
    params_pred = nn_model([elec_input, therm_input1, therm_input2])[0]
    print(params_pred)
