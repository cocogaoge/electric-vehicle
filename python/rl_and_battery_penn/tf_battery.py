import tensorflow as tf


# --- OCV插值函数的TensorFlow实现 ---
# Scipy的RegularGridInterpolator不易直接在Graph模式下使用
# 我们需要手动实现一个2D线性插值

@tf.function
def tf_interp2d(points, values, xi):
    # points: (soc_keys, temp_keys)
    # values: 形状 [len(soc_keys), len(temp_keys)]
    # xi: 形状 (2,) 的 Tensor，内容为 [soc_in, temp_in]
    soc_keys, temp_keys = points
    soc_in, temp_in = xi[0], xi[1]

    soc_len = tf.shape(soc_keys, out_type=tf.int32)[0]
    temp_len = tf.shape(temp_keys, out_type=tf.int32)[0]

    # 用 reduce_min/max 进行裁剪，避免任何直接 [] 索引
    soc = tf.clip_by_value(soc_in, tf.reduce_min(soc_keys), tf.reduce_max(soc_keys))
    temp = tf.clip_by_value(temp_in, tf.reduce_min(temp_keys), tf.reduce_max(temp_keys))

    # 手工实现 searchsorted(side='right'):
    # hi = 统计有多少 key <= 值；然后夹在 [1, len-1] 范围内
    soc_hi = tf.reduce_sum(tf.cast(soc_keys <= soc, tf.int32))
    temp_hi = tf.reduce_sum(tf.cast(temp_keys <= temp, tf.int32))

    soc_hi = tf.clip_by_value(soc_hi, 1, soc_len - 1)
    temp_hi = tf.clip_by_value(temp_hi, 1, temp_len - 1)

    soc_lo = soc_hi - 1
    temp_lo = temp_hi - 1
    # 先按行 gather，再按列 gather，避免 gather_nd 的标量梯度问题
    row_lo = tf.gather(values, soc_lo)  # 形状 [temp_len]
    row_hi = tf.gather(values, soc_hi)  # 形状 [temp_len]

    y11 = tf.gather(row_lo, temp_lo)  # 标量
    y12 = tf.gather(row_lo, temp_hi)  # 标量
    y21 = tf.gather(row_hi, temp_lo)  # 标量
    y22 = tf.gather(row_hi, temp_hi)  # 标量

    # 权重
    w_soc = (soc - tf.gather(soc_keys, soc_lo)) / (tf.gather(soc_keys, soc_hi) - tf.gather(soc_keys, soc_lo) + 1e-8)
    w_temp = (temp - tf.gather(temp_keys, temp_lo)) / (
                tf.gather(temp_keys, temp_hi) - tf.gather(temp_keys, temp_lo) + 1e-8)

    # 双线性插值（都是标量，便于后续写入 TensorArray）
    y1 = y11 * (1.0 - w_temp) + y12 * w_temp
    y2 = y21 * (1.0 - w_temp) + y22 * w_temp
    return y1 * (1.0 - w_soc) + y2 * w_soc

@tf.function
def OCV_cell(constants, SOC0, Tb0, future_current):
    OCV_single_cell = tf.cond(
        future_current >= 0,
        lambda: tf_interp2d(
            (constants['soc_keys'], constants['temp_charge_keys']),
            constants['ocv_charge'],
            tf.stack([SOC0, Tb0], axis=0)  # xi 必须是 Tensor
        ),
        lambda: tf_interp2d(
            (constants['soc_keys'], constants['temp_discharge_keys']),
            constants['ocv_discharge'],
            tf.stack([SOC0, Tb0], axis=0)
        )
    )
    return OCV_single_cell
# --- 将你的电池模型函数用TensorFlow重写 ---
# 这个函数处理一个时间步的迭代
#@tf.function
def differentiable_battery_step(prev_state, drivers, params, constants):
    # 解包上一时刻的状态
    Ut0, Tb0, Tout0, SOC0, Up0 = prev_state
    # 解包外界驱动变量
    future_current, control_Tin, control_flow, Tamb = drivers

    # 解包神经网络输出的参数

    Rom = tf.clip_by_value(params[0], 1e-4, 2.0)  # 0.0001 ~ 0.05 Ω（包级）
    Rp = tf.clip_by_value(params[1], 1e-4, 2.0)  # 0.0001 ~ 1 Ω
    Cp = tf.clip_by_value(params[2], 1e-3, 1e5)  # 0.001 ~ 1e5 F
    ocv_bias = tf.clip_by_value(params[3], -1, 1)  # -1 ~ 1 V
    h = tf.clip_by_value(params[4], 0.1, 100)
    hca = tf.clip_by_value(params[5], 0.1, 1000)
    Rc = tf.clip_by_value(params[6], 1e-3, 100)
    # 解包物理常数
    S,   mass, Vc, specific_heat,  batt_cap, dt, num_cell = constants['S'], constants['mass'], constants['Vc'], constants['specific_heat'],  \
    constants['batt_cap'], constants['dt'], constants['num_cell']
    mdot = 0.01773 * control_flow

    OCV = OCV_cell(constants, SOC0, Tb0, future_current) * num_cell + ocv_bias

    # 状态更新

    SOC = SOC0 + future_current * dt / (3600 * batt_cap)*100  # 修正：充电为正，SOC增加
    SOC = tf.clip_by_value(SOC, 0.0, 100.0)
    #Up = (future_current / Cp - Up0 / (Rp * Cp)) * dt + Up0 #欧拉法计算的模型

    tau = tf.maximum(Rp * Cp, 1e-6)#标准的离散化
    alpha = tf.exp(-constants['dt'] / tau)
    Up = alpha * Up0 + future_current * Rp * (1.0 - alpha)
    # 极化电压 Up 给一个宽松的范围
    Up = tf.clip_by_value(Up, -100.0, 100.0)

    Ut = OCV + Up + future_current * Rom  # 修正：标准ECM模型公式
    # 热模型
    heat = tf.abs(future_current * (OCV - Ut))  # 产热
    disheat = h * S * (Tb0 - Tamb) + (Tb0 - Tout0) / Rc  # 散热
    Tb = (heat - disheat) * dt / (mass * specific_heat) + Tb0  # 电芯温度
    # 电池温度 Tb 也应该在物理现实范围内
    Tb = tf.clip_by_value(Tb, -40.0, 70.0)
    Tc = (mdot * 3400. * (control_Tin - Tout0) + (Tb0 - Tout0) / Rc + 0.27 * hca * (Tamb - Tout0)) / (Vc * 1050. * 3400.) * dt + Tout0  # 出口温度
    # 出口温度 Tc 也一样
    Tc = tf.clip_by_value(Tc, 0, 70.0)
    # 打包新状态
    current_state = (Ut, Tb, Tc, SOC, Up)
    return current_state