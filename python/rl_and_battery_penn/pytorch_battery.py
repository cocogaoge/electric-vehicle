import torch

# --- OCV插值函数的PyTorch实现 ---
def torch_interp2d(points, values, xi):
    """
    手动实现的2D双线性插值，支持梯度反向传播
    """
    soc_keys, temp_keys = points
    soc_in, temp_in = xi[0], xi[1]

    soc_len = len(soc_keys)
    temp_len = len(temp_keys)

    # 裁剪边界
    soc = torch.clamp(soc_in, min=soc_keys[0], max=soc_keys[-1])
    temp = torch.clamp(temp_in, min=temp_keys[0], max=temp_keys[-1])

    # 查找索引
    soc_hi = torch.sum(soc_keys <= soc).clamp(1, soc_len - 1)
    temp_hi = torch.sum(temp_keys <= temp).clamp(1, temp_len - 1)

    soc_lo = soc_hi - 1
    temp_lo = temp_hi - 1

    # 获取四个角的值
    row_lo = values[soc_lo]
    row_hi = values[soc_hi]

    y11 = row_lo[temp_lo]
    y12 = row_lo[temp_hi]
    y21 = row_hi[temp_lo]
    y22 = row_hi[temp_hi]

    # 计算权重
    w_soc = (soc - soc_keys[soc_lo]) / (soc_keys[soc_hi] - soc_keys[soc_lo] + 1e-8)
    w_temp = (temp - temp_keys[temp_lo]) / (temp_keys[temp_hi] - temp_keys[temp_lo] + 1e-8)

    # 双线性插值
    y1 = y11 * (1.0 - w_temp) + y12 * w_temp
    y2 = y21 * (1.0 - w_temp) + y22 * w_temp
    
    return y1 * (1.0 - w_soc) + y2 * w_soc

def OCV_cell(constants, SOC0, Tb0, future_current):
    if future_current >= 0:
        return torch_interp2d(
            (constants['soc_keys'], constants['temp_charge_keys']),
            constants['ocv_charge'],
            torch.stack([SOC0, Tb0])
        )
    else:
        return torch_interp2d(
            (constants['soc_keys'], constants['temp_discharge_keys']),
            constants['ocv_discharge'],
            torch.stack([SOC0, Tb0])
        )

def differentiable_battery_step(prev_state, drivers, params, constants):
    # 解包状态
    Ut0, Tb0, Tout0, SOC0, Up0 = prev_state
    future_current, control_Tin, control_flow, Tamb = drivers

    # 解包并限制神经网络输出的参数
    Rom = torch.clamp(params[0], 1e-4, 2.0)
    Rp = torch.clamp(params[1], 1e-4, 2.0)
    Cp = torch.clamp(params[2], 1e-3, 1e5)
    ocv_bias = torch.clamp(params[3], -1.0, 1.0)
    h = torch.clamp(params[4], 0.1, 100.0)
    hca = torch.clamp(params[5], 0.1, 1000.0)
    Rc = torch.clamp(params[6], 1e-3, 100.0)

    # 物理常数
    S, mass, Vc, specific_heat, batt_cap, dt, num_cell = (
        constants['S'], constants['mass'], constants['Vc'], 
        constants['specific_heat'], constants['batt_cap'], 
        constants['dt'], constants['num_cell']
    )
    mdot = 0.01773 * control_flow

    OCV = OCV_cell(constants, SOC0, Tb0, future_current) * num_cell + ocv_bias

    # 状态更新
    SOC = SOC0 + future_current * dt / (3600 * batt_cap) * 100
    SOC = torch.clamp(SOC, 0.0, 100.0)

    tau = torch.max(Rp * Cp, torch.tensor(1e-6, device=Rp.device))
    alpha = torch.exp(-dt / tau)
    Up = alpha * Up0 + future_current * Rp * (1.0 - alpha)
    Up = torch.clamp(Up, -100.0, 100.0)

    Ut = OCV + Up + future_current * Rom

    # 热模型
    heat = torch.abs(future_current * (OCV - Ut))
    disheat = h * S * (Tb0 - Tamb) + (Tb0 - Tout0) / Rc
    Tb = (heat - disheat) * dt / (mass * specific_heat) + Tb0
    Tb = torch.clamp(Tb, -40.0, 70.0)

    Tc = (mdot * 3400. * (control_Tin - Tout0) + (Tb0 - Tout0) / Rc + 0.27 * hca * (Tamb - Tout0)) / (Vc * 1050. * 3400.) * dt + Tout0
    Tc = torch.clamp(Tc, 0.0, 70.0)

    return (Ut, Tb, Tc, SOC, Up)