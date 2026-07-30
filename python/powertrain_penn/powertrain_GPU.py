# powertrain.py
# GPU友好：移除 tf.numpy_function 与 SciPy 插值，改为纯 TF/NP 双线性插值；去掉 eager 强制
import numpy as np
import tensorflow as tf
from typing import Any, Dict, Optional

__VERSION__ = "powertrain vGPU-bilinear-interp"

ETA_MAX = 0.99
ETA_MIN_DRIVE = 0.85
ETA_MIN_REGEN = 0.60
W_EPS_RPM = 10.0  # rpm
T_EPS = 1.0      # Nm

# ============= 工具：TF/NP 双线性插值（GPU 友好） =============
def tf_bilinear_interp2d(x, y, x_grid, y_grid, z_grid):
    """
    在规则网格 (x_grid: torque, y_grid: speed_rpm) 上对 z_grid 做双线性插值。
    x, y 标量；x_grid, y_grid 1D；z_grid 2D (len(x_grid), len(y_grid))
    """
    x = tf.cast(x, tf.float32)
    y = tf.cast(y, tf.float32)
    xg = tf.cast(tf.convert_to_tensor(x_grid), tf.float32)
    yg = tf.cast(tf.convert_to_tensor(y_grid), tf.float32)
    zg = tf.cast(tf.convert_to_tensor(z_grid), tf.float32)

    x = tf.clip_by_value(x, xg[0], xg[-1])
    y = tf.clip_by_value(y, yg[0], yg[-1])

    ix1 = tf.searchsorted(xg, x, side='right') - 1
    iy1 = tf.searchsorted(yg, y, side='right') - 1
    ix1 = tf.clip_by_value(ix1, 0, tf.shape(xg)[0] - 2)
    iy1 = tf.clip_by_value(iy1, 0, tf.shape(yg)[0] - 2)

    x0 = tf.gather(xg, ix1); x1 = tf.gather(xg, ix1 + 1)
    y0 = tf.gather(yg, iy1); y1 = tf.gather(yg, iy1 + 1)

    tx = (x - x0) / (x1 - x0 + 1e-9)
    ty = (y - y0) / (y1 - y0 + 1e-9)

    z00 = zg[ix1, iy1];      z10 = zg[ix1 + 1, iy1]
    z01 = zg[ix1, iy1 + 1];  z11 = zg[ix1 + 1, iy1 + 1]

    z0 = z00 + tx * (z10 - z00)
    z1 = z01 + tx * (z11 - z01)
    z = z0 + ty * (z1 - z0)
    return z

def np_bilinear_interp2d(x, y, x_grid, y_grid, z_grid):
    xg = np.asarray(x_grid, dtype=float)
    yg = np.asarray(y_grid, dtype=float)
    zg = np.asarray(z_grid, dtype=float)

    x = float(np.clip(x, xg[0], xg[-1]))
    y = float(np.clip(y, yg[0], yg[-1]))

    ix1 = int(np.clip(np.searchsorted(xg, x, side='right') - 1, 0, len(xg) - 2))
    iy1 = int(np.clip(np.searchsorted(yg, y, side='right') - 1, 0, len(yg) - 2))

    x0, x1 = xg[ix1], xg[ix1 + 1]
    y0, y1 = yg[iy1], yg[iy1 + 1]
    tx = (x - x0) / (x1 - x0 + 1e-12)
    ty = (y - y0) / (y1 - y0 + 1e-12)

    z00 = zg[ix1, iy1]; z10 = zg[ix1 + 1, iy1]
    z01 = zg[ix1, iy1 + 1]; z11 = zg[ix1 + 1, iy1 + 1]
    z0 = z00 + tx * (z10 - z00)
    z1 = z01 + tx * (z11 - z01)
    z = z0 + ty * (z1 - z0)
    return float(z)

# ============= AGS → Cd =============
def _cd_from_ags(ags_open, base_cd, cd_min, cd_max):
    # 拟合关系（ΔCd 近似）
    Cd_delta = (-0.00444 * ags_open ** 2 + 0.7467 * ags_open - 0.1) * 0.001
    Cd_eff = base_cd + tf.clip_by_value(Cd_delta, cd_min, cd_max)
    return Cd_eff

def powertrain_step(sim_state, drivers, params_correct, params):
    # 速度 km/h -> m/s
    v_prev_kmh = tf.cast(sim_state[1], tf.float32)
    v_prev_mps = v_prev_kmh / tf.constant(3.6, tf.float32)

    if len(drivers) >= 15:
        (Ubat, v_tgt, Slope,
         Tin_front, Tin_rear,
         mdot_front, mdot_rear,
         ags_open,
         Brk_masterCylinder_pressure, Brk_Cylinder_pressure,
         T_f_meas, N_f_meas, T_r_meas, N_r_meas,
         v_next_true_kmh) = drivers
        v_next_true_mps = tf.cast(v_next_true_kmh, tf.float32) / tf.constant(3.6, tf.float32)
    else:
        (Ubat, v_tgt, Slope,
         Tin_front, Tin_rear,
         mdot_front, mdot_rear,
         ags_open,
         Brk_masterCylinder_pressure, Brk_Cylinder_pressure,
         T_f_meas, N_f_meas, T_r_meas, N_r_meas) = drivers
        v_next_true_mps = None

    Eff_Correct_F = tf.cast(params_correct[0, 0], tf.float32)
    Eff_Correct_R = tf.cast(params_correct[0, 1], tf.float32)
    Machine_EFF   = tf.cast(params_correct[0, 2], tf.float32)
    beta          = tf.cast(params_correct[0, 3], tf.float32)
    Cp_Correct_F  = tf.cast(params_correct[0, 4], tf.float32)
    Cp_Correct_R  = tf.cast(params_correct[0, 5], tf.float32)
    Aux_Pack_extra_kW = tf.cast(params_correct[0, 6], tf.float32)

    dt = float(params.get('dt', 1.0))
    m = float(params.get('mass', 2100.0))
    Rw = float(params.get('wheel_radius', 0.33))
    rho = float(params.get('air_density', 1.2))
    Cd0 = float(params.get('Cd', 0.22))
    A = float(params.get('frontal_area', 2.2))
    Crr = float(params.get('Crr', 0.010))
    g = 9.81
    motors = params.get('motors', [])

    cp_front = Cp_Correct_F * float(params.get('cp_front', params.get('cp_cool', 3600.0)))
    cp_rear  = Cp_Correct_R * float(params.get('cp_rear',  params.get('cp_cool', 3600.0)))

    # AGS -> Cd
    cd_min = float(params.get('cd_min', 0.05))
    cd_max = float(params.get('cd_max', 0.9))
    Cd_eff = _cd_from_ags(ags_open, base_cd=Cd0, cd_min=cd_min, cd_max=cd_max)

    # 阻力
    F_aero = 0.5 * rho * A * Cd_eff * tf.square(v_prev_mps)
    slope_tan = Slope / 100.0
    N = m * g * (1.0 - slope_tan ** 2 / 2.0)
    F_roll = N * Crr
    F_slope = m * g * slope_tan
    F_res = F_aero + F_roll + F_slope

    # 前电机
    mtr_f = motors[0] if len(motors) > 0 else {}
    i_fd_f = tf.constant(float(mtr_f.get('i_fd', 10.0)), tf.float32)
    eta_gb_f = Machine_EFF * tf.constant(float(mtr_f.get('eta_gb', 0.98)), tf.float32)
    T_f = tf.cast(T_f_meas, tf.float32)
    N_f = tf.cast(N_f_meas, tf.float32)

    map_f_drive = mtr_f.get('eta_map_drive')
    map_f_brake = mtr_f.get('eta_map_brake')
    eta_f_drive = tf_bilinear_interp2d(T_f,
                                       N_f,
                                       map_f_drive['motor_torque'], map_f_drive['motor_speed'],
                                       map_f_drive['efficiency'])
    eta_f_brake = tf_bilinear_interp2d(T_f,
                                       N_f,
                                       map_f_brake['motor_torque'], map_f_brake['motor_speed'],
                                       map_f_brake['efficiency'])
    eta_min_f = tf.where(T_f >= 0.0, tf.constant(ETA_MIN_DRIVE, tf.float32), tf.constant(ETA_MIN_REGEN, tf.float32))
    near_zero = tf.logical_or(tf.abs(N_f) < W_EPS_RPM, tf.abs(T_f) < T_EPS)
    eff_base_f = tf.where(near_zero, eta_min_f, tf.where(T_f >= 0.0, eta_f_drive, eta_f_brake))
    eff_base_f = tf.clip_by_value(eff_base_f, eta_min_f, tf.constant(ETA_MAX, tf.float32))
    eff_f = tf.clip_by_value(eff_base_f * Eff_Correct_F, eta_min_f, tf.constant(ETA_MAX, tf.float32))

    w_f = N_f * tf.constant(2.0 * np.pi / 60.0, tf.float32)
    P_mech_f = T_f * w_f
    P_elec_f = tf.where(T_f >= 0.0, P_mech_f / tf.maximum(eff_f, 1e-3), P_mech_f * eff_f)
    P_loss_f = P_elec_f - P_mech_f
    Q_cool_f = tf.maximum(0.0, beta * P_loss_f)
    T_whl_f = T_f * i_fd_f * eta_gb_f

    # 后电机
    mtr_r = motors[1] if len(motors) > 1 else {}
    i_fd_r = tf.constant(float(mtr_r.get('i_fd', 10.0)), tf.float32)
    eta_gb_r = Machine_EFF * tf.constant(float(mtr_r.get('eta_gb', 0.98)), tf.float32)
    T_r = tf.cast(T_r_meas, tf.float32)
    N_r = tf.cast(N_r_meas, tf.float32)

    map_r_drive = mtr_r.get('eta_map_drive')
    map_r_brake = mtr_r.get('eta_map_brake')
    eta_r_drive = tf_bilinear_interp2d(T_r,
                                       N_r,
                                       map_r_drive['motor_torque'], map_r_drive['motor_speed'],
                                       map_r_drive['efficiency'])
    eta_r_brake = tf_bilinear_interp2d(T_r,
                                       N_r,
                                       map_r_brake['motor_torque'], map_r_brake['motor_speed'],
                                       map_r_brake['efficiency'])

    eta_min_r = tf.where(T_r >= 0.0, tf.constant(ETA_MIN_DRIVE, tf.float32), tf.constant(ETA_MIN_REGEN, tf.float32))
    near_zero_r = tf.logical_or(tf.abs(N_r) < W_EPS_RPM, tf.abs(T_r) < T_EPS)
    eff_base_r = tf.where(near_zero_r, eta_min_r, tf.where(T_r >= 0.0, eta_r_drive, eta_r_brake))
    eff_base_r = tf.clip_by_value(eff_base_r, eta_min_r, tf.constant(ETA_MAX, tf.float32))
    eff_r = tf.clip_by_value(eff_base_r * Eff_Correct_R, eta_min_r, tf.constant(ETA_MAX, tf.float32))

    w_r = N_r * tf.constant(2.0 * np.pi / 60.0, tf.float32)
    P_mech_r = T_r * w_r
    P_elec_r = tf.where(T_r >= 0.0, P_mech_r / tf.maximum(eff_r, 1e-3), P_mech_r * eff_r)
    P_loss_r = P_elec_r - P_mech_r
    Q_cool_r = tf.maximum(0.0, beta * P_loss_r)
    T_whl_r = T_r * i_fd_r * eta_gb_r

    # 机械制动（teacher forcing）
    if v_next_true_mps is not None:
        a_true = (tf.cast(v_next_true_mps, tf.float32) - v_prev_mps) / tf.constant(dt, tf.float32)
        F_trac_needed = m * a_true + tf.cast(F_res, tf.float32)
        T_whl_needed = F_trac_needed * Rw
        T_mech_whl = tf.minimum(0.0, T_whl_needed - (T_whl_f + T_whl_r))
        bias = float(params.get('brake_bias_front', 0.5))
        T_mech_front_whl = bias * T_mech_whl
        T_mech_rear_whl  = (1.0 - bias) * T_mech_whl
    else:
        Pm = float(Brk_masterCylinder_pressure)
        Pc = float(Brk_Cylinder_pressure)
        kf = float(params.get('brake_k_front', 0.0))
        kr = float(params.get('brake_k_rear', 0.0))
        thr = float(params.get('brake_pressure_threshold', 0.0))
        P_eff = max(0.0, max(Pm, Pc) - thr)
        T_mech_front_whl = - max(0.0, kf * P_eff)
        T_mech_rear_whl  = - max(0.0, kr * P_eff)

    T_whl_deliv = T_whl_f + T_whl_r + T_mech_front_whl + T_mech_rear_whl
    F_trac = T_whl_deliv / Rw

    # 速度积分 m/s → km/h
    a_phy = (F_trac - tf.cast(F_res, tf.float32)) / m
    v_new_mps = tf.maximum(tf.constant(0.0, tf.float32), v_prev_mps + a_phy * tf.constant(dt, tf.float32))
    v_new_kmh = v_new_mps * tf.constant(3.6, tf.float32)

    # 电池侧功率
    P_elec_tot_motor_W = P_elec_f + P_elec_r
    Aux_extra_W = tf.constant(1000.0, tf.float32) * Aux_Pack_extra_kW
    P_pack_tot_W = P_elec_tot_motor_W + Aux_extra_W

    # 冷却出口温度
    mdot_front_eff = tf.maximum(0.0, tf.cast(mdot_front, tf.float32))
    mdot_rear_eff  = tf.maximum(0.0, tf.cast(mdot_rear,  tf.float32))
    cond_front = tf.logical_or(mdot_front_eff <= 1e-6, cp_front <= 1.0)
    cond_rear  = tf.logical_or(mdot_rear_eff  <= 1.0,  cp_rear <= 1.0)

    Tout_front_out = tf.where(cond_front, tf.cast(Tin_front, tf.float32),
                              tf.cast(Tin_front, tf.float32) + Q_cool_f / (mdot_front_eff * cp_front))
    Tout_rear_out  = tf.where(cond_rear,  tf.cast(Tin_rear,  tf.float32),
                              tf.cast(Tin_rear,  tf.float32) + Q_cool_r / (mdot_rear_eff  * cp_rear))

    sim_state = (
        Ubat,
        v_new_kmh,
        Slope,
        Tin_front,
        Tin_rear,
        mdot_front,
        mdot_rear,
        ags_open,
        P_pack_tot_W,
        P_elec_f,
        P_elec_r,
        Tout_front_out,
        Tout_rear_out,
        N_f,
        T_f,
        N_r,
        T_r
    )
    return sim_state

def powertrain_step_np(sim_state, drivers, params_correct, params):
    v_prev_kmh = float(sim_state[1])
    v_prev_mps = v_prev_kmh / 3.6

    if len(drivers) >= 15:
        (Ubat, v_tgt, Slope,
         Tin_front, Tin_rear,
         mdot_front, mdot_rear,
         ags_open,
         Brk_masterCylinder_pressure, Brk_Cylinder_pressure,
         T_f_meas, N_f_meas, T_r_meas, N_r_meas,
         v_next_true_kmh) = drivers
        v_next_true_mps = float(v_next_true_kmh) / 3.6
    else:
        (Ubat, v_tgt, Slope,
         Tin_front, Tin_rear,
         mdot_front, mdot_rear,
         ags_open,
         Brk_masterCylinder_pressure, Brk_Cylinder_pressure,
         T_f_meas, N_f_meas, T_r_meas, N_r_meas) = drivers
        v_next_true_mps = None

    Eff_Correct_F   = float(params_correct[0, 0])
    Eff_Correct_R   = float(params_correct[0, 1])
    Machine_EFF     = float(params_correct[0, 2])
    beta            = float(params_correct[0, 3])
    Cp_Correct_F    = float(params_correct[0, 4])
    Cp_Correct_R    = float(params_correct[0, 5])
    Aux_Pack_extra_kW = float(params_correct[0, 6])

    dt   = float(params.get('dt', 1.0))
    m    = float(params.get('mass', 2100.0))
    Rw   = float(params.get('wheel_radius', 0.33))
    rho  = float(params.get('air_density', 1.2))
    Cd0  = float(params.get('Cd', 0.22))
    A    = float(params.get('frontal_area', 2.2))
    Crr  = float(params.get('Crr', 0.010))
    g    = 9.81
    motors = params.get('motors', [])
    cp_front_base = float(params.get('cp_front', params.get('cp_cool', 3600.0)))
    cp_rear_base  = float(params.get('cp_rear',  params.get('cp_cool', 3600.0)))
    cp_front = Cp_Correct_F * cp_front_base
    cp_rear  = Cp_Correct_R * cp_rear_base

    cd_min = float(params.get('cd_min', 0.05))
    cd_max = float(params.get('cd_max', 0.9))
    Cd_delta = (-0.00444 * ags_open ** 2 + 0.7467 * ags_open - 0.1) * 0.001
    Cd_eff = Cd0 + np.clip(Cd_delta, cd_min, cd_max)

    F_aero = 0.5 * rho * A * Cd_eff * (v_prev_mps ** 2)
    slope_tan = Slope / 100.0
    N_normal = m * g * (1.0 - slope_tan ** 2 / 2.0)
    F_roll = N_normal * Crr
    F_slope = m * g * slope_tan
    F_res = F_aero + F_roll + F_slope

    # 前电机
    mtr_f = motors[0] if len(motors) > 0 else {}
    i_fd_f  = float(mtr_f.get('i_fd', 10.0))
    eta_gb_f = Machine_EFF * float(mtr_f.get('eta_gb', 0.98))
    T_f = float(T_f_meas)
    N_f = float(N_f_meas)
    w_f = N_f * 2.0 * np.pi / 60.0

    map_f_drive = mtr_f.get('eta_map_drive')
    map_f_brake = mtr_f.get('eta_map_brake')
    eta_f_drive = np_bilinear_interp2d(T_f, N_f, map_f_drive['motor_torque'], map_f_drive['motor_speed'], map_f_drive['efficiency'])
    eta_f_brake = np_bilinear_interp2d(T_f, N_f, map_f_brake['motor_torque'], map_f_brake['motor_speed'], map_f_brake['efficiency'])
    eta_min_f = ETA_MIN_DRIVE if T_f >= 0 else ETA_MIN_REGEN
    eff_base_f = eta_min_f if (abs(N_f) < W_EPS_RPM or abs(T_f) < T_EPS) else (eta_f_drive if T_f >= 0 else eta_f_brake)
    eff_base_f = float(np.clip(eff_base_f, eta_min_f, ETA_MAX))
    eff_f = float(np.clip(eff_base_f * Eff_Correct_F, eta_min_f, ETA_MAX))

    P_mech_f = T_f * w_f
    P_elec_f = P_mech_f / max(eff_f, 1e-3) if T_f >= 0 else P_mech_f * eff_f
    P_loss_f = P_elec_f - P_mech_f
    Q_cool_f = max(0.0, beta * P_loss_f)
    T_whl_f = T_f * i_fd_f * eta_gb_f

    # 后电机
    mtr_r = motors[1] if len(motors) > 1 else {}
    i_fd_r  = float(mtr_r.get('i_fd', 10.0))
    eta_gb_r = Machine_EFF * float(mtr_r.get('eta_gb', 0.98))
    T_r = float(T_r_meas)
    N_r = float(N_r_meas)
    w_r = N_r * 2.0 * np.pi / 60.0

    map_r_drive = mtr_r.get('eta_map_drive')
    map_r_brake = mtr_r.get('eta_map_brake')
    eta_r_drive = np_bilinear_interp2d(T_r, N_r, map_r_drive['motor_torque'], map_r_drive['motor_speed'], map_r_drive['efficiency'])
    eta_r_brake = np_bilinear_interp2d(T_r, N_r, map_r_brake['motor_torque'], map_r_brake['motor_speed'], map_r_brake['efficiency'])
    eta_min_r = ETA_MIN_DRIVE if T_r >= 0 else ETA_MIN_REGEN
    eff_base_r = eta_min_r if (abs(N_r) < W_EPS_RPM or abs(T_r) < T_EPS) else (eta_r_drive if T_r >= 0 else eta_r_brake)
    eff_base_r = float(np.clip(eff_base_r, eta_min_r, ETA_MAX))
    eff_r = float(np.clip(eff_base_r * Eff_Correct_R, eta_min_r, ETA_MAX))

    P_mech_r = T_r * w_r
    P_elec_r = P_mech_r / max(eff_r, 1e-3) if T_r >= 0 else P_mech_r * eff_r
    P_loss_r = P_elec_r - P_mech_r
    Q_cool_r = max(0.0, beta * P_loss_r)
    T_whl_r = T_r * i_fd_r * eta_gb_r

    # 机械制动
    if v_next_true_mps is not None:
        a_true = (v_next_true_mps - v_prev_mps) / dt
        F_trac_needed = m * a_true + F_res
        T_whl_needed = F_trac_needed * Rw
        T_mech_whl = min(0.0, T_whl_needed - (T_whl_f + T_whl_r))
        bias = float(params.get('brake_bias_front', 0.5))
        T_mech_front_whl = bias * T_mech_whl
        T_mech_rear_whl  = (1.0 - bias) * T_mech_whl
    else:
        Pm = float(Brk_masterCylinder_pressure)
        Pc = float(Brk_Cylinder_pressure)
        kf = float(params.get('brake_k_front', 0.0))
        kr = float(params.get('brake_k_rear', 0.0))
        thr = float(params.get('brake_pressure_threshold', 0.0))
        P_eff = max(0.0, max(Pm, Pc) - thr)
        T_mech_front_whl = - max(0.0, kf * P_eff)
        T_mech_rear_whl  = - max(0.0, kr * P_eff)

    T_whl_deliv = T_whl_f + T_whl_r + T_mech_front_whl + T_mech_rear_whl
    F_trac = T_whl_deliv / Rw

    # 速度
    a_phy = (F_trac - F_res) / m
    v_new_mps = max(0.0, v_prev_mps + a_phy * dt)
    v_new_kmh = v_new_mps * 3.6

    # 电池侧功率
    P_elec_tot_motor_W = P_elec_f + P_elec_r
    Aux_extra_W = 1000.0 * Aux_Pack_extra_kW
    P_pack_tot_W = P_elec_tot_motor_W + Aux_extra_W

    # 冷却出口温度
    mdot_front_eff = max(0.0, float(mdot_front))
    mdot_rear_eff  = max(0.0, float(mdot_rear))
    if mdot_front_eff <= 1e-6 or cp_front <= 1.0:
        Tout_front_out = Tin_front
    else:
        Tout_front_out = Tin_front + Q_cool_f / (mdot_front_eff * cp_front)
    if mdot_rear_eff <= 1.0 or cp_rear <= 1.0:
        Tout_rear_out = Tin_rear
    else:
        Tout_rear_out = Tin_rear + Q_cool_r / (mdot_rear_eff * cp_rear)

    sim_state = (
        Ubat,
        v_new_kmh,
        Slope,
        Tin_front,
        Tin_rear,
        mdot_front,
        mdot_rear,
        ags_open,
        P_pack_tot_W,
        P_elec_f,
        P_elec_r,
        Tout_front_out,
        Tout_rear_out,
        N_f,
        T_f,
        N_r,
        T_r
    )
    return sim_state