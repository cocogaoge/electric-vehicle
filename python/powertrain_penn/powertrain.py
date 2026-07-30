# powertrain.py
import numpy as np
import pandas as pd
import tensorflow as tf
from typing import Any, Dict, List, Optional
from scipy.interpolate import RegularGridInterpolator

# 凡是修改后，都要在下面一行说明版本
__VERSION__ = "powertrain v1029 (AGS→Cd MAP 外特性)"

ETA_MAX = 0.99
ETA_MIN_DRIVE = 0.85
ETA_MIN_REGEN = 0.60
W_EPS_RPM = 10.0  # 近零速死区阈值，单位 rpm
T_EPS = 1.0  # Nm


def get_efficiency(n_rpm: float, torque: float, eta_map: Dict[str, np.ndarray],
                   motor_type: str,  # 'front' 或 'rear'
                   Eff_Correct_F: float,
                   Eff_Correct_R: float) -> float:
    # 地图缺失 → 合理常数效率
    if eta_map is None:
        return ETA_MIN_DRIVE if torque >= 0 else ETA_MIN_REGEN

    # 近零速/近零扭矩：避免数值炸裂
    if abs(n_rpm) < W_EPS_RPM or abs(torque) < T_EPS:
        return ETA_MIN_DRIVE if torque >= 0 else ETA_MIN_REGEN

    # 正常插值（轴：扭矩Nm、速度rpm）
    try:
        if 'interp_rpm' not in eta_map:
            eta_map['interp_rpm'] = RegularGridInterpolator(
                (eta_map['motor_torque'], eta_map['motor_speed']),  # speed=RPM
                eta_map['efficiency'],
                bounds_error=False, fill_value=np.nan
            )
        val = eta_map['interp_rpm']([[torque, n_rpm]])
        eta = float(val[0]) if np.ndim(val) else float(val)
    except Exception:
        eta = np.nan

    # 最近邻兜底（可选）
    if not np.isfinite(eta) or eta <= 0.0:
        try:
            if 'interp_rpm_near' not in eta_map:
                eta_map['interp_rpm_near'] = RegularGridInterpolator(
                    (eta_map['motor_torque'], eta_map['motor_speed']),
                    eta_map['efficiency'], method='nearest',
                    bounds_error=False, fill_value=np.nan
                )
            val = eta_map['interp_rpm_near']([[torque, n_rpm]])
            eta = float(val[0]) if np.ndim(val) else float(val)
        except Exception:
            eta = np.nan

    # 限幅兜底
    eta_min = ETA_MIN_DRIVE if torque >= 0 else ETA_MIN_REGEN
    if not np.isfinite(eta) or eta <= 0.0:
        return eta_min
    eta = float(np.clip(eta, eta_min, ETA_MAX))

    # 应用修正系数
    if torque >= 0:  # 驱动
        if motor_type == 'front':
            eta *= Eff_Correct_F
        else:  # 例如 'rear'
            eta *= Eff_Correct_R
    else:  # 制动
        if motor_type == 'front':
            eta *= Eff_Correct_F
        else:  # 例如 'rear'
            eta *= Eff_Correct_R

    return float(np.clip(eta, eta_min, ETA_MAX))


# 基于 AGS 开度计算有效Cd（支持ΔCd或绝对Cd、np.interp限幅安全） ===
import tensorflow as tf
tf.config.run_functions_eagerly(True)
def _cd_from_ags(ags_open, base_cd, cd_min, cd_max):
    # 计算 C_d 使用拟合关系式
    Cd = (-0.00444 * ags_open ** 2 + 0.7467 * ags_open - 0.1) * 0.001

    # 将 Cd 限制在 cd_min 和 cd_max 范围内
    Cd_eff = base_cd + tf.clip_by_value(Cd, cd_min, cd_max)

    return Cd_eff


def _interp_limit(w: float, w_grid: np.ndarray, y_grid: np.ndarray) -> float:
    """在 w_grid 上对 y_grid 做限幅插值（越界取端点）。"""
    w_clamped = float(np.clip(w, w_grid.min(), w_grid.max()))
    return float(np.interp(w_clamped, w_grid, y_grid))


def _limit_torque_outer( w_mot: float, T_req: float, outer: Optional[Dict[str, Any]] = None, P_max_mech: Optional[float] = None) -> float:
    """
    外特性限矩：
      - 扭矩-转速上/下边界（正扭矩/再生扭矩）；
      - 机械功率上限（恒功率区/弱磁区等的统一处理）。
    参数 outer（可选）示例：
      {
        'w_grid': np.array([...]),          # rad/s, 单调递增
        'T_max_pos': np.array([...]),       # 与 w_grid 等长，>0
        'T_max_neg': np.array([...]),       # 与 w_grid 等长，<0（再生）
        # 可选的插值限幅后再统一clip
      }
    P_max_mech（可选）：机械功率上限（W）。如果提供，则 |T| <= P_max_mech / |w|
    返回：按外特性与功率极限限幅后的扭矩（单位同 T_req）。
    """
    if outer is None and P_max_mech is None:
        return T_req

    T_lim = T_req

    # 1) 扭矩-转速边界
    if outer is not None:
        w_grid = np.asarray(outer.get('w_grid', []), dtype=float)
        Tmax_pos_grid = np.asarray(outer.get('T_max_pos', []), dtype=float)
        Tmax_neg_grid = np.asarray(outer.get('T_max_neg', []), dtype=float)

        if w_grid.size > 1 and Tmax_pos_grid.size == w_grid.size and Tmax_neg_grid.size == w_grid.size:
            Tmax_pos = _interp_limit(abs(w_mot), w_grid, Tmax_pos_grid)   # 取绝对转速，正扭矩上界
            Tmax_neg = _interp_limit(abs(w_mot), w_grid, Tmax_neg_grid)   # 取绝对转速，负扭矩下界（应为负）
            # 以曲线作为第一道限幅
            T_lim = float(np.clip(T_lim, Tmax_neg, Tmax_pos))

    # 2) 机械功率上限（恒功率/弱磁区等）
    if P_max_mech is not None and P_max_mech > 1.0:
        w_abs = abs(w_mot)
        if w_abs > 1e-3:
            T_power_cap = P_max_mech / w_abs
            # 功率上限是对绝对值的约束；保持原扭矩方向
            T_lim = float(np.clip(T_lim, -T_power_cap, T_power_cap))

    return T_lim


def powertrain_step(sim_state, drivers, params_correct, params):
    # ===== 1) 解包（速度按 km/h 存储，内部统一用 m/s 计算）=====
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

    # NN 校正参数
    Eff_Correct_F = params_correct[0, 0]
    Eff_Correct_R = params_correct[0, 1]
    Machine_EFF   = params_correct[0, 2]
    beta          = params_correct[0, 3]
    Cp_Correct_F  = params_correct[0, 4]
    Cp_Correct_R  = params_correct[0, 5]
    Aux_Pack_extra_kW = params_correct[0, 6]

    # ===== 2) 参数 =====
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

    # ===== 3) AGS → Cd（保持你原先的增量限幅逻辑）=====
    cd_min = float(params.get('cd_min', 0.05))
    cd_max = float(params.get('cd_max', 0.9))
    Cd_delta = (-0.00444 * ags_open ** 2 + 0.7467 * ags_open - 0.1) * 0.001
    Cd_eff = Cd0 + tf.clip_by_value(Cd_delta, cd_min, cd_max)

    # ===== 4) 阻力与牵引力（速度用 m/s）=====
    F_aero = 0.5 * rho * A * Cd_eff * tf.square(v_prev_mps)
    slope_tan = Slope / 100.0
    N = m * g * (1.0 - slope_tan ** 2 / 2.0)
    F_roll = N * Crr
    F_slope = m * g * slope_tan
    F_res = F_aero + F_roll + F_slope

    # ===== 5) 前电机 =====
    mtr_f = motors[0] if len(motors) > 0 else {}
    i_fd_f = tf.constant(float(mtr_f.get('i_fd', 10.0)), tf.float32)
    eta_gb_f = Machine_EFF * tf.constant(float(mtr_f.get('eta_gb', 0.98)), tf.float32)
    T_f = T_f_meas
    N_f = N_f_meas
    w_f = N_f * tf.constant(2.0 * np.pi / 60.0, tf.float32)

    def eff_base_py(n_rpm, torque, eta_drive, eta_brake, motor_type):
        eta_map = eta_drive if torque >= 0.0 else eta_brake
        return np.float32(get_efficiency(n_rpm, torque, eta_map, motor_type, 1.0, 1.0))

    eff_base_f = tf.numpy_function(
        func=lambda n, t: eff_base_py(float(n), float(t),
                                      mtr_f.get('eta_map_drive'), mtr_f.get('eta_map_brake'),
                                      'front'),
        inp=[N_f, T_f],
        Tout=tf.float32
    )
    eta_min_f = tf.where(T_f >= 0.0, tf.constant(ETA_MIN_DRIVE, tf.float32), tf.constant(ETA_MIN_REGEN, tf.float32))
    eff_base_f = tf.where(tf.math.is_finite(eff_base_f), eff_base_f, eta_min_f)
    eff_f = tf.clip_by_value(eff_base_f * Eff_Correct_F, eta_min_f, tf.constant(ETA_MAX, tf.float32))
    eff_f = tf.where(tf.math.is_finite(eff_f), eff_f, eta_min_f)

    P_mech_f = T_f * w_f
    P_elec_f = tf.where(T_f >= 0.0, P_mech_f / tf.maximum(eff_f, 1e-3), P_mech_f * eff_f)
    P_loss_f = P_elec_f - P_mech_f
    Q_cool_f = tf.maximum(0.0, beta * P_loss_f)
    T_whl_f = T_f * i_fd_f * eta_gb_f

    # ===== 6) 后电机 =====
    mtr_r = motors[1] if len(motors) > 1 else {}
    i_fd_r = tf.constant(float(mtr_r.get('i_fd', 10.0)), tf.float32)
    eta_gb_r = Machine_EFF * tf.constant(float(mtr_r.get('eta_gb', 0.98)), tf.float32)
    T_r = T_r_meas
    N_r = N_r_meas
    w_r = N_r * tf.constant(2.0 * np.pi / 60.0, tf.float32)

    eff_base_r = tf.numpy_function(
        func=lambda n, t: eff_base_py(float(n), float(t),
                                      mtr_r.get('eta_map_drive'), mtr_r.get('eta_map_brake'),
                                      'rear'),
        inp=[N_r, T_r],
        Tout=tf.float32
    )
    eta_min_r = tf.where(T_r >= 0.0, tf.constant(ETA_MIN_DRIVE, tf.float32), tf.constant(ETA_MIN_REGEN, tf.float32))
    eff_base_r = tf.where(tf.math.is_finite(eff_base_r), eff_base_r, eta_min_r)
    eff_r = tf.clip_by_value(eff_base_r * Eff_Correct_R, eta_min_r, tf.constant(ETA_MAX, tf.float32))
    eff_r = tf.where(tf.math.is_finite(eff_r), eff_r, eta_min_r)

    P_mech_r = T_r * w_r
    P_elec_r = tf.where(T_r >= 0.0, P_mech_r / tf.maximum(eff_r, 1e-3), P_mech_r * eff_r)
    P_loss_r = P_elec_r - P_mech_r
    Q_cool_r = tf.maximum(0.0, beta * P_loss_r)
    T_whl_r = T_r * i_fd_r * eta_gb_r

    # ===== 7) 机械制动扭矩（teacher forcing 用 m/s 速度差计算 a_true）=====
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

    # ===== 8) 速度积分（内部 m/s → 外部 km/h）=====
    a_phy = (F_trac - tf.cast(F_res, tf.float32)) / m
    v_new_mps = tf.maximum(tf.constant(0.0, tf.float32), v_prev_mps + a_phy * tf.constant(dt, tf.float32))
    v_new_kmh = v_new_mps * tf.constant(3.6, tf.float32)

    # ===== 9) 电池侧功率 =====
    P_elec_tot_motor_W = P_elec_f + P_elec_r
    Aux_extra_W = tf.constant(1000.0, tf.float32) * Aux_Pack_extra_kW
    P_pack_tot_W = P_elec_tot_motor_W + Aux_extra_W

    # ===== 10) 冷却出口温度 =====
    mdot_front_eff = max(0.0, float(mdot_front))
    mdot_rear_eff = max(0.0, float(mdot_rear))
    Tout_front = Tin_front if (mdot_front_eff <= 1e-6 or cp_front <= 1.0) else (Tin_front + Q_cool_f / (mdot_front_eff * cp_front))
    Tout_rear  = Tin_rear  if (mdot_rear_eff  <= 1.0  or cp_rear  <= 1.0) else (Tin_rear  + Q_cool_r / (mdot_rear_eff  * cp_rear))

    sim_state = (
        Ubat,
        v_new_kmh,  # 存回 km/h
        Slope,
        Tin_front,
        Tin_rear,
        mdot_front,
        mdot_rear,
        ags_open,
        P_pack_tot_W,
        P_elec_f,
        P_elec_r,
        Tout_front,
        Tout_rear,
        N_f,
        T_f,
        N_r,
        T_r
    )
    return sim_state


# 说明：仅在物理计算内部把速度从 km/h 转为 m/s，计算完成后再转回 km/h 存入状态
def powertrain_step_np(sim_state, drivers, params_correct, params):
    # ===== 1) 解包（速度按 km/h 存储，内部统一用 m/s 计算）=====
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

    # NN 校正参数
    Eff_Correct_F   = float(params_correct[0, 0])
    Eff_Correct_R   = float(params_correct[0, 1])
    Machine_EFF     = float(params_correct[0, 2])
    beta            = float(params_correct[0, 3])
    Cp_Correct_F    = float(params_correct[0, 4])
    Cp_Correct_R    = float(params_correct[0, 5])
    Aux_Pack_extra_kW = float(params_correct[0, 6])

    # ===== 2) 参数 =====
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

    # ===== 3) AGS → Cd（保持你原先的增量限幅逻辑）=====
    cd_min = float(params.get('cd_min', 0.05))
    cd_max = float(params.get('cd_max', 0.9))
    Cd_delta = (-0.00444 * ags_open ** 2 + 0.7467 * ags_open - 0.1) * 0.001
    Cd_eff = Cd0 + np.clip(Cd_delta, cd_min, cd_max)

    # ===== 4) 阻力（速度用 m/s）=====
    F_aero = 0.5 * rho * A * Cd_eff * (v_prev_mps ** 2)
    slope_tan = Slope / 100.0
    N_normal = m * g * (1.0 - slope_tan ** 2 / 2.0)
    F_roll = N_normal * Crr
    F_slope = m * g * slope_tan
    F_res = F_aero + F_roll + F_slope

    # ===== 5) 前电机 =====
    mtr_f = motors[0] if len(motors) > 0 else {}
    i_fd_f  = float(mtr_f.get('i_fd', 10.0))
    eta_gb_f = Machine_EFF * float(mtr_f.get('eta_gb', 0.98))
    T_f = float(T_f_meas)
    N_f = float(N_f_meas)
    w_f = N_f * 2.0 * np.pi / 60.0

    eta_map_drive_f = mtr_f.get('eta_map_drive')
    eta_map_brake_f = mtr_f.get('eta_map_brake')
    eta_base_f = get_efficiency(N_f, T_f, eta_map_drive_f if T_f >= 0 else eta_map_brake_f, 'front', 1.0, 1.0)
    eta_min_f = ETA_MIN_DRIVE if T_f >= 0 else ETA_MIN_REGEN
    eta_base_f = np.clip(eta_base_f, eta_min_f, ETA_MAX)
    eff_f = np.clip(eta_base_f * Eff_Correct_F, eta_min_f, ETA_MAX)

    P_mech_f = T_f * w_f
    P_elec_f = P_mech_f / max(eff_f, 1e-3) if T_f >= 0 else P_mech_f * eff_f
    P_loss_f = P_elec_f - P_mech_f
    Q_cool_f = max(0.0, beta * P_loss_f)
    T_whl_f = T_f * i_fd_f * eta_gb_f

    # ===== 6) 后电机 =====
    mtr_r = motors[1] if len(motors) > 1 else {}
    i_fd_r  = float(mtr_r.get('i_fd', 10.0))
    eta_gb_r = Machine_EFF * float(mtr_r.get('eta_gb', 0.98))
    T_r = float(T_r_meas)
    N_r = float(N_r_meas)
    w_r = N_r * 2.0 * np.pi / 60.0

    eta_map_drive_r = mtr_r.get('eta_map_drive')
    eta_map_brake_r = mtr_r.get('eta_map_brake')
    eta_base_r = get_efficiency(N_r, T_r, eta_map_drive_r if T_r >= 0 else eta_map_brake_r, 'rear', 1.0, 1.0)
    eta_min_r = ETA_MIN_DRIVE if T_r >= 0 else ETA_MIN_REGEN
    eta_base_r = np.clip(eta_base_r, eta_min_r, ETA_MAX)
    eff_r = np.clip(eta_base_r * Eff_Correct_R, eta_min_r, ETA_MAX)

    P_mech_r = T_r * w_r
    P_elec_r = P_mech_r / max(eff_r, 1e-3) if T_r >= 0 else P_mech_r * eff_r
    P_loss_r = P_elec_r - P_mech_r
    Q_cool_r = max(0.0, beta * P_loss_r)
    T_whl_r = T_r * i_fd_r * eta_gb_r

    # ===== 7) 机械制动扭矩（teacher forcing 用 m/s 速度差计算 a_true）=====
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

    # ===== 8) 速度积分（内部 m/s → 外部 km/h）=====
    a_phy = (F_trac - F_res) / m
    v_new_mps = max(0.0, v_prev_mps + a_phy * dt)
    v_new_kmh = v_new_mps * 3.6

    # ===== 9) 电池侧功率 =====
    P_elec_tot_motor_W = P_elec_f + P_elec_r
    Aux_extra_W = 1000.0 * Aux_Pack_extra_kW
    P_pack_tot_W = P_elec_tot_motor_W + Aux_extra_W

    # ===== 10) 冷却出口温度 =====
    mdot_front_eff = max(0.0, float(mdot_front))
    mdot_rear_eff  = max(0.0, float(mdot_rear))
    if mdot_front_eff <= 1e-6 or cp_front <= 1.0:
        Tout_front = Tin_front
    else:
        Tout_front = Tin_front + Q_cool_f / (mdot_front_eff * cp_front)

    if mdot_rear_eff <= 1.0 or cp_rear <= 1.0:
        Tout_rear = Tin_rear
    else:
        Tout_rear = Tin_rear + Q_cool_r / (mdot_rear_eff * cp_rear)

    sim_state = (
        Ubat,
        v_new_kmh,  # 存回 km/h
        Slope,
        Tin_front,
        Tin_rear,
        mdot_front,
        mdot_rear,
        ags_open,
        P_pack_tot_W,
        P_elec_f,
        P_elec_r,
        Tout_front,
        Tout_rear,
        N_f,
        T_f,
        N_r,
        T_r
    )
    return sim_state