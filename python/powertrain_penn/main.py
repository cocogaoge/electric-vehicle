# main.py
import sys
import importlib
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Dict, Tuple
from drive_cycle_loader import load_drive_cycle_from_csv

# 让当前目录优先导入
sys.path.insert(0, r"D:\DL_Dynamic")
import powertrain_1208
import importlib
importlib.reload(powertrain)
from powertrain_1208 import powertrain_step
print("Loaded version:", getattr(powertrain_1208, "VERSION", getattr(powertrain_1208, "VERSION", "unknown")))
print("Module file :", getattr(powertrain_1208, "file", "n/a"))

# ========= 项目里的“其他子函数”（占位示例，需要替换为真实实现） =========
def calc_battery_voltage(k: int, last_row: pd.Series, params: dict) -> float:
    """
    根据项目的电池模型，计算第 k 步的电池端电压 Ubat。
    这里先给一个很简单的占位：随时间轻微下降。
    可以改成：由电池仿真(battery(...))返回的电压。
    """
    U0 = 800.0                               # 初始电压占位
    droop_per_s = 0.35                       # 每秒下降 0.35 V（占位）
    return U0 - droop_per_s * k

def calc_coolant_inlet(k: int, last_row: pd.Series, params: dict,
                       key_out: str, key_in: str) -> float:
    """
    一阶回落到环境：Tin = Tprev - alpha*(Tprev - Tamb)
    - 优先用上一时刻的该回路出口温度 key_out（例如 'Tout_cool_front'）
    - 若没有，再退回上一时刻入口 key_in；还没有则用环境温度
    """
    Tamb = params.get('Tamb', 20.0)
    alpha = params.get('cool_in_alpha', 0.1)

    if key_out in last_row and pd.notna(last_row[key_out]):
        Tprev = float(last_row[key_out])
    elif key_in in last_row and pd.notna(last_row[key_in]):
        Tprev = float(last_row[key_in])
    else:
        Tprev = float(Tamb)

    return Tprev - alpha * (Tprev - Tamb)

# 给一个“计算 AGS 开度”的占位函数（后续可替换成真实控制逻辑）
def calc_ags_open(k: int, last_row: pd.Series, params: dict) -> float:
    """
    例：让 AGS 在 [0, 90] 范围内平滑摆动（占位）。你可改成按冷却/空调/能耗的真实控制。
    """
    amp = params.get('ags_amp', 45.0)     # 幅值
    bias = params.get('ags_bias', 45.0)   # 偏置（中心值）
    period = params.get('ags_period', 30) # 周期（秒）
    return float(np.clip(bias + amp * np.sin(2*np.pi * (k % period) / period), 0.0, 90.0))

# 给一个计算冷却液质量流量的占位函数（后续由真实控制逻辑替代）
def calc_modt(k: int, last_row: pd.Series, params: dict) -> float:
    return float(params.get('mdot_default', 0.2))

def read_eta_map_rpm(file_path: str) -> Dict[str, np.ndarray]:
    import os
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"效率地图文件不存在：{file_path}")

    tried = []
    df = None
    for enc in ("utf-8-sig", "utf-8", "gbk"):
        for sep in (",", ";", "\t"):
            try:
                df = pd.read_csv(file_path, index_col=0, encoding=enc, sep=sep)
                tried.append((enc, sep, "OK"))
                break
            except Exception as e:
                tried.append((enc, sep, str(e)))
        if df is not None:
            break
    if df is None:
        raise RuntimeError(f"读取效率地图失败：{file_path}\n尝试：{tried}")

    def _to_float_list(xs):
        out = []
        for x in xs:
            s = str(x).strip().lower().replace("rpm", "").replace("nm", "")
            s = s.replace("(", "").replace(")", "").replace("[", "").replace("]", "")
            out.append(float(s))
        return np.array(out, dtype=float)

    motor_torque = _to_float_list(df.index.to_list())      # Nm
    motor_speed_rpm = _to_float_list(df.columns.to_list()) # rpm
    efficiency = df.to_numpy(dtype=float)

    if efficiency.shape != (motor_torque.size, motor_speed_rpm.size):
        raise ValueError(f"效率矩阵尺寸不匹配：{efficiency.shape} vs ({motor_torque.size},{motor_speed_rpm.size})")

    # 轴升序排序 + 重排
    ti = np.argsort(motor_torque)
    wi = np.argsort(motor_speed_rpm)
    motor_torque = motor_torque[ti]
    motor_speed_rpm = motor_speed_rpm[wi]
    efficiency = efficiency[np.ix_(ti, wi)]

    # 简单填充缺失值（可选）
    efficiency = np.where(np.isfinite(efficiency), efficiency, 0.01)

    print(f"[eta-map] {os.path.basename(file_path)}: speed(rpm) range "
          f"{motor_speed_rpm.min():.1f} ~ {motor_speed_rpm.max():.1f}")

    return {
        'motor_speed': motor_speed_rpm,   # 注意：这里就是 rpm
        'motor_torque': motor_torque,     # Nm
        'efficiency': efficiency          # 形状 (Nt, Nw)
    }

# ========= 读取 map CSV 数据 =========
front_drive_map = read_eta_map_rpm(r'D:\DL_Dynamic\MAP\Fmotor_Drveff.csv')
front_brake_map = read_eta_map_rpm(r'D:\DL_Dynamic\MAP\Fmotor_Brkeff.csv')
rear_drive_map = read_eta_map_rpm(r'D:\DL_Dynamic\MAP\Rmotor_Drveff.csv')
rear_brake_map = read_eta_map_rpm(r'D:\DL_Dynamic\MAP\Rmotor_Brkeff.csv')

# ========= 动力总成参数 =========
params = {
    'dt': 1.0,       # 步长 s
    'mass': 2483.0,       # 整车质量 kg
    'wheel_radius': 0.34,    # 车辆轮胎半径 m
    'Cd': 0.20,   # 基线Cd（AGS关小/闭合时）风阻系数
    'frontal_area': 2.47, # 迎风面积 m2
    'Crr': 0.010, # 滚动阻力系数
    'k_v': 0.8,
    "motors": [
        {
            "name": "Front",
            "i_fd": 9.913,
            "eta_gb": 0.965,
            "T_max": 338.0,    # 兜底硬限
            "T_min": -338.0,   # 兜底硬限（再生）
            "eta_map_drive": front_drive_map,  # 驱动效率
            "eta_map_brake": front_brake_map,  # 制动效率
            "share": 0.45,
            "beta_cool": 0.8,
            # === 外特性（示例：统一到电机轴侧，单位一致） ===
            "outer": {
                "w_grid":     np.array([0, 300, 650, 800, 1200, 1600, 2000, 2200]),        # rad/s
                "T_max_pos":  np.array([338, 338, 338, 275, 183, 137.5, 110, 100]),          # Nm（正扭矩上界）
                "T_max_neg":  -np.array([338, 338, 338, 275, 183, 137.5, 110, 100]),        # Nm（负扭矩下界）
            },
            "P_max_mech": 212e3,   # 机械功率上限，W（恒功率/弱磁区统一处理）
        },
        {
            "name": "Rear",
            "i_fd": 11.146,
            "eta_gb": 0.965,
            "T_max": 528.0,
            "T_min": -528.0,
            "eta_map_drive": rear_drive_map,  # 驱动效率
            "eta_map_brake": rear_brake_map,  # 制动效率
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
    'cp_cool': 3600.0,  # 冷却液比热容 J/(kg·K) 50%乙二醇-水
    'cp_front': 3600,   # 前轴冷却液比热容
    'cp_rear':  3600,   # 后轴冷却液比热容

    # 供占位子函数用到的几个参数
    'Tamb': 30.0,             # 冷却系统的“参考温度”
    'cool_in_alpha': 0.15,    # 冷却回落系数
    'mdot_default': 0.2,      # 默认质量流量（kg/s）

    # AGS→ΔCd 插值表及限幅配置 ===
    # 说明：下面表 y 是 ΔCd（增量），单位为绝对Cd增量（示例值）。如果你的表给的是“绝对Cd”，把 is_delta 改为 False。
    'ags_table': {
        'x': [0, 6, 12, 18, 24, 36, 48, 60, 78, 90],                 # 开度刻度
        'y': [0, 0.001, 0.002, 0.004, 0.006, 0.009, 0.012, 0.017, 0.018, 0.018],  # 对应ΔCd
        'is_delta': True
        # 'is_delta': False
    },
    'cd_min': 0.05,
    'cd_max': 0.9,
}

# ========= 选择并加载工况（CSV） =========
# 放在：E:\xiaomi\Dynamic\Cycle\CCBC.csv / CHTCB.csv / CHTCC.csv / CWTVC.csv
cycle_name = "CWTVC"   # ← 改这里就能切换工况：CCBC / CHTCB / CHTCC / CWTVC
dt = float(params.get('dt', 1.0))
v_series, sim_time = load_drive_cycle_from_csv(
    cycle_name=cycle_name,
    base_dir=r'D:\DL_Dynamic\Cycle',
    unit='kmh'          # 关键：CSV 速度单位是 km/h
)
print(f"[cycle] loaded: peak={v_series.max():.2f} m/s  (~{v_series.max()*3.6:.1f} km/h)")
print(f"[cycle] {cycle_name}: steps={sim_time}, dt={dt}s, duration={sim_time*dt:.1f}s")

# 统一的目标速度获取函数（从 v_series 取）
def drive_cycle_target_speed(k: int, params: dict) -> float:
    k = min(int(k), len(v_series)-1)
    return float(v_series[k])

# ========= 初始化状态表 =========
pt_df = pd.DataFrame([{
    'VehSpeed'   : 0.0,         # 初速
    'P_elec_tot' : float('nan'),
    'Tin_cool_front': 30.0,
    'Tin_cool_rear' : 30.0,
    'Ubat'       : 800.0,
    'v_tgt'      : 0.0,
    'mdot_front' : 0.2,
    'mdot_rear'  : 0.2,
}])

# ========= 主循环：每步由 main 调度“子函数→powertrain_step” =========
for k in range(1, sim_time + 1):
    last = pt_df.iloc[-1]                         # 取上一时刻的行
    # 1) 目标车速由工况生成器给出
    v_tgt = float(v_series[k if k < len(v_series) else -1])
    # 2) 电池端电压由“电池子函数”给
    Ubat = calc_battery_voltage(k, last, params)
    # 3) 冷却入口温度由“热管理子函数”给
    Tin_front = calc_coolant_inlet(k, last, params, key_out='Tout_cool_front', key_in='Tin_cool_front')
    Tin_rear  = calc_coolant_inlet(k, last, params, key_out='Tout_cool_rear',  key_in='Tin_cool_rear')
    # 4) 计算本步 AGS 开度，由AGS开度函数提供
    ags = calc_ags_open(k, last, params)
    # 5) 计算本步前后轴的冷却液质量流量
    mdot_front = calc_modt(k, last, params)
    mdot_rear  = calc_modt(k, last, params)
    # 6) 调一次动力总成单步
    pt_df = powertrain_step(
        pt_df, params=params,Ubat=Ubat, v_tgt=v_tgt,
        Tin_front=Tin_front, Tin_rear=Tin_rear,
        ags_open=ags,
        mdot_front=mdot_front, mdot_rear=mdot_rear
    )

# ========= 打印（全过程）=========
pt_df = pt_df.copy()
pt_df['t'] = np.arange(len(pt_df)) * dt

base_cols = [c for c in ['t','Ubat','P_elec_tot','VehSpeed','v_tgt','Tout_cool_front','Tout_cool_rear',
                    'Tin_cool_front','Tin_cool_rear','mdot_front','mdot_rear','Cd_eff','ags_open','wmot','nmot']
        if c in pt_df.columns]
tmot_cols = [c for c in pt_df.columns if c.endswith('_Tmot')]
wmot_cols = [c for c in pt_df.columns if c.endswith('_wmot')]
nmot_cols = [c for c in pt_df.columns if c.endswith('_nmot')]
cols = base_cols + tmot_cols + wmot_cols + nmot_cols
pd.set_option('display.max_rows', None)

print("\n== full timeline (key cols + motors T/w/n) ==")
print(pt_df[cols].to_string(index=False))

# ========= 数据可视化处理 =========
# 仿真跑完后已有 pt_df
# 画数据图
import visualize_pt
importlib.reload(visualize_pt)
from visualize_pt import visualize_all
visualize_all(pt_df, outdir="figs", show=False)

# 画MAP图及工况点分布图
from visualize_pt import plot_eta_maps_4up, plot_eta_map_one
# 一键四图
plot_eta_maps_4up(pt_df, params, outdir="figs", show=True)
# 或者分别调用：
# plot_eta_map_one(pt_df, params, motor_index=0, mode='drive', outdir='figs', show=True)  # 前-驱
# plot_eta_map_one(pt_df, params, motor_index=0, mode='brake', outdir='figs', show=True)  # 前-制
# plot_eta_map_one(pt_df, params, motor_index=1, mode='drive', outdir='figs', show=True)  # 后-驱
# plot_eta_map_one(pt_df, params, motor_index=1, mode='brake', outdir='figs', show=True)  # 后-制
