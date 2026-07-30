import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
from env2 import ThermoDriveEnv
from thermalvehicle import load_speed_profile_time_v, SpeedProfile, load_eff_map_csv_A1_empty_Acol_torque_Brow_speed, \
    MotorMapSet, load_cop_map_excel_A1_empty_Tamb_col_Qrow, DiscreteDualMotorLongitudinalModel, BatteryPackModel, \
    MotorCoolantTwoStateThermal, HeatPumpPTC2L
import os
from rule_based import LowTempExpertFullAligned, HighTempExpertFullAligned
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"


def make_env(
    speed_csv="CLTC_WLTC.csv",
    #cop_xlsx="COP.xlsx",
    #cop_xlsx="COP_expert_heating.xlsx",
    cop_xlsx="COP_agent_cooling.xlsx",
    dt=1.0,
    
    f_drive_csv="Fmotor_Drveff.csv",
    f_brake_csv="Fmotor_Brkeff.csv",
    r_drive_csv="Rmotor_Drveff.csv",
    r_brake_csv="Rmotor_Brkeff.csv",

    Tamb_degC = None
    ):#Tamb_degC=-10.0,

    # 1) profile
    t_prof, v_prof = load_speed_profile_time_v(speed_csv, t_col=0, v_col=1, has_header=True)
    profile = SpeedProfile(t_prof, v_prof)
    # 2) motor maps
    front_drive = load_eff_map_csv_A1_empty_Acol_torque_Brow_speed(f_drive_csv, fill_eta=0.7)
    front_brake = load_eff_map_csv_A1_empty_Acol_torque_Brow_speed(f_brake_csv, fill_eta=0.7)
    rear_drive = load_eff_map_csv_A1_empty_Acol_torque_Brow_speed(r_drive_csv, fill_eta=0.7)
    rear_brake = load_eff_map_csv_A1_empty_Acol_torque_Brow_speed(r_brake_csv, fill_eta=0.7)
    front_maps = MotorMapSet(front_drive, front_brake)
    rear_maps = MotorMapSet(rear_drive, rear_brake)
    # 3) dynamics
    dyn = DiscreteDualMotorLongitudinalModel(
        dt=dt,
        m=2483.0,
        Rw=0.31,
        Crr=0.012,
        rho=1.225,
        A=2.2,
        Cd=0.29,
        theta=0.0,
        delta=0.05,
        i_f=9.9,
        i_r=11.0,
        front_maps=front_maps,
        rear_maps=rear_maps,
        v0_kmh=profile.v_ref(0.0),
    )


    # 4) thermal
    batt = BatteryPackModel(dt=dt) #, Tamb_degC=Tamb_degC
    th_f = MotorCoolantTwoStateThermal(dt=dt)
    th_r = MotorCoolantTwoStateThermal(dt=dt)

    # 5) hp+ptc + cop map
    hpptc = HeatPumpPTC2L(dt=dt)
    _, _, _, cop_itp = load_cop_map_excel_A1_empty_Tamb_col_Qrow(cop_xlsx, sheet_name=0, fill_cop=1.0)

    # 6) env

    env = ThermoDriveEnv(
        profile=profile,
        dyn=dyn,
        batt=batt,
        th_f=th_f,
        th_r=th_r,
        hpptc=hpptc,
        cop_itp=cop_itp,
        dt=dt,
        
        Tbatt_tar=5.0,  # 电池目标温度
        Tm_tar=0.0,  # 电机目标温度
        # reward weights
        wE=0.02,  # 能耗权重（对kW）
        wsw=0.6,  # mode切换惩罚
        Tamb_degC = Tamb_degC
    ) #Tamb_degC=Tamb_degC,
    return env

def plot_logs(logs, path1, path2):
    t_log = logs["t_log"]

    fig1, ax = plt.subplots(6, 1, figsize=(10, 9), sharex=True)

    ax[0].plot(t_log, logs["v_ref_log"], label="v_ref (km/h)", linewidth=2)
    ax[0].plot(t_log, logs["v_act_log"], label="v_actual (km/h)", linewidth=2)
    ax[0].set_ylabel("Speed (km/h)")
    ax[0].grid(True)
    ax[0].legend()

    ax[1].plot(t_log, logs["Tmf_log"], label="Front motor torque (Nm)")
    ax[1].plot(t_log, logs["Tmr_log"], label="Rear motor torque (Nm)")
    ax[1].set_ylabel("Torque (Nm)")
    ax[1].grid(True)
    ax[1].legend()

    ax[2].plot(t_log, logs["Pmot_f_log"], label="Front motor elec power (W)")
    ax[2].plot(t_log, logs["Pmot_r_log"], label="Rear motor elec power (W)")
    ax[2].set_ylabel("Motor P_elec (W)")
    ax[2].grid(True)
    ax[2].legend()

    ax4 = ax[3]
    l1 = ax4.plot(t_log, logs["Php_log"], color="tab:blue", label="Heat pump Power (W)")
    l2 = ax4.plot(t_log, logs["Pptc_log"], color="tab:red", label="PTC P_elec (W)")
    ax4.set_ylabel("HP & PTC Power (W)")
    ax4.grid(True)
    lines = l1 + l2
    labels = [ln.get_label() for ln in lines]
    ax4.legend(lines, labels, loc="best")

    lines = l1 + l2
    labels = [ln.get_label() for ln in lines]
    ax4.legend(lines, labels, loc="best")

    ax[4].plot(t_log, logs["SOC_log"], label="Battery SOC", linewidth=2)
    ax[4].set_xlabel("Time (s)")
    ax[4].set_ylabel("SOC")
    ax[4].grid(True)
    ax[4].legend()

    ax[5].plot(t_log, logs["alpha_f_log"], label="alpha_f (front share)", linewidth=2)
    ax[5].set_ylabel("Torque split")
    ax[5].set_ylim(-0.05, 1.05)
    ax[5].grid(True)
    ax[5].legend()

    fig1.tight_layout()
    fig1.savefig(path1, dpi=300, bbox_inches="tight")

    fig2, bx = plt.subplots(5, 1, figsize=(10, 9), sharex=True)

    b1 = bx[0]
    b1r = b1.twinx()
    l1 = b1.plot(t_log, logs["Ibatt_log"], color="tab:blue", label="I_batt (A)")
    l2 = b1r.plot(t_log, logs["Vbatt_log"], color="tab:red", label="V_batt (V)")
    b1.set_ylabel("I_batt (A)")
    b1r.set_ylabel("V_batt (V)")
    b1.grid(True)
    lines = l1 + l2
    labels = [ln.get_label() for ln in lines]
    b1.legend(lines, labels, loc="best")

    b2 = bx[1]
    l1 = b2.plot(t_log, logs["Tin_batt_log"], label="Batt Tin (degC)")
    l2 = b2.plot(t_log, logs["Tout_batt_log"], label="Batt Tout (degC)")
    l3 = b2.plot(t_log, logs["Tb_log"], color="tab:red", label="Batt Tb (degC)")
    b2.set_ylabel("Battery T (degC)")
    b2.grid(True)
    lines = l1 + l2 + l3
    labels = [ln.get_label() for ln in lines]
    b2.legend(lines, labels, loc="best")

    b3 = bx[2]
    l1 = b3.plot(t_log, logs["Tin_f_log"], label="Front motor Tin (degC)")
    l2 = b3.plot(t_log, logs["Tout_f_log"], label="Front motor Tout (degC)")
    l3 = b3.plot(t_log, logs["Tm_f_log"], color="tab:red", label="Front motor Tm (degC)")
    b3.set_ylabel("Front motor T (degC)")
    b3.grid(True)
    lines = l1 + l2 + l3
    labels = [ln.get_label() for ln in lines]
    b3.legend(lines, labels, loc="best")

    b4 = bx[3]
    l1 = b4.plot(t_log, logs["Tin_r_log"], label="Rear motor Tin (degC)")
    l2 = b4.plot(t_log, logs["Tout_r_log"], label="Rear motor Tout (degC)")
    l3 = b4.plot(t_log, logs["Tm_r_log"], color="tab:red", label="Rear motor Tm (degC)")
    b4.set_xlabel("Time (s)")
    b4.set_ylabel("Rear motor T (degC)")
    b4.grid(True)
    lines = l1 + l2 + l3
    labels = [ln.get_label() for ln in lines]
    b4.legend(lines, labels, loc="best")

    b5 = bx[4]
    l1 = b5.step(t_log, logs["mode_log"], where="post", color="red", linewidth=1.5, label="Mode")
    b5.set_ylabel("Mode")
    b5.set_yticks([1, 2, 3, 4])
    b5.set_ylim(0.8, 4.2)
    lines = l1
    labels = [ln.get_label() for ln in lines]
    b5.legend(lines, labels, loc="best")

    fig2.tight_layout()
    fig2.savefig(path2, dpi=300, bbox_inches="tight")

def save_logs_to_excel(logs, filename="episode_logs.xlsx"):
    seq_keys = [k for k, v in logs.items()
                if isinstance(v, np.ndarray) and v.ndim == 1]

    df = pd.DataFrame({k: logs[k] for k in seq_keys})

    with pd.ExcelWriter(filename, engine="openpyxl") as writer:
        df.to_excel(writer, sheet_name="timeseries", index=False)
        summary = pd.DataFrame({
            "ep_ret": [logs.get("ep_ret", np.nan)],
            "steps": [len(df)],
        })
        summary.to_excel(writer, sheet_name="summary", index=False)

    print(f"Saved to: {filename}")

def run_one_episode_and_log(model, env, init_opt=None, max_steps=5000):
    if init_opt is not None:
        out = env.env_method("reset", seed=None, options=init_opt)[0]
        if isinstance(out, tuple) and len(out) == 2:
            obs0, info0 = out
        else:
            obs0, info0 = out, {}

        # 没有 VecNormalize 就不要 normalize
        if hasattr(env, "normalize_obs"):
            obs = env.normalize_obs(obs0).reshape((1, -1)).astype(np.float32)
        else:
            obs = np.asarray(obs0, dtype=np.float32).reshape((1, -1))
    else:
        obs = env.reset()

    ep_ret = 0.0

    # --- logs ---
    t_log = []
    v_ref_log = []
    v_act_log = []

    Tmf_log = []
    Tmr_log = []
    alpha_f_log = []

    Pmot_f_log = []
    Pmot_r_log = []

    Php_log = []
    Pptc_log = []
    Php_elec_log = []
    Pptc_elec_log = []
    Pelec_total_log = []

    SOC_log = []
    Ibatt_log = []
    Vbatt_log = []

    Tin_batt_log = []
    Tout_batt_log = []
    Tb_log = []

    Tin_f_log = []
    Tout_f_log = []
    Tm_f_log = []

    Tin_r_log = []
    Tout_r_log = []
    Tm_r_log = []

    mode_log = []
    mdot_log = []
    amb_log = []

    for k in range(max_steps):
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, done, info = env.step(action)

        info0 = info[0]  # DummyVecEnv: list[dict]

        reward_scalar = reward.item()
        ep_ret += reward_scalar

        t_s = float(info0.get("t_s", k))
        t_log.append(t_s)

        mode_log.append(int(info0.get("mode", 0)))

        v_ref_log.append(float(info0.get("v_ref_kmh", np.nan)))
        v_act_log.append(float(info0.get("v_kmh", np.nan)))

        Tmf_log.append(float(info0.get("T_mf_Nm", np.nan)))
        Tmr_log.append(float(info0.get("T_mr_Nm", np.nan)))
        af = float(info0.get("alpha_f", np.nan))
        alpha_f_log.append(af)

        Pmot_f_log.append(float(info0.get("Pelec_f_W", np.nan)))
        Pmot_r_log.append(float(info0.get("Pelec_r_W", np.nan)))

        Php_elec_log.append(float(info0.get("P_hp_elec_W", np.nan)))
        Pptc_elec_log.append(float(info0.get("P_ptc_elec_W", np.nan)))

        Php_log.append(float(info0.get("Q_hp", np.nan)))
        Pptc_log.append(float(info0.get("P_ptc", np.nan)))

        Pelec_total_log.append(float(info0.get("Pelec_total_W", np.nan)))

        SOC_log.append(float(info0.get("SOC", np.nan)))
        Ibatt_log.append(float(info0.get("I_batt_A", np.nan)))
        Vbatt_log.append(float(info0.get("V_batt_V", np.nan)))

        Tin_batt_log.append(float(info0.get("Tin_batt", np.nan)))
        Tout_batt_log.append(float(info0.get("Tout_batt", np.nan)))
        Tb_log.append(float(info0.get("Tb_degC", np.nan)))

        Tin_f_log.append(float(info0.get("Tin_f_degC", np.nan)))
        Tout_f_log.append(float(info0.get("Tout_f_degC", np.nan)))
        Tm_f_log.append(float(info0.get("Tm_f_degC", np.nan)))

        Tin_r_log.append(float(info0.get("Tin_r_degC", np.nan)))
        Tout_r_log.append(float(info0.get("Tout_r_degC", np.nan)))
        Tm_r_log.append(float(info0.get("Tm_r_degC", np.nan)))
        mdot_log.append(float(info0.get("mdot", np.nan)))
        amb_log.append(float(info0.get("ambient", np.nan)))

        if (k % 50) == 0:
            print(k, "reward", reward_scalar, "Ptot", info0.get("Pelec_total_W"), "mode", info0.get("mode"))

        if bool(done):
            print("episode done, return:", ep_ret, "steps:", k + 1)
            break

    logs = {
        "t_log": np.array(t_log),
        "v_ref_log": np.array(v_ref_log),
        "v_act_log": np.array(v_act_log),
        "mode_log": np.array(mode_log),
        "Tmf_log": np.array(Tmf_log),
        "Tmr_log": np.array(Tmr_log),
        "alpha_f_log": np.array(alpha_f_log),
        "Pmot_f_log": np.array(Pmot_f_log),
        "Pmot_r_log": np.array(Pmot_r_log),
        "Php_log": np.array(Php_log),
        "Php_elec_log": np.array(Php_elec_log),
        "Pptc_log": np.array(Pptc_log),
        "Pptc_elec_log": np.array(Pptc_elec_log),
        "Pelec_total_log": np.array(Pelec_total_log),
        "SOC_log": np.array(SOC_log),
        "Ibatt_log": np.array(Ibatt_log),
        "Vbatt_log": np.array(Vbatt_log),
        "Tin_batt_log": np.array(Tin_batt_log),
        "Tout_batt_log": np.array(Tout_batt_log),
        "Tb_log": np.array(Tb_log),
        "Tin_f_log": np.array(Tin_f_log),
        "Tout_f_log": np.array(Tout_f_log),
        "Tm_f_log": np.array(Tm_f_log),
        "Tin_r_log": np.array(Tin_r_log),
        "Tout_r_log": np.array(Tout_r_log),
        "Tm_r_log": np.array(Tm_r_log),
        "mdot_log": np.array(mdot_log),
        "amb_log": np.array(amb_log),
        "ep_ret": ep_ret,
    }
    return logs

if __name__ == "__main__":
    # 直接新建环境，不加载旧 VecNormalize（因为旧的是15维，现已19维）
    env = DummyVecEnv([lambda: make_env(dt=1.0,Tamb_degC=45.0)])

    # 低温专家策略
    #expert = LowTempExpertFullAligned(action_space=env.action_space)

    # 高温专家策略
    expert = HighTempExpertFullAligned(action_space=env.action_space)

    init_opt = dict(
        Tb0_degC=45.0, Tc_b0_degC=45.0,
        Tm0_degC=45.0, Tc_m0_degC=45.0,
        Thp0_degC=45.0,
        SOC0=0.70,
    )

    logs = run_one_episode_and_log(expert, env, init_opt=init_opt, max_steps=5000)
    plot_logs(logs, "expert_high_results1.png", "expert_high_results2.png")
    save_logs_to_excel(logs, "expert_test_high.xlsx")