import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from stable_baselines3 import TD3
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
from train_high import make_env
import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"




def run_one_episode_and_log(model, env, init_opt=None, max_steps=5000):
    if init_opt is not None:
        # env_method 返回: [ (obs, info) ]  （n_env=1）
        out = env.env_method("reset", seed=None, options=init_opt)[0]
        obs0, info0 = out  # 关键：拆包
        # VecNormalize 期望 (n_env, obs_dim)
        obs = env.normalize_obs(obs0).reshape((1, -1)).astype(np.float32)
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
        #ep_ret += float(reward)

        # 时间（如果 info 里有 t_s 用它；否则用 k 代替）
        t_s = float(info0.get("t_s", k))
        t_log.append(t_s)

        mode_log.append(int(info0.get("mode", 0)))

        # 车速
        v_ref_log.append(float(info0.get("v_ref_kmh", np.nan)))
        v_act_log.append(float(info0.get("v_kmh", np.nan)))

        # 扭矩
        Tmf_log.append(float(info0.get("T_mf_Nm", np.nan)))
        Tmr_log.append(float(info0.get("T_mr_Nm", np.nan)))
        af = float(info0.get("alpha_f", np.nan))
        alpha_f_log.append(af)



        # 电机电功率
        Pmot_f_log.append(float(info0.get("Pelec_f_W", np.nan)))
        Pmot_r_log.append(float(info0.get("Pelec_r_W", np.nan)))

        # 热泵/ptc 功率（电功率）

        Php_elec_log.append(float(info0.get("P_hp_elec_W", np.nan)))
        Pptc_elec_log.append(float(info0.get("P_ptc_elec_W", np.nan)))

        Php_log.append(float(info0.get("Q_hp", np.nan)))
        Pptc_log.append(float(info0.get("P_ptc", np.nan)))

        # 总功率
        Pelec_total_log.append(float(info0.get("Pelec_total_W", np.nan)))

        # 电池 SOC、电流电压
        SOC_log.append(float(info0.get("SOC", np.nan)))
        Ibatt_log.append(float(info0.get("I_batt_A", np.nan)))
        Vbatt_log.append(float(info0.get("V_batt_V", np.nan)))

        # 电池温度/出入口
        Tin_batt_log.append(float(info0.get("Tin_batt", np.nan)))
        Tout_batt_log.append(float(info0.get("Tout_batt", np.nan)))
        Tb_log.append(float(info0.get("Tb_degC", np.nan)))

        # 前电机热
        Tin_f_log.append(float(info0.get("Tin_f_degC", np.nan)))
        Tout_f_log.append(float(info0.get("Tout_f_degC", np.nan)))
        Tm_f_log.append(float(info0.get("Tm_f_degC", np.nan)))

        # 后电机热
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


def plot_logs(logs, path1, path2):
    t_log = logs["t_log"]

    # ============ Figure 1 ============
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


    # 合并图例（左轴两条 + 右轴一条）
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
    fig1.savefig(path1, dpi=300, bbox_inches="tight")  # 保存

    # ============ Figure 2 ============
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

    # 右轴：mode（1~4）
    b5 = bx[4]

    l1 = b5.step(t_log, logs["mode_log"], where="post", color="red", linewidth=1.5, label="Mode")  # 阶梯更像“状态”
    b5.set_ylabel("Mode")
    b5.set_yticks([1, 2, 3, 4])
    b5.set_ylim(0.8, 4.2)
    lines = l1
    labels = [ln.get_label() for ln in lines]
    b5.legend(lines, labels, loc="best")

    fig2.tight_layout()
    fig2.savefig(path2, dpi=300, bbox_inches="tight")  # 保存
    #plt.show()



def save_logs_to_excel(logs, filename="episode_logs.xlsx"):
    # 1) 把所有“等长序列”放进 DataFrame
    seq_keys = [k for k, v in logs.items()
                if isinstance(v, np.ndarray) and v.ndim == 1]

    df = pd.DataFrame({k: logs[k] for k in seq_keys})

    # 2) 写 Excel：一个 sheet 存时序数据，一个 sheet 存汇总信息
    with pd.ExcelWriter(filename, engine="openpyxl") as writer:
        df.to_excel(writer, sheet_name="timeseries", index=False)

        summary = pd.DataFrame({
            "ep_ret": [logs.get("ep_ret", np.nan)],
            "steps": [len(df)],
        })
        summary.to_excel(writer, sheet_name="summary", index=False)

    print(f"Saved to: {filename}")

if __name__ == "__main__":
    env = DummyVecEnv([lambda: make_env(dt=1.0,Tamb_degC=45.0)]) #, 
    env = VecNormalize.load("runs_td3/vecnormalize_xm3_5_3.pkl", env)
    env.training = False
    env.norm_reward = False
    model = TD3.load("runs_td3/td3_final_xm3_5_3", env=env)
    #model = TD3.load("runs_td3/best_model/best_model", env=env)
    init_opt = dict(
        Tb0_degC=45.0, Tc_b0_degC=45.0,
        Tm0_degC=45.0, Tc_m0_degC=45.0,
        Thp0_degC=45.0,
        SOC0=0.70,
    )

    logs = run_one_episode_and_log(model, env, init_opt=init_opt, max_steps=5000)
    plot_logs(logs, "xm3_5_3_results1.png", "xm3_5_3_results2.png")
    save_logs_to_excel(logs, "test_xm3_5_3.xlsx")
    
