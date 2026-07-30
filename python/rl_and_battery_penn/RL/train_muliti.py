import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import time
import numpy as np
import pandas as pd
import torch.multiprocessing as mp
import torch

import gymnasium as gym
from gymnasium import spaces

from stable_baselines3 import TD3
from stable_baselines3.common.noise import NormalActionNoise, VectorizedActionNoise
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecNormalize, sync_envs_normalization
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.buffers import ReplayBuffer
from stable_baselines3.common.logger import configure

# ====== 你已有的 env 构造依赖 ======
from env import ThermoDriveEnv
from thermalvehicle import (
    load_speed_profile_time_v, SpeedProfile,
    load_eff_map_csv_A1_empty_Acol_torque_Brow_speed, MotorMapSet,
    load_cop_map_excel_A1_empty_Tamb_col_Qrow,
    DiscreteDualMotorLongitudinalModel, BatteryPackModel,
    MotorCoolantTwoStateThermal, HeatPumpPTC2L
)

# -----------------------------
# 1) 复用你现有的 make_env / make_env_fn
# -----------------------------
def make_env(
    speed_csv="CLTC_WLTC.csv",
    cop_xlsx="COP.xlsx",
    dt=1.0,
    f_drive_csv="Fmotor_Drveff.csv",
    f_brake_csv="Fmotor_Brkeff.csv",
    r_drive_csv="Rmotor_Drveff.csv",
    r_brake_csv="Rmotor_Brkeff.csv",
    ):
    t_prof, v_prof = load_speed_profile_time_v(speed_csv, t_col=0, v_col=1, has_header=True)
    profile = SpeedProfile(t_prof, v_prof)

    front_drive = load_eff_map_csv_A1_empty_Acol_torque_Brow_speed(f_drive_csv, fill_eta=0.2)
    front_brake = load_eff_map_csv_A1_empty_Acol_torque_Brow_speed(f_brake_csv, fill_eta=0.2)
    rear_drive  = load_eff_map_csv_A1_empty_Acol_torque_Brow_speed(r_drive_csv, fill_eta=0.2)
    rear_brake  = load_eff_map_csv_A1_empty_Acol_torque_Brow_speed(r_brake_csv, fill_eta=0.2)
    front_maps = MotorMapSet(front_drive, front_brake)
    rear_maps  = MotorMapSet(rear_drive, rear_brake)

    dyn = DiscreteDualMotorLongitudinalModel(
        dt=dt, m=1800.0, Rw=0.31, Crr=0.012, rho=1.225, A=2.2, Cd=0.29,
        theta=0.0, delta=0.05, i_f=9.9, i_r=11.0,
        front_maps=front_maps, rear_maps=rear_maps,
        v0_kmh=profile.v_ref(0.0),
    )

    batt = BatteryPackModel(dt=dt)
    th_f = MotorCoolantTwoStateThermal(dt=dt)
    th_r = MotorCoolantTwoStateThermal(dt=dt)

    hpptc = HeatPumpPTC2L(dt=dt)
    _, _, _, cop_itp = load_cop_map_excel_A1_empty_Tamb_col_Qrow(cop_xlsx, sheet_name=0, fill_cop=1.0)

    env = ThermoDriveEnv(
        profile=profile, dyn=dyn, batt=batt, th_f=th_f, th_r=th_r, hpptc=hpptc, cop_itp=cop_itp,
        dt=dt, 
        Tbatt_tar=5.0, Tm_tar=0.0,
        wE=0, wsw=0.5,
    )
    return env


def make_env_fn(rank: int, seed: int = 0,  dt: float = 1.0):
    def _init():
        env = make_env(dt=dt)
        env = Monitor(env)
        env.reset(seed=seed + rank)
        env.action_space.seed(seed + rank)
        return env
    return _init


# -----------------------------
# 2) SpaceOnlyEnv：给 TD3 构造网络用
# -----------------------------
class SpaceOnlyEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, observation_space: spaces.Space, action_space: spaces.Space):
        super().__init__()
        self.observation_space = observation_space
        self.action_space = action_space

    def reset(self, seed=None, options=None):
        raise RuntimeError("SpaceOnlyEnv is for model init only.")

    def step(self, action):
        raise RuntimeError("SpaceOnlyEnv is for model init only.")


# -----------------------------
# 3) 噪声退火：loop 内版本
# -----------------------------
def set_action_noise_sigma(action_noise_obj, sigma: float):
    """兼容 NormalActionNoise / VectorizedActionNoise"""
    if action_noise_obj is None:
        return
    if isinstance(action_noise_obj, VectorizedActionNoise):
        for n in action_noise_obj.noises:
            if hasattr(n, "_sigma"):
                n._sigma = np.ones_like(n._sigma) * sigma
            elif hasattr(n, "sigma"):
                n.sigma = np.ones_like(n.sigma) * sigma
    else:
        n = action_noise_obj
        if hasattr(n, "_sigma"):
            n._sigma = np.ones_like(n._sigma) * sigma
        elif hasattr(n, "sigma"):
            n.sigma = np.ones_like(n.sigma) * sigma


def linear_anneal(t, t_end, s0, s1):
    frac = min(max(t / max(1, t_end), 0.0), 1.0)
    return s0 + frac * (s1 - s0)


# -----------------------------
# 4) 多智能体动作拼装（含热 ZOH）
# -----------------------------
class ActionAssembler:
    """
    a_full = [P_ptc, Q_hp, mode, mdot, alpha_f]
    Heat: 4-d => [P_ptc, Q_hp, mode, mdot]
    Drive:1-d => [alpha_f]

    heat 更新周期 = heat_period_steps (默认 60)
    """
    def __init__(self, n_envs: int, heat_period_steps: int = 60):
        self.n_envs = n_envs
        self.heat_period_steps = int(heat_period_steps)
        self.heat_hold = np.zeros((n_envs, 4), dtype=np.float32)
        self.counter = np.zeros(n_envs, dtype=np.int64)

    def reset_envs(self, env_indices):
        self.heat_hold[env_indices, :] = 0.0
        self.counter[env_indices] = 0

    def maybe_update_heat(self, heat_actions: np.ndarray, env_mask_update: np.ndarray):
        """
        env_mask_update: bool array shape (n_envs,) 表示这些 env 在当前步需要刷新热动作
        """
        if env_mask_update.any():
            self.heat_hold[env_mask_update] = heat_actions[env_mask_update]
            self.counter[env_mask_update] = 0

    def step_counters(self):
        self.counter += 1

    def need_update_mask(self):
        return self.counter % self.heat_period_steps == 0

    def assemble(self, drive_actions: np.ndarray):
        """
        drive_actions shape (n_envs,1)
        return full_actions shape (n_envs,5)
        """
        return np.concatenate([self.heat_hold, drive_actions], axis=1)


# -----------------------------
# 5) 评估函数（替代 EvalCallback）
# -----------------------------
@torch.no_grad()  # 如果你没 import torch 也没关系，可删；这里保持简洁不强依赖
def evaluate_multiagent(eval_env, heat_model, drive_model, assembler, n_episodes=1200, deterministic=True):
    """
    eval_env: VecNormalize(DummyVecEnv) 且 training=False
    注意：评估时 heat 也要按 60s 更新（使用同样 assembler 逻辑）
    """
    n_envs = eval_env.num_envs
    assert n_envs == 1, "建议评估用单环境 DummyVecEnv，便于可控统计。"

    ep_returns = []
    ep_lengths = []

    for _ in range(n_episodes):
        obs = eval_env.reset()
        done = np.array([False])
        assembler.reset_envs([0])

        ep_ret = 0.0
        ep_len = 0

        while not done[0]:
            # heat: 每 60s 更新一次
            mask = assembler.need_update_mask()
            if mask[0]:
                aH, _ = heat_model.predict(obs, deterministic=deterministic)
                assembler.maybe_update_heat(aH, mask)

            aD, _ = drive_model.predict(obs, deterministic=deterministic)
            a_full = assembler.assemble(aD)

            obs, reward, done, infos = eval_env.step(a_full)
            assembler.step_counters()

            ep_ret += float(reward[0])
            ep_len += 1

        ep_returns.append(ep_ret)
        ep_lengths.append(ep_len)

    return float(np.mean(ep_returns)), float(np.mean(ep_lengths))


# -----------------------------
# 6) 主训练：双 TD3 + 自定义 loop
# -----------------------------
def main():
    # Windows 多进程建议
    mp.set_start_method("spawn", force=True)

    # ----- 输出目录 -----
    run_dir = "runs_td3_ma"
    tb_root = os.path.join(run_dir, "tb_runs")
    ckpt_dir = os.path.join(run_dir, "checkpoints")
    best_dir = os.path.join(run_dir, "best_model")
    metrics_dir = os.path.join(run_dir, "metrics")
    os.makedirs(tb_root, exist_ok=True)
    os.makedirs(ckpt_dir, exist_ok=True)
    os.makedirs(best_dir, exist_ok=True)
    os.makedirs(metrics_dir, exist_ok=True)

    tb_name = time.strftime("TD3_MA_%Y%m%d_%H%M%S")

    # ----- VecEnv（训练） -----
    n_envs = 100
    base_seed = 40
    train_env = SubprocVecEnv([make_env_fn(i, seed=base_seed, dt=1.0) for i in range(n_envs)])
    train_env = VecNormalize(
        train_env,
        norm_obs=True,
        norm_reward=True,
        clip_obs=10.0,
        clip_reward=10.0,
    )

    # ----- VecEnv（评估，单环境） -----
    eval_env = DummyVecEnv([make_env_fn(0, seed=base_seed, dt=1.0)])
    eval_env = VecNormalize(eval_env, norm_obs=True, norm_reward=False, clip_obs=10.0)
    eval_env.training = False
    eval_env.norm_reward = False

    # ----- 动作空间拆分 -----
    obs_space = train_env.observation_space

    act_heat = spaces.Box(low=-1.0, high=1.0, shape=(4,), dtype=np.float32)
    act_drive = spaces.Box(low=-1.0, high=1.0, shape=(1,), dtype=np.float32)

    heat_init_env = SpaceOnlyEnv(obs_space, act_heat)
    drive_init_env = SpaceOnlyEnv(obs_space, act_drive)

    # ----- 网络结构（沿用你原来的） -----
    policy_kwargs = dict(net_arch=dict(pi=[512, 512, 256], qf=[512, 512, 256]))

    # ----- 噪声（按 n_envs 做 vectorize） -----
    heat_noise = NormalActionNoise(mean=np.zeros(4), sigma=0.15 * np.ones(4))
    drive_noise = NormalActionNoise(mean=np.zeros(1), sigma=0.10 * np.ones(1))

    heat_noise = VectorizedActionNoise(heat_noise, n_envs=n_envs)
    drive_noise = VectorizedActionNoise(drive_noise, n_envs=n_envs)

    # ----- 两个 TD3（注意：env 用 init env，仅用于网络构造；实际 rollout 用 train_env） -----
    model_heat = TD3(
        policy="MlpPolicy",
        env=heat_init_env,
        policy_kwargs=policy_kwargs,
        action_noise=heat_noise,
        learning_rate=1e-4,
        buffer_size=500_000,
        learning_starts=200_000,
        batch_size=256,
        tau=0.005,
        gamma=0.99,
        train_freq=(1, "step"),     # 我们手动 train，这里不靠它
        gradient_steps=1,
        policy_delay=2,
        target_policy_noise=0.2,
        target_noise_clip=0.5,
        verbose=0,
        tensorboard_log=tb_root,
        device="cuda",
    )

    model_drive = TD3(
        policy="MlpPolicy",
        env=drive_init_env,
        policy_kwargs=policy_kwargs,
        action_noise=drive_noise,
        learning_rate=1e-4,
        buffer_size=500_000,
        learning_starts=200_000,
        batch_size=256,
        tau=0.005,
        gamma=0.99,
        train_freq=(1, "step"),
        gradient_steps=1,
        policy_delay=2,
        target_policy_noise=0.2,
        target_noise_clip=0.5,
        verbose=0,
        tensorboard_log=tb_root,
        device="cuda",
    )
    # ----- 建立经验池，因为要采用并行计算，所以如果不把n_envs并行环境数输入，最后经验入池的时候会出现维度错误 -----
    model_drive.replay_buffer = ReplayBuffer(
        buffer_size=model_drive.buffer_size,
        observation_space=obs_space,
        action_space=act_drive,
        device=model_drive.device,
        n_envs=n_envs,
        optimize_memory_usage=False,
        handle_timeout_termination=True,
    )

    # heat replay buffer
    model_heat.replay_buffer = ReplayBuffer(
        buffer_size=model_heat.buffer_size,
        observation_space=obs_space,
        action_space=act_heat,
        device=model_heat.device,
        n_envs=1,
        optimize_memory_usage=False,
        handle_timeout_termination=True,
    )
    # ----- 手动初始化 logger -----    
    # tensorboard 目录
    log_dir = os.path.join(tb_root, tb_name)
    new_logger = configure(log_dir, ["stdout", "tensorboard"])

    model_heat.set_logger(new_logger)
    model_drive.set_logger(new_logger)

    # ----- 多时间尺度拼装器 -----
    assembler = ActionAssembler(n_envs=n_envs, heat_period_steps=60)

    # ----- 训练超参（可按你文档调） -----
    total_timesteps = 2_000_000
    heat_train_every = 60            # 热：每 60 秒训练一次
    heat_grad_steps = 10             # 热：一次训练做更多 gradient_steps
    drive_train_every = 1            # 动力：每秒训练
    drive_grad_steps = 2

    # ----- 噪声退火（你原来 1.5M steps） -----
    anneal_total = 2_000_000
    noise_update_every = 3600
    heat_sigma_start, heat_sigma_end = 0.15, 0.0
    drive_sigma_start, drive_sigma_end = 0.10, 0.0

    # ----- checkpoint / eval 频率 -----
    save_freq = 50_000
    eval_freq = 20_000
    n_eval_episodes = 10

    best_score = -np.inf  # 以 eval mean return 为准（注意：eval_env 是 norm_reward=False）

    # ----- Raw episode return 统计（来自 info["raw_reward"]） -----
    raw_running = np.zeros(n_envs, dtype=np.float64)
    len_running = np.zeros(n_envs, dtype=np.int64)
    ep_raw_returns = []
    ep_lengths = []
    ep_end_steps = []

    # ====== rollout init ======
    obs = train_env.reset()
    assembler.reset_envs(np.arange(n_envs))

    last_noise_update = 0
    last_eval = 0
    last_save = 0

    t0 = time.time()

    for step in range(1, total_timesteps + 1):
        # 1) 热动作：按 env 各自计数决定是否刷新
        heat_update_mask = assembler.need_update_mask()
        if heat_update_mask.any():
            aH, _ = model_heat.predict(obs, deterministic=False)
            assembler.maybe_update_heat(aH, heat_update_mask)

        # 2) 动力动作：每秒更新
        aD, _ = model_drive.predict(obs, deterministic=False)  # shape (n_envs,1)

        # 3) 拼装 full action（n_envs,5）
        a_full = assembler.assemble(aD)

        # 4) 环境推进
        next_obs, reward, done, infos = train_env.step(a_full)
        assembler.step_counters()

        if done.any():
            done_idx = np.where(done)[0]
            for i in done_idx:
                info_i = infos[i] if (infos is not None and len(infos) > i) else None

                if info_i is not None and ("raw_ep_return" in info_i):
                    ep_raw_returns.append(float(info_i["raw_ep_return"]))
                    ep_lengths.append(int(info_i.get("raw_ep_len", 0)))
                    ep_end_steps.append(int(step))
                else:
                    # 兜底：如果没取到，就先记 NaN 或 0
                    ep_raw_returns.append(np.nan)
                    ep_lengths.append(np.nan)
                    ep_end_steps.append(int(step))

            assembler.reset_envs(done_idx)

        # 6) 写入 replay buffer
        # Drive buffer：每步整批写入（保持不变）
        model_drive.replay_buffer.add(obs, next_obs, aD, reward, done, infos)

        # Heat buffer：只在该 env 刷新 heat 的步写入
        if heat_update_mask.any():
            idx = np.where(heat_update_mask)[0]
            # 逐条写入（每步最多写 n_envs/60 条，开销很小）
            for i in idx:
                model_heat.replay_buffer.add(
                obs[i:i+1],
                next_obs[i:i+1],
                assembler.heat_hold[i:i+1],   # 或者用 aH[i:i+1]（更新步两者相同）
                reward[i:i+1],
                done[i:i+1],
                [infos[i]] if infos is not None else None,
            )

        # 7) 训练（按 schedule）
        #    Drive：每步或每 train_every
        if step > model_drive.learning_starts and (step % drive_train_every == 0):
            model_drive.train(batch_size=model_drive.batch_size, gradient_steps=drive_grad_steps)

        #    Heat：每 60s 训练一次（并补偿更多梯度步）
        if step > model_heat.learning_starts and (step % heat_train_every == 0):
            model_heat.train(batch_size=model_heat.batch_size, gradient_steps=heat_grad_steps)

        # 8) done 处理：VecEnv 会自动 reset，但你需要重置 ZOH 计数器 + raw_return 累计器
        if done.any():
            done_idx = np.where(done)[0]
            # 记录 episode 结束数据
            for i in done_idx:
                ep_raw_returns.append(float(raw_running[i]))
                ep_lengths.append(int(len_running[i]))
                ep_end_steps.append(int(step))
                raw_running[i] = 0.0
                len_running[i] = 0
            # 重置这些 env 的热 hold 与计数
            assembler.reset_envs(done_idx)

        # 9) 噪声退火（每 noise_update_every 步更新一次）
        if (step - last_noise_update) >= noise_update_every:
            last_noise_update = step
            hs = linear_anneal(step, anneal_total, heat_sigma_start, heat_sigma_end)
            ds = linear_anneal(step, anneal_total, drive_sigma_start, drive_sigma_end)
            set_action_noise_sigma(model_heat.action_noise, hs)
            set_action_noise_sigma(model_drive.action_noise, ds)

        # 10) 评估（替代 EvalCallbackSync）
        if (step - last_eval) >= eval_freq:
            last_eval = step
            # 同步 VecNormalize 统计量
            sync_envs_normalization(train_env, eval_env)

            # 评估时用单环境 assembler（n_envs=1）
            eval_assembler = ActionAssembler(n_envs=1, heat_period_steps=60)
            mean_ret, mean_len = evaluate_multiagent(
                eval_env, model_heat, model_drive, eval_assembler,
                n_episodes=n_eval_episodes, deterministic=True
            )

            # best 保存
            if mean_ret > best_score:
                best_score = mean_ret
                model_heat.save(os.path.join(best_dir, "heat_td3_best"))
                model_drive.save(os.path.join(best_dir, "drive_td3_best"))
                train_env.save(os.path.join(best_dir, "vecnormalize.pkl"))

            print(f"[Eval] step={step} mean_return={mean_ret:.4f} mean_len={mean_len:.1f} best={best_score:.4f}")

        # 11) checkpoint（替代 CheckpointCallback）
        if (step - last_save) >= save_freq:
            last_save = step
            model_heat.save(os.path.join(ckpt_dir, f"heat_td3_{step}"))
            model_drive.save(os.path.join(ckpt_dir, f"drive_td3_{step}"))
            # replay buffer 单独保存（如需）
            model_heat.save_replay_buffer(os.path.join(ckpt_dir, f"heat_rb_{step}.pkl"))
            model_drive.save_replay_buffer(os.path.join(ckpt_dir, f"drive_rb_{step}.pkl"))
            train_env.save(os.path.join(ckpt_dir, f"vecnormalize_{step}.pkl"))

            # raw episode return 落盘
            df = pd.DataFrame({
                "episode": np.arange(1, len(ep_raw_returns) + 1),
                "raw_return": ep_raw_returns,
                "ep_length": ep_lengths,
                "end_timesteps": ep_end_steps,
            })
            df.to_csv(os.path.join(metrics_dir, "raw_episode_return.csv"), index=False, encoding="utf-8-sig")

            elapsed = time.time() - t0
            print(f"[Ckpt] step={step} saved. elapsed={elapsed/60:.1f} min, episodes={len(ep_raw_returns)}")

        obs = next_obs

    # 训练结束：最终保存
    model_heat.save(os.path.join(run_dir, "heat_td3_final_ma1"))
    model_drive.save(os.path.join(run_dir, "drive_td3_final_ma1"))
    train_env.save(os.path.join(run_dir, "vecnormalize_final_ma1.pkl"))

    df = pd.DataFrame({
        "episode": np.arange(1, len(ep_raw_returns) + 1),
        "raw_return": ep_raw_returns,
        "ep_length": ep_lengths,
        "end_timesteps": ep_end_steps,
    })
    df.to_csv(os.path.join(metrics_dir, "raw_episode_return_ma1.csv"), index=False, encoding="utf-8-sig")

    print("Training finished.")


if __name__ == "__main__":
    main()