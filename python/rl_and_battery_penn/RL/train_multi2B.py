import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import time
import numpy as np
import pandas as pd
import torch.multiprocessing as mp

import gymnasium as gym
from gymnasium import spaces

from stable_baselines3 import TD3
from stable_baselines3.common.noise import NormalActionNoise, VectorizedActionNoise
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecNormalize, sync_envs_normalization
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.buffers import ReplayBuffer
from stable_baselines3.common.logger import configure

# ====== 你的 env 构造依赖（保持和你工程一致） ======
from env import ThermoDriveEnv
from thermalvehicle import (
    load_speed_profile_time_v, SpeedProfile,
    load_eff_map_csv_A1_empty_Acol_torque_Brow_speed, MotorMapSet,
    load_cop_map_excel_A1_empty_Tamb_col_Qrow,
    DiscreteDualMotorLongitudinalModel, BatteryPackModel,
    MotorCoolantTwoStateThermal, HeatPumpPTC2L
)

# -----------------------------
# 1) make_env / make_env_fn（与你之前一致）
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
        wE=0.0, wsw=0.5,
    )
    return env


def make_env_fn(rank: int, seed: int = 0, dt: float = 1.0):
    def _init():
        env = make_env(dt=dt)
        env = Monitor(env)
        env.reset(seed=seed + rank)
        env.action_space.seed(seed + rank)
        return env
    return _init


# -----------------------------
# 2) SpaceOnlyEnv：仅用于构网（drive 1维）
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
# 3) full action 拼装（heat 4维 + drive 1维）
# -----------------------------
def assemble_full_action(aH: np.ndarray, aD: np.ndarray) -> np.ndarray:
    """
    aH: (n_envs,4)
    aD: (n_envs,1)
    return: (n_envs,5)
    """
    return np.concatenate([aH, aD], axis=1)


# -----------------------------
# 4) 评估：heat 固定 + drive（deterministic）
# -----------------------------
def evaluate_stageB(eval_env, heat_model, drive_model, n_episodes=10):
    assert eval_env.num_envs == 1
    ep_returns, ep_lengths = [], []

    for _ in range(n_episodes):
        obs = eval_env.reset()
        done = np.array([False])
        ep_ret, ep_len = 0.0, 0

        while not done[0]:
            aH, _ = heat_model.predict(obs, deterministic=True)   # (1,4)
            aD, _ = drive_model.predict(obs, deterministic=True)  # (1,1)
            a_full = assemble_full_action(aH, aD)
            obs, reward, done, infos = eval_env.step(a_full)
            ep_ret += float(reward[0])
            ep_len += 1

        ep_returns.append(ep_ret)
        ep_lengths.append(ep_len)

    return float(np.mean(ep_returns)), float(np.mean(ep_lengths))


# -----------------------------
# 5) 主：阶段B训练 drive
# -----------------------------
def main():
    mp.set_start_method("spawn", force=True)

    # ====== 输出目录 ======
    run_dir = "runs_drive_stageB"
    tb_root = os.path.join(run_dir, "tb_runs")
    ckpt_dir = os.path.join(run_dir, "checkpoints")
    best_dir = os.path.join(run_dir, "best_model")
    metrics_dir = os.path.join(run_dir, "metrics")
    os.makedirs(tb_root, exist_ok=True)
    os.makedirs(ckpt_dir, exist_ok=True)
    os.makedirs(best_dir, exist_ok=True)
    os.makedirs(metrics_dir, exist_ok=True)
    tb_name = time.strftime("DRIVE_STAGEB_%Y%m%d_%H%M%S")

    # ====== VecEnv(训练) ======
    n_envs = 100
    base_seed = 42
    heat_model = TD3.load("runs_td3_ma/td3_final_ma_A.zip", device="cuda")
    heat_model.policy.set_training_mode(False)

    train_env = SubprocVecEnv([make_env_fn(i, seed=base_seed, dt=1.0) for i in range(n_envs)])
    train_env = VecNormalize.load("runs_td3_ma/vecnormalize_ma_A.pkl", train_env)
    train_env.training = True
    train_env.norm_reward = True

    # ====== VecEnv(评估) ======
    eval_env = DummyVecEnv([make_env_fn(0, seed=base_seed, dt=1.0)])
    eval_env = VecNormalize(eval_env, norm_obs=True, norm_reward=False, clip_obs=10.0)
    eval_env.training = False
    eval_env.norm_reward = False

    # ====== drive 动作空间 / 初始化 env（仅构网）=====
    obs_space = train_env.observation_space
    act_drive = spaces.Box(low=-1.0, high=1.0, shape=(1,), dtype=np.float32)
    drive_init_env = SpaceOnlyEnv(obs_space, act_drive)

    # ====== drive 模型 ======
    policy_kwargs = dict(net_arch=dict(pi=[512, 512, 256], qf=[512, 512, 256]))

    drive_noise = VectorizedActionNoise(
        NormalActionNoise(mean=np.zeros(1), sigma=0.10 * np.ones(1)),
        n_envs=n_envs
    )

    drive_model = TD3(
        "MlpPolicy",
        env=drive_init_env,  # 仅构网
        policy_kwargs=policy_kwargs,
        action_noise=drive_noise,
        learning_rate=1e-4,
        buffer_size=600_000,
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

    # replay buffer：必须 n_envs=100（每步整批 add）
    drive_model.replay_buffer = ReplayBuffer(
        buffer_size=drive_model.buffer_size,
        observation_space=obs_space,
        action_space=act_drive,
        device=drive_model.device,
        n_envs=n_envs,
        optimize_memory_usage=False,
        handle_timeout_termination=True,
    )

    # logger（否则手动 train 会缺 _logger）
    drive_model.set_logger(configure(os.path.join(tb_root, tb_name), ["stdout", "tensorboard"]))
    drive_model._current_progress_remaining = 1.0

    # ====== 训练超参 ======
    total_steps = 5_000_000
    grad_steps = 2
    eval_freq = 20_000
    save_freq = 50_000
    n_eval_episodes = 10

    best_score = -np.inf

    # ====== episode 统计（只在 info["episode"] 出现时计数）=====
    ep_returns = []
    ep_lengths = []
    ep_end_steps = []

    obs = train_env.reset()
    last_eval = 0
    last_save = 0
    t0 = time.time()

    for step in range(1, total_steps + 1):

        # ---- heat & drive 每秒都决策（无时域划分）----
        aH, _ = heat_model.predict(obs, deterministic=True)     # (n_envs,4)
        aD, _ = drive_model.predict(obs, deterministic=False)   # (n_envs,1)
        a_full = assemble_full_action(aH, aD)                   # (n_envs,5)

        next_obs, reward, done, infos = train_env.step(a_full)

        # ---- 只存 drive buffer（动作1维）----
        drive_model.replay_buffer.add(obs, next_obs, aD, reward, done, infos)

        # ---- 只训练 drive ----
        if step > drive_model.learning_starts:
            drive_model._current_progress_remaining = 1.0 - step / total_steps
            drive_model.train(batch_size=drive_model.batch_size, gradient_steps=grad_steps)

        # ---- episode 统计：只在 Monitor 写入 episode 字段时记录 ----
        if infos is not None:
            for i in range(n_envs):
                info_i = infos[i]
                if info_i is None:
                    continue
                if "episode" in info_i:
                    ep = info_i["episode"]
                    ep_returns.append(float(ep.get("r", np.nan)))
                    ep_lengths.append(int(ep.get("l", 0)))
                    ep_end_steps.append(int(step))

        # ---- eval ----
        if (step - last_eval) >= eval_freq:
            last_eval = step
            sync_envs_normalization(train_env, eval_env)
            mean_ret, mean_len = evaluate_stageB(eval_env, heat_model, drive_model, n_episodes=n_eval_episodes)

            if mean_ret > best_score:
                best_score = mean_ret
                drive_model.save(os.path.join(best_dir, "drive_td3_best"))
                train_env.save(os.path.join(best_dir, "vecnormalize.pkl"))

            print(f"[Eval] step={step} mean_return={mean_ret:.4f} mean_len={mean_len:.1f} best={best_score:.4f}")

        # ---- save checkpoint ----
        if (step - last_save) >= save_freq:
            last_save = step
            drive_model.save(os.path.join(ckpt_dir, f"drive_td3_{step}"))
            drive_model.save_replay_buffer(os.path.join(ckpt_dir, f"drive_rb_{step}.pkl"))
            train_env.save(os.path.join(ckpt_dir, f"vecnormalize_{step}.pkl"))

            # metrics 落盘
            df = pd.DataFrame({
                "episode": np.arange(1, len(ep_returns) + 1),
                "return": ep_returns,
                "ep_length": ep_lengths,
                "end_timesteps": ep_end_steps,
            })
            df.to_csv(os.path.join(metrics_dir, "episode_metrics.csv"), index=False, encoding="utf-8-sig")

            elapsed = time.time() - t0
            print(f"[Ckpt] step={step} saved. elapsed={elapsed/60:.1f} min, episodes={len(ep_returns)}")

        obs = next_obs

    # ====== final save ======
    drive_model.save(os.path.join(run_dir, "drive_td3_final_ma_B"))
    train_env.save(os.path.join(run_dir, "vecnormalize_final_ma_B.pkl"))

    df = pd.DataFrame({
        "episode": np.arange(1, len(ep_returns) + 1),
        "return": ep_returns,
        "ep_length": ep_lengths,
        "end_timesteps": ep_end_steps,
    })
    df.to_csv(os.path.join(metrics_dir, "episode_metrics.csv"), index=False, encoding="utf-8-sig")

    print("StageB training finished.")


if __name__ == "__main__":
    main()