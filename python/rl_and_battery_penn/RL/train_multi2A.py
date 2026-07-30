import os
#os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"   # 允许重复OpenMP（止血）
#os.environ["OMP_NUM_THREADS"] = "1"           # 限制线程，减少冲突与抖动
#os.environ["MKL_NUM_THREADS"] = "1"
from env import ThermoDriveEnv
from thermalvehicle import load_speed_profile_time_v, SpeedProfile, load_eff_map_csv_A1_empty_Acol_torque_Brow_speed, \
    MotorMapSet, load_cop_map_excel_A1_empty_Tamb_col_Qrow, DiscreteDualMotorLongitudinalModel, BatteryPackModel, \
    MotorCoolantTwoStateThermal, HeatPumpPTC2L
import numpy as np
from stable_baselines3 import TD3
from stable_baselines3.common.noise import NormalActionNoise
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize, SubprocVecEnv, sync_envs_normalization
from stable_baselines3.common.callbacks import EvalCallback, CheckpointCallback
from stable_baselines3.common.monitor import Monitor
import time
import matplotlib.pyplot as plt
from stable_baselines3.common.callbacks import BaseCallback
import csv
import pandas as pd
import torch.multiprocessing as mp
import gymnasium as gym
from gymnasium import spaces

def make_env_fn_heat(rank: int, seed: int, dt: float, alpha_fixed: float):
    def _init():
        env = make_env(dt=dt)          # 创建原始 ThermoDriveEnv
        env = HeatTrainWrapper(env, alpha_fixed=alpha_fixed)  # 包装：只训练热
        env = Monitor(env)
        env.reset(seed=seed + rank)
        env.action_space.seed(seed + rank)
        return env
    return _init

class HeatTrainWrapper(gym.Wrapper):
    def __init__(self, env, alpha_fixed=0.5):
        super().__init__(env)
        self.alpha_fixed = float(alpha_fixed)
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(4,), dtype=np.float32)
        self.observation_space = env.observation_space

    def step(self, action):
        heat = np.asarray(action, dtype=np.float32).reshape(4,)
        full_action = np.concatenate([heat, np.array([self.alpha_fixed], dtype=np.float32)], axis=0)
        return self.env.step(full_action)

class NoiseAnnealCallback(BaseCallback):
    """
    线性退火探索噪声 sigma：
    - 兼容单环境 NormalActionNoise
    - 兼容多环境 VectorizedActionNoise(SubprocVecEnv等)
    """
    def __init__(
        self,
        sigma_start=0.15,
        sigma_end=0.03,
        total_anneal_steps=1_500_000,
        update_every_steps=2000,
        verbose=0,
    ):
        super().__init__(verbose)
        self.sigma_start = float(sigma_start)
        self.sigma_end = float(sigma_end)
        self.total_anneal_steps = int(total_anneal_steps)
        self.update_every_steps = int(update_every_steps)
        self._last_update = 0

    def _compute_sigma(self, t: int) -> float:
        # 线性退火
        frac = min(max(t / max(1, self.total_anneal_steps), 0.0), 1.0)
        return self.sigma_start + frac * (self.sigma_end - self.sigma_start)

    def _set_sigma(self, sigma: float) -> None:
        an = getattr(self.model, "action_noise", None)
        if an is None:
            return

        # 1) 多环境：VectorizedActionNoise
        #    它一般有属性 `noises`（list），每个元素是 NormalActionNoise/OrnsteinUhlenbeckActionNoise
        noises = getattr(an, "noises", None)
        if noises is not None:
            for n in noises:
                if hasattr(n, "_sigma"):
                    n._sigma = np.ones_like(n._sigma) * sigma
                elif hasattr(n, "sigma"):
                    # 极少数版本实现不同，兜底
                    n.sigma = np.ones_like(n.sigma) * sigma
            return

        # 2) 单环境：NormalActionNoise（或 OU）
        if hasattr(an, "_sigma"):
            an._sigma = np.ones_like(an._sigma) * sigma
        elif hasattr(an, "sigma"):
            an.sigma = np.ones_like(an.sigma) * sigma

    def _on_step(self) -> bool:
        if (self.num_timesteps - self._last_update) < self.update_every_steps:
            return True
        self._last_update = self.num_timesteps

        sigma = self._compute_sigma(self.num_timesteps)
        self._set_sigma(sigma)

        #if self.verbose > 0:
        #    print(f"[NoiseAnneal] steps={self.num_timesteps} sigma={sigma:.5f}")
        return True

class RawEpisodeReturnCallback(BaseCallback):
    """
    记录并实时绘制：每个 episode 的 env 原始 return（来自 info["raw_reward"]）
    - x轴：episode index（从1开始）
    - y轴：raw episode return（每回合从0累计）
    同时周期性保存到 CSV/XLSX。
    """
    def __init__(self, save_dir: str, plot_every_episodes: int = 5, save_every_episodes: int = 20, verbose: int = 0):
        super().__init__(verbose)
        self.save_dir = save_dir
        self.plot_every_episodes = int(plot_every_episodes)
        self.save_every_episodes = int(save_every_episodes)

        self._raw_ret_running = None   # 每个并行env一个累加器（你是1个env也兼容）
        self.episode_raw_returns = []
        self.episode_lengths = []
        self.episode_end_steps = []    # 结束时刻的全局 timesteps
        self._episode_count = 0

        self.fig = None
        self.ax = None

        os.makedirs(self.save_dir, exist_ok=True)
        self.csv_path = os.path.join(self.save_dir, "raw_episode_return_ma_A.csv")
        self.xlsx_path = os.path.join(self.save_dir, "raw_episode_return_ma_A.xlsx")

    def _on_training_start(self) -> None:
        n_envs = self.training_env.num_envs
        self._raw_ret_running = np.zeros(n_envs, dtype=np.float64)
        self._len_running = np.zeros(n_envs, dtype=np.int64)

        plt.ion()
        self.fig, self.ax = plt.subplots(1, 1, figsize=(9, 4.8))
        self.ax.set_title("Raw Episode Return (env internal)")
        self.ax.set_xlabel("Episode")
        self.ax.set_ylabel("Raw return")
        self.fig.tight_layout()
        self.fig.show()

    def _on_step(self) -> bool:
        infos = self.locals.get("infos", [])
        dones = self.locals.get("dones", [])

        # VecEnv: infos/dones 是按 env 索引的 list/array
        for i, info in enumerate(infos):
            if info is None:
                continue

            # 取 env 内部原始 reward
            rr = info.get("raw_reward", None)
            if rr is not None and np.isfinite(rr):
                self._raw_ret_running[i] += float(rr)

            self._len_running[i] += 1

            if dones is not None and len(dones) > i and dones[i]:
                # episode 结束：落盘一条 C
                self._episode_count += 1
                self.episode_raw_returns.append(float(self._raw_ret_running[i]))
                self.episode_lengths.append(int(self._len_running[i]))
                self.episode_end_steps.append(int(self.num_timesteps))

                # 清零，确保“每回合从0开始累计”
                self._raw_ret_running[i] = 0.0
                self._len_running[i] = 0

                # 实时画图（按 episode 频率）
                #if (self._episode_count % self.plot_every_episodes) == 0:
                    #self._redraw()

                # 周期性保存
                if (self._episode_count % self.save_every_episodes) == 0:
                    self._save()

        return True

    def _redraw(self):
        if self.ax is None:
            return
        self.ax.cla()
        self.ax.set_title("Raw Episode Return (env internal)")
        self.ax.set_xlabel("Episode")
        self.ax.set_ylabel("Raw return")

        y = np.asarray(self.episode_raw_returns, dtype=float)
        x = np.arange(1, len(y) + 1)
        self.ax.plot(x, y)

        # 也可加个滑动平均，便于观察
        if len(y) >= 20:
            w = min(50, len(y))
            ma = np.convolve(y, np.ones(w)/w, mode="valid")
            self.ax.plot(np.arange(w, len(y)+1), ma)

        self.fig.canvas.draw()
        self.fig.canvas.flush_events()
        plt.pause(0.001)

    def _save(self):
        df = pd.DataFrame({
            "episode": np.arange(1, len(self.episode_raw_returns) + 1),
            "raw_return": self.episode_raw_returns,
            "ep_length": self.episode_lengths,
            "end_timesteps": self.episode_end_steps,
        })
        df.to_csv(self.csv_path, index=False, encoding="utf-8-sig")
        # xlsx 可选：数据量大时写 xlsx 会慢，建议训练中先写 csv，结束再转 xlsx
        #df.to_excel(self.xlsx_path, index=False)

        #if self.verbose > 0:
        #    print(f"[RawEpisodeReturnCallback] saved: {self.csv_path} and {self.xlsx_path}")

    def _on_training_end(self) -> None:
        #self._redraw()
        self._save()
        #plt.ioff()
        #plt.show()

def make_env(
    speed_csv="CLTC_WLTC.csv",
    cop_xlsx="COP.xlsx",
    dt=1.0,
    
    f_drive_csv="Fmotor_Drveff.csv",
    f_brake_csv="Fmotor_Brkeff.csv",
    r_drive_csv="Rmotor_Drveff.csv",
    r_brake_csv="Rmotor_Brkeff.csv",
    ):#Tamb_degC=-10.0,

    # 1) profile
    t_prof, v_prof = load_speed_profile_time_v(speed_csv, t_col=0, v_col=1, has_header=True)
    profile = SpeedProfile(t_prof, v_prof)
    # 2) motor maps
    front_drive = load_eff_map_csv_A1_empty_Acol_torque_Brow_speed(f_drive_csv, fill_eta=0.2)
    front_brake = load_eff_map_csv_A1_empty_Acol_torque_Brow_speed(f_brake_csv, fill_eta=0.2)
    rear_drive = load_eff_map_csv_A1_empty_Acol_torque_Brow_speed(r_drive_csv, fill_eta=0.2)
    rear_brake = load_eff_map_csv_A1_empty_Acol_torque_Brow_speed(r_brake_csv, fill_eta=0.2)
    front_maps = MotorMapSet(front_drive, front_brake)
    rear_maps = MotorMapSet(rear_drive, rear_brake)
    # 3) dynamics
    dyn = DiscreteDualMotorLongitudinalModel(
        dt=dt,
        m=1800.0,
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
    ) #Tamb_degC=Tamb_degC,
    return env

def make_env_fn(rank: int, seed: int = 0,  dt: float = 1.0):#Tamb_degC: float = -10.0,
    """
    多个环境并行运算
    rank: 子环境编号，用于区分 seed
    注意：必须在文件顶层定义，便于子进程pickle
    """
    def _init():
        env = make_env( dt=dt)  # 你现有的make_env Tamb_degC=Tamb_degC,
        env = Monitor(env)
        # 每个子环境不同seed，保证多样性
        env.reset(seed=seed + rank)
        env.action_space.seed(seed + rank)
        return env
    return _init

class EvalCallbackSync(EvalCallback):
    """
    并行计算式需要同步评估
    """
    def _on_step(self) -> bool:
        # 每次触发eval前同步统计量（obs rms）
        if self.eval_freq > 0 and self.n_calls % self.eval_freq == 0:
            sync_envs_normalization(self.training_env, self.eval_env)
        return super()._on_step()

if __name__ == "__main__":

    # ---------- 训练输出目录 ----------
    run_dir = "runs_td3_ma"
    tb_root = os.path.join(run_dir, "tb_runs")  # 根目录
    os.makedirs(tb_root, exist_ok=True)
    tb_name = time.strftime("TD3_%Y%m%d_%H%M%S")


    ckpt_dir = os.path.join(run_dir, "checkpoints")
    best_dir = os.path.join(run_dir, "best_model")
    os.makedirs(ckpt_dir, exist_ok=True)
    os.makedirs(best_dir, exist_ok=True)

    metrics_dir = os.path.join(run_dir, "metrics")



    # ---------- VecEnv ----------
    # 单进程环境
    #train_env = DummyVecEnv([make_train_env])
    #train_env = DummyVecEnv([lambda: make_env(Tamb_degC=-10.0, dt=1.0)])
    # 多进程环境
    # Windows 下强烈建议：
    mp.set_start_method("spawn", force=True)

    n_envs = 100  # 先试 4
    base_seed = 42
    alpha_fixed = 0.5  

    train_env = SubprocVecEnv([
        make_env_fn_heat(i, seed=base_seed, dt=1.0, alpha_fixed=alpha_fixed)
        for i in range(n_envs)
    ])

    
    train_env = VecNormalize(train_env, norm_obs=True, norm_reward=True, clip_obs=10.0, clip_reward=10.0)




    # 评估环境：必须单独建一份，并且评估时用训练得到的归一化参数
    #eval_env = DummyVecEnv([make_eval_env])
    eval_env = DummyVecEnv([make_env_fn_heat(0, seed=base_seed, dt=1.0, alpha_fixed=alpha_fixed)]) #, Tamb_degC=-10.0
    eval_env = VecNormalize(
        eval_env,
        norm_obs=True,
        norm_reward=False,
        clip_obs=10.0,
    )
    eval_env.training = False
    eval_env.norm_reward = False

    # ---------- TD3探索噪声 ----------
    # 你的动作是 [-1,1]，5维；噪声可先用 0.1~0.2 级别
    n_actions = train_env.action_space.shape[-1]
    action_noise = NormalActionNoise(mean=np.zeros(n_actions), sigma=0.15 * np.ones(n_actions))

    # ---------- 回调：保存checkpoint + 保存best ----------
    checkpoint_cb = CheckpointCallback(
        save_freq=50_000,  # 每多少 step 保存一次
        save_path=ckpt_dir,
        name_prefix="td3",
        save_replay_buffer=True,
        save_vecnormalize=True,
    )

    # ---------- 多进程用的评估回调 ----------
    eval_cb = EvalCallbackSync(
        eval_env,
        best_model_save_path=best_dir,
        log_path=os.path.join(run_dir, "eval_logs"),
        eval_freq=20_000,
        n_eval_episodes=10,
        deterministic=True,
        render=False,
    )

    policy_kwargs = dict(
        net_arch=dict(
            pi=[512, 512, 256],
            qf=[512, 512, 256],
        )
    )

    noise_cb = NoiseAnnealCallback(
        sigma_start=0.15,
        sigma_end=0.0,
        total_anneal_steps=2_000_000,
        update_every_steps=3600,
        verbose=1,
    )

    # ---------- TD3模型 ----------
    model = TD3(
        policy="MlpPolicy",
        env=train_env,
        policy_kwargs=policy_kwargs,
        action_noise=action_noise,
        learning_rate=1e-4,
        buffer_size=600_000,
        learning_starts=300_000,
        batch_size=256,
        tau=0.005,
        gamma=0.99,
        train_freq=(1, "step"),
        gradient_steps=2,
        policy_delay=2,
        target_policy_noise=0.2,
        target_noise_clip=0.5,
        verbose=1,
        tensorboard_log=tb_root,
        device="cuda",
    )
    print("policy device:", model.policy.device)

    # ---------- 开始训练 ----------
    total_timesteps = 5000_000  # 你先跑 50万看看趋势；后续可上百万
    #model.learn(
    #    total_timesteps=total_timesteps,
    #    callback=[checkpoint_cb, eval_cb],
    #    tb_log_name=tb_name,
    #)

    #liveplot_cb = LivePlotCallback(eval_cb=eval_cb, plot_every_steps=3600, window=50)
    #save_metrics_cb = SaveMetricsCallback(save_dir=metrics_dir, eval_cb=eval_cb, verbose=1)
    raw_ret_cb = RawEpisodeReturnCallback(
        save_dir=metrics_dir,
        plot_every_episodes=20,  # 每5个episode刷新一次图
        save_every_episodes=100,  # 每20个episode保存一次
        verbose=1,
    )

    model.learn(
        total_timesteps=total_timesteps,
        callback=[checkpoint_cb, eval_cb, raw_ret_cb, noise_cb],
        tb_log_name=tb_name,
    )

    # ---------- 保存最终模型 + VecNormalize ----------
    final_path = os.path.join(run_dir, "td3_final_ma_A")
    model.save(final_path)
    train_env.save(os.path.join(run_dir, "vecnormalize_ma_A.pkl"))

    print("Training finished. Saved to:", final_path)

