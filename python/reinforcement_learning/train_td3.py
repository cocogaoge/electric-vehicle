"""Train or smoke-test the TD3 electro-thermal control agent."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

MODULE_DIR = Path(__file__).resolve().parent
REPOSITORY_ROOT = MODULE_DIR.parent
sys.path.insert(0, str(MODULE_DIR))
sys.path.insert(0, str(REPOSITORY_ROOT))

class LinearNormalActionNoise:
    """Gaussian action noise with linearly decaying standard deviation."""

    def __init__(self, dimensions: int, initial_sigma: float, decay_steps: int) -> None:
        self.dimensions = int(dimensions)
        self.initial_sigma = float(initial_sigma)
        self.decay_steps = max(1, int(decay_steps))
        self.calls = 0

    def __call__(self) -> np.ndarray:
        fraction = min(1.0, self.calls / self.decay_steps)
        sigma = self.initial_sigma * (1.0 - fraction)
        self.calls += 1
        return np.random.normal(0.0, sigma, size=self.dimensions).astype(np.float32)

    def reset(self) -> None:
        return None


def parse_args() -> argparse.Namespace:
    data_dir = REPOSITORY_ROOT / "data"
    model_input_dir = data_dir / "model_inputs" / "reinforcement_learning"
    public_dir = data_dir / "public_dataset_10k"
    parser = argparse.ArgumentParser(description="Train the TD3 thermal-energy controller")
    parser.add_argument("--drive-cycle", type=Path, default=model_input_dir / "CLTC_WLTC.csv")
    parser.add_argument("--front-drive-map", type=Path, default=model_input_dir / "Fmotor_Drveff.csv")
    parser.add_argument("--front-brake-map", type=Path, default=model_input_dir / "Fmotor_Brkeff.csv")
    parser.add_argument("--rear-drive-map", type=Path, default=model_input_dir / "Rmotor_Drveff.csv")
    parser.add_argument("--rear-brake-map", type=Path, default=model_input_dir / "Rmotor_Brkeff.csv")
    parser.add_argument(
        "--heating-cop-map", type=Path, default=public_dir / "COP_agent_heating.xlsx"
    )
    parser.add_argument(
        "--cooling-cop-map", type=Path, default=public_dir / "COP_agent_cooling.xlsx"
    )
    parser.add_argument("--ambient", type=float, default=-10.0, help="ambient temperature, degC")
    parser.add_argument("--total-timesteps", type=int, default=2_000_000)
    parser.add_argument("--seed", type=int, default=40)
    parser.add_argument("--output-dir", type=Path, default=MODULE_DIR / "outputs")
    parser.add_argument(
        "--check-only",
        action="store_true",
        help="validate the environment and execute 20 random steps without training",
    )
    return parser.parse_args()


def build_environment(args: argparse.Namespace):
    """Build one coupled environment from explicit calibration paths."""
    from heat_pump import HeatPumpCopMaps
    from components import (
        BatteryPackModel,
        CoolantConditioner,
        DriveCycle,
        DualMotorVehicle,
        EfficiencyMap,
        MotorMaps,
        MotorThermalModel,
    )
    from environment import ThermoDriveEnv

    front_maps = MotorMaps(
        EfficiencyMap.from_csv(args.front_drive_map),
        EfficiencyMap.from_csv(args.front_brake_map),
    )
    rear_maps = MotorMaps(
        EfficiencyMap.from_csv(args.rear_drive_map),
        EfficiencyMap.from_csv(args.rear_brake_map),
    )
    vehicle = DualMotorVehicle(front_maps, rear_maps, dt_s=1.0)
    cop_map = HeatPumpCopMaps.from_files(args.heating_cop_map, args.cooling_cop_map)
    return ThermoDriveEnv(
        drive_cycle=DriveCycle.from_csv(args.drive_cycle),
        vehicle=vehicle,
        battery=BatteryPackModel(dt_s=1.0, ambient_deg_c=args.ambient),
        front_thermal=MotorThermalModel(dt_s=1.0),
        rear_thermal=MotorThermalModel(dt_s=1.0),
        conditioner=CoolantConditioner(cop_map, dt_s=1.0),
        ambient_deg_c=args.ambient,
        dt_s=1.0,
    )


def smoke_test(args: argparse.Namespace) -> None:
    from stable_baselines3.common.env_checker import check_env

    env = build_environment(args)
    check_env(env, warn=True)
    observation, _ = env.reset(seed=args.seed)
    for _ in range(20):
        observation, reward, terminated, truncated, _ = env.step(env.action_space.sample())
        if not np.all(np.isfinite(observation)) or not np.isfinite(reward):
            raise RuntimeError("Non-finite value encountered during environment smoke test")
        if terminated or truncated:
            observation, _ = env.reset()
    print(f"Environment smoke test passed; observation shape={observation.shape}")


def main() -> None:
    args = parse_args()
    np.random.seed(args.seed)
    if args.check_only:
        smoke_test(args)
        return

    from stable_baselines3 import TD3
    from stable_baselines3.common.callbacks import CheckpointCallback, EvalCallback
    from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

    checkpoint_dir = args.output_dir / "checkpoints"
    best_dir = args.output_dir / "best_model"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    best_dir.mkdir(parents=True, exist_ok=True)

    train_env = DummyVecEnv([lambda: build_environment(args)])
    train_env = VecNormalize(train_env, norm_obs=True, norm_reward=True, clip_obs=10.0)
    eval_env = DummyVecEnv([lambda: build_environment(args)])
    eval_env = VecNormalize(eval_env, norm_obs=True, norm_reward=False, clip_obs=10.0)
    eval_env.training = False
    eval_env.norm_reward = False

    checkpoint_callback = CheckpointCallback(
        save_freq=50_000,
        save_path=str(checkpoint_dir),
        name_prefix="td3",
        save_replay_buffer=True,
        save_vecnormalize=True,
    )
    evaluation_callback = EvalCallback(
        eval_env,
        best_model_save_path=str(best_dir),
        log_path=str(args.output_dir / "evaluation"),
        eval_freq=20_000,
        n_eval_episodes=3,
        deterministic=True,
    )
    model = TD3(
        policy="MlpPolicy",
        env=train_env,
        policy_kwargs={"net_arch": [512, 512, 256]},
        action_noise=LinearNormalActionNoise(5, initial_sigma=0.15, decay_steps=2_000_000),
        learning_rate=1e-4,
        buffer_size=600_000,
        learning_starts=300_000,
        batch_size=256,
        tau=0.005,
        gamma=0.99,
        train_freq=(1, "step"),
        gradient_steps=1,
        policy_delay=2,
        verbose=1,
        seed=args.seed,
        device="auto",
    )
    model.learn(
        total_timesteps=args.total_timesteps,
        callback=[checkpoint_callback, evaluation_callback],
    )
    model.save(args.output_dir / "td3_final")
    train_env.save(args.output_dir / "vecnormalize.pkl")
    print(f"Training complete. Outputs: {args.output_dir}")


if __name__ == "__main__":
    main()
