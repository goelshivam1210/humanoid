"""Environment factory functions."""

import gymnasium as gym
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import SubprocVecEnv

from config import HumanoidArgs
from wrappers import TargetSpeedWrapper, EnergyWrapper, InjuryWrapper


def _wrap_env(env: gym.Env, args: HumanoidArgs) -> gym.Env:
    """Apply wrappers based on config flags. Order matters."""
    if args.use_speed_wrapper:
        env = TargetSpeedWrapper(
            env,
            target_speed=args.target_speed,
            weight=args.speed_reward_weight,
            sharpness=args.speed_sharpness,
            random_speed=args.use_random_speed,
            speed_min=args.speed_min,
            speed_max=args.speed_max,
        )
    if args.use_energy:
        env = EnergyWrapper(
            env,
            weight=args.energy_weight,
            adaptive=args.use_adaptive_energy,
        )
    if args.use_injuries:
        env = InjuryWrapper(
            env,
            num_injured=args.num_injured_joints,
            torque_reduction=args.injury_torque_reduction,
        )
    return env


def make_env(args: HumanoidArgs, seed: int):
    """Return a callable that creates one wrapped environment (for SubprocVecEnv)."""

    def _init():
        env = gym.make(args.env_id, healthy_reward=args.healthy_reward)
        env = _wrap_env(env, args)
        env = Monitor(env)
        env.reset(seed=seed)
        return env

    return _init


def make_vec_env(args: HumanoidArgs) -> SubprocVecEnv:
    """Create a vectorized env with num_envs parallel workers."""
    env_fns = [make_env(args, seed=args.seed + i) for i in range(args.num_envs)]
    return SubprocVecEnv(env_fns)


def make_eval_env(args: HumanoidArgs) -> SubprocVecEnv:
    """Create a single eval environment (1 worker)."""
    env_fns = [make_env(args, seed=args.seed + 1000)]
    return SubprocVecEnv(env_fns)