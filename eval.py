"""Evaluate a trained Humanoid model. Record GIFs and plot metrics."""

import os
from dataclasses import dataclass

import tyro
import numpy as np
import gymnasium as gym
import matplotlib.pyplot as plt
from matplotlib.animation import PillowWriter

from config import HumanoidArgs
from wrappers import TargetSpeedWrapper, EnergyWrapper, InjuryWrapper


@dataclass
class EvalArgs:
    """Evaluation settings."""

    model_path: str = "./humanoid_output/best_model.zip"
    n_episodes: int = 5
    record_gif: bool = True
    gif_fps: int = 30
    max_steps: int = 1000
    output_dir: str = "./humanoid_eval"
    render_width: int = 480
    render_height: int = 480

    # Wrapper flags (should match training)
    use_speed_wrapper: bool = False
    target_speed: float = 1.0
    use_random_speed: bool = False
    use_energy: bool = False
    use_injuries: bool = False


def make_eval_single(args: EvalArgs, render: bool = False) -> gym.Env:
    """Create a single eval environment."""
    render_mode = "rgb_array" if render else None
    env = gym.make(
        "Humanoid-v5",
        render_mode=render_mode,
        width=args.render_width,
        height=args.render_height,
    )
    if args.use_speed_wrapper:
        env = TargetSpeedWrapper(
            env,
            target_speed=args.target_speed,
            random_speed=args.use_random_speed,
        )
    if args.use_energy:
        env = EnergyWrapper(env)
    if args.use_injuries:
        env = InjuryWrapper(env)
    return env


def record_gif(frames: list[np.ndarray], path: str, fps: int = 30):
    """Save frames as animated GIF."""
    fig, ax = plt.subplots()
    ax.axis("off")
    fig.subplots_adjust(left=0, right=1, top=1, bottom=0)

    writer = PillowWriter(fps=fps)
    with writer.saving(fig, path, dpi=80):
        for frame in frames:
            ax.clear()
            ax.axis("off")
            ax.imshow(frame)
            writer.grab_frame()
    plt.close(fig)
    print(f"  GIF saved: {path}")


def evaluate(args: EvalArgs):
    """Run evaluation episodes."""
    from stable_baselines3 import PPO

    os.makedirs(args.output_dir, exist_ok=True)

    print(f"\nLoading model from {args.model_path}")
    model = PPO.load(args.model_path)

    # Track metrics across episodes
    all_rewards = []
    all_lengths = []
    all_velocities = []

    for ep in range(args.n_episodes):
        print(f"\n── Episode {ep + 1}/{args.n_episodes} ──")

        # Create env (with rendering for first episode if recording)
        render = args.record_gif and ep == 0
        env = make_eval_single(args, render=render)
        obs, info = env.reset()

        frames = []
        ep_reward = 0.0
        ep_velocities = []

        for step in range(args.max_steps):
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, info = env.step(action)
            ep_reward += reward

            v_x = info.get("x_velocity", info.get("forward_velocity", 0.0))
            ep_velocities.append(v_x)

            if render:
                frames.append(env.render())

            if terminated or truncated:
                break

        all_rewards.append(ep_reward)
        all_lengths.append(step + 1)
        all_velocities.append(np.mean(ep_velocities) if ep_velocities else 0.0)

        print(f"  Reward: {ep_reward:.1f}  |  Steps: {step + 1}  |  Avg velocity: {all_velocities[-1]:.2f} m/s")

        # Save GIF for first episode
        if render and frames:
            gif_path = os.path.join(args.output_dir, "episode_0.gif")
            record_gif(frames, gif_path, fps=args.gif_fps)

        env.close()

    # Summary
    print(f"\n{'='*50}")
    print(f"Results over {args.n_episodes} episodes:")
    print(f"  Reward:   {np.mean(all_rewards):.1f} ± {np.std(all_rewards):.1f}")
    print(f"  Length:   {np.mean(all_lengths):.0f} ± {np.std(all_lengths):.0f}")
    print(f"  Velocity: {np.mean(all_velocities):.2f} ± {np.std(all_velocities):.2f} m/s")
    print(f"{'='*50}")

    # Plot summary
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))

    axes[0].bar(range(args.n_episodes), all_rewards, color="steelblue")
    axes[0].set_title("Episode Rewards")
    axes[0].set_xlabel("Episode")

    axes[1].bar(range(args.n_episodes), all_lengths, color="coral")
    axes[1].set_title("Episode Lengths")
    axes[1].set_xlabel("Episode")

    axes[2].bar(range(args.n_episodes), all_velocities, color="seagreen")
    axes[2].set_title("Avg Velocity (m/s)")
    axes[2].set_xlabel("Episode")
    if args.use_speed_wrapper:
        axes[2].axhline(y=args.target_speed, color="red", linestyle="--", label="target")
        axes[2].legend()

    plt.tight_layout()
    plot_path = os.path.join(args.output_dir, "eval_summary.png")
    plt.savefig(plot_path, dpi=150)
    plt.close()
    print(f"\nPlot saved: {plot_path}")


if __name__ == "__main__":
    args = tyro.cli(EvalArgs)
    evaluate(args)