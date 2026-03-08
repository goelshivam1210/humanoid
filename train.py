"""Train Humanoid-v5 with PPO. Progress prints to terminal."""

import os
import sys
import time

import tyro
import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback, EvalCallback

from config import HumanoidArgs
from env import make_vec_env, make_eval_env


# ─── Callbacks ───────────────────────────────────────────────────────────────


class ProgressCallback(BaseCallback):
    """Print training progress every `print_freq` timesteps."""

    def __init__(self, print_freq: int = 10_000):
        super().__init__()
        self.print_freq = print_freq
        self.last_print = 0
        self.start_time = None
        self.episode_rewards = []

    def _on_training_start(self):
        self.start_time = time.time()
        print(f"\n{'='*60}")
        print(f"Training started | {self.locals['total_timesteps']:,} total timesteps")
        print(f"{'='*60}\n")
        sys.stdout.flush()

    def _on_step(self) -> bool:
        # Collect episode rewards from monitor
        for info in self.locals.get("infos", []):
            if "episode" in info:
                self.episode_rewards.append(info["episode"]["r"])

        # Print progress
        if self.num_timesteps - self.last_print >= self.print_freq:
            elapsed = time.time() - self.start_time
            fps = self.num_timesteps / elapsed if elapsed > 0 else 0
            total = self.locals["total_timesteps"]
            pct = 100 * self.num_timesteps / total

            msg = (
                f"Step {self.num_timesteps:>10,} / {total:,}  "
                f"({pct:5.1f}%)  |  "
                f"FPS: {fps:,.0f}  |  "
                f"Elapsed: {elapsed/60:.1f}m"
            )

            if self.episode_rewards:
                recent = self.episode_rewards[-20:]
                msg += f"  |  Reward (last 20): {np.mean(recent):.1f} ± {np.std(recent):.1f}"

            print(msg)
            sys.stdout.flush()
            self.last_print = self.num_timesteps

        return True

    def _on_training_end(self):
        elapsed = time.time() - self.start_time
        print(f"\n{'='*60}")
        print(f"Training finished in {elapsed/60:.1f} minutes")
        print(f"{'='*60}\n")
        sys.stdout.flush()


class WandbCallback(BaseCallback):
    """Log training metrics to Weights & Biases."""

    def __init__(self):
        super().__init__()
        self.episode_rewards = []
        self.episode_lengths = []

    def _on_step(self) -> bool:
        import wandb

        for info in self.locals.get("infos", []):
            if "episode" in info:
                self.episode_rewards.append(info["episode"]["r"])
                self.episode_lengths.append(info["episode"]["l"])

                wandb.log(
                    {
                        "train/episode_reward": info["episode"]["r"],
                        "train/episode_length": info["episode"]["l"],
                    },
                    step=self.num_timesteps,
                )

        return True


# ─── W&B Setup ───────────────────────────────────────────────────────────────


def init_wandb(args: HumanoidArgs):
    """Initialize W&B run."""
    import wandb

    run_name = args.run_name or None
    config = vars(args)

    wandb.init(
        project=args.wandb_project,
        name=run_name,
        config=config,
        sync_tensorboard=True,
    )
    print(f"W&B run: {wandb.run.url}")
    return wandb.run


def finish_wandb(args: HumanoidArgs):
    """Upload best model and finish W&B run."""
    import wandb

    best_model_path = os.path.join(args.save_dir, "best_model.zip")
    if os.path.exists(best_model_path):
        artifact = wandb.Artifact("best-model", type="model")
        artifact.add_file(best_model_path)
        wandb.log_artifact(artifact)
        print(f"Uploaded best model to W&B")

    wandb.finish()


# ─── Main ────────────────────────────────────────────────────────────────────


def train(args: HumanoidArgs):
    """Run PPO training."""
    os.makedirs(args.save_dir, exist_ok=True)

    # Print config
    print("\n── Config ──")
    for k, v in vars(args).items():
        print(f"  {k}: {v}")
    print()
    sys.stdout.flush()

    # W&B
    if args.use_wandb:
        init_wandb(args)

    # Environments
    print("Creating environments...")
    train_env = make_vec_env(args)
    eval_env = make_eval_env(args)
    print(f"  Train: {args.num_envs} parallel envs")
    print(f"  Obs space: {train_env.observation_space.shape}")
    print(f"  Act space: {train_env.action_space.shape}")
    sys.stdout.flush()

    # PPO model
    policy_kwargs = dict(
        net_arch=dict(pi=args.pi_layers, vf=args.vf_layers),
    )

    model = PPO(
        "MlpPolicy",
        train_env,
        learning_rate=args.learning_rate,
        n_steps=args.n_steps,
        batch_size=args.batch_size,
        n_epochs=args.n_epochs,
        gamma=args.gamma,
        gae_lambda=args.gae_lambda,
        clip_range=args.clip_range,
        ent_coef=args.ent_coef,
        vf_coef=args.vf_coef,
        max_grad_norm=args.max_grad_norm,
        policy_kwargs=policy_kwargs,
        tensorboard_log=os.path.join(args.save_dir, "tb_logs"),
        verbose=0,  # We use our own ProgressCallback instead
        seed=args.seed,
        device="cpu",
    )

    # Callbacks
    callbacks = [ProgressCallback(print_freq=10_000)]

    eval_callback = EvalCallback(
        eval_env,
        best_model_save_path=args.save_dir,
        eval_freq=args.eval_freq // args.num_envs,  # SB3 counts per-env steps
        n_eval_episodes=args.n_eval_episodes,
        verbose=1,
    )
    callbacks.append(eval_callback)

    if args.use_wandb:
        callbacks.append(WandbCallback())

    # Train!
    model.learn(
        total_timesteps=args.total_timesteps,
        callback=callbacks,
        log_interval=args.log_interval,
    )

    # Save final model
    final_path = os.path.join(args.save_dir, "final_model")
    model.save(final_path)
    print(f"\nFinal model saved to {final_path}.zip")

    # Cleanup
    if args.use_wandb:
        finish_wandb(args)

    train_env.close()
    eval_env.close()

    print("Done!")


if __name__ == "__main__":
    args = tyro.cli(HumanoidArgs)
    train(args)