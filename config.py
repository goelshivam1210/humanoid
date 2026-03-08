"""Hyperparameter configuration for Humanoid walking training."""

from dataclasses import dataclass, field


@dataclass
class HumanoidArgs:
    """All hyperparameters in one place. Use with tyro.cli(HumanoidArgs)."""

    # ── Environment ──────────────────────────────────────────────
    env_id: str = "Humanoid-v5"
    num_envs: int = 8
    healthy_reward: float = 2.0

    # ── Speed wrapper ────────────────────────────────────────────
    use_speed_wrapper: bool = False
    target_speed: float = 1.0          # m/s
    speed_reward_weight: float = 3.0
    speed_sharpness: float = 2.0       # Gaussian penalty sharpness

    # Multi-speed: sample random target each episode
    use_random_speed: bool = False
    speed_min: float = 0.3
    speed_max: float = 2.5

    # ── Energy wrapper ───────────────────────────────────────────
    use_energy: bool = False
    energy_weight: float = 0.5         # penalty coefficient
    use_adaptive_energy: bool = False   # scale penalty by target speed

    # ── Injury wrapper ───────────────────────────────────────────
    use_injuries: bool = False
    num_injured_joints: int = 2
    injury_torque_reduction: float = 0.2  # 20% torque reduction

    # ── PPO hyperparameters ──────────────────────────────────────
    total_timesteps: int = 2_000_000
    learning_rate: float = 3e-4
    n_steps: int = 2048
    batch_size: int = 64
    n_epochs: int = 10
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_range: float = 0.2
    ent_coef: float = 0.0
    vf_coef: float = 0.5
    max_grad_norm: float = 0.5

    # ── Network architecture ─────────────────────────────────────
    pi_layers: list[int] = field(default_factory=lambda: [256, 256])
    vf_layers: list[int] = field(default_factory=lambda: [256, 256])

    # ── Training logistics ───────────────────────────────────────
    save_dir: str = "./humanoid_output"
    eval_freq: int = 50_000            # steps between evals
    n_eval_episodes: int = 5
    log_interval: int = 1              # PPO log every N updates
    seed: int = 42

    # ── Weights & Biases ─────────────────────────────────────────
    use_wandb: bool = False
    wandb_project: str = "humanoid-walk"
    run_name: str = ""