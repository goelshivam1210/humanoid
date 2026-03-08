# Humanoid Walk — MuJoCo + PPO

Train a MuJoCo Humanoid-v5 to walk at different speeds with energy efficiency and joint injury robustness.

## Setup

```bash
pip install gymnasium[mujoco] stable-baselines3 tyro matplotlib tensorboard
# Optional:
pip install wandb tqdm rich
```

## Quick Start

```bash
# Basic training (just run and walk)
python train.py --total-timesteps 5000000

# With W&B logging
python train.py --total-timesteps 5000000 --use-wandb --run-name my-run
```

## Progressive Training

```bash
# Level 1: Baseline walking
python train.py --total-timesteps 5000000 --save-dir ./out/baseline

# Level 2: Walk at 0.7 m/s
python train.py --use-speed-wrapper --target-speed 0.7 --save-dir ./out/slow

# Level 3: Slow + energy efficient
python train.py --use-speed-wrapper --target-speed 0.7 --use-energy --save-dir ./out/slow_energy

# Level 4: + joint injuries
python train.py --use-speed-wrapper --target-speed 0.7 --use-energy --use-injuries --save-dir ./out/slow_energy_injury

# Level 5: Multi-speed with everything
python train.py --use-speed-wrapper --use-random-speed --use-energy --use-adaptive-energy --use-injuries \
    --total-timesteps 10000000 --save-dir ./out/full
```

## Evaluation

```bash
# Evaluate best model
python eval.py --model-path ./out/baseline/best_model.zip --record-gif

# Evaluate with wrappers (match training flags)
python eval.py --model-path ./out/slow/best_model.zip --use-speed-wrapper --target-speed 0.7
```

## Wrappers

Three composable wrappers applied in order: Speed → Energy → Injury

| Wrapper | What it does | Obs change |
|---------|-------------|------------|
| **TargetSpeedWrapper** | Gaussian reward for matching target speed | +1 dim (target speed) |
| **EnergyWrapper** | Penalizes torque² and \|torque × velocity\| | None |
| **InjuryWrapper** | Randomly weakens joints, shows mask to policy | +17 dim (injury mask) |

**Observation dimensions:** Base=348, +1 speed, +17 injury = 366 max.

## Files

| File | Purpose |
|------|---------|
| `config.py` | All hyperparameters (tyro dataclass) |
| `wrappers.py` | TargetSpeed, Energy, Injury wrappers |
| `env.py` | Environment factory (vec env creation) |
| `train.py` | PPO training with progress printing |
| `eval.py` | Evaluate model, record GIFs, plot metrics |

## Notes

- **Device:** CPU only. MPS (Mac Silicon) has float64 issues with SB3.
- **Speed:** ~4,000 steps/sec with 8 parallel envs on M-series Mac.
- **Progress:** Prints every 10k steps with reward, FPS, and completion %.
- Use `python -u train.py ...` if output still seems buffered.