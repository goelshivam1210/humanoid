"""Composable wrappers for Humanoid-v5.

Composition order: base_env → TargetSpeedWrapper → EnergyWrapper → InjuryWrapper
"""

import gymnasium as gym
import numpy as np


class TargetSpeedWrapper(gym.Wrapper):
    """Replace default forward reward with Gaussian speed-tracking reward.

    Reward = weight * exp(-sharpness * (v_x - target)^2)

    Appends target_speed to observation (+1 dim).
    """

    def __init__(
        self,
        env: gym.Env,
        target_speed: float = 1.0,
        weight: float = 3.0,
        sharpness: float = 2.0,
        random_speed: bool = False,
        speed_min: float = 0.3,
        speed_max: float = 2.5,
    ):
        super().__init__(env)
        self.target_speed = target_speed
        self.weight = weight
        self.sharpness = sharpness
        self.random_speed = random_speed
        self.speed_min = speed_min
        self.speed_max = speed_max
        self._current_target = target_speed

        # Extend observation space by 1 for target speed
        low = np.append(self.observation_space.low, -np.inf)
        high = np.append(self.observation_space.high, np.inf)
        self.observation_space = gym.spaces.Box(
            low=low.astype(np.float64),
            high=high.astype(np.float64),
        )

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        if self.random_speed:
            self._current_target = np.random.uniform(self.speed_min, self.speed_max)
        else:
            self._current_target = self.target_speed
        return self._add_speed_obs(obs), info

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)

        # Get forward velocity (x_velocity is tracked by Humanoid-v5)
        v_x = info.get("x_velocity", 0.0)

        # Gaussian speed reward replaces default forward reward
        speed_error = v_x - self._current_target
        speed_reward = self.weight * np.exp(-self.sharpness * speed_error**2)

        # Remove default forward reward, add speed reward
        # Humanoid-v5 default: forward_reward = 1.25 * v_x
        default_forward = 1.25 * v_x
        reward = reward - default_forward + speed_reward

        info["speed_reward"] = speed_reward
        info["target_speed"] = self._current_target
        info["forward_velocity"] = v_x

        return self._add_speed_obs(obs), reward, terminated, truncated, info

    def _add_speed_obs(self, obs):
        return np.append(obs, self._current_target)


class EnergyWrapper(gym.Wrapper):
    """Penalize energy consumption to encourage efficient gaits.

    Penalty = weight * (electrical_power + mechanical_power)
    - electrical_power = sum(torque^2)
    - mechanical_power = sum(|torque * angular_velocity|)
    """

    def __init__(
        self,
        env: gym.Env,
        weight: float = 0.5,
        adaptive: bool = False,
    ):
        super().__init__(env)
        self.weight = weight
        self.adaptive = adaptive
        self._current_weight = weight

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)

        if self.adaptive:
            # Adapt energy penalty based on target speed (if speed wrapper is active)
            # Slow speeds → stricter penalty, fast speeds → lenient
            target = info.get("target_speed", 1.0)
            if target < 0.6:
                self._current_weight = self.weight * 1.6   # strict for slow
            elif target > 1.5:
                self._current_weight = self.weight * 0.4   # lenient for fast
            else:
                self._current_weight = self.weight          # normal
        else:
            self._current_weight = self.weight

        return obs, info

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)

        # Get joint velocities from MuJoCo data
        qvel = self.unwrapped.data.qvel
        torques = action  # action = joint torques in Humanoid-v5

        # Compute power costs
        electrical = np.sum(torques**2)
        mechanical = np.sum(np.abs(torques * qvel[6 : 6 + len(torques)]))
        energy_penalty = self._current_weight * (electrical + mechanical)

        reward -= energy_penalty

        info["energy_penalty"] = energy_penalty
        info["electrical_power"] = electrical
        info["mechanical_power"] = mechanical

        return obs, reward, terminated, truncated, info


class InjuryWrapper(gym.Wrapper):
    """Simulate joint injuries by reducing max torque on random joints.

    On each reset, randomly selects joints and reduces their max torque.
    Appends 17-dim injury mask to observation so the policy can adapt.
    """

    def __init__(
        self,
        env: gym.Env,
        num_injured: int = 2,
        torque_reduction: float = 0.2,
    ):
        super().__init__(env)
        self.num_injured = num_injured
        self.torque_reduction = torque_reduction
        self.num_joints = env.action_space.shape[0]  # 17 for Humanoid
        self.injury_mask = np.ones(self.num_joints)   # 1.0 = healthy

        # Extend observation space by num_joints for injury mask
        low = np.append(self.observation_space.low, np.zeros(self.num_joints))
        high = np.append(self.observation_space.high, np.ones(self.num_joints))
        self.observation_space = gym.spaces.Box(
            low=low.astype(np.float64),
            high=high.astype(np.float64),
        )

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)

        # Random injury: pick joints, reduce their capacity
        self.injury_mask = np.ones(self.num_joints)
        if self.num_injured > 0:
            injured_joints = np.random.choice(
                self.num_joints, size=self.num_injured, replace=False
            )
            self.injury_mask[injured_joints] = 1.0 - self.torque_reduction

        info["injury_mask"] = self.injury_mask.copy()
        return self._add_injury_obs(obs), info

    def step(self, action):
        # Scale actions by injury mask before passing to physics
        injured_action = action * self.injury_mask
        obs, reward, terminated, truncated, info = self.env.step(injured_action)
        info["injury_mask"] = self.injury_mask.copy()
        return self._add_injury_obs(obs), reward, terminated, truncated, info

    def _add_injury_obs(self, obs):
        return np.append(obs, self.injury_mask)