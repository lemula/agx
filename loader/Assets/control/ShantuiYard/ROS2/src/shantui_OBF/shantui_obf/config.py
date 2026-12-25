"""Configuration shared by data collection, dream training, and runtime."""
from dataclasses import dataclass


@dataclass(frozen=True)
class OBFConfig:
    """Paper settings with Shantui-specific signal and mass calibration."""

    # The paper uses 15 ms samples.  Unity's 10 ms lockstep log is resampled
    # to this interval by the data collector.
    dt: float = 0.015
    hidden_size: int = 512
    mixtures: int = 3
    temperature: float = 1.1
    target_mass_kg: float = 800.0
    max_episode_seconds: float = 22.5
    action_delay_seconds: float = 0.225
    prime_fraction: float = 0.10
    speed_limit_mps: float = 1.6
    lift_rate_mps: float = 0.09
    curl_rate_mps: float = 0.14
    command_speed_limit_mps: float = 0.45
    command_lift_low: float = -0.048
    command_lift_high: float = 0.070
    command_curl_low: float = -0.035
    command_curl_high: float = 0.095
    # Keep policy-generated cylinder rates below the AGX electric-cylinder
    # envelope. The force shield in policy.py takes over gradually near 90 kN.
    policy_lift_rate_limit: float = 0.046
    policy_curl_rate_limit: float = 0.075

    @property
    def horizon(self) -> int:
        return max(1, round(self.max_episode_seconds / self.dt))

    @property
    def action_delay_steps(self) -> int:
        return max(1, round(self.action_delay_seconds / self.dt))
