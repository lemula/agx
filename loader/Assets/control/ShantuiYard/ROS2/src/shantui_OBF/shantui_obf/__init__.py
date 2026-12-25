"""World-model and PPO automatic bucket-filling controller.

The package follows Eriksson et al. (2024) while keeping the Shantui
integration small.  The world model and policy only own the loading phase.
Approach, exit, weighing, navigation, and safety interlocks remain in the
existing ShantuiYard mission.
"""

from .config import OBFConfig
from .signals import OBFAction, OBFObservation, ObservationEncoder, action_to_command

__all__ = [
    "OBFAction",
    "OBFConfig",
    "OBFObservation",
    "ObservationEncoder",
    "action_to_command",
]
