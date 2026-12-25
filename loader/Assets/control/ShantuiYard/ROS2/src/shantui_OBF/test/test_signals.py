from types import SimpleNamespace

import numpy as np
import pytest

from shantui_obf.config import OBFConfig
from shantui_obf.signals import (OBFObservation, ObservationEncoder,
                                 action_to_command, observation_from_state)


def state():
    return SimpleNamespace(curl=.02, lift=.01, curl_n=1200., left_n=24000.,
                           right_n=25000., speed=.2, wheel_speed=.24)


def test_yard_state_mapping_and_bounded_encoding():
    observation = observation_from_state(state())
    assert observation == OBFObservation(.02, .01, 1200., 24500., .2, .24)
    encoded = ObservationEncoder().encode(observation)
    assert encoded.shape == (6,)
    assert np.all(encoded <= 1.) and np.all(encoded >= -1.)


def test_action_integrates_existing_cylinder_interface():
    config = OBFConfig()
    speed, lift, curl = action_to_command((1., -1., .5), observation_from_state(state()), config=config)
    assert speed == pytest.approx(.225)
    assert lift < .01
    assert curl > .02
    assert config.command_lift_low <= lift <= config.command_lift_high
    assert config.command_curl_low <= curl <= config.command_curl_high
