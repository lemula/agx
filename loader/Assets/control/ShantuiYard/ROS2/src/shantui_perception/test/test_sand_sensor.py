from math import inf, nan
from types import SimpleNamespace

import pytest
from shantui_perception import SandSensor, estimate_kg, toe_range


def test_scan_rejects_missing_and_spurious_returns():
    assert toe_range([1.9, 2., -1., nan, 2.2]) == 2.
    assert toe_range([1., 1.8, 2.2, 4., 0.]) == 2.
    for scan in ([-1.] * 5, [1., 2., 3.], [1., 2., .3, 6., inf]):
        with pytest.raises(RuntimeError):
            toe_range(scan)


def test_signed_wheel_speed_and_filter():
    m = SimpleNamespace(speed=.25, wheel_speed=.5, gamma=0., lift=.07, curl=.095,
                        split=0., left_n=24000., right_n=24000., curl_n=0.,
                        lip_height=.1, heel_height=.1, reach=5., x=.1, y=0., yaw=1.)
    sensor = SandSensor()
    assert sensor.update(m) == pytest.approx((5280., .05))
    m.speed, m.wheel_speed = -.5, -.7
    assert sensor.update(m)[1] == pytest.approx(.045)
    m.speed = nan
    with pytest.raises(RuntimeError):
        sensor.update(m)


def test_static_weighing():
    assert estimate_kg(46780.) == 0.
    assert estimate_kg(46780. + 66.8 * 935.) == pytest.approx(935.)
    with pytest.raises(RuntimeError):
        estimate_kg(1., scale=0.)
