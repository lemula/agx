"""100 Hz physical protection and control tests, independent of Unity."""
from types import SimpleNamespace

import pytest

from shantui_scoop import Scoop
from shantui_scoop.gravel import GravelControl

NOMINAL = SimpleNamespace(left_n=35000., right_n=32000., curl_n=10000.)
RATES = False, .42, .036, .035


def test_recessed_face_reduces_probe_speed_and_counts_late_contact():
    gravel = GravelControl(.94)
    assert gravel.probe(0.) == .52
    assert gravel.probe(.47) < gravel.probe(.30) < gravel.probe(.26)
    gravel.contact(.17)
    assert not gravel.limit(.08, RATES)[0]
    assert gravel.limit(.12, RATES)[0]
    gravel.contact(.44)
    assert gravel.limit(0., RATES)[0]
    flat = GravelControl(.66)
    assert flat.probe(.10) == .41
    assert flat.limit(.1, RATES) == RATES


@pytest.mark.parametrize('name', ['left_n','right_n','curl_n'])
def test_single_cylinder_pre_limit_with_no_slip_and_slow_release(name):
    m = SimpleNamespace(**vars(NOMINAL))
    setattr(m, name, -102000.)
    gravel = GravelControl(.93)
    for _ in range(5):
        gravel.observe(m, 0.)
    engage, v, lift, curl = gravel.limit(.08, RATES)
    assert engage and 0. < v < .26 and 0. < lift < .036 and 0. < curl <= .035
    assert gravel.loss == 0. and gravel.stress > .5
    gravel.observe(NOMINAL, 0.)
    assert v < gravel.limit(.08, RATES)[1] < .30
    for _ in range(90):
        gravel.observe(NOMINAL, 0.)
    assert gravel.limit(.08, RATES)[1] == pytest.approx(.52)


def test_spin_and_force_are_independent_and_combined_limits_reduce_stroke():
    gravel = GravelControl(.86)
    for _ in range(6):
        gravel.observe(NOMINAL, .55)
    engage, v, lift, curl = gravel.limit(.3, RATES)
    assert engage and v < .1 and lift > .036 and gravel.stress == 0.
    for _ in range(6):
        gravel.observe(SimpleNamespace(left_n=106000., right_n=97000., curl_n=0.), .55)
    both = gravel.limit(.3, RATES)
    assert both[1] < .1 and both[2] < lift and both[3] < curl


@pytest.mark.parametrize('slope', [.1, 1.20, float('nan')])
def test_invalid_measured_slope(slope):
    with pytest.raises(ValueError):
        GravelControl(slope)


def test_gravel_preserves_hard_stall_and_overload_interlocks():
    scoop = Scoop(None)
    scoop.stage = 'Scan'
    scoop.set_entry(-.033, .9, GravelControl(.9))
    scoop.stage = 'Fill'
    scoop.stall = 126
    scoop.progress_at = scoop.progress_time = scoop.contact_lip = scoop.contact_rear = 0.
    scoop.lip = .45
    m = SimpleNamespace(left_n=106000., right_n=97000., curl_n=0., gamma=0., split=0.,
                        speed=0., reach=5., lift=-.048, wheel_speed=.45, curl=-.034,
                        lip_height=.06, heel_height=.06, x=-12., y=-2., yaw=1.57)
    with pytest.raises(RuntimeError, match='Stalled'):
        scoop._fill(m)
    for _ in range(25):
        scoop._observe(m)
    with pytest.raises(RuntimeError, match='overload'):
        scoop._observe(m)
