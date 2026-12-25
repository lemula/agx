import pytest

from shantui_obf.perturb import NoisyAdmittance


def test_zero_noise_matches_deterministic_law():
    from shantui_scoop import admittance
    noisy = NoisyAdmittance(0., seed=7)
    args = (.4, .25, .1, False, True)
    assert noisy(*args) == admittance(*args)


def test_noise_is_repeatable_and_bounded():
    args = (.4, .25, .1, False, True)
    first = NoisyAdmittance(.1, seed=19)
    second = NoisyAdmittance(.1, seed=19)
    assert first(*args) == second(*args)
    _, feed, lift, curl = first(*args)
    assert 0. <= feed <= .45
    assert 0. <= lift <= .09
    assert 0. <= curl <= .14


def test_noise_rejects_unbounded_std():
    with pytest.raises(ValueError):
        NoisyAdmittance(.51)
