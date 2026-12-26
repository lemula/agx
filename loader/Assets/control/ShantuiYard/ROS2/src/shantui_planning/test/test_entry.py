"""Map and kinematic checks for the replaceable per-pass planner."""
from math import pi
from types import SimpleNamespace

import pytest

from shantui_planning.entry import EntryPlanner, GravelFace


def frame(toe=lambda x: 2.2, slope=.66, center=0.):
    return SimpleNamespace(
        tick=200, face_tick=200, face_source='S01' if center else 'S02', y=-5.,
        profile=[SimpleNamespace(x=center+i/5, toe_y=toe(i/5), height=1.6, slope=slope)
                 for i in range(-19, 20)])


def test_opposite_voids_produce_opposite_gates_without_a_lane_schedule():
    planner = EntryPlanner()
    for side in [-1., 1.]:
        m = frame(lambda x: 2.2 if side*x > 1.1 else 2.7)
        planner.survey(m, 'S02', .05)
        x = planner.gate('S02', 0., .05)
        assert 2.1 <= side*x <= 2.55
        assert planner.gate('S02', 0., -2.55) == x
        assert planner.gate('S01', -12.3, -12.25) == -12.25


def test_reuse_a_supported_recess_when_shoulders_are_invisible():
    planner = EntryPlanner()
    m = frame(lambda x: 2.69)
    m.profile = [p for p in m.profile if abs(p.x) < 1.2]
    planner.survey(m, 'S02', .05)
    assert abs(planner.gate('S02', 0., 2.55)) < .5


@pytest.mark.parametrize('slope,stroke', [(.32, -.0365), (.66, -.035), (1., -.032)])
@pytest.mark.parametrize('sign', [-1., 1.])
def test_entry_line_intersects_gate_and_rolls_back_on_steeper_face(slope, stroke, sign):
    m = frame(lambda x: 2.5+sign*.06*x, slope, -12.3)
    e = EntryPlanner().refine(m, 'S01', -12.3, -12.3, 2.5)
    assert e.line(m.y) == pytest.approx(-12.3)
    assert e.line(2.5) == pytest.approx(e.x)
    assert 0. < sign*(e.yaw-pi/2) <= .01601
    assert (e.x+12.3)*sign < 0.
    assert e.curl == pytest.approx(stroke) and -.0365 <= e.curl <= -.032


@pytest.mark.parametrize('issue', ['stale','wrong','sparse','hole','unordered','invalid','mismatch'])
def test_no_cut_on_missing_inconsistent_or_stale_data(issue):
    m = frame()
    if issue == 'stale':
        m.face_tick -= 1
    if issue == 'wrong':
        m.face_source = 'S01'
    if issue == 'sparse':
        m.profile = m.profile[:9]
    if issue == 'hole':
        m.profile = [p for p in m.profile if abs(p.x) >= .4]
    if issue == 'unordered':
        m.profile.reverse()
    if issue == 'invalid':
        m.profile[0].slope = float('nan')
    with pytest.raises(RuntimeError):
        EntryPlanner().refine(m, 'S02', .05, 0., 3. if issue == 'mismatch' else 2.2)


def test_crossing_an_older_spill_strip_is_penalized_after_two_visits():
    planner = EntryPlanner()
    planner.survey(frame(), 'S02', .05)
    m = frame(lambda x: 2.20 if x > 1.2 else 2.65)
    planner.survey(m, 'S02', -2.50)
    assert planner.gate('S02', 0., -2.55) >= 2.5


def test_monitor_rejects_a_shift_or_occlusion_after_commit():
    planner = EntryPlanner()
    entry = planner.refine(frame(), 'S02', .05, 0., 2.2)
    m = frame(lambda x: 2.22)
    m.tick = m.face_tick = 220
    planner.monitor(m, 'S02', entry)
    for row in m.profile:
        row.toe_y += .50
    with pytest.raises(RuntimeError, match='changed'):
        planner.monitor(m, 'S02', entry)
    m.profile.clear()
    with pytest.raises(RuntimeError, match='Missing'):
        planner.monitor(m, 'S02', entry)


def test_steep_recut_prefers_supported_shoulder_over_disturbed_center():
    planner = EntryPlanner()
    m = frame(lambda x: 2.64, slope=.82)
    for x in (.05, -2.50, 2.55):
        planner.survey(m, 'S02', x)
    assert planner.gate('S02', 0., .05) == pytest.approx(-2.5)
    # A flank without support is never selected merely for its clearance.
    m.profile = [p for p in m.profile if p.x > -1.2]
    planner.survey(m, 'S02', 2.55)
    assert planner.gate('S02', 0., .05) > 2.


@pytest.mark.parametrize('gradient', [-.04, -.003, 0., .003, .04])
def test_gravel_normal_rejects_low_edges_and_corrects_the_blade_offset(gradient):
    center = -12.3
    m = frame(lambda x: 2.7+gradient*x, slope=.93, center=center)
    for r in m.profile:
        if r.x-center < -.90:
            r.toe_y = 2.06
            r.height = .42
    planner = EntryPlanner({'S01': GravelFace()})
    e = planner.refine(m, 'S01', center, center, 2.46)
    assert e.line(m.y) == pytest.approx(center)
    assert e.line(e.y)-e.x == pytest.approx(.05)
    assert e.yaw-pi/2 == pytest.approx(max(-.006, min(.006, gradient)), abs=1.e-6)
    assert e.curl == pytest.approx(-.0323)


def test_gravel_avoids_a_central_ridge_even_when_its_sides_have_support():
    center = -12.3
    m = frame(lambda x: 2.2 if abs(x) <= .21 else 2.7, slope=.93, center=center)
    planner = EntryPlanner({'S01': GravelFace()})
    planner.survey(m, 'S01', center+2.55)
    assert abs(planner.gate('S01', center, center)-center) > 1.1
    with pytest.raises(RuntimeError, match='gravel face'):
        planner.refine(m, 'S01', center, center, 2.47)
    # Missing shoulders must not turn a rejected centre into the fallback target.
    m.profile = [r for r in m.profile if abs(r.x-center) < 1.01]
    planner.survey(m, 'S01', center)
    with pytest.raises(RuntimeError, match='No supported'):
        planner.gate('S01', center, center)


def test_gravel_geometry_does_not_change_dry_sand_or_observation_freshness():
    m = frame(lambda x: 2.5+.05*x, slope=.82)
    planner = EntryPlanner({'S01': GravelFace()})
    assert planner.refine(m, 'S02', 0., 0., 2.5) == EntryPlanner().refine(m, 'S02', 0., 0., 2.5)
    with pytest.raises(RuntimeError, match='current pile'):
        planner.refine(m, 'S01', -12.25, -12.3, 2.5)
