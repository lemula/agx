"""Independent V3 single-bucket AGX material and contact audit.

Read-only, offline. No native truth is an input to the control or reward code.
The dispatch label names a station contract. Only voxel measurements identify
the physical assignment for the comparisons below.
"""
import csv
from pathlib import Path

import numpy as np


# Independent readback expectations, in the order of PROPERTIES, at each voxel.
PROPERTIES = ('density', 'friction_deg', 'cohesion_pa', 'young_pa', 'compression_index',
              'particle_cohesion_pa', 'particle_friction')
PROFILES = {
    'sand': (1474, 39.00124, 0, 4500000, .05, 0, .3),
    'rock': (1474, 43.99743, 0, 4600000, .025, 0, .4),
    'dirt': (1474, 39.98099, 2100, 6500000, .11, 2500, .4),
    'wet': (1474, 33.00237, 5000, 4000000, .05, 15000, .3),
    'lime': (1400, 45.26367, 0, 10000000, .05, 0, .7),
}
_TOL = (.01, .01, .01, 2., 1e-5, .01, 1e-5)
_SITE_X = {'S01': -12.3, 'S02': 0.}
_SAMPLES = [(dx, z) for dx in (-.9, 0., .9) for z in (2.6, 3.2, 5.5)] + [(0., 0.)]
_GRID = [(s, dx, z) for s in _SITE_X for dx, z in _SAMPLES]
_BASE = ('station', 'x', 'z', 'height_m', *PROPERTIES[:3])
_DETAIL = ('tick', 'source', 'zone', *_BASE, *PROPERTIES[3:], 'compaction', 'occupancy')
_FORCE = ('tick', 'force_x', 'force_y', 'force_z', 'contact_n', 'separation_n', 'deformation_n',
          'inner_kg', 'total_kg', 'penetration_valid', 'penetration_n')
_COMMAND = ('speed_cmd', 'rate_cmd', 'lift_cmd', 'curl_cmd')
# Diagnostics only. The common-command response below requires exact equality.
# Float32 round-trip envelopes in m/s, rad/s, m and m.
_CMD_TOL = np.array([2e-7, 5e-8, 5e-8, 3e-8])
_SCALE = np.array([2., .30, .0042, .00575])  # speed, hinge rate, lift and curl increments


def _require(ok, message):
    if not ok:
        raise ValueError(message)


def _file(prefix, suffix):
    return Path(f'{prefix}.{suffix}')


def _rows(prefix, suffix, fields):
    with _file(prefix, suffix).open(newline='', encoding='utf-8-sig') as f:
        reader = csv.DictReader(f)
        _require(reader.fieldnames == list(fields), f'Unexpected {suffix} fields')
        rows = list(reader)
        _require(all(None not in r and None not in r.values() for r in rows), f'Broken {suffix} row')
        return rows


def _check_scan(prefix, tick):
    """The second grid is acquired after the first scan step, before approaching."""
    path = _file(prefix, 'exec.csv')
    if not path.is_file():
        return False
    expected = None
    seen = False
    with path.open(newline='', encoding='utf-8-sig') as f:
        for k, r in enumerate(csv.DictReader(f)):
            _require(r['tick'] == str(k) and r['cycle'] == '1' and r['accepted'] in ('0', '1'),
                     'Wrong material-trial clock or cycle')
            seen = True
            if r['accepted'] == '1' and r['stage'] in ('Scan', 'Approach', 'Probe'):
                expected = k + 1
                break
    _require(seen and expected == tick, 'Wrong or missing settled grid')
    return True


def _profile(row, code):
    values = [float(row[key]) for key in PROPERTIES]
    _require(all(abs(got - ref) < tol for got, ref, tol in zip(values, PROFILES[code], _TOL)),
             f'Wrong native {code} material at {row["station"]} x={row["x"]} z={row["z"]}')
    return dict(zip(PROPERTIES, values))


def verify(prefix: Path, site: str, medium: str, height: float) -> dict:
    """Check both heaps and both aprons. Never require contact or a successful task."""
    _require(site in _SITE_X and medium in PROFILES and .90 <= height <= 1.10, 'Invalid assignment')
    other = 'S02' if site == 'S01' else 'S01'
    # Opposite patch retains its ordinary material unless that would duplicate
    # the target profile, in which case use the ordinary crossed assignment.
    control = 'sand' if other == 'S02' else 'rock'
    if control == medium:
        control = 'rock' if control == 'sand' else 'sand'
    fixture = _rows(prefix, 'fixture.csv', _BASE)
    detail = _rows(prefix, 'medium.csv', _DETAIL)
    _require(len(fixture) == 18 and len(detail) in (20, 40), 'Incomplete material grid')
    initial = [r for r in detail[:20] if r['zone'] == 'heap']
    _require(fixture == [{key: r[key] for key in _BASE} for r in initial], 'Mismatched fixture copies')
    approach = int(detail[20]['tick']) if len(detail) == 40 else None
    _require(approach is None or approach > 0, 'Invalid settled grid tick')
    checked = _check_scan(prefix, approach)
    states = []
    for offset in range(0, len(detail), 20):
        phase = []
        for (station, dx, z), r in zip(_GRID, detail[offset:offset+20]):
            _require(r['tick'] == str(0 if offset == 0 else approach) and r['source'] == site
                     and r['station'] == station and abs(float(r['x']) - _SITE_X[station] - dx) < 2e-5
                     and abs(float(r['z']) - z) < 2e-5, 'Missing, duplicate or mismatched voxel')
            h = float(r['height_m'])
            if z == 0.:
                _profile(r, 'sand')
                _require(r['zone'] == 'lane' and abs(h) < .002 and r['compaction'] == r['occupancy'] == '',
                         'Invalid approach apron')
                continue
            _profile(r, medium if station == site else control)
            compact, occupied = float(r['compaction']), float(r['occupancy'])
            _require(r['zone'] == 'heap' and .1 < h <= 2.5 and 0 < compact <= 2 and
                     0 <= occupied <= 2, 'Invalid surface voxel')
            if not offset:
                # Allow two heightmap quantizations on a 4 m range. This check
                # precedes stepping. Natural settling is recorded independently.
                _require(abs(h - .66 * (z-2.2) * height) < .0003 and abs(compact - 1.) < 1e-5,
                         'Unexpected initial geometry or compaction')
            if station == site:
                phase.append((h, compact, occupied))
        _require(any(point[2] > 0 for point in phase), 'No occupied heap surface')
        states.append(np.asarray(phase))
    response = None
    if approach is not None:
        changes = np.abs(states[1] - states[0]).max(axis=0)
        response = dict(zip(('height_m', 'compaction', 'occupancy'), changes.tolist()))
    measured = _profile(next(r for r in initial if r['station'] == site), medium)
    return dict(site=site, medium=medium, height=float(height), other_medium=control, **measured,
                approach_tick=approach, checked_execution=checked, grids=len(states),
                max_change_to_approach=response, initial_compaction=float(states[0][:, 1].mean()),
                initial_occupancy_range=[float(states[0][:, 2].min()), float(states[0][:, 2].max())])


def _native(prefix):
    with _file(prefix, 'contact.csv').open(encoding='utf-8-sig') as f:
        _require(f.readline().strip() == ','.join(_FORCE), 'Unexpected contact audit fields')
        a = np.loadtxt(f, delimiter=',', comments=None, ndmin=2)
    _require(len(a) > 0 and a.shape[1] == len(_FORCE) and np.isfinite(a).all() and
             np.array_equal(a[:, 0], np.arange(len(a))), 'Missing or invalid contact frame')
    _require((a[:, 4:] >= 0).all() and (a[:, 7] <= a[:, 8]+1e-5).all() and
             np.isin(a[:, 9], (0, 1)).all() and (a[a[:, 9] == 0, 10] == 0).all() and
             np.allclose(np.linalg.norm(a[:, 1:4], axis=1), a[:, 4], rtol=2e-6, atol=1e-5),
             'Inconsistent native force, validity or mass')
    return a


def _first(mask):
    hits = np.flatnonzero(mask)
    return int(hits[0]) if hits.size else None


def _onset(a):
    # A digging response can predate the controller's filtered contact flag.
    # Use the earliest of the four native force norms as a common censoring rule.
    return _first((a[:, (4, 5, 6, 10)] >= 1.).any(axis=1))


def contact(prefix: Path) -> dict:
    """Summarise raw AGX diagnostics, not a measured cutting resistance or payload."""
    a = _native(prefix)
    return dict(frames=len(a), native_1n=_onset(a), penetration_1n=_first(a[:, 10] >= 1.),
                contact_1n=_first(a[:, 4] >= 1.), penetration_peak_n=float(a[:, 10].max()),
                contact_peak_n=float(a[:, 4].max()), inner_peak_kg=float(a[:, 7].max()),
                total_peak_kg=float(a[:, 8].max()))


def _execution(prefix, n):
    """All commands are real Drive receipts. Row k measures state before command k."""
    cmd = np.empty((n-1, 4))
    pose = np.empty((n, 5))
    cut = None
    count = 0
    with _file(prefix, 'exec.csv').open(newline='', encoding='utf-8-sig') as f:
        for k, r in enumerate(csv.DictReader(f)):
            last = k == n-1
            _require(k < n and r['tick'] == str(k) and r['cycle'] == '1' and
                     r['accepted'] == ('0' if last else '1'), 'Contact and command clocks differ')
            pose[k] = [r[key] for key in ('lip_z', 'speed', 'wheel_speed', 'lift', 'curl')]
            if last:
                _require(all(r[key] == '' for key in _COMMAND), 'Unexpected terminal Drive receipt')
            else:
                cmd[k] = [r[key] for key in _COMMAND]
                if r['stage'] == 'Cut' and cut is None:
                    cut = k
            count += 1
    _require(count == n and np.isfinite(cmd).all() and np.isfinite(pose).all(),
             'Truncated or invalid execution trace')
    return cmd, pose, cut


def _trial(prefix):
    forces = _native(prefix)
    cmd, pose, cut = _execution(prefix, len(forces))
    with _file(prefix, 'csv').open(newline='', encoding='utf-8-sig') as f:
        r = next(csv.DictReader(f), None)
        _require(r and r['tick'] == '0' and r['source'] in _SITE_X, 'Missing trial context')
        scene = (r['source'], r['receiver'], int(r['sensor_seed']),
                 *(float(r[k]) for k in ('start_x', 'start_y', 'start_yaw')))
    rows = _rows(prefix, 'medium.csv', _DETAIL)
    grid = [float(r['height_m']) for r in rows if r['station'] == scene[0] and r['zone'] == 'heap']
    _require(len(grid) in (9, 18) and np.isfinite(grid).all() and
             all(r['source'] == scene[0] for r in rows), 'Wrong paired grid')
    with np.load(_file(prefix, 'shadow.npz'), allow_pickle=False) as shadow:
        tick = shadow['tick']
        obs = shadow['observation']
        actions = shadow['action'] if 'action' in shadow else None
        goals = shadow['goals'] if 'goals' in shadow else None
        # A rejected final physical step may have no sensor observation.
        end = len(forces)
        _require(any(np.array_equal(tick, np.arange(0, n, 5)) for n in (end-1, end))
                 and obs.shape == (len(tick), 160) and np.isfinite(obs).all() and
                 np.isin(obs[:, 120], (0, 1)).all(), 'Invalid observation grid')
        if actions is not None:
            _require(actions.shape == (len(tick), 4) and (np.abs(actions) <= 1.).all(),
                     'Invalid policy action grid')
        if goals is not None:
            _require(actions is not None and goals.shape == (len(tick), 2) and
                     np.isfinite(goals).all() and ((goals >= 0.) & (goals <= 1.25)).all(),
                     'Invalid policy goal grid')
        keys = ('nominal_sha256',) if actions is None else ('nominal_sha256', 'actor_sha256', 'sample')
        _require(all(k in shadow for k in keys), 'Missing shadow identity')
        identity = tuple(shadow[k].item() for k in keys)
    active = _first(obs[:, 120] == 1.)
    return dict(force=forces, cmd=cmd, pose=pose, onset=_onset(forces), scene=scene, grid=np.array(grid),
                obs=obs, action=actions, identity=identity, cut=cut, goals=goals,
                active=None if active is None else int(tick[active]))


def _window(trial, steps):
    # Align to this arm's native onset. The two existing lanes both face world +Z.
    start = trial['onset']
    stop = start + steps
    force = trial['force'][start:stop]
    valid = force[:, 9] == 1.
    diff = trial['pose'][stop] - trial['pose'][start]
    return dict(lip_z_change_m=float(diff[0]), speed_change_mps=float(diff[1]),
                wheel_change_mps=float(diff[2]), lift_change_m=float(diff[3]), curl_change_m=float(diff[4]),
                penetration_samples=int(valid.sum()),
                penetration_mean_n=float(force[valid, 10].mean()) if valid.any() else None,
                contact_peak_n=float(force[:, 4].max()))


def _snapshot(trial, anchor, offset):
    """Physical state at k and the most recent 20 Hz decision at or before k."""
    if anchor is None:
        return None
    k = anchor + offset
    j = k // 5
    if k < 0 or k >= len(trial['pose']) or j >= len(trial['obs']):
        return None
    x = trial['obs'][j]
    active = bool(x[120])
    valid = active and trial['goals'] is not None
    # The goal head also outputs placeholders off contact. Never interpret those
    # as active targets or search backwards for an earlier valid goal.
    proposal = None if trial['action'] is None else (trial['action'][j]*_SCALE).tolist()
    return dict(tick=k, decision_tick=j*5, active=active, goal_valid=valid,
                prediction_m=float(trial['goals'][j, 0]) if valid else None,
                goal_m=float(trial['goals'][j, 1]) if valid else None,
                proposal_si=proposal, speed_mps=float(trial['pose'][k, 1]),
                lip_z_change_m=float(trial['pose'][k, 0] - trial['pose'][anchor, 0]),
                observed_lip_peak_m=float(x[97]*1.25) if active else None,
                observed_lip_now_m=float(x[98]*1.25) if active else None)


def _timeline(a, b, key, common):
    # Each arm has its own anchor; the first Cut receipt is a 100 Hz transition
    # and can precede the first policy decision with an active contact bit.
    samples = {}
    for offset in (-50, 0, 25, 50, 100):
        left, right = (_snapshot(t, t[key], offset) for t in (a, b))
        difference = fixed = None
        if left is not None and right is not None:
            fixed = max(left['tick'], right['tick']) <= common
            if left['goal_valid'] and right['goal_valid']:
                difference = right['goal_m'] - left['goal_m']
        samples[str(offset*10)] = dict(a=left, b=right, exact_commands_to_state=fixed,
                                      goal_b_minus_a_m=difference)
    return samples


def paired_prefix(prefix_a: Path, prefix_b: Path) -> dict:
    """Report differences after verify(), without assigning cause or passing a task.

    Censor the two input histories BEFORE the earlier native response. A difference
    may reflect settling, stochastic physics or a context mismatch. Even equality
    on the sampled grids cannot exclude differences elsewhere in the pile.
    Native and Cut time lines use signed millisecond offsets. Proposals are
    pre-protection [m/s, rad/s, m, m], with increments for the last two axes.
    """
    a, b = _trial(prefix_a), _trial(prefix_b)
    onsets = [a['onset'], b['onset']]
    n = min(len(a['cmd']), len(b['cmd']))
    gap = np.abs(a['cmd'][:n] - b['cmd'][:n])
    change = _first((gap > 0).any(axis=1))
    over = _first((gap > _CMD_TOL).any(axis=1))
    common = n if change is None else change
    size = min(len(a['obs']), len(b['obs']))
    diff = np.abs(a['obs'][:size] - b['obs'][:size])
    changed = _first((diff > 0).any(axis=1))
    pre = decisions = identical_obs = identical_policy = identical_receipts = peak = fixed = None
    windows = {}
    if None not in onsets:
        pre = min(onsets)
        decisions = (pre + 4) // 5
        _require(decisions <= size, 'Missing observation before native contact')
        if decisions:
            peak = float(np.max(diff[:decisions]))
            identical_obs = peak == 0.
            identical_receipts = common >= pre
            if a['action'] is not None and b['action'] is not None:
                identical_policy = np.array_equal(a['action'][:decisions], b['action'][:decisions])
        # An accepted command at k influences frame k+1. Thus the state at the
        # first unequal command still belongs to the exact fixed-command prefix.
        fixed = max(0, common - max(onsets))
        for length in sorted({25, 50, 100, fixed}):
            if length and all(r['onset'] + length < len(r['force']) for r in (a, b)):
                windows[str(length*10)] = dict(exact_commands=length <= fixed,
                                               a=_window(a, length), b=_window(b, length))
    grid = np.abs(a['grid'][:9] - b['grid'][:9])
    settled = None
    if len(a['grid']) == len(b['grid']) == 18:
        settled = float(np.max(np.abs(a['grid'][9:] - b['grid'][9:])))
    return dict(same_station_seed_start=a['scene'] == b['scene'],
                same_shadow_context=a['identity'] == b['identity'],
                initial_height_gap_m=float(grid.max()), approach_height_gap_m=settled,
                native_onsets=onsets, prefix_ticks=pre, prefix_decisions=decisions,
                identical_inputs=identical_obs, input_max_abs=peak, identical_actions=identical_policy,
                identical_receipts=identical_receipts, first_input_difference=None if changed is None else changed*5,
                first_input_columns=[] if changed is None else np.flatnonzero(diff[changed] > 0).tolist(),
                first_receipt_difference=change, first_receipt_over_tolerance=over,
                receipt_tolerance_si=_CMD_TOL.tolist(), identical_receipt_ticks=common,
                fixed_post_onset_s=None if fixed is None else fixed/100., response_ms=windows,
                cut_ticks=[a['cut'], b['cut']], first_active_ticks=[a['active'], b['active']],
                native_ms=_timeline(a, b, 'onset', common), cut_ms=_timeline(a, b, 'cut', common))
