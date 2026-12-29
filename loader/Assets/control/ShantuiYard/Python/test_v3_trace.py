"""Clock, command, segmentation and feature isolation tests for the four-axis logger."""
import json
import unittest

import numpy as np

from v3_trace import ACT, OBS, read_pairs, windows


def trial(n=10):
    logs, receipts = [], []
    for t in range(n + 1):
        terminal = t == n
        stage = 'Complete' if terminal else 'Cut'
        obs = dict.fromkeys(OBS, 0.)
        obs.update(stamp=dict(sec=t//100, nanosec=t%100*10**7), enabled=True, stop=False,
                   valid=True, clear=True, speed=.3, lift=.01, curl=.02, hopper_kg=800.)
        cmd = dict(stage=stage, done=terminal, hold=terminal, success=terminal, cycle=1, waiting=False,
                   speed=-(t+1)*.01, rate=min(t+1, 5)*.0002,
                   lift=.01+(t+1)*.0006, curl=.02-(t+1)*.001)
        logs.append(dict(tick=t, stage_pre='Cut', cycle_pre=1, obs=obs, cmd=cmd, sensor_ticks={'imu': t}))
        row = dict.fromkeys(OBS, '0')
        row.update(tick=str(t), stage=stage, cycle='1', accepted=str(int(not terminal)), lip_x='0', lip_z='0',
                   hits='0', traffic_hits='0', emergency='0', lift='.01', curl='.02', lip_y='0')
        row.update({k+'_cmd': '' if terminal else str(cmd[k]) for k in ACT})
        receipts.append(row)
    return logs, receipts


def join(logs, receipts):
    return read_pairs(map(json.dumps, logs), receipts)


class TraceTest(unittest.TestCase):
    def test_endpoints_signed_actions_and_no_truth(self):
        data = join(*trial(12))
        block = windows(*data[:-1])
        np.testing.assert_array_equal(block['tick'], [0, 5])
        np.testing.assert_allclose(block['target'], [[-.05, .001, .003, -.005], [-.1, .001, .003, -.005]])
        self.assertEqual(block['sent_100hz'].shape, (2, 5, 4))
        np.testing.assert_allclose(block['previous_command'][1], block['sent_100hz'][0, -1])
        self.assertTrue(block['mask'].all())
        self.assertNotIn('hopper_kg', block['observation_fields'])
        self.assertEqual(len(data[1]), 12)

    def test_transition_and_slew(self):
        logs, rows = trial()
        logs[3]['cycle_pre'] = 0
        logs[9]['cmd']['lift'] = .08
        rows[9]['lift_cmd'] = '.08'
        block = windows(*join(logs, rows)[:-1])
        np.testing.assert_array_equal(block['mask'], [[False]*4, [True, True, False, True]])

    def test_bounded_fit_and_stroke_lead(self):
        logs, rows = trial()
        logs[3]['cmd']['speed'] = -.03
        rows[3]['speed_cmd'] = '-.03'
        rows[2]['lift'] = '0'
        logs[2]['obs']['lift'] = 0.
        block = windows(*join(logs, rows)[:-1])
        self.assertLess(block['ramp_rmse'][0, 0], .01 / np.sqrt(5))
        self.assertAlmostEqual(block['endpoint_target'][0, 0], -.05)
        np.testing.assert_array_equal(block['mask'][0], [True, True, False, True])

    def test_invalid_observation_masks_both_sides(self):
        logs, rows = trial()
        logs[5]['obs']['valid'] = False
        self.assertFalse(windows(*join(logs, rows)[:-1])['mask'].any())

    def test_misalignment_or_intervention(self):
        for key, value in [('tick', '0'), ('lift', '.011'), ('left_n', '100'), ('lip_x', 'nan'),
                           ('speed_cmd', '0'), ('traffic_hits', '1'), ('accepted', '0')]:
            with self.subTest(key=key):
                logs, rows = trial()
                rows[2][key] = value
                with self.assertRaises(ValueError):
                    join(logs, rows)

    def test_incomplete_and_bad_time(self):
        logs, rows = trial()
        for a, b in [(logs[:-1], rows[:-1]), (logs, rows[:-1]), (logs + logs, rows + rows)]:
            with self.assertRaises(ValueError):
                join(a, b)
        logs[4]['sensor_ticks']['imu'] = 5
        with self.assertRaisesRegex(ValueError, 'Future'):
            join(logs, rows)
        logs[4]['sensor_ticks']['imu'] = 4
        logs[4]['obs']['stamp']['nanosec'] = 0
        with self.assertRaisesRegex(ValueError, 'timestamp'):
            join(logs, rows)

    def test_terminal_is_never_an_action(self):
        logs, rows = trial()
        rows[-1]['curl_cmd'] = '0'
        with self.assertRaisesRegex(ValueError, 'terminal'):
            join(logs, rows)

    def test_command_limits_even_when_both_logs_agree(self):
        logs, rows = trial()
        logs[4]['cmd']['speed'] = 2.1
        rows[4]['speed_cmd'] = '2.1'
        with self.assertRaisesRegex(ValueError, 'range'):
            join(logs, rows)


if __name__ == '__main__':
    unittest.main()
