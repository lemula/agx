from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from v3_cycle_player import shock_groups
from v3_cycle_readout import peak_ticks, stroke_detail
from v3_cycle_run import digest
from v3_cycle_shock import ANCHOR, MODES


class PeakClockTests(TestCase):
    def setUp(self):
        self.info = dict(lift_tick=7,lift_mm=.82356,curl_tick=3,curl_mm=.01)
        self.frames = {k:dict(tick=k,accepted='1',lift='.07',curl='.112',lift_cmd='.0702',
                              curl_cmd='.11221',speed='1.5',left_n='110584',right_n='110580',curl_n='-15900')
                       for k in range(11)}
        self.frames[3]['curl'] = '.11201'
        self.frames[6]['lift_cmd'] = '.07000215'
        self.frames[7]['lift'] = '.06917644'

    def test_non_policy_tick_uses_exact_preceding_command(self):
        ranges = peak_ticks(self.info,11)
        rows = stroke_detail(self.info,ranges,self.frames)
        self.assertEqual(rows['lift']['start'],1)
        self.assertEqual(rows['lift']['tick'],7)
        self.assertEqual(rows['lift']['samples'][6],[-.82356,.00215,1.5,110584.,110580.,-15900.])
        self.assertEqual(rows['curl']['samples'][2][0],.01)
        self.assertEqual(rows['curl']['target_mm'],112)
        self.assertEqual(len(rows['curl']['samples']),10)

    def test_pre_action_receipt_and_magnitude_are_required(self):
        ranges = peak_ticks(self.info,11)
        with self.assertRaises(ValueError):
            stroke_detail(dict(self.info,lift_mm=.823),ranges,self.frames)
        self.frames[6]['accepted'] = '0'
        with self.assertRaises(ValueError):
            stroke_detail(self.info,ranges,self.frames)

    def test_missing_carry_window_never_filled(self):
        self.assertEqual(peak_ticks(dict(lift_mm=None,curl_mm=None),400),{})
        self.assertEqual(stroke_detail({}, {}, {}),{})
        with self.assertRaises(ValueError):
            peak_ticks(dict(lift_mm=0.),400)
        with self.assertRaises(ValueError):
            peak_ticks(dict(lift_tick=9,lift_mm=0.),9)

    def test_peak_context_is_one_second(self):
        windows = peak_ticks(dict(lift_tick=4527,lift_mm=.82356),9000)
        self.assertEqual(windows['lift'],range(4477,4578))


class LocalReplayTests(TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.records = {}
        self.report = dict(cases={})
        for k in [f'p{i:02}' for i in range(12)]+[ANCHOR]:
            block = self.records[k] = {}
            parts = {}
            for arm in MODES:
                folder = Path(tmp.name)/arm
                folder.mkdir(exist_ok=True)
                path = folder/(k+'.index.json')
                path.write_text(arm+k)
                block[arm] = (dict(name=k, passed=False, ticks=101, unity=1), folder)
                parts[arm] = dict(passed=False, steps=101, status=1, archive=digest(path))
            if k == ANCHOR:
                self.report['anchor'] = dict(modes=parts)
            else:
                self.report['cases'][k] = dict(modes=parts)

    def test_anchor_and_failures_stay_visible(self):
        groups = shock_groups(self.records, self.report)
        self.assertEqual(next(iter(groups)), ANCHOR)
        self.assertEqual(list(groups[ANCHOR]), list(MODES))
        self.assertEqual(sum(map(len, groups.values())), 52)
        self.assertEqual(groups[ANCHOR]['off'][1], ANCHOR)

    def test_crossed_assignments_rejected(self):
        self.records[ANCHOR]['off'] = self.records[ANCHOR]['steady']
        with self.assertRaises(ValueError):
            shock_groups(self.records, self.report)

    def test_pooled_anchor_rejected(self):
        self.report['cases'][ANCHOR] = self.report['anchor']
        with self.assertRaises(ValueError):
            shock_groups(self.records, self.report)
