"""Synthetic 100 Hz sensor records for the independent per-bite diagnostics."""
import csv
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from traction_report import analyze, main, raw_slip


def sample(i, stage='Probe', **extra):
    row = dict(tick=i, cycle=1, source='S01', receiver='H04', stage=stage, requested=8, delivered=0,
               wheel_speed=.40, speed=.40, slip=0., left_n=55000., right_n=52000., curl_n=24000.)
    row.update(extra)
    return row


def result(rows):
    return analyze(rows)[0]['cycles'][0]


class TractionAudit(TestCase):
    def test_slip_clamps_and_low_speed_gate(self):
        for wheel, speed, expected in [(.1,0.,0.),(-.2,.4,0.),(.4,.65,0.),(.4,-.1,1.),(.4,.1,.75)]:
            self.assertAlmostEqual(raw_slip(sample(1,wheel_speed=wheel,speed=speed)), expected)

    def test_filtered_and_raw_separate_peaks_and_runs(self):
        rows = [sample(i, speed=.2, slip=s) for i,s in enumerate([.35,.26,.25,.38,.37,.26])]
        bite = result(rows)
        self.assertEqual(bite['filtered_slip'], dict(peak=.38,total_s=.05,longest_s=.03))
        self.assertEqual(bite['raw_slip'], dict(peak=.5,total_s=.06,longest_s=.06))

    def test_signed_forces_and_across_cylinders(self):
        rows = [sample(i, 'Probe' if i<3 else 'Cut', left_n=-105000., curl_n=-109000.)
                for i in range(7)]
        rows[1]['left_n'] = -105001.
        rows[2]['right_n'] = 110000.
        rows[3]['curl_n'] = -109001.
        rows[5]['left_n'] = -120000.
        rows[5]['right_n'] = -125000.
        bite = result(rows)
        self.assertEqual(bite['any_overload'],dict(total_s=.04,longest_s=.03))
        self.assertEqual(bite['cylinders']['left_n'],dict(peak_n=120000.,total_s=.02,longest_s=.01))
        self.assertEqual(bite['cylinders']['curl_n'],dict(peak_n=109001.,total_s=.01,longest_s=.01))

    def test_low_progress_counts_only_whole_intervals_in_cut_and_fill(self):
        rows = [sample(0), sample(1, 'Cut')]
        rows += [sample(i+2, 'Fill', speed=v) for i,v in enumerate([0.]*82+[.4]*41+[0.]*80)]
        rows += [sample(len(rows)+i,'Breakout',speed=0.) for i in range(64)]
        self.assertEqual(result(rows)['low_progress'],
                         dict(windows=4,min_advance_m=0.,total_s=1.23,longest_s=.82))

    def test_fault_sample_keeps_sensor_overload_not_controller_defaults(self):
        rows = [sample(i, left_n=110000., slip=.32) for i in range(25)]
        rows.append(sample(25,'Fault',left_n=110000.))
        report,_ = analyze(rows)
        bite = report['cycles'][0]
        self.assertEqual(bite['any_overload']['longest_s'],.26)
        self.assertEqual(bite['filtered_slip']['longest_s'],.25)
        self.assertEqual((report['final_stage'],report['delivered']),('Fault',0))

    def test_separate_bites_skip_transfer_and_include_interrupted_work(self):
        rows = [sample(i, stage, left_n=115000.) for i, stage in enumerate(
            ('Probe','Cut','Fill','Breakout','Reverse','Weigh'))]
        rows += [sample(10,'ExitDock',left_n=130000.,delivered=1),
                 sample(15,cycle=2,delivered=1), sample(16,'Fault',cycle=2,delivered=1)]
        report,_ = analyze(rows)
        self.assertEqual(len(report['cycles']),2)
        self.assertEqual([b['any_overload']['longest_s'] for b in report['cycles']],[.04,0.])
        self.assertEqual(report['final_stage'],'Fault')
        self.assertEqual(report['delivered'],1)
        self.assertEqual(report['maxima']['overload_s'],.04)
        self.assertEqual(report['maxima']['cylinders_n']['left_n'],115000.)

    def test_no_bite_before_early_stop(self):
        report, data = analyze([sample(0,'Prepare'),sample(5,'Fault')])
        self.assertFalse(data)
        self.assertEqual(report['cycles'],[])

    def test_refuse_sparse_incomplete_or_invalid_records(self):
        for rows in [[sample(1), sample(3)], [sample(0),sample(2,'Fault')],
                     [sample(1),sample(2,'Fill')], [sample(0),sample(1,'Probe',source='S02')],
                     [sample(1,slip=1.5)], [dict(tick=0,stage='Probe')]]:
            with self.subTest(rows=rows), self.assertRaises(ValueError):
                analyze(rows)

    def test_cli_labels_fault_and_full_independently(self):
        with TemporaryDirectory() as tmp:
            trace, old, output = [Path(tmp)/name for name in ('run.csv','base.csv','out.json')]
            for f,stage in [(trace,'Full'),(old,'Fault')]:
                with f.open('w') as data:
                    csvfile = csv.DictWriter(data, fieldnames=sample(0).keys())
                    csvfile.writeheader()
                    csvfile.writerows([sample(0,'Prepare'),sample(1,stage)])
            with patch.object(sys,'argv',['report',str(trace),'--baseline',str(old),'--output',str(output)]):
                main()
            report = json.loads(output.read_text())
            self.assertEqual(report['run']['final_stage'],'Full')
            self.assertEqual(report['baseline']['final_stage'],'Fault')
            self.assertNotIn('passed', report['baseline'])
