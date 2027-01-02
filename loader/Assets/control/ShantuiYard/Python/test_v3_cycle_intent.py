from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from v3_cycle_intent import ALPHA, D_INITIAL, before_stop, compare, describe, settle, summarize
from v3_cycle_intent import digest, patch_record


class TargetDynamics(unittest.TestCase):
    def test_patch_audit_uses_extension_free_identifier_and_requires_exact_hash(self):
        with TemporaryDirectory() as temp:
            src = Path(temp)/'frozen-R-dirt.json'
            src.write_text('{"label":"frozen"}')
            proof = {'records':{'frozen-R-dirt':digest(src)}}
            self.assertEqual(patch_record(src, proof), {'label':'frozen'})
            with self.assertRaises(ValueError):
                patch_record(src, {'records':{'other':digest(src)}})
            src.write_text('{"label":"wrong"}')
            with self.assertRaises(ValueError):
                patch_record(src, proof)

    def test_constant_head_can_move_without_any_online_update(self):
        curve = settle(np.full(16, 1.22))
        row = describe(np.arange(0,80,5), curve, np.zeros((16,4)))
        self.assertGreater(row['span_mm'], 40.)
        self.assertEqual(row['beyond_peak_mm'], 0.)
        self.assertIsNone(row['first_1mm'])
        self.assertAlmostEqual(curve[0,0], (1.-ALPHA)*D_INITIAL + ALPHA*1.22)

    def test_earliest_crossing_is_before_release_or_sustained_stop(self):
        speed = np.full(100, .25)
        speed[:10] = 0.
        speed[16:25] = .01  # Nine samples do not stop the window.
        speed[33:43] = -.02
        t = np.arange(10,80,5)
        self.assertEqual(before_stop(speed,t,28),(33,4))
        self.assertEqual(before_stop(speed,t,60),(33,5))
        self.assertEqual(before_stop(speed,t,None),(33,5))
        self.assertEqual(before_stop(speed,np.array([],int),20),(None,0))
        self.assertEqual(before_stop(speed,np.arange(0,10,5),20),(0,0))
        self.assertEqual(before_stop(speed[:18],np.array([10,15]),None),(None,2))
        with self.assertRaises(ValueError):
            before_stop(speed,np.array([10,20]),33)

    def test_filter_residual_traces_only_updates_after_first_prediction(self):
        curve = settle([1.17,1.17,1.15,1.17])
        shift = np.zeros((4,4))
        shift[2,0] = -.023
        row = describe(np.array([40,45,50,55]),curve,shift)
        self.assertAlmostEqual(row['beyond_peak_mm'], 5.)
        self.assertAlmostEqual(row['beyond_end_mm'], -3.75)
        self.assertEqual(row['first_1mm'],50)
        self.assertEqual(row['action_peak_si'],[.023,0.,0.,0.])
        self.assertIsNone(describe([],[],[]))

    def test_compare_never_extrapolates_shorter_contact(self):
        a = dict(trace=settle([1.16]*6).tolist(),first_prediction_m=1.16)
        b = dict(trace=settle([1.18]*6+[1.03]*5).tolist(),first_prediction_m=1.18)
        pair = compare(a,b)
        self.assertAlmostEqual(pair['prediction_at_entry_mm'],20.)
        self.assertEqual(pair['peak_beyond_gap_mm'],0.)
        self.assertGreater(pair['peak_target_gap_mm'],15.)
        self.assertEqual(set(pair['offsets']),{'0','250'})
        self.assertIsNone(compare(a,dict(trace=[])))

    def test_missing_windows_do_not_become_zero_variation(self):
        out = summarize({'x':dict(moving=None),'control':dict(moving={})},
                        {'x':dict(exact_at_onset=False, aligned=None)})
        self.assertEqual(out,dict(n=1,moving=0,pairs=0,exact_native=0))
        with self.assertRaises(ValueError):
            settle([np.nan])


if __name__=='__main__':
    unittest.main()
