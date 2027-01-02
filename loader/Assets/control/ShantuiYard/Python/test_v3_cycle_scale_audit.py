import json
from math import isclose
import unittest

import v3_cycle_scale_audit as scale


def dispatch(minimum=600., carried=620., transition='Seal', gap=None):
    header = 'tick,cycle,stage,speed,lift,curl,carried_kg,bucket_kg'
    rows = [f'{k},1,Weigh,0,.070,.095,{carried},{minimum if k == 75 else 620.}'
            for k in range(0, 147, 5) if k != gap]
    rows.append(f'147,1,{transition},0,.07,.095,0,0')
    return ('\n'.join([header, *rows])+'\n').encode()


def obs(n=148, speed=None):
    return b'\n'.join(json.dumps(dict(tick=k, stage_pre='Weigh', obs=dict(
        left_n=46000., right_n=46000., lift=.070, curl=.095,
        speed=.030 if k == speed else 0.))).encode() for k in range(n))


def expected():
    tick, estimate = scale.force_reading(obs())
    return dict(weighed=True, weigh_tick=tick, estimate_kg=estimate, payload_kg=620.,
                minimum_bucket_kg=600., sufficient_estimate=True)


class Audit(unittest.TestCase):
    def test_filter_includes_history_and_ready_frame(self):
        tick, estimate = scale.force_reading(obs())
        mean = sum(92000.*(1.-.89**i) for i in range(49,149))/100.
        self.assertEqual(tick,147)
        self.assertTrue(isclose(estimate, (mean-46780.)/66.8, abs_tol=1.e-9))

    def test_interrupted_force_window_starts_again(self):
        self.assertEqual(scale.force_reading(obs(249,100))[0],248)
        with self.assertRaises(ValueError):
            scale.force_reading(obs(248,100))

    def test_observation_clock_must_be_complete(self):
        with self.assertRaises(ValueError):
            scale.force_reading(obs().replace(b'"tick": 138', b'"tick": 139'))

    def test_two_independent_requirements(self):
        baseline = scale.audit(obs(), dispatch(), expected())
        self.assertTrue(baseline['independent_ok'])
        self.assertEqual((baseline['samples'], baseline['end']), (20,145))
        for minimum, carried in ((599.99,650.),(600.,599.99)):
            ref = dict(expected(), minimum_bucket_kg=minimum, payload_kg=carried)
            result = scale.audit(obs(), dispatch(minimum,carried), ref)
            self.assertFalse(result['independent_ok'])
            self.assertEqual(result['bucket_below'], int(minimum < 600))

    def test_reference_does_not_need_policy_field(self):
        ref = expected()
        del ref['sufficient_estimate']
        self.assertTrue(scale.audit(obs(), dispatch(), ref)['force_ok'])

    def test_missing_or_unstable_dispatch(self):
        for data in (dispatch(gap=90), dispatch(transition='Weigh'), dispatch(carried='nan'),
                     dispatch().replace(b',0,.070', b',.025,.070')):
            with self.assertRaises(ValueError):
                scale.independent_reading(data,147)

    def test_disagreement_is_not_fixed_by_the_auditor(self):
        for key, value in (('weigh_tick',148), ('sufficient_estimate',False), ('estimate_kg',600.),
                           ('payload_kg',619.), ('minimum_bucket_kg',601.)):
            ref = expected()
            ref[key] = value
            with self.assertRaises(ValueError):
                scale.audit(obs(), dispatch(), ref)


if __name__ == '__main__':
    unittest.main()
