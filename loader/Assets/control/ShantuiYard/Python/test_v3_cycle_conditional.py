from contextlib import contextmanager
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import numpy as np

import v3_cycle_conditional as e
from v3_cycle_conditional_report import differences, prefix
from v3_cycle_run import identity
from v3_cycle_stress import new_tasks


@contextmanager
def replica():
    with TemporaryDirectory() as t:
        w = Path(t).resolve()
        (w/'Library').mkdir()
        stamp = w/'Library'/('v3installed-'+e.MODULE.name+'.sha256')
        actor = w/e.MODULE.name
        actor.write_bytes((e.YARD/e.MODULE).read_bytes())
        stamp.write_text(e.digest(actor))
        with patch.object(e,'fresh',return_value=(None,w)):
            yield w,actor,stamp


class ConditionalSteeringTests(TestCase):
    def test_diff_is_one_module_and_bound_to_original(self):
        before = identity()
        src = (e.YARD/e.MODULE).read_bytes()
        after = e.revised_identity(before,src)
        self.assertEqual([k for k,v in after['source'].items() if before['source'][k]!=v],
                         [str(e.MODULE)])
        self.assertEqual(before['deployed_bridge'],after['deployed_bridge'])
        self.assertEqual(e.revision(src).replace(e.NEW,e.OLD),src)
        for bad in (src+b' ',e.revision(src),src+src):
            with self.assertRaises(ValueError):
                e.revised_identity(before,bad)

    def test_assignments_preserve_pose_by_material_and_seed(self):
        poses = new_tasks()
        dummy = dict(sample=None,goal=None,disable='')
        spec = dict(previous={str(i):dummy for i in range(10)},poses=poses)
        out = e.allocation(spec,{'planned':{'g1RW':dummy}})
        self.assertEqual(list(map(lambda k:len(out[k]['order']),e.PARTS)),[3,36,30])
        self.assertEqual({k for s,k in out['poses']['order']},set(poses))
        for s,k in out['poses']['order']:
            self.assertEqual(int(s),poses[k]['seed'])
            self.assertEqual(out['poses']['cells'][s][k],poses[k]['task'])

    def test_restores_actor_and_stamp_on_exception(self):
        with replica() as (w,actor,stamp):
            old = actor.read_bytes()
            code = e.revised_identity(identity(),old)
            with self.assertRaisesRegex(RuntimeError,'interrupted'):
                with e.workers([w],dict(code=code)):
                    actor.write_bytes(e.revision(old))
                    stamp.write_text(e.digest(actor))
                    raise RuntimeError('interrupted')
            self.assertEqual(actor.read_bytes(),old)
            self.assertEqual(stamp.read_text(),sha256(old).hexdigest())
            stamp.write_text('unrecognized')
            with self.assertRaises(ValueError):
                with e.workers([w],dict(code=code)):
                    self.fail('Cannot use an unrecognized replica')

    def test_unknown_change_never_replaced(self):
        with replica() as (w,actor,stamp):
            code = e.revised_identity(identity(),actor.read_bytes())
            with self.assertRaises(ValueError):
                with e.workers([w],dict(code=code)):
                    actor.write_bytes(b'foreign controller')
                    stamp.write_text(e.digest(actor))
            self.assertEqual(actor.read_bytes(),b'foreign controller')

    def test_before_weighing_is_not_the_same_as_before_action(self):
        def sample():
            t = dict(obs=np.zeros((5,160)),action=np.zeros((5,4)),cmd=np.zeros((25,4)),
                     force=np.zeros((25,2)),grid=[1.],scene='a',identity=('f','a',-1))
            t['obs'][2:,119] = 1
            return t
        a,b = sample(),sample()
        r = dict(weigh=8,first_loaded=10,estimate=711.)
        b['action'][3,1] = .12
        b['cmd'][15,1] = .1
        self.assertTrue(prefix(a,b,r,r)['steering_first'])
        b['obs'][2,67] = .2
        self.assertTrue(prefix(a,b,r,r)['exact'])
        self.assertFalse(prefix(a,b,r,r)['matched_after'])
        b['force'][4,1] = 10.
        self.assertFalse(prefix(a,b,r,r)['exact'])
        b['obs'][1,119] = 1.
        with self.assertRaises(ValueError):
            prefix(a,b,r,r)

    def test_pose_draws_preserve_complete_triplets(self):
        rows = []
        control = dict(passed=False,ok=True,corrected=2,ticks=3751,kg=0.,seconds=155.)
        treatment = dict(control,passed=True,kg=813.,seconds=100.)
        for task in new_tasks().values():
            rows.append(dict(seed=task['seed'],spec=task['task'],cluster=task['cluster'],
                        modes=dict(joint=control,conditional=treatment)))
        a = differences(rows,draws=19)
        self.assertEqual(a['strict']['ci95'],[1.,1.])
        self.assertEqual(a['physical']['point'],0.)
        self.assertAlmostEqual(a['qeff']['point'],813.*.036)
        with self.assertRaises(ValueError):
            differences(rows[1:],draws=10)
