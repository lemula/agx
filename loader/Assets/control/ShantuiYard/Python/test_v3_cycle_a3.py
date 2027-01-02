"""Tests for A3 invariants, gradient isolation and the common optimizer schedule."""
import importlib.util
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

if importlib.util.find_spec('torch'):
    import torch

    from test_v3_cycle_torch import states
    from v3_cycle_a3 import D_INITIAL, TOL, audit_goals, initialize, lock, paths, digest
    from v3_cycle_ppo import HYPER, improve, prepare
    from v3_cycle_run import CycleActor
    from v3_cycle_torch import Policy, Value, export, load_actor
    from shantui_yard.v3_rl_actor import TURN


@unittest.skipUnless(importlib.util.find_spec('torch'), 'offline Torch not installed')
class FixedTarget(unittest.TestCase):
    def setUp(self):
        tmp=TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root=Path(tmp.name)
        self.source=root/'original.npz'
        self.actor=root/'neutral.npz'
        self.nominal=root/'sample'
        self.nominal.write_bytes(b'numerical test only')
        self.sha=digest(self.nominal)
        torch.manual_seed(488)
        torch.set_num_threads(1)
        m=Policy()
        with torch.no_grad():
            m.log_turn.copy_(torch.from_numpy(np.log(TURN)))
            m.cycle_sigma.copy_(torch.tensor([.00125, .004, .013, .012]).log())
            m.slowdown[0]=.28
            m.goal_weight.normal_(0.,.01)
            m.goal_bias.fill_(2.4)
        export(m,self.source,self.sha)
        initialize(self.source,self.actor,self.nominal,True)

    def test_two_tensors_only(self):
        with np.load(self.source)as x,np.load(self.actor)as y:
            self.assertEqual({k for k in x if not np.array_equal(x[k],y[k])},
                             {'goal_bias','goal_weight'})
        model=load_actor(self.actor,self.sha)
        with torch.no_grad():
            model.work_log[3]+=.01
        self.actor.unlink()
        export(model,self.actor,self.sha)
        with self.assertRaises(ValueError):
            initialize(self.source,self.actor,self.nominal)

    def test_full_optimizer_update_keeps_target_fixed(self):
        model=load_actor(self.actor,self.sha)
        trainable=lock(model)
        value=Value()
        groups={id(p) for p in trainable}
        self.assertNotIn(id(model.goal_weight),groups)
        self.assertNotIn(id(model.goal_bias),groups)
        self.assertIn(id(model.gru.weight_ih_l0),groups)
        arrays,reports={},{}
        for k in range(16):
            net=CycleActor(self.actor,self.sha,seed=100+k)
            x=states(20+k)
            data=[]
            for row in x:
                net.step(row)
                self.assertLess(abs(net.goal-D_INITIAL),TOL)
                data.append((net.z.copy(),net.mu.copy(),net.logp,net.mask,net.log_std,net.rise,
                             [net.prediction,net.goal]))
            keys=('z','mu','logp','mask','log_std','rise','goals')
            arrays[k]=dict(observation=x,**dict(zip(keys,map(np.asarray,zip(*data)))))
            reports[k]=dict(passed=k>0,course_pass=k>0,ticks=len(x)*5,decisions=len(x),
                            scope='full',kg=600.+k*10.,physical={},
                            drive=dict(combined_outside=0,motor_limit_any=0))
        episodes,info=prepare(reports,arrays,model,value,'L5',0.,.72)
        before={k:x.clone() for k,x in model.state_dict().items()}
        history=improve(episodes,model,value,torch.optim.Adam(trainable,lr=HYPER['lr']),
                        torch.optim.Adam(value.parameters(),lr=HYPER['critic_lr']),
                        np.random.default_rng([4379,417,8]))
        self.assertEqual(len(history['steps']),12)
        self.assertLess(info['parity']['goal'],TOL)
        self.assertIsNone(model.goal_weight.grad)
        self.assertIsNone(model.goal_bias.grad)
        self.assertFalse(torch.equal(model.gru.weight_ih_l0,before['gru.weight_ih_l0']))
        self.assertTrue(torch.equal(model.goal_weight,before['goal_weight']))
        self.assertTrue(torch.equal(model.goal_bias,before['goal_bias']))
        with torch.no_grad():
            model.goal_weight[0]=.001
        with self.assertRaises(ValueError):
            lock(model)

    def test_separate_storage_and_ledger(self):
        base=self.actor.parent
        self.assertEqual(paths(base,417,1)[1],base/'start.npz')
        self.assertEqual(paths(base,521,2)[1],base/'521/save01/actor.npz')
        with self.assertRaises(ValueError):
            paths(base,420,1)
        audit_goals({'k':dict(course_pass=False,drive=dict(goal=None))})
        with self.assertRaises(ValueError):
            audit_goals({'k':dict(course_pass=True,drive=dict(goal=None))})
        with self.assertRaises(ValueError):
            audit_goals({'k':dict(drive=dict(goal=dict(low=1.16,high=1.1601,first=1.16,last=1.16)))})


if __name__=='__main__':
    unittest.main()
