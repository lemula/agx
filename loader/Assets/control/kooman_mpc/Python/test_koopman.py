"""Deterministic equation checks only. No training or vehicle data."""
from pathlib import Path
import tempfile
import unittest
import numpy as np
from numpy.testing import assert_allclose
from planning import Planner, PlanOptions, rk4, START, PILE, TRUCK, PAPER_LIMIT, DL300_LIMIT
from koopman import Predictor, models, analytic, NZ, DT
from control import Cycle, Reference, STAGES, MPC, N, local, LOW, HIGH


class Tests(unittest.TestCase):
    def test_direction_and_no_fallback(self):
        with tempfile.TemporaryDirectory() as td:
            with self.assertRaises(FileNotFoundError):
                models('Deep',td)
            for gear,name in [(1,'forward'),(-1,'reverse')]:
                # Synthetic matrices exercise loading/standardization, never deployed.
                a=np.eye(NZ)*.98
                b=np.zeros((NZ,2))
                b[3,0],b[5,1]=gear*.03,.05
                ne=np.zeros_like(a)
                ng=np.zeros_like(a)
                ne[0,6],ng[2,3]=.2,.1
                np.savez(Path(td)/(name+'.npz'),gear=gear,dt=DT,layers=2,activation='tanh',
                         A=a,B=b,Ne=ne,Ng=ng,mu_x=np.arange(6)*.02,sigma_x=np.arange(1,7),
                         mu_u=[gear*.1,.02],sigma_u=[.6,.13],
                         W0=np.eye(6),b0=np.zeros(6),W1=np.ones((32,6))*.03,b1=np.zeros(32))
            both=models('Deep',td)
            with self.assertRaises(ValueError):
                Predictor.load(Path(td)/'forward.npz',-1)
            for gear,m in both.items():
                x=np.array([0.,0.,0.,gear*.5,.08,.1])
                z=m.lift(x)
                assert_allclose(m.decode(z),x)
                assert_allclose(z[6:],.03*np.tanh((x-m.mx)/m.sx).sum())
                u=np.tile([.2,.07],(N,1))
                pred=m.rollout(x,u)
                frozen=m.rollout(x,u,freeze=True)
                assert_allclose(pred[0],frozen[0])
                self.assertGreater(np.linalg.norm(pred[-1]-frozen[-1]),1e-5)
                loss=m.loss(np.vstack([x,m.decode(pred[:2])]),u[:2],u[:1],np.ones(5))
                self.assertTrue(np.isfinite(loss) and loss>0)
                free,h=MPC(m,STAGES[0]).prediction(x)
                assert_allclose(free+h@((u-m.mu)/m.su).ravel(),m.decode(frozen),atol=1e-12)

    def test_global_heading_boundary(self):
        p=np.array([[1.,3.,-np.pi+.02,0.],[2.,3.,np.pi-.03,0.]])
        q=local(p,[1.,3.,np.pi-.01])
        assert_allclose(q[:,2],[.03,-.02],atol=1e-10)
        assert_allclose(q[0,:2],0.)

    def test_planning_and_anchor(self):
        for limit in (PAPER_LIMIT,DL300_LIMIT):
            p=Planner(PlanOptions(max_angle=limit))
            a=p.approach(START)
            b,c=p.transfer(PILE)
            assert_allclose(b.states[-1],c.states[0],atol=1e-6)
            for j,leg in enumerate((a,b,c)):
                assert_allclose(leg.states[-1,3],0.,atol=1e-6)
                self.assertLessEqual(abs(leg.states[:,4]).max(),limit+1e-6)
                self.assertGreaterEqual(min(leg.gear*leg.states[:,3]),-1e-6)
                for x,u,y in zip(leg.states,leg.controls,leg.states[1:]):
                    assert_allclose(rk4(x,u,p.p.dt),y,atol=1e-6)
                ref=Reference(leg,STAGES[j])
                ref.sample(leg.states[12])
                old=ref.anchor
                ref.sample(leg.states[3])
                self.assertGreaterEqual(ref.anchor,old)
                refs,goal=ref.sample(leg.states[-1])
                assert_allclose(refs[-1,:2],0.,atol=1e-6)
                self.assertTrue(ref.complete(np.insert(leg.target,4,10.)))

    def test_command_limits_and_warm_start(self):
        for s in STAGES:
            m=analytic(s.gear)
            ctrl=MPC(m,s)
            x=np.array([4.,2.,-.8,s.gear,0.,.38])
            refs=np.tile([0,3.,-1.,.55],(N,1))
            act=ctrl.solve(x,refs,np.zeros(6),np.array([-.2,.2]))
            u=np.vstack([act,ctrl.warm.reshape(N,2)[:-1]])
            self.assertTrue(np.all(u>=LOW-1e-4) and np.all(u<=HIGH+1e-4))
            local_x=x.copy()
            local_x[:3]=0.
            states=m.decode(m.rollout(local_x,u,freeze=True))
            self.assertLessEqual(max(abs(states[:,5])),DL300_LIMIT+1e-4)

    def test_handover(self):
        c=Cycle(models('Analytic',None))
        def update(x): return c.update(np.insert(x,4,0.))
        self.assertEqual(update(START)['phase'],1)
        arrival=PILE.copy()
        arrival[0]-=.25
        arrival[3]=.3
        self.assertTrue(update(arrival)['braking'])
        arrival[3]=0.
        self.assertEqual(update(arrival)['gear'],-1)
        assert_allclose(c.path.path[0,:2],arrival[:2])
        remaining=c.remaining
        self.assertEqual(update(remaining.states[0])['phase'],3)
        self.assertIs(c.remaining,remaining)
        self.assertTrue(update(TRUCK)['done'])


if __name__=='__main__':
    unittest.main()
