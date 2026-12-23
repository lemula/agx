using System;
using UnityEngine;

namespace ShantuiYard
{
    // Local lane frame: s along the entry heading, y positive to the left.
    // Each reference interval is 0.2 s, aligned with LPV_MPC/Python/model.py.
    public interface ILanePlanner
    {
        LaneReference Plan(float signedDistance,float limit,float taper,float minimum);
    }
    public interface ITravelTracker : IDisposable
    {
        Vector2 Track(LaneReference path,ScoopSample measured,bool newLeg);
    }
    public struct LaneReference
    {
        public float Speed;
        public float[] Preview;
    }

    public sealed class StraightLane : ILanePlanner
    {
        readonly float[] preview=new float[10];
        public LaneReference Plan(float signedDistance,float limit,float taper,float minimum)
        {
            float left=Mathf.Abs(signedDistance);
            float direction=Mathf.Sign(signedDistance);
            for(int i=0;i<preview.Length;i++) {
                float speed=left<=0?0:Mathf.Clamp(left*taper,minimum,limit);
                preview[i]=direction*speed;
                left-=speed*.2f;
            }
            return new LaneReference{Speed=preview[0],Preview=preview};
        }
    }

    // No optimizer or external process is required for a single straight scoop.
    public sealed class StraightTracker:ITravelTracker
    {
        public Vector2 Track(LaneReference path,ScoopSample m,bool newLeg) =>
            new Vector2(path.Speed,Mathf.Clamp(-2*m.Angle,-.08f,.08f));
        public void Dispose() {}
    }
}
