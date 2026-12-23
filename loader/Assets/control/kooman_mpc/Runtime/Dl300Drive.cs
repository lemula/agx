using System.Linq;
using AGXUnity;
using AGXUnity.Model;
using UnityEngine;

namespace DL300Koopman
{
    // Share the measured state, gearbox and actuator mapping between identification and MPC.
    public sealed class Dl300Drive
    {
        public const float PhysicsStep = .01f;
        public const int SampleTicks = 5;
        readonly WheelLoader loader;
        readonly Transform front, rear;
        readonly RigidBody body;
        readonly TargetSpeedController steering;

        public Dl300Drive(WheelLoader loader)
        {
            this.loader=loader;
            loader.GetInitialized<WheelLoader>();
            body=loader.FrontBody;
            front=Axle(body,loader.LeftFrontWheel,loader.RightFrontWheel);
            rear=Axle(loader.GetComponentsInChildren<RigidBody>().Single(b=>b.name=="RearBody"),
                      loader.LeftRearWheel,loader.RightRearWheel);
            loader.SteeringHinge.GetController<LockController>().Enable=false;
            steering=loader.SteeringHinge.GetController<TargetSpeedController>();
            steering.Enable=true;
        }

        static Transform Axle(RigidBody frame, RigidBody left, RigidBody right)
        {
            var t=new GameObject("Axle").transform;
            t.SetParent(frame.transform,false);
            t.position=(left.transform.position+right.transform.position)*.5f;
            t.rotation=Quaternion.LookRotation(Vector3.Cross(Vector3.up,left.transform.position-right.transform.position));
            return t;
        }

        static float Heading(Transform t) => Mathf.Atan2(t.forward.z,t.forward.x);

        public float[] Measure()
        {
            var p=front.position;
            float h=Heading(front);
            var f=new Vector3(Mathf.Cos(h),0,Mathf.Sin(h));
            var left=new Vector3(-f.z,0,f.x);
            var v=body.LinearVelocity+Vector3.Cross(body.AngularVelocity,p-body.transform.position);
            float gamma=Mathf.DeltaAngle(h*Mathf.Rad2Deg,Heading(rear)*Mathf.Rad2Deg)*Mathf.Deg2Rad;
            return new[]{p.x,p.z,h,Vector3.Dot(v,f),Vector3.Dot(v,left),gamma};
        }

        public void Apply(int gear,float effort,float rate)
        {
            if(gear!=0) loader.GearBox.setGear(gear==1?1:0);
            // Positive native waist speed increases rear heading minus front heading.
            steering.Speed=rate;
            loader.Engine.setThrottle(Mathf.Max(0,effort));
            var brake=loader.BrakeHinge.getMotor1D();
            float torque=Mathf.Max(0,-effort)*150000;
            brake.setSpeed(0);
            brake.setForceRange(-torque,torque);
            brake.setEnable(torque>0);
        }

    }
}
