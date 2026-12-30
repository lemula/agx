using System;
using AGXUnity;
using UnityEngine;

namespace LoaderLpv
{
    // Screw-shaft parameters, after any reduction. SI units except rpm.
    [Serializable]
    public class ScrewAxis
    {
        public Constraint Joint;
        public float Min, Max, Lead, Rpm, Torque, Watts;
        [Range(.1f,1)] public float Efficiency=.88f;
        public float MaxSpeed => Lead*Rpm/60;
        public float MaxForce => 2*Mathf.PI*Efficiency*Torque/Lead;
        public float Position => Joint.GetCurrentAngle();
        public float Force => Motor.GetCurrentForce();
        // Read-only diagnostics. Bit 0: travel range, 1: motor speed, 2: end stop.
        public int LastLimits { get; private set; }
        TargetSpeedController Motor => Joint.GetController<TargetSpeedController>();

        public ScrewAxis(Constraint joint,float low,float high,float lead,float rpm,float torque,float watts)
        {
            Joint=joint;
            Min=low;
            Max=high;
            Lead=lead;
            Rpm=rpm;
            Torque=torque;
            Watts=watts;
        }

        public void Configure()
        {
            if (!(Lead>0 && Torque>0 && Rpm>0 && Watts>0 && Min<Max))
                throw new InvalidOperationException("Invalid screw settings on "+Joint.name);
            var range=Joint.GetController<RangeController>();
            range.Range=new RangeReal(Min,Max);
            range.Enable=true;
            Joint.GetController<LockController>().Enable=false;
            Motor.Compliance=1e-10f;
            Motor.ForceRange=new RangeReal(-MaxForce,MaxForce);
            Motor.LockAtZeroSpeed=true;
            Motor.Speed=0;
            Motor.Enable=true;
        }

        public void Move(float target,float feedForward=0)
        {
            float x=Position;
            float v=Mathf.Clamp(16*(Mathf.Clamp(target,Min,Max)-x)+feedForward,-MaxSpeed,MaxSpeed);
            LastLimits=(target<Min || target>Max ? 1 : 0) | (Mathf.Abs(v)>=MaxSpeed ? 2 : 0);
            if ((x<=Min && v<0)||(x>=Max && v>0)) {
                LastLimits|=4;
                v=0;
            }
            float limit=Mathf.Min(MaxForce,Efficiency*Watts/Mathf.Max(.001f,Mathf.Max(Mathf.Abs(v),Mathf.Abs(Joint.GetCurrentSpeed()))));
            Motor.ForceRange=new RangeReal(-limit,limit);
            Motor.Speed=Mathf.Abs(v)<.0001f ? 0 : v;
        }
    }

    [DisallowMultipleComponent]
    public sealed class ShantuiElectricDrive : MonoBehaviour
    {
        public ScrewAxis Steering, LeftLift, RightLift, Bucket;
        public Constraint Waist;
        public Constraint[] Wheels; // FL, FR, RL, RR
        public Transform Front, Rear;
        public float Radius=.5875f, HalfTrack=.88015f, WheelTorque=12000;
        public const float Lf=1.17f, Lr=1.48f;
        public const string Group="ShantuiLinkage";
        public float Gamma => Vector3.SignedAngle(Front.forward,Rear.forward,Vector3.up)*Mathf.Deg2Rad;
        public float Speed => Vector3.Dot(rearBody.LinearVelocity + Vector3.Cross(rearBody.AngularVelocity,
            Rear.position-rearBody.transform.position),Rear.forward);
        public float Lift => (LeftLift.Position+RightLift.Position)*.5f;
        public bool Ready {get; private set;}
        float velocity, requestedAngle;
        // Only the simulator audit reads these. No change to Drive inputs,
        // motor gains, joint limits, or the controller's observations.
        public float AppliedRate { get; private set; }
        public float PreviousTarget { get; private set; }
        public float BoundedTarget { get; private set; }
        public float AngleTarget => requestedAngle;
        public float WheelTarget => velocity;
        RigidBody rearBody;

        void Awake() => CollisionGroupsManager.Instance.SetEnablePair(Group,Group,false);

        public void Initialize()
        {
            if (Ready) return;
            rearBody=Rear.GetComponentInParent<RigidBody>();
            requestedAngle=Gamma;
            Waist.GetInitialized<Constraint>();
            foreach(var joint in Wheels) {
                joint.GetInitialized<Constraint>();
                joint.GetController<TargetSpeedController>().ForceRange=new RangeReal(-WheelTorque,WheelTorque);
            }
            foreach(var axis in new[]{Steering,LeftLift,RightLift,Bucket}) {
                axis.Joint.GetInitialized<Constraint>();
                axis.Configure();
            }
            Ready=true;
        }

        // Rotate the forward clevis about Hinge9. Rear clevis stays on the rear frame.
        static float Length(float g)
        {
            float s=Mathf.Sin(g), c=Mathf.Cos(g);
            return new Vector2(-.204f*c-.9421f*s+.1998f,-.204f*s+.9421f*c+.013f).magnitude;
        }

        public void Drive(float speed,float rate,float lift,float curl,float dt)
        {
            float g=Gamma;
            float w=Mathf.Clamp(rate,-.30f,.30f);
            if (g*w>0 && Mathf.Abs(g)>=.401f) w=0;
            float slope=(Length(g+.001f)-Length(g-.001f))/.002f;
            // Integrate the requested articulation, limit windup under tyre scrub.
            float desired=Mathf.Clamp(requestedAngle,g-.03f,g+.03f);
            AppliedRate=w;
            PreviousTarget=requestedAngle;
            BoundedTarget=desired;
            Steering.Move(Steering.Position,slope*(w+18f*(desired-g)));
            requestedAngle=Mathf.Clamp(desired+w*dt,-.4f,.4f);
            float split=LeftLift.Position-RightLift.Position;
            LeftLift.Move(lift-.5f*split);
            RightLift.Move(lift+.5f*split);
            Bucket.Move(curl);

            velocity=Mathf.MoveTowards(velocity,Mathf.Clamp(speed,-2,2),4f*dt);
            float yaw=(velocity*Mathf.Sin(g)-Lf*w)/(Lf+Lr*Mathf.Cos(g));
            float vf=velocity*Mathf.Cos(g)+Lr*yaw*Mathf.Sin(g);
            for(int i=0;i<4;i++) {
                float v=i<2 ? vf : velocity;
                v+=(i%2==0 ? -HalfTrack : HalfTrack)*(i<2 ? yaw+w : yaw);
                var motor=Wheels[i].GetController<TargetSpeedController>();
                motor.Speed=-v/Radius;
            }
        }

        public void Hold()
        {
            if (!Ready) return;
            requestedAngle=Gamma;
            velocity=0;
            foreach(var wheel in Wheels) wheel.GetController<TargetSpeedController>().Speed=0;
            foreach(var axis in new[]{Steering,LeftLift,RightLift,Bucket}) axis.Move(axis.Position);
        }

        void OnDisable()
        {
            if (Ready && Waist && Waist.Native!=null) Hold();
        }
    }
}
