using System;
using AGXUnity;
using AGXUnity.Model;
using AGXUnity.Utils;
using UnityEngine;
using Body = AGXUnity.RigidBody;

namespace LoaderWork
{
    [DisallowMultipleComponent]
    public sealed class LoaderActuation : MonoBehaviour
    {
        public Body RearBody, FrontBody;
        public Transform RearAxle, FrontAxle;
        public Constraint Steering, LiftLeft, LiftRight, Curl;
        public Constraint[] Wheels;
        public DeformableTerrainShovel Shovel;
        public ContactMaterial[] Contacts;
        public float RearLength, FrontLength;
        public float NativeToLeft = 1f;
        [Tooltip("AGX scene calibration for the tilt cylinder. The imported prefab is unchanged.")]
        public float MaxTiltStroke = .073f;
        public const float AngleLimit = 24f * Mathf.Deg2Rad;
        public const float RateLimit = .25f;

        public float Lift => (LiftLeft.GetCurrentAngle() + LiftRight.GetCurrentAngle()) * .5f;
        public float Tilt => Curl.GetCurrentAngle();
        public float Articulation => NativeToLeft * Steering.GetCurrentAngle();
        public float LiftMismatch => Mathf.Abs(LiftLeft.GetCurrentAngle() - LiftRight.GetCurrentAngle());
        public float Speed
        {
            get
            {
                Vector3 centerVelocity = RearBody.Native.getVelocity().ToHandedVector3();
                Vector3 rotation = RearBody.Native.getAngularVelocity().ToHandedVector3();
                Vector3 origin = RearBody.Native.getPosition().ToHandedVector3();
                Vector3 axleVelocity = centerVelocity + Vector3.Cross(rotation, RearAxle.position - origin);
                return Vector3.Dot(axleVelocity, Vector3.ProjectOnPlane(RearAxle.forward, Vector3.up).normalized);
            }
        }
        public float WheelSpeed
        {
            get
            {
                float sum = 0;
                foreach (var wheel in Wheels) sum -= wheel.GetCurrentSpeed() * .178854f;
                return sum / Wheels.Length;
            }
        }
        public bool IsBraked { get; private set; } = true;
        public bool Ready { get; private set; }

        float wheelReference;
        Simulation simulation;

        void Awake()
        {
            foreach (var contact in Contacts)
                ContactMaterialManager.Instance.Add(contact);
        }

        public void Initialize()
        {
            if (Ready) return;
            simulation = Simulation.Instance.GetInitialized<Simulation>();
            foreach (var wheel in Wheels) wheel.GetInitialized<Constraint>();
            Steering.GetInitialized<Constraint>();
            LiftLeft.GetInitialized<Constraint>();
            LiftRight.GetInitialized<Constraint>();
            Curl.GetInitialized<Constraint>();
            var tiltLimit = Curl.GetController<RangeController>();
            tiltLimit.Range = new RangeReal(tiltLimit.Range.Min, MaxTiltStroke);
            Shovel.GetInitialized<DeformableTerrainShovel>();
            Ready = RearBody.Native != null && FrontBody.Native != null && Shovel.Native != null;
            if (!Ready) throw new InvalidOperationException("Loader AGX bindings did not initialize.");
            Hold();
        }

        public void Apply(float speed, float articulationRate, bool brake, float lift, float tilt)
        {
            float dt = simulation.TimeStep;
            brake |= !EnabledAndFinite(speed, articulationRate, lift, tilt) || LiftMismatch > .008f;
            if (brake)
                wheelReference = 0;
            else
                wheelReference = Mathf.MoveTowards(wheelReference, speed, .4f * dt);

            float motorSpeed = brake ? 0 : Mathf.Clamp(wheelReference + .55f * (wheelReference - Speed),
                -.19f, .40f);
            float boundedRate = Mathf.Clamp(articulationRate, -RateLimit, RateLimit);
            float phi = Articulation;
            if (Mathf.Abs(phi) >= AngleLimit && phi * boundedRate > 0)
                boundedRate = 0;
            float denomin = FrontLength + RearLength * Mathf.Cos(phi);
            float rearRate = (motorSpeed * Mathf.Sin(phi) - FrontLength * boundedRate) / denomin;
            float frontRate = rearRate + boundedRate;
            float frontSpeed = motorSpeed * Mathf.Cos(phi) + RearLength * rearRate * Mathf.Sin(phi);
            for (int i = 0; i < Wheels.Length; ++i)
            {
                var wheel = Wheels[i];
                var motor = wheel.GetController<TargetSpeedController>();
                var positionLock = wheel.GetController<LockController>();
                positionLock.Enable = false;
                float force = brake ? 600 : 300;
                motor.ForceRange = new RangeReal(-force, force);
                motor.Enable = true;
                float centerSpeed = i < 2 ? frontSpeed : motorSpeed;
                float yawRate = i < 2 ? frontRate : rearRate;
                float offset = (i % 2 == 0 ? -.5f : .5f) * .52228f;
                motor.Speed = brake ? 0 : -(centerSpeed + offset * yawRate) / .178854f;
            }

            IsBraked = brake;
            if (!EnabledAndFinite(speed, articulationRate, lift, tilt) || LiftMismatch > .008f)
            {
                HoldMechanism();
                return;
            }
            SetRate(Steering, NativeToLeft * boundedRate);
            lift = Mathf.Clamp(lift, -.098f, .018f);
            tilt = Mathf.Clamp(tilt, -.038f, MaxTiltStroke - .002f);
            Position(LiftLeft, lift, .036f);
            Position(LiftRight, lift, .036f);
            Position(Curl, tilt, .032f);
        }

        bool EnabledAndFinite(params float[] values)
        {
            if (!isActiveAndEnabled) return false;
            foreach (float value in values)
                if (float.IsNaN(value) || float.IsInfinity(value)) return false;
            return true;
        }

        void HoldMechanism()
        {
            SetRate(Steering, 0);
            SetRate(LiftLeft, 0);
            SetRate(LiftRight, 0);
            SetRate(Curl, 0);
        }

        public void Hold()
        {
            if (!Ready || simulation == null || Steering == null || LiftLeft == null || LiftRight == null ||
                Curl == null || Array.Exists(Wheels, joint => joint == null || joint.Native == null))
                return;
            Apply(0, 0, true, Lift, Tilt);
            HoldMechanism();
        }

        static void Position(Constraint joint, float target, float limit)
        {
            float error = target - joint.GetCurrentAngle();
            SetRate(joint, Mathf.Abs(error) < .0007f ? 0 : Mathf.Clamp(error * 7, -limit, limit));
        }

        static void SetRate(Constraint joint, float rate)
        {
            var drive = joint.GetController<TargetSpeedController>();
            var hold = joint.GetController<LockController>();
            if (Mathf.Abs(rate) < .0001f)
            {
                drive.Enable = false;
                if (!hold.Enable) hold.Position = joint.GetCurrentAngle();
                hold.Enable = true;
                return;
            }
            hold.Enable = false;
            drive.Speed = rate;
            drive.Enable = true;
        }

        void OnDisable() => Hold();
    }
}
