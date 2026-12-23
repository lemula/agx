using System;
using AGXUnity;
using AGXUnity.Model;
using UnityEngine;

namespace ExcavatorModel
{
    [DisallowMultipleComponent]
    public sealed class ExcavatorPhysics : ScriptComponent
    {
        public AGXUnity.RigidBody Undercarriage;
        public Track LeftTrack;
        public Track RightTrack;
        public Constraint LeftDrive;
        public Constraint RightDrive;
        public Constraint Swing;
        public Constraint Boom;
        public Constraint Stick;
        public Constraint Bucket;
        public DeformableTerrainShovel Shovel;
        public ContactMaterial[] Contacts = Array.Empty<ContactMaterial>();
        public AGXUnity.RigidBody BucketLink;
        public AGXUnity.RigidBody[] BucketCylinderBarrels;

        [Tooltip("Enable in a dedicated scene. Hold Left Alt while pressing the controls.")]
        public bool KeyboardInput;
        [Tooltip("Enable track drive for isolated commissioning. Keep off while working on the cooperative platform.")]
        public bool EnableTravel;

        private Simulation simulation;
        private Vector2 trackSpeed;
        private float swingSpeed;
        private Vector3 oilSpeed;

        // Normalized commands. Each drive is independent for differential steering.
        public void SetCommand(float left, float right, float swing, float boom, float stick, float bucket)
        {
            trackSpeed = new Vector2(Unit(left), Unit(right));
            swingSpeed = Unit(swing);
            oilSpeed = new Vector3(Unit(boom), Unit(stick), Unit(bucket));
        }

        private static float Unit(float value)
        {
            return float.IsNaN(value) ? 0f : Mathf.Clamp(value, -1f, 1f);
        }

        protected override bool Initialize()
        {
            simulation = Simulation.Instance.GetInitialized<Simulation>();
            ApplyMountMode();
            foreach (var constraint in new[] { LeftDrive, RightDrive, Swing, Boom, Stick, Bucket })
                if (!constraint || !constraint.GetInitialized<Constraint>())
                    return false;
            if (!LeftTrack.GetInitialized<Track>() || !RightTrack.GetInitialized<Track>() ||
                !Shovel.GetInitialized<DeformableTerrainShovel>())
                return false;

            foreach (var material in Contacts)
                if (material)
                    simulation.Native.getMaterialManager().add(material.GetInitialized<ContactMaterial>().Native);

            // The imported barrels and the linkage plate overlap at their lugs.
            // Keep terrain contact on these parts and filter only those two pairs.
            var space = simulation.Native.getSpace();
            var link = BucketLink.GetInitialized<AGXUnity.RigidBody>();
            foreach (var barrel in BucketCylinderBarrels)
                foreach (var outer in barrel.GetInitialized<AGXUnity.RigidBody>().Shapes)
                    foreach (var inner in link.Shapes)
                        space.setEnableCollisions(outer.NativeGeometry, inner.NativeGeometry, false);

            simulation.StepCallbacks.PreStepForward += ApplyCommand;
            return true;
        }

        private void Update()
        {
            if (!KeyboardInput)
                return;
            if (!Input.GetKey(KeyCode.LeftAlt))
            {
                SetCommand(0, 0, 0, 0, 0, 0);
                return;
            }

            float drive = Axis(KeyCode.W, KeyCode.S);
            float steer = Axis(KeyCode.D, KeyCode.A);
            SetCommand(drive + steer, drive - steer, Axis(KeyCode.E, KeyCode.Q),
                Axis(KeyCode.R, KeyCode.F), Axis(KeyCode.T, KeyCode.G), Axis(KeyCode.Y, KeyCode.H));
        }

        private static float Axis(KeyCode positive, KeyCode negative)
        {
            return (Input.GetKey(positive) ? 1 : 0) - (Input.GetKey(negative) ? 1 : 0);
        }

        private void ApplyCommand()
        {
            if (!isActiveAndEnabled)
                return;
            ApplyMountMode();
            RampDrive(LeftDrive, EnableTravel ? -trackSpeed.x * 2f : 0f);
            RampDrive(RightDrive, EnableTravel ? -trackSpeed.y * 2f : 0f);
            WriteSpeed(Swing, swingSpeed * 0.27f);
            WriteSpeed(Boom, oilSpeed.x * 0.035f);
            WriteSpeed(Stick, oilSpeed.y * 0.035f);
            WriteSpeed(Bucket, oilSpeed.z * 0.035f);
        }

        private void ApplyMountMode()
        {
            var mode = EnableTravel ? agx.RigidBody.MotionControl.DYNAMICS : agx.RigidBody.MotionControl.STATIC;
            if (Undercarriage.MotionControl != mode)
                Undercarriage.MotionControl = mode;
        }

        private void RampDrive(Constraint constraint, float target)
        {
            float speed = constraint.GetController<TargetSpeedController>().Speed;
            WriteSpeed(constraint, Mathf.MoveTowards(speed, target, 6f * simulation.TimeStep));
        }

        private static void WriteSpeed(Constraint constraint, float speed)
        {
            if (!constraint || constraint.Native == null)
                return;
            var motor = constraint.GetController<TargetSpeedController>();
            if (motor.Speed != speed)
                motor.Speed = speed;
        }

        protected override void OnDisable()
        {
            SetCommand(0, 0, 0, 0, 0, 0);
            foreach (var constraint in new[] { LeftDrive, RightDrive, Swing, Boom, Stick, Bucket })
                WriteSpeed(constraint, 0f);
            base.OnDisable();
        }

        protected override void OnDestroy()
        {
            if (simulation)
                simulation.StepCallbacks.PreStepForward -= ApplyCommand;
            base.OnDestroy();
        }
    }
}
