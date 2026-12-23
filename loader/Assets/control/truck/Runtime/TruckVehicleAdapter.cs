using System;
using System.Linq;
using AGXUnity;
using AGXUnity.Model;
using AGXUnity.Utils;
using UnityEngine;
using Math = System.Math;

namespace TruckControl
{
    [DisallowMultipleComponent]
    public sealed class TruckVehicleAdapter : MonoBehaviour
    {
        public string VehicleId = "truck_1";
        public TruckPhysicsController Physics;
        public Transform RearAxle;
        public bool Automatic = true;
        public float CommandTimeout = 0.3f;
        public float Kp = 0.8f, Ki = 0.6f;
        // Measured with the imported CAD steering pins: native positive yaw is ROS left.
        public float SteeringSign = -1f;
        [Range(0.25f, 1f)] public float SoilParticleSizeScaling = 1f;
        public float StopSpeed = 0.02f, StopDwell = 0.3f;
        public string Interlock = "awaiting_command";
        public string MissionPhase = "awaiting_ros", MissionFault = "";
        public bool Watchdog = true, ContactObserved;
        public int ObstacleContacts;
        public VehicleState LastState { get; private set; }
        TruckCommand command;
        double received = double.NegativeInfinity;
        float integral, stoppedFor;
        double baselineMass;
        Simulation simulation;
        bool previousAutomatic;
        bool handover;

        void Start()
        {
            Physics = Physics != null ? Physics : GetComponent<TruckPhysicsController>();
            Physics.GetInitialized<TruckPhysicsController>();
            simulation = Simulation.Instance;
            if (RearAxle == null) throw new InvalidOperationException("Rear axle calibration is missing.");
            baselineMass = Physics.CargoTerrain.Native.calculateTotalSolidMass();
            Physics.CargoTerrain.Native.getProperties().setSoilParticleSizeScaling(SoilParticleSizeScaling);
            Physics.BeforeApplyControls += BeforeStep;
            previousAutomatic = Automatic;
            Physics.KeyboardInput = !Automatic;
            Stop("awaiting_command");
        }

        public void Accept(TruckCommand value)
        {
            if (value == null || value.id != VehicleId || !Finite(value.speed) ||
                !Finite(value.steering) || !Finite(value.bed_angle) ||
                !Finite(value.issued_at) || !Finite(value.valid_until)) return;
            command = value;
            MissionPhase=value.phase ?? "";
            MissionFault=value.fault ?? "";
            received = MonotonicTime;
        }

        static bool Finite(double x) { return !double.IsNaN(x) && !double.IsInfinity(x); }
        static double MonotonicTime { get { return System.Diagnostics.Stopwatch.GetTimestamp()/(double)System.Diagnostics.Stopwatch.Frequency; } }

        public Vector3 Forward { get { var f = RearAxle.forward; f.y = 0; return f.normalized; } }
        public float Speed
        {
            get {
                if (Physics == null || Physics.Chassis.Native == null) return 0;
                var linear = Physics.Chassis.Native.getVelocity().ToHandedVector3();
                var angular = Physics.Chassis.Native.getAngularVelocity().ToHandedVector3();
                var p = Physics.Chassis.Native.getPosition().ToHandedVector3();
                return Vector3.Dot(linear + Vector3.Cross(angular, RearAxle.position - p), Forward);
            }
        }

        void BeforeStep()
        {
            float dt = simulation.TimeStep;
            float speed = Speed;
            stoppedFor = Mathf.Abs(speed) < StopSpeed ? stoppedFor + dt : 0;
            if (previousAutomatic != Automatic) {
                command = null;
                Physics.KeyboardInput = false;
                previousAutomatic = Automatic;
                handover = true;
                Stop("mode_change");
                return;
            }
            if(handover){
                if(stoppedFor<StopDwell){Stop("mode_change_wait_stop");return;}
                handover=false;
                Physics.KeyboardInput=!Automatic;
            }
            if (!Automatic) { Watchdog=false; Interlock="manual"; return; }
            double now = simulation.Native.getTimeStamp();
            Watchdog = command == null || MonotonicTime - received > CommandTimeout ||
                       command.valid_until < now || command.issued_at > now + 0.1;
            if (Watchdog) { Stop("command_timeout"); return; }
            if (ObstacleContacts > 0) { Stop("collision_latched"); return; }
            float bed = Physics.BedHinge.GetCurrentAngle();
            bool shift = Math.Abs(command.speed) > 0.001 &&
                         (command.speed < 0 ? Physics.Gear != 0 : Physics.Gear < 2);
            Physics.Steer = Mathf.Clamp(SteeringSign * (float)command.steering /
                                       (Physics.MaxSteeringDegrees * Mathf.Deg2Rad), -1, 1);
            if (shift && stoppedFor < StopDwell) { Stop("stopping_before_shift", false); return; }
            if (shift) {
                Physics.Gear = command.speed < 0 ? 0 : 2;
                integral = 0;
                Stop("gear_changed", false);
                return;
            }
            if (bed > 2 * Mathf.Deg2Rad && Math.Abs(command.speed) > 0.001) {
                Stop("bed_not_down", false); return;
            }
            if (Math.Abs(command.bed_angle - bed) > 0.01) {
                if (!command.brake || stoppedFor < StopDwell ||
                    (command.bed_angle > bed && !command.dump_authorized)) {
                    Stop("tipping_not_authorized", false); return;
                }
                if(command.bed_angle > bed && Vector3.Angle(RearAxle.up,Vector3.up)>5f){
                    Stop("tipping_slope_limit",false);return;
                }
                Physics.Tip = Mathf.Sign((float)command.bed_angle - bed);
            }
            else Physics.Tip = 0;
            if (command.brake || Math.Abs(command.speed) < 0.001) {
                Physics.Drive = 0;
                Physics.Brake = true;
                integral = 0;
                Interlock = "holding";
                return;
            }
            float direction = command.speed < 0 ? -1 : 1;
            float error = (float)Math.Abs(command.speed) - direction * speed;
            // First forward gear and reverse have different shaft-to-wheel ratios.
            float ratio = direction > 0 ? 9.42f : 3.3f;
            float maximum = Physics.MaxEngineRPM / 60 * 2 * Mathf.PI * Physics.TireRadius / (ratio * 3.21f);
            float feedforward = (float)Math.Abs(command.speed) / maximum;
            float raw = feedforward + Kp * error + integral;
            if ((raw > 0 && raw < 1) || (raw >= 1 && error < 0) || (raw <= 0 && error > 0))
                integral = Mathf.Clamp(integral + Ki * error * dt, -0.3f, 0.3f);
            Physics.Drive = direction * Mathf.Clamp(raw, 0.001f, 1);
            Physics.Brake = false;
            Interlock = "tracking";
        }

        public void Stop(string reason, bool resetSteering = true)
        {
            if (Physics == null) return;
            Physics.Drive = 0; Physics.Brake = true; Physics.Tip = 0;
            if (resetSteering) Physics.Steer = 0;
            integral = 0;
            Interlock = reason;
        }

        public VehicleState ReadState()
        {
            var p = RearAxle.position;
            var f = Forward;
            double dynamic = 0, mass = 0;
            bool valid = Physics.CargoTerrain != null && Physics.CargoTerrain.Native != null;
            if (valid) {
                var cargo = Physics.CargoTerrain;
                mass = Math.Max(0, cargo.Native.calculateTotalSolidMass() - baselineMass);
                var particles = cargo.GetParticles();
                for (uint i = 0; particles != null && i < particles.size(); ++i) {
                    var particle = particles.at(i);
                    var local = cargo.transform.InverseTransformPoint(particle.getPosition().ToHandedVector3());
                    if (Mathf.Abs(local.x) <= cargo.SizeMeters.x * 0.5f + 0.025f &&
                        Mathf.Abs(local.z) <= cargo.SizeMeters.y * 0.5f + 0.025f &&
                        local.y >= -0.04f && local.y <= 0.45f)
                        dynamic += particle.getMass();
                }
                mass += dynamic;
            }
            LastState = new VehicleState {
                id = VehicleId, task = command == null ? "" : command.task,
                x = p.z, y = -p.x, yaw = Math.Atan2(-f.x, f.z), speed = Speed,
                steering = MeasuredSteering(), gear = Physics.Gear,
                bed_angle = Physics.BedHinge.GetCurrentAngle(), brake = Physics.Brake || Mathf.Abs(Physics.Drive)<1e-4f,
                watchdog = Watchdog, interlock = Interlock,
                payload_mass = mass, dynamic_mass = dynamic, payload_valid = valid,
                obstacle_contacts = ObstacleContacts, contact_observed = ContactObserved,
                automatic=Automatic && enabled && Physics.enabled,
                particle_cohesion=valid && Physics.CargoTerrain.DefaultTerrainMaterial!=null && Physics.CargoTerrain.DefaultTerrainMaterial.Native!=null ? Physics.CargoTerrain.DefaultTerrainMaterial.Native.getParticleProperties().getParticleCohesion() : -1,
                terrain_cohesion=valid && Physics.CargoTerrain.DefaultTerrainMaterial!=null && Physics.CargoTerrain.DefaultTerrainMaterial.Native!=null ? Physics.CargoTerrain.DefaultTerrainMaterial.Native.getParticleProperties().getParticleTerrainCohesion() : -1,
                particle_size_scaling=valid ? Physics.CargoTerrain.Native.getProperties().getSoilParticleSizeScaling() : -1
            };
            return LastState;
        }

        float MeasuredSteering()
        {
            float left = Mathf.Tan(Physics.SteeringHinges[0].GetCurrentAngle());
            float right = Mathf.Tan(Physics.SteeringHinges[1].GetCurrentAngle());
            return Mathf.Abs(left + right) < 1e-7f ? 0 : Mathf.Atan(2 * left * right / (left + right));
        }

        void OnDisable()
        {
            if (Physics != null) { Physics.BeforeApplyControls -= BeforeStep; Stop("adapter_disabled"); }
        }

        void OnEnable()
        {
            if(!Application.isPlaying || Physics==null || simulation==null)return;
            Physics.BeforeApplyControls-=BeforeStep;
            Physics.BeforeApplyControls+=BeforeStep;
            command=null;received=double.NegativeInfinity;
            Watchdog=true;stoppedFor=0;handover=true;
            Physics.KeyboardInput=false;
            Stop("adapter_enabled");
        }
    }
}
