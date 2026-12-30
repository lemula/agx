using System;
using System.Collections.Generic;
using System.IO;
using AGXUnity;
using AGXUnity.Utils;
using UnityEditor;
using UnityEngine;

namespace ShantuiYard.Editor
{
    // Additional, opt-in measurements in an isolated, single-pass replay.
    // No reference to a controller, ROS topic, scene edit or motor setter.
    [InitializeOnLoad]
    internal static class V3WheelAudit
    {
        const string Switch = "SHANTUI_WHEEL_REPLAY";
        const int First = 4050, Last = 5800;

        static V3WheelAudit()
        {
            if (!Application.isBatchMode || Environment.GetEnvironmentVariable(Switch) != "1")
                return;
            EditorApplication.playModeStateChanged += state => {
                if (state == PlayModeStateChange.EnteredPlayMode)
                    EditorApplication.delayCall += Attach;
            };
        }

        static void Attach()
        {
            string course = Environment.GetEnvironmentVariable("YARD_V3_TRAVEL");
            if ((course != "haul" && course != "circuit") ||
                Environment.GetEnvironmentVariable("YARD_V3_WRITER") != "policy" ||
                Environment.GetEnvironmentVariable("YARD_V3_RECORD") != "1" ||
                Environment.GetEnvironmentVariable("YARD_TRAFFIC") != "0")
                return;
            var job = UnityEngine.Object.FindObjectOfType<YardDriver>();
            if (job && job.Tick == 0)
                new Recorder(job, Simulation.Instance);
        }

        sealed class Recorder
        {
            // Same order as ShantuiElectricDrive.Wheels.
            readonly string[] names = { "左前轮", "右前轮", "左后轮", "右后轮" };
            readonly RigidBody[] wheels = new RigidBody[4];
            readonly Dictionary<uint, int> byBody = new Dictionary<uint, int>();
            readonly double[] normal = new double[4];
            readonly int[] patches = new int[4];
            readonly Simulation sim;
            readonly YardDriver job;
            StreamWriter history, particles, contacts, geometry;

            public Recorder(YardDriver yard, Simulation simulation)
            {
                job = yard;
                sim = simulation;
                sim.StepCallbacks.PostStepForward += Record;
            }

            StreamWriter Open(string ext, string fields)
            {
                var output = new StreamWriter(new FileStream(job.Output + ext, FileMode.CreateNew, FileAccess.Write));
                output.WriteLine(fields);
                return output;
            }

            void Begin()
            {
                foreach (var body in job.Drive.GetComponentsInChildren<RigidBody>())
                {
                    int wheel = Array.IndexOf(names, body.name);
                    if (wheel < 0) continue;
                    if (wheels[wheel]) throw new InvalidDataException("Duplicate wheel body");
                    wheels[wheel] = body;
                    byBody.Add(body.Native.getId(), wheel);
                }
                if (byBody.Count != 4) throw new InvalidDataException("Expected four distinct Shantui wheels");
                history = Open(".wheel.csv", "tick,speed,lip_y,front_pitch_rad,rear_pitch_rad,front_roll_rad,rear_roll_rad,left_mps,right_mps,all_contacts,wheel,x,y,z,spin_mps,rigid_patches,rigid_normal_n");
                particles = Open(".grains.csv", "tick,particle,x,y,z,vx,vy,vz,radius,mass");
                contacts = Open(".interactions.csv", "tick,wheel,particle,enabled,impacting,x,y,z,depth,force_n,impact_normal_n");
                geometry = Open(".geometry.csv", "tick,wheel,component,other,enabled,x,y,z,nx,ny,nz,depth,normal_n,tangent_n,patch_n");
                sim.ContactCallbacks.OnForce(Rigid);
            }

            // Solved geometry-to-geometry contact resultants, kept separate
            // from the granular contact array. Returning false edits nothing.
            bool Rigid(ref ContactData c)
            {
                if (!c.HasContactPointForceData) return false;
                for (int i = 0; i < 4; ++i)
                {
                    var hub = wheels[i].transform;
                    bool a = c.Component1 && c.Component1.transform.IsChildOf(hub);
                    bool b = c.Component2 && c.Component2.transform.IsChildOf(hub);
                    if (!a && !b) continue;
                    ++patches[i];
                    normal[i] += c.TotalNormalForce.magnitude;
                    var other = a ? c.Component2 : c.Component1;
                    string kind = other ? other.GetType().Name : "unmapped";
                    string label = other ? other.name.Replace(',', '_').Replace('\n', '_').Replace('\r', '_') : "unmapped";
                    foreach (var point in c.Points)
                    {
                        var p = point.Position;
                        var n = point.Normal;
                        geometry.WriteLine(FormattableString.Invariant($"{job.Tick},{i},{kind},{label},{(point.Enabled?1:0)},{p.x:R},{p.y:R},{p.z:R},{n.x:R},{n.y:R},{n.z:R},{point.Depth:R},{point.Force.Normal.magnitude:R},{point.Force.Tangential.magnitude:R},{c.TotalNormalForce.magnitude:R}"));
                    }
                }
                return false;
            }

            static float Angle(Vector3 axis) => Mathf.Asin(Mathf.Clamp(axis.y, -1f, 1f));

            void Record()
            {
                // Job.Tick has advanced after issuing the previous command.
                // The synchronized post-step pose is the next pre-action state.
                int k = job.Tick;
                if (k < First - 1) return;
                if (k == First - 1) { Begin(); return; }
                if (k > Last || job.Done) { Close(); return; }
                var d = job.Drive;
                var soil = job.Terrain.GetSoilSimulationInterface();
                var interactions = soil.getParticleGeometryContacts();
                int count = interactions.Count;
                var touching = new HashSet<uint>();
                for (int j = 0; j < count; ++j)
                {
                    var c = interactions[j];
                    if (!soil.isParticleGeometryContactValid(c)) continue;
                    var body = c.getGeometryObject()?.getRigidBody();
                    if (body == null || !byBody.TryGetValue(body.getId(), out int i)) continue;
                    var position = c.getPoint().ToHandedVector3();
                    var id = c.getParticleId();
                    touching.Add(id);
                    var force = c.getLocalForce().ToHandedVector3().magnitude;
                    contacts.WriteLine(FormattableString.Invariant($"{k},{i},{id},{(c.getEnabled()?1:0)},{(c.getIsImpacting()?1:0)},{position.x:R},{position.y:R},{position.z:R},{c.getDepth():R},{force:R},{c.getImpactNormalForce():R}"));
                }

                var edge = job.Shovel.CuttingEdge.Center;
                for (int i = 0; i < 4; ++i)
                {
                    var p = wheels[i].transform.position;
                    float spin = -d.Wheels[i].GetCurrentSpeed() * d.Radius;
                    history.WriteLine(FormattableString.Invariant($"{k},{d.Speed:R},{edge.y:R},{Angle(d.Front.forward):R},{Angle(d.Rear.forward):R},{Angle(d.Front.right):R},{Angle(d.Rear.right):R},{d.LeftLift.Joint.GetCurrentSpeed():R},{d.RightLift.Joint.GetCurrentSpeed():R},{count},{i},{p.x:R},{p.y:R},{p.z:R},{spin:R},{patches[i]},{normal[i]:R}"));
                    patches[i] = 0;
                    normal[i] = 0.0;
                }
                var grains = job.Terrain.GetParticles();
                uint length = (uint)grains.size();
                for (uint j = 0; j < length; ++j)
                {
                    var particle = grains.at(j);
                    var p = particle.getPosition().ToHandedVector3();
                    var id = particle.getId();
                    bool near = touching.Contains(id);
                    for (int i = 0; i < 4 && !near; ++i)
                        near = (wheels[i].transform.position-p).sqrMagnitude <= 1.21f;
                    if (!near) continue;
                    var v = particle.getVelocity().ToHandedVector3();
                    particles.WriteLine(FormattableString.Invariant($"{k},{id},{p.x:R},{p.y:R},{p.z:R},{v.x:R},{v.y:R},{v.z:R},{particle.getRadius():R},{particle.getMass():R}"));
                }
                if (k == Last) Close();
            }

            void Close()
            {
                sim.StepCallbacks.PostStepForward -= Record;
                sim.ContactCallbacks.Remove(Rigid);
                history?.Dispose();
                particles?.Dispose();
                contacts?.Dispose();
                geometry?.Dispose();
            }
        }
    }
}
