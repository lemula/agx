using System;
using System.Collections.Generic;
using System.IO;
using AGXUnity;
using AGXUnity.Utils;
using UnityEditor;
using UnityEngine;

namespace ShantuiYard.Editor
{
    // Diagnostic only. Keep the earlier history of each watched particle and
    // each grain later observed close to the ground in the transport area.
    [InitializeOnLoad]
    internal static class V3GrainTrace
    {
        const int First = 2700, Last = 5800;
        static V3GrainTrace()
        {
            if (!Application.isBatchMode || Environment.GetEnvironmentVariable("SHANTUI_GRAIN_REPLAY") != "1")
                return;
            EditorApplication.playModeStateChanged += state => {
                if (state == PlayModeStateChange.EnteredPlayMode)
                    EditorApplication.delayCall += Attach;
            };
        }

        static void Attach()
        {
            var job = UnityEngine.Object.FindObjectOfType<YardDriver>();
            string course = Environment.GetEnvironmentVariable("YARD_V3_TRAVEL");
            if (!job || job.Tick != 0 || (course != "haul" && course != "circuit") ||
                Environment.GetEnvironmentVariable("YARD_V3_RECORD") != "1" ||
                Environment.GetEnvironmentVariable("YARD_TRAFFIC") != "0" ||
                Environment.GetEnvironmentVariable("YARD_V3_WRITER") != "policy") return;
            new Recorder(job, Simulation.Instance);
        }

        sealed class Recorder
        {
            readonly YardDriver job;
            readonly Simulation sim;
            readonly SortedSet<uint> selected = new SortedSet<uint> { 427, 529, 568, 654, 657, 661 };
            readonly Dictionary<uint, List<Sample>> history = new Dictionary<uint, List<Sample>>();
            StreamWriter samples, kept;

            struct Sample
            {
                public int Tick;
                public Vector3 Position, Velocity, Relative;
                public double Mass;
                public bool Inside;
            }

            public Recorder(YardDriver yard, Simulation simulation)
            {
                job = yard;
                sim = simulation;
                sim.StepCallbacks.PostStepForward += Observe;
            }

            void Observe()
            {
                int k = job.Tick;
                if (k < First) return;
                if (k == First)
                {
                    samples = new StreamWriter(new FileStream(job.Output+".track.csv", FileMode.CreateNew, FileAccess.Write));
                    kept = new StreamWriter(new FileStream(job.Output+".envelope.csv", FileMode.CreateNew, FileAccess.Write));
                    samples.WriteLine("tick,particle,x,y,z,vx,vy,vz,mass,along,side,dy,inside");
                    kept.WriteLine("tick,x,y,z,fx,fz,count,inside,kg,h0,h1,h2,h3,h4,h5,h6,h7");
                }
                var edge = job.Shovel.CuttingEdge.Center;
                var forward = Vector3.ProjectOnPlane(job.Drive.Front.forward, Vector3.up).normalized;
                var side = Vector3.Cross(Vector3.up, forward);
                var grains = job.Terrain.GetParticles();
                uint count = (uint)grains.size();
                double sum = 0;
                int n = 0;
                for (uint j = 0; j < count; ++j)
                {
                    var grain = grains.at(j);
                    uint id = (uint)grain.getId();
                    var p = grain.getPosition().ToHandedVector3();
                    var r = p-edge;
                    float a = Vector3.Dot(r, forward), s = Vector3.Dot(side, r);
                    bool inside = a >= -1.65f && a <= .30f && Mathf.Abs(s) <= 1.28f &&
                                  r.y >= -.64f && r.y <= 1.15f;
                    if (inside)
                    {
                        sum += grain.getMass();
                        ++n;
                    }
                    if (p.y <= .20f && p.z < -5f) selected.Add(id);
                    if (!history.TryGetValue(id, out var trace))
                        history.Add(id, trace = new List<Sample>());
                    trace.Add(new Sample {
                        Tick = k, Position = p, Velocity = grain.getVelocity().ToHandedVector3(),
                        Relative = new Vector3(a, s, r.y), Mass = grain.getMass(), Inside = inside
                    });
                }
                kept.Write(FormattableString.Invariant($"{k},{edge.x:R},{edge.y:R},{edge.z:R},{forward.x:R},{forward.z:R},{count},{n},{sum:R}"));
                var ground = job.Terrain;
                // Match V3TerrainHistory. The last site is the original c5 contact.
                kept.WriteLine(FormattableString.Invariant($",{ground.GetHeight(138,118):R},{ground.GetHeight(145,124):R},{ground.GetHeight(137,118):R},{ground.GetHeight(136,118):R},{ground.GetHeight(156,131):R},{ground.GetHeight(177,135):R},{ground.GetHeight(268,177):R},{ground.GetHeight(276,181):R}"));
                if (k >= Last || job.Done)
                {
                    sim.StepCallbacks.PostStepForward -= Observe;
                    foreach (var id in selected)
                        if (history.TryGetValue(id, out var trace))
                            foreach (var item in trace)
                            {
                                var p = item.Position;
                                var v = item.Velocity;
                                var r = item.Relative;
                                samples.WriteLine(FormattableString.Invariant($"{item.Tick},{id},{p.x:R},{p.y:R},{p.z:R},{v.x:R},{v.y:R},{v.z:R},{item.Mass:R},{r.x:R},{r.y:R},{r.z:R},{(item.Inside ? 1 : 0)}"));
                            }
                    history.Clear();
                    samples?.Dispose();
                    kept?.Dispose();
                }
            }
        }
    }
}
