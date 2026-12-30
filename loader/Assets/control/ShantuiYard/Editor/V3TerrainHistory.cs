using System;
using System.IO;
using AGXUnity;
using AGXUnity.Utils;
using UnityEditor;
using UnityEngine;

namespace ShantuiYard.Editor
{
    // Optional history of fixed terrain samples, never sent over the bridge.
    // Sites come from previously measured contact points, not a map for control.
    [InitializeOnLoad]
    internal static class V3TerrainHistory
    {
        static readonly Vector2Int[] Sites = {
            new Vector2Int(-118,-138), new Vector2Int(-111,-132),
            new Vector2Int(-119,-138), new Vector2Int(-120,-138),
            new Vector2Int(-100,-125), new Vector2Int(-79,-121),
            new Vector2Int(12,-79)
        };
        const int Last = 5800;
        static V3TerrainHistory()
        {
            if (!Application.isBatchMode || Environment.GetEnvironmentVariable("SHANTUI_GRID_REPLAY") != "1" ||
                Environment.GetEnvironmentVariable("SHANTUI_WHEEL_REPLAY") != "1")
                return;
            EditorApplication.playModeStateChanged += state => {
                if (state == PlayModeStateChange.EnteredPlayMode)
                    EditorApplication.delayCall += Attach;
            };
        }

        static void Attach()
        {
            var job = UnityEngine.Object.FindObjectOfType<YardDriver>();
            if (!job || job.Tick != 0 || Environment.GetEnvironmentVariable("YARD_V3_RECORD") != "1" ||
                Environment.GetEnvironmentVariable("YARD_V3_WRITER") != "policy") return;
            new Recorder(job, Simulation.Instance);
        }

        sealed class Recorder
        {
            readonly YardDriver job;
            readonly Simulation sim;
            StreamWriter grid, loose;

            public Recorder(YardDriver yard, Simulation simulation)
            {
                job = yard;
                sim = simulation;
                sim.StepCallbacks.PostStepForward += Observe;
            }

            void Observe()
            {
                int k = job.Tick;
                if (k == 1)
                {
                    grid = new StreamWriter(new FileStream(job.Output+".terrain.csv", FileMode.CreateNew, FileAccess.Write));
                    loose = new StreamWriter(new FileStream(job.Output+".loose.csv", FileMode.CreateNew, FileAccess.Write));
                    grid.WriteLine("tick,site,ix,iz,height,particles");
                    loose.WriteLine("tick,particle,x,y,z,vx,vy,vz,radius,mass");
                }
                var grains = job.Terrain.GetParticles();
                uint count = (uint)grains.size();
                for (int i = 0; i < Sites.Length; ++i)
                {
                    var q = Sites[i];
                    float h = job.Terrain.GetHeight(256+q.x,256+q.y);
                    grid.WriteLine(FormattableString.Invariant($"{k},{i},{q.x},{q.y},{h:R},{count}"));
                }
                for (uint j = 0; j < count; ++j)
                {
                    var particle = grains.at(j);
                    var p = particle.getPosition().ToHandedVector3();
                    if (p.z > -7.3f || p.y > 1.3f) continue;
                    bool near = false;
                    foreach (var q in Sites)
                    {
                        float dx = p.x-.1f*q.x, dz = p.z-.1f*q.y;
                        if (dx*dx+dz*dz <= .25f) { near = true; break; }
                    }
                    if (!near) continue;
                    var v = particle.getVelocity().ToHandedVector3();
                    loose.WriteLine(FormattableString.Invariant($"{k},{particle.getId()},{p.x:R},{p.y:R},{p.z:R},{v.x:R},{v.y:R},{v.z:R},{particle.getRadius():R},{particle.getMass():R}"));
                }
                if (k >= Last || job.Done)
                {
                    sim.StepCallbacks.PostStepForward -= Observe;
                    grid?.Dispose();
                    loose?.Dispose();
                }
            }
        }
    }
}
