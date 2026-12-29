using System;
using System.Globalization;
using System.IO;
using AGXUnity;
using AGXUnity.Model;
using AGXUnity.Rendering;
using AGXUnity.Utils;
using UnityEditor;
using UnityEngine;
using Object = UnityEngine.Object;

namespace ShantuiYard.Editor
{
    // No stored scene changes. Station labels, overhead camera, receiver and
    // approach surface remain fixed. Only the two heap volumes receive presets.
    internal static class V3Fixture
    {
        const string Materials = "Assets/control/ShantuiYard/Materials/";
        static string Env(string name) => Environment.GetEnvironmentVariable(name);
        static string Condition => Env("YARD_V3_SCENE");
        static float Scale => float.Parse(Env("YARD_V3_HEIGHT"), CultureInfo.InvariantCulture);
        static bool Enabled => Application.isBatchMode && !string.IsNullOrEmpty(Condition);
        static bool Crossed => Condition == "cross";
        static bool MassCheck => !string.IsNullOrEmpty(Env("YARD_V3_BALLAST_KG"));
        static double initialMass;

        public static void Configure()
        {
            if (!Enabled) return;
            if (Env("YARD_V3_RECORD") != "1" || Env("YARD_V3_PILOT") != "1" ||
                string.IsNullOrEmpty(Env("YARD_DISPATCH_PLAN")) || Env("YARD_AGENT") != "off" ||
                (Condition != "standard" && !Crossed && Condition != "empty") ||
                (Condition == "empty") != !string.IsNullOrEmpty(Env("YARD_V3_EMPTY")) ||
                !(Scale >= .90f && Scale <= 1.10f))
                throw new InvalidOperationException("Invalid V3 simulation fixture");
            var job = Object.FindObjectOfType<YardDriver>();
            var dual = job.GetComponent<DualYard>();
            var data = Object.Instantiate(job.Surface.terrainData);
            int n = data.heightmapResolution;
            if (n != 513) throw new InvalidDataException("Unexpected dual terrain grid");
            float[,] heights = data.GetHeights(0, 0, n, n);
            for (int z = 0; z < n; ++z)
                for (int x = 0; x < n; ++x)
                    heights[z, x] *= Scale;
            data.SetHeights(0, 0, heights);
            job.Surface.GetComponent<Terrain>().terrainData = data;
            job.Surface.terrainData = data;
            // Symmetric masks, even for the material that matches the default ground.
            var volume = new GameObject("V3 | S02 physical volume");
            volume.transform.SetParent(job.Terrain.transform, false);
            volume.transform.position = new Vector3(0, 1.2f, 6.85f);
            var patch = dual.PilotPatch = volume.AddComponent<TerrainMaterialPatch>();
            var dry = Object.Instantiate(AssetDatabase.LoadAssetAtPath<DeformableTerrainMaterial>(
                Materials + "Dry sand.asset"));
            var rock = Object.Instantiate(AssetDatabase.LoadAssetAtPath<DeformableTerrainMaterial>(
                Materials + "Crushed rock.asset"));
            dual.RockPatch.TerrainMaterial = Crossed ? dry : rock;
            patch.TerrainMaterial = Crossed ? rock : dry;
            patch.DisableShapes = patch.DisableVisuals = true;
            patch.OverrideVisuals = false;
            var mask = new GameObject("V3 | S02 mask");
            mask.transform.SetParent(volume.transform, false);
            var shape = mask.AddComponent<AGXUnity.Collide.Box>();
            shape.HalfExtents = new Vector3(5.4f, 1.75f, 5.55f);
            ShapeVisual.Create(shape).GetComponent<MeshRenderer>().enabled = false;
        }

        public static void Verify(YardDriver job)
        {
            if (!Enabled) return;
            if (!job.Dual || !job.Rig || job.Rig.CrossTraffic || job.Tick != 0 || !job.Dual.PilotPatch)
                throw new InvalidOperationException("V3 requires fresh dual scene without cross traffic");
            if (MassCheck) Ballast(job, true);
            var terrain = job.Terrain.GetInitialized<DeformableTerrain>();
            job.Dual.PilotPatch.GetInitialized<TerrainMaterialPatch>();
            job.Dual.RockPatch.GetInitialized<TerrainMaterialPatch>();
            using var audit = new StreamWriter(new FileStream(job.Output + ".fixture.csv",
                FileMode.CreateNew, FileAccess.Write));
            audit.WriteLine("station,x,z,height_m,density,friction_deg,cohesion_pa");
            foreach (int cx in new[] { 133, 256 }) {
                bool first = cx == 133;
                string site = first ? "S01" : "S02";
                float expected = first != Crossed ? 44f : 39f;
                foreach (int dx in new[] { -9, 0, 9 }) {
                    foreach (int dz in new[] { 26, 32, 55 }) {
                        float x = (cx + dx - 256) * .1f, z = dz * .1f;
                        float h = terrain.GetHeight(cx + dx, 256 + dz);
                        var point = new Vector3(x, .10f, z).ToHandedVec3();
                        var b = terrain.Native.getTerrainMaterial(point).getBulkProperties();
                        double rho = b.getDensity(), phi = b.getFrictionAngle() * Mathf.Rad2Deg;
                        double c = b.getCohesion();
                        if (!(System.Math.Abs(expected - phi) < .01 && System.Math.Abs(rho - 1474) < .01
                              && System.Math.Abs(c) < .01 && h > .10f &&
                              (dz != 32 || Mathf.Abs(h - Scale * .66f) < .01f)))
                            throw new InvalidDataException(FormattableString.Invariant(
                                $"Unexpected V3 voxel {site} x={x} z={z} h={h} rho={rho} phi={phi}"));
                        audit.WriteLine(FormattableString.Invariant($"{site},{x:R},{z:R},{h:R},{rho:R},{phi:R},{c:R}"));
                    }
                }
            }
        }

        // One transient simulator body only. Keep the native centre of mass
        // and geometry fixed. This is not a model of the distribution of soil.
        static void Ballast(YardDriver job, bool install)
        {
            int extra = int.Parse(Env("YARD_V3_BALLAST_KG"), CultureInfo.InvariantCulture);
            string trial = Env("YARD_V3_EMPTY");
            if (Condition != "empty" || (trial != "e11" && trial != "e12" && trial != "e13") ||
                (extra != 0 && extra != 200 && extra != 400 && extra != 600))
                throw new InvalidOperationException("Ballast requires a separate held-out excitation");
            var properties = job.Shovel.RigidBody.GetInitialized<AGXUnity.RigidBody>().Native.getMassProperties();
            if (install) {
                initialMass = properties.getMass();
                if (extra != 0) properties.setMass(initialMass + extra);
            }
            double actual = properties.getMass();
            if (!(initialMass > 0 && System.Math.Abs(actual - initialMass - extra) < .001))
                throw new InvalidDataException("V3 bucket mass check failed");
            using var ledger = new StreamWriter(new FileStream(job.Output + ".ballast.csv",
                install ? FileMode.CreateNew : FileMode.Append, FileAccess.Write));
            if (install) ledger.WriteLine("tick,initial_kg,extra_kg,readback_kg");
            ledger.WriteLine(FormattableString.Invariant($"{job.Tick},{initialMass:R},{extra},{actual:R}"));
        }

        // A calibration has no delivery. Never mark a dispatch successful here.
        public static bool EmptyEnd(YardDriver job)
        {
            if (!Enabled || Condition != "empty" || job.Stage != "EmptyComplete" ||
                !job.Done || job.Success || job.EmergencyStop || job.Hits != 0 || job.Rig.TrafficHits != 0)
                return false;
            if (MassCheck) Ballast(job, false);
            return true;
        }
    }
}
