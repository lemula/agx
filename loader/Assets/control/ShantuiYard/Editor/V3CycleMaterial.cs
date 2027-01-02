using System;
using System.Globalization;
using System.IO;
using AGXUnity;
using AGXUnity.Model;
using AGXUnity.Utils;
using UnityEditor;
using UnityEngine;
using Math = System.Math;
using Object = UnityEngine.Object;

namespace ShantuiYard.Editor
{
    // Optional, transient physical assignment. The task, floor, station visuals,
    // scanner, route and hopper contracts remain those of the ordinary dual yard.
    internal sealed class V3CycleMaterial
    {
        const string MediumKey = "YARD_V3_MEDIUM";
        const string SiteKey = "YARD_V3_SITE";
        const string Pending = "ShantuiYard.V3CycleMaterial";
        const string Header = "station,x,z,height_m,density,friction_deg,cohesion_pa";
        static string Env(string name) => Environment.GetEnvironmentVariable(name);
        readonly string site;
        readonly string medium;
        bool sampled;
        readonly float height;

        // Independent signatures of the five allowed native bulk materials. A failed
        // preset load can leave plausible default values; the name alone is insufficient.
        static (string preset, double density, double angle, double cohesion, double particle,
                double modulus, double compression) Profile(string code)
        {
            switch (code) {
                case "sand": return ("sand_1", 1474, 39.00124, 0, 0, 4.5e6, .05);
                case "rock": return ("gravel_1", 1474, 43.99743, 0, 0, 4.6e6, .025);
                case "dirt": return ("dirt_1", 1474, 39.98099, 2100, 2500, 6.5e6, .11);
                case "wet": return ("wet_sand", 1474, 33.00237, 5000, 15000, 4.0e6, .05);
                case "lime": return ("limestone_dry_loose", 1400, 45.26367, 0, 0, 1.0e7, .05);
                default: throw new ArgumentException("Unsupported V3 medium");
            }
        }

        V3CycleMaterial(string station, string code)
        {
            if (station != "S01" && station != "S02")
                throw new ArgumentException("Missing or invalid V3 station");
            Profile(code);
            site = station;
            medium = code;
            height = float.Parse(Env("YARD_V3_HEIGHT"), CultureInfo.InvariantCulture);
            if (!(height >= .90f && height <= 1.10f))
                throw new ArgumentException("Invalid heap height");
        }

        public static void CheckRequest()
        {
            SessionState.EraseString(Pending);
            if (string.IsNullOrEmpty(Env(MediumKey)) && string.IsNullOrEmpty(Env(SiteKey))) return;
            // Refuse rebuilds before YardTrial.Run could write a project asset.
            if (!Application.isBatchMode || EditorApplication.isPlaying ||
                Env("YARD_BUILD") == "1" || !File.Exists(DualYardBuilder.Scene) ||
                !File.Exists(Env("YARD_DISPATCH_PLAN")) || string.IsNullOrEmpty(Env("YARD_OUTPUT")) ||
                Env("YARD_V3_SCENE") != "standard" || Env("YARD_V3_RECORD") != "1" ||
                Env("YARD_V3_PILOT") != "1" || Env("YARD_V3_CONTACT") != "1" ||
                Env("YARD_AGENT") != "off" || Env("YARD_TRAFFIC") != "0" ||
                !string.IsNullOrEmpty(Env("YARD_V3_EMPTY")) || !string.IsNullOrEmpty(Env("YARD_V3_BALLAST_KG")))
                throw new InvalidOperationException("V3 medium requires an isolated, fixed-plan trial");
            _ = new V3CycleMaterial(Env(SiteKey), Env(MediumKey));
        }

        // Retain distinct patches at both stations, including when the target
        // material happens to equal the reference station's original preset.
        string Assigned(string station)
        {
            if (station == site) return medium;
            string original = station == "S01" ? "rock" : "sand";
            if (original != medium) return original;
            return original == "rock" ? "sand" : "rock";
        }

        public static void Configure()
        {
            if (string.IsNullOrEmpty(Env(MediumKey))) return;
            var assignment = new V3CycleMaterial(Env(SiteKey), Env(MediumKey));
            var dual = Object.FindObjectOfType<DualYard>();
            if (!dual || !dual.PilotPatch || !dual.RockPatch ||
                dual.PilotPatch.TerrainMaterial == dual.RockPatch.TerrainMaterial)
                throw new InvalidOperationException("Expected distinct V3 fixture masks");

            void Apply(TerrainMaterialPatch patch, string station)
            {
                var clone = patch.TerrainMaterial;
                if (!clone || EditorUtility.IsPersistent(clone))
                    throw new InvalidOperationException("Refusing to edit a shared material");
                var spec = Profile(assignment.Assigned(station));
                if (clone.PresetName != spec.preset) clone.SetPresetNameAndUpdateValues(spec.preset);
                if (!(Math.Abs(clone.Density - spec.density) < .01 &&
                      Math.Abs(clone.FrictionAngle - spec.angle) < .01 &&
                      Math.Abs(clone.Cohesion - spec.cohesion) < .01))
                    throw new InvalidDataException("Could not load V3 material");
            }
            Apply(dual.RockPatch, "S01");
            Apply(dual.PilotPatch, "S02");

            // SessionState survives the editor's Play mode domain reload. Remove
            // both keys before DispatchPanel.Awake or YardDriver.Start can run.
            SessionState.SetString(Pending, assignment.site + "/" + assignment.medium);
            Environment.SetEnvironmentVariable(MediumKey, null);
            Environment.SetEnvironmentVariable(SiteKey, null);
            if (Env(MediumKey) != null || Env(SiteKey) != null)
                throw new InvalidOperationException("V3 assignment leaked to the child environment");
        }

        public static V3CycleMaterial Restore()
        {
            var request = SessionState.GetString(Pending, "");
            if (request == "") return null;
            SessionState.EraseString(Pending);
            var parts = request.Split('/');
            if (parts.Length != 2 || Env(MediumKey) != null || Env(SiteKey) != null)
                throw new InvalidOperationException("Unexpected V3 environment after reload");
            return new V3CycleMaterial(parts[0], parts[1]);
        }

        public void Verify(YardDriver job)
        {
            var panel = job.GetComponent<DispatchPanel>();
            if (!Application.isBatchMode || !job.Dual || !job.Dual.PilotPatch || !job.Rig ||
                job.Rig.CrossTraffic || job.Tick != 0 || job.Done || !panel || panel.Approved == null ||
                panel.Count != 1 || panel.Current(1).source != site || panel.Agent != "off")
                throw new InvalidOperationException("Require one matching stationary-start V3 dispatch");
            job.Dual.PilotPatch.GetInitialized<TerrainMaterialPatch>();
            job.Dual.RockPatch.GetInitialized<TerrainMaterialPatch>();
            ReadGrid(job, true);
        }

        public void BeforeApproach(YardDriver job)
        {
            if (sampled || job.Done ||
                (job.Stage != "Scan" && job.Stage != "Approach" && job.Stage != "Probe")) return;
            ReadGrid(job, false);
            sampled = true;
        }

        void ReadGrid(YardDriver job, bool initial)
        {
            var terrain = job.Terrain.GetInitialized<DeformableTerrain>();
            var native = terrain.Native;
            var grid = native.getTerrainGridControl();
            using var fixture = initial ? new StreamWriter(new FileStream(job.Output + ".fixture.csv",
                FileMode.CreateNew, FileAccess.Write)) : null;
            using var audit = new StreamWriter(new FileStream(job.Output + ".medium.csv",
                initial ? FileMode.CreateNew : FileMode.Append, FileAccess.Write));
            fixture?.WriteLine(Header);
            if (initial)
                audit.WriteLine("tick,source,zone," + Header +
                    ",young_pa,compression_index,particle_cohesion_pa,particle_friction,compaction,occupancy");
            foreach (int cx in new[] { 133, 256 }) {
                string station = cx == 133 ? "S01" : "S02";
                void Sample(int dx, int dz)
                {
                    bool lane = dz == 0;
                    var spec = Profile(lane ? "sand" : Assigned(station));
                    int ix = cx + dx, iz = 256 + dz;
                    float x = (ix - 256) * .1f, z = dz * .1f;
                    float h = terrain.GetHeight(ix, iz);
                    var point = new Vector3(x, .10f, z).ToHandedVec3();
                    var material = native.getTerrainMaterial(point);
                    var bulk = material.getBulkProperties();
                    var grains = material.getParticleProperties();
                    double rho = bulk.getDensity(), phi = bulk.getFrictionAngle() * Mathf.Rad2Deg;
                    double c = bulk.getCohesion(), young = bulk.getYoungsModulus();
                    double compression = material.getCompactionProperties().getCompressionIndex();
                    double cohesion = grains.getParticleCohesion(), friction = grains.getParticleSurfaceFriction();
                    if (!(Math.Abs(rho - spec.density) < .01 && Math.Abs(phi - spec.angle) < .01 &&
                          Math.Abs(c - spec.cohesion) < .01 && Math.Abs(young - spec.modulus) < 2 &&
                          Math.Abs(compression - spec.compression) < .00001 &&
                          Math.Abs(cohesion - spec.particle) < .01 && friction > 0 && friction <= 1))
                        throw new InvalidDataException($"Unexpected native material at {station} ({ix},{iz})");
                    string row = FormattableString.Invariant($"{station},{x:R},{z:R},{h:R},{rho:R},{phi:R},{c:R}");
                    string surface = ","; // No active soil column at the zero-depth apron.
                    if (lane) {
                        if (!(Math.Abs(h) < .002)) throw new InvalidDataException("Non-flat V3 apron");
                    } else {
                        if (!(h > .10 && h <= 2.5 && (!initial || Math.Abs(h - .66 * (z - 2.2) * height) < .01)))
                            throw new InvalidDataException("Unexpected V3 heap shape");
                        // Both heightfield indices are reversed by DeformableTerrain.GetHeight.
                        var p = new agx.Vec2i(512 - ix, 512 - iz);
                        float compact = grid.getSurfaceCompaction(p), occupancy = grid.getSurfaceOccupancy(p);
                        if (!(compact > 0 && compact <= 2 && occupancy >= 0 && occupancy <= 2))
                            throw new InvalidDataException("Invalid V3 surface voxel");
                        surface = FormattableString.Invariant($"{compact:R},{occupancy:R}");
                        fixture?.WriteLine(row);
                    }
                    string zone = lane ? "lane" : "heap";
                    audit.WriteLine(FormattableString.Invariant($"{job.Tick},{site},{zone},{row},{young:R},{compression:R},{cohesion:R},{friction:R},{surface}"));
                }
                foreach (int dx in new[] { -9, 0, 9 })
                    foreach (int dz in new[] { 26, 32, 55 })
                        Sample(dx, dz);
                Sample(0, 0);
            }
        }
    }
}
