using System;
using System.IO;
using AGXUnity;
using AGXUnity.Model;
using AGXUnity.Rendering;
using AGXUnity.Utils;
using UnityEditor;
using UnityEditor.SceneManagement;
using UnityEngine;
using Object = UnityEngine.Object;

namespace ShantuiYard.Editor
{
    // Editor-only response test in the original S02 straight lane. No ROS publisher,
    // no planner, no scenario rebuild. Never save the scene or modify a shared preset.
    [InitializeOnLoad]
    public static class V3MaterialTrial
    {
        const string Root = "Assets/control/ShantuiYard/";
        const string Active = "ShantuiYard.V3MaterialTrial";
        const float Dt = .01f;
        static V3MaterialTrial() => EditorApplication.playModeStateChanged += OnState;

        static string Lane => Environment.GetEnvironmentVariable("YARD_V3_LANE") ?? "center";

        public static void Run()
        {
            if (!Application.isBatchMode || EditorApplication.isPlaying)
                throw new InvalidOperationException("Use a separate Unity batch process");
            var material = Environment.GetEnvironmentVariable("YARD_V3_MATERIAL");
            if (material != "sand" && material != "gravel" && material != "sand_1550" && material != "gravel_1550")
                throw new ArgumentException("YARD_V3_MATERIAL must be sand, gravel, sand_1550 or gravel_1550");
            var output = Environment.GetEnvironmentVariable("YARD_OUTPUT");
            if (string.IsNullOrEmpty(output) || File.Exists(output + ".csv"))
                throw new IOException("Set a fresh YARD_OUTPUT prefix");
            EditorSceneManager.OpenScene(Root + "Scenes/ShantuiDrySand.unity");
            var job = Object.FindObjectOfType<SandMission>();
            if (Lane != "center" && Lane != "left" && Lane != "right")
                throw new ArgumentException("YARD_V3_LANE must be center, left or right");
            // Shift the entire vehicle across the level segment of the same face.
            float offset = Lane == "center" ? 0 : Lane == "left" ? -.15f : .15f;
            job.Drive.transform.position += Vector3.right * offset;
            PrefabUtility.RecordPrefabInstancePropertyModifications(job.Drive.transform);
            job.enabled = false; // retain Awake contact materials, disable the original Start/Step loop
            var data = Object.Instantiate(job.Surface.terrainData);
            job.Surface.GetComponent<Terrain>().terrainData = data;
            job.Surface.terrainData = data;
            AddPatch(job.Sand, material);
            SessionState.SetBool(Active, true);
            EditorApplication.isPlaying = true;
        }

        static void AddPatch(DeformableTerrain terrain, string material)
        {
            // Same patch dimensions as DualYardBuilder. The approach and wheel surface
            // remain dry sand, only voxels around the heap get the second material.
            var volume = new GameObject("V3 | S02 material mask");
            volume.transform.SetParent(terrain.transform, false);
            volume.transform.position = new Vector3(0, 1.2f, 6.85f);
            var patch = volume.AddComponent<TerrainMaterialPatch>();
            var filename = material.StartsWith("gravel", StringComparison.Ordinal) ? "Crushed rock" : "Dry sand";
            var preset = AssetDatabase.LoadAssetAtPath<DeformableTerrainMaterial>(
                Root + "Materials/" + filename + ".asset");
            var clone = Object.Instantiate(preset);
            if (material.EndsWith("_1550", StringComparison.Ordinal)) clone.Density = 1550;
            patch.TerrainMaterial = clone;
            patch.DisableShapes = patch.DisableVisuals = true;
            patch.OverrideVisuals = false;
            var mask = new GameObject("V3 | Voxel mask");
            mask.transform.SetParent(volume.transform, false);
            var shape = mask.AddComponent<AGXUnity.Collide.Box>();
            shape.HalfExtents = new Vector3(5.4f, 1.75f, 5.55f);
            ShapeVisual.Create(shape).GetComponent<MeshRenderer>().enabled = false;
        }

        static void OnState(PlayModeStateChange state)
        {
            if (state != PlayModeStateChange.EnteredPlayMode || !SessionState.GetBool(Active, false)) return;
            SessionState.EraseBool(Active);
            EditorApplication.delayCall += () => {
                try {
                    Measure();
                    EditorApplication.Exit(0);
                } catch (System.Exception ex) {
                    Debug.LogException(ex);
                    EditorApplication.Exit(1);
                }
            };
        }

        static void Measure()
        {
            var job = Object.FindObjectOfType<SandMission>();
            if (!job || job.enabled) throw new InvalidOperationException("Unexpected controller");
            var sim = Simulation.Instance.GetInitialized<Simulation>();
            sim.AutoSteppingMode = Simulation.AutoSteppingModes.Disabled;
            agx.agxSWIG.setNumThreads(1);
            Time.fixedDeltaTime = sim.TimeStep = Dt;
            job.Drive.Initialize();
            var terrain = job.Sand.GetInitialized<DeformableTerrain>();
            job.Shovel.GetInitialized<DeformableTerrainShovel>();
            var material = Environment.GetEnvironmentVariable("YARD_V3_MATERIAL");
            var expected = terrain.GetComponentInChildren<TerrainMaterialPatch>()
                .GetInitialized<TerrainMaterialPatch>().TerrainMaterial;
            var bulk = terrain.Native.getTerrainMaterial(new Vector3(0, 1, 6.68f).ToHandedVec3())
                .getBulkProperties();
            double rho = bulk.getDensity(), phi = bulk.getFrictionAngle() * Mathf.Rad2Deg;
            double cohesion = bulk.getCohesion();
            var toe = terrain.Native.getTerrainMaterial(new Vector3(0, .10f, 2.6f).ToHandedVec3())
                .getBulkProperties();
            // This fixture has a 257 x 257, 0.1 m grid centred on the world origin.
            float height = terrain.GetHeight(128, 160);
            if (!(System.Math.Abs(height - .66) < .01 &&
                  System.Math.Abs(toe.getDensity() - rho) < .01 &&
                  System.Math.Abs(toe.getFrictionAngle() * Mathf.Rad2Deg - phi) < .01 &&
                  System.Math.Abs(phi - expected.FrictionAngle) < .01 &&
                  System.Math.Abs(rho - expected.Density) < .01 && System.Math.Abs(cohesion - expected.Cohesion) < .01))
                throw new InvalidDataException("Native heap material does not match requested preset");
            Debug.Log(FormattableString.Invariant($"V3 probe {material} density={rho} angle={phi} cohesion={cohesion}"));
            var scanner = new ProfileScanner(job.Drive, job.Shovel, job.Surface, job.LipBottom);
            var output = Path.GetFullPath(Environment.GetEnvironmentVariable("YARD_OUTPUT"));
            Directory.CreateDirectory(Path.GetDirectoryName(output));
            using var writer = new StreamWriter(new FileStream(output + ".csv", FileMode.CreateNew, FileAccess.Write));
            writer.WriteLine("tick,material,density,friction_deg,cohesion_pa,speed,wheel_speed,lift,curl,left_n,right_n,curl_n,lip_x,lip_y,lip_z,reach,lift_cmd,curl_cmd,speed_cmd,rate_cmd,split,gamma,rear_z,initial_height_m,pair_id");
            int overload = 0;
            try {
                for (int tick = 0; tick <= 1040; tick++) {
                    // Fixed kinematic requests. Do not switch commands on measured force or slip.
                    float lift = Mathf.MoveTowards(0, ScoopController.CutLift, (tick + 1) * Dt * .084f);
                    float curl = Mathf.MoveTowards(0, ScoopController.CutCurl, (tick + 1) * Dt * .115f);
                    float v = Mathf.Clamp((tick - 150) * Dt * .8f, 0, .40f);
                    var m = scanner.Read(false);
                    var p = job.Shovel.CuttingEdge.Center;
                    overload = Mathf.Max(Mathf.Abs(m.LeftN), Mathf.Abs(m.RightN)) > 105000 ||
                        Mathf.Abs(m.CurlN) > 109000 ? overload + 1 : 0;
                    if (tick == 0 && Mathf.Abs(p.x - (Lane == "center" ? 0 : Lane == "left" ? -.15f : .15f)) > .01f)
                        throw new InvalidDataException("V3 lane mismatch");
                    if (overload > 25 || Mathf.Abs(m.LiftSplit) > .005f || Mathf.Abs(m.Angle) > .09f ||
                        (tick > 100 && Mathf.Min(m.LipHeight, m.HeelHeight) < .004f))
                        throw new InvalidDataException("V3 probe limit at tick " + tick);
                    writer.WriteLine(FormattableString.Invariant($"{tick},{material},{rho:R},{phi:R},{cohesion:R},{m.Speed:R},{m.WheelSpeed:R},{m.Lift:R},{m.Curl:R},{m.LeftN:R},{m.RightN:R},{m.CurlN:R},{p.x:R},{p.y:R},{p.z:R},{m.LipReach:R},{lift:R},{curl:R},{v:R},0,{m.LiftSplit:R},{m.Angle:R},{job.Drive.Rear.position.z:R},{height:R},{Lane}"));
                    job.Drive.Drive(v, 0, lift, curl, Dt);
                    sim.DoStep();
                }
            } finally {
                job.Drive.Hold();
            }
        }
    }
}
