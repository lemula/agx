using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using AGXUnity;
using UnityEditor;
using UnityEditor.SceneManagement;
using UnityEngine;

namespace LoaderWork.Editor
{
    [InitializeOnLoad]
    public static class LoaderBatch
    {
        static LoaderBatch() => EditorApplication.playModeStateChanged += OnModeChanged;

        public static void Probe()
        {
            SessionState.SetString("LoaderWork.Batch", "probe");
            Open();
        }

        public static void Run()
        {
            SessionState.SetString("LoaderWork.Batch", "run");
            Open();
        }

        static void Open()
        {
            if (!File.Exists(LoaderWorkSetup.ScenePath))
                LoaderWorkSetup.Build();
            else
                EditorSceneManager.OpenScene(LoaderWorkSetup.ScenePath);
            if (SessionState.GetString("LoaderWork.Batch", "") == "probe")
            {
                var mission = UnityEngine.Object.FindObjectOfType<LoaderMission>();
                if (mission != null) mission.AutoStart = false;
            }
            Application.runInBackground = true;
            EditorApplication.isPlaying = true;
        }

        static void OnModeChanged(PlayModeStateChange mode)
        {
            string operation = SessionState.GetString("LoaderWork.Batch", "");
            if (mode != PlayModeStateChange.EnteredPlayMode || operation == "") return;
            EditorApplication.delayCall += () =>
            {
                try
                {
                    if (operation == "probe") Calibrate();
                    else Validate();
                }
                catch (System.Exception e)
                {
                    Debug.LogException(e);
                    EditorApplication.Exit(1);
                }
            };
        }

        static void Validate()
        {
            var mission = UnityEngine.Object.FindObjectOfType<LoaderMission>();
            mission.Initialize();
            var simulation = Simulation.Instance;
            simulation.AutoSteppingMode = Simulation.AutoSteppingModes.Disabled;
            simulation.TimeStep = .01f;
            string cycles = Environment.GetEnvironmentVariable("LOADER_WORK_CYCLES");
            if (int.TryParse(cycles, out int requested) && requested > 0)
                mission.Yard.TargetCycles = requested;
            var watch = System.Diagnostics.Stopwatch.StartNew();
            var destination = Environment.GetEnvironmentVariable("LOADER_WORK_RESULT") ?? "/tmp/loader_work_result.json";
            EditorApplication.CallbackFunction pump = null;
            pump = () =>
            {
                try
                {
                    for (int i = 0; i < 36 && !mission.Finished && mission.Fault == ""; i++)
                        simulation.DoStep();
                    if (!mission.Finished && mission.Fault == "" && watch.Elapsed.TotalMinutes < 20)
                        return;
                    var report = mission.Summarize();
                    File.WriteAllText(destination, JsonUtility.ToJson(report, true));
                    EditorApplication.update -= pump;
                    SessionState.EraseString("LoaderWork.Batch");
                    EditorApplication.Exit(mission.Finished ? 0 : 1);
                }
                catch (System.Exception e)
                {
                    Debug.LogException(e);
                    EditorApplication.update -= pump;
                    EditorApplication.Exit(1);
                }
            };
            EditorApplication.update += pump;
        }

        static void Calibrate()
        {
            var yard = UnityEngine.Object.FindObjectOfType<LoaderYard>();
            var vehicle = yard.Vehicle;
            vehicle.Initialize();
            var simulation = Simulation.Instance;
            simulation.AutoSteppingMode = Simulation.AutoSteppingModes.Disabled;
            simulation.TimeStep = .01f;
            var data = new List<object>();
            var mesh = vehicle.Shovel.GetComponentInChildren<MeshFilter>();
            Action<string> record = label =>
            {
                var edge = vehicle.Shovel.CuttingEdge.Center;
                var axle = vehicle.RearAxle.position;
                var minimum = mesh.sharedMesh.vertices.Min(v => mesh.transform.TransformPoint(v).y);
                data.Add(new
                {
                    label, time = simulation.Native.getTimeStamp(), axle = new[] { axle.x, axle.y, axle.z },
                    edge = new[] { edge.x, edge.y, edge.z }, minimum, forward = vehicle.RearAxle.forward.ToString("F4"),
                    vehicle.RearLength, vehicle.FrontLength, vehicle.Speed, vehicle.WheelSpeed, vehicle.Lift, vehicle.Tilt,
                    vehicle.Articulation,
                    top = vehicle.Shovel.TopEdge.Center.ToString("F4"),
                    bottomFront = mesh.sharedMesh.vertices.Select(v => mesh.transform.TransformPoint(v))
                        .Where(v => v.z > axle.z + 1.25f).Select(v => v.y).DefaultIfEmpty(0).Min(),
                    bottomRear = mesh.sharedMesh.vertices.Select(v => mesh.transform.TransformPoint(v))
                        .Where(v => v.z < axle.z + 1.12f).Select(v => v.y).DefaultIfEmpty(0).Min(),
                    dynamicMass = vehicle.Shovel.Native.getDynamicMass(),
                    front = vehicle.FrontAxle.forward.ToString("F4"),
                    mass = vehicle.Shovel.Native.getInnerSoilMass(), particles = yard.Terrain.GetParticles().size()
                });
            };
            Action<int, float, float, float, float> step = (steps, speed, rate, lift, tilt) =>
            {
                for (int i = 0; i < steps; i++)
                {
                    vehicle.Apply(speed, rate, speed == 0, lift, tilt);
                    simulation.DoStep();
                }
            };
            step(120, 0, 0, 0, 0);
            record("neutral");
            step(180, 0, 0, yard.CutLift, yard.CutTilt);
            record("cut");
            step(280, 0, 0, yard.TravelLift, yard.CarryTilt);
            record("carry");
            step(310, 0, 0, yard.HighLift, yard.CarryTilt);
            record("high_closed");
            step(340, 0, 0, yard.HighLift, yard.DumpTilt);
            record("high_open");
            step(340, 0, 0, yard.TravelLift, yard.CarryTilt);
            step(100, 0, .20f, yard.TravelLift, yard.CarryTilt);
            record("positive_steer");
            step(100, 0, -.20f, yard.TravelLift, yard.CarryTilt);
            step(100, .18f, 0, yard.TravelLift, yard.CarryTilt);
            record("drive");
            step(600, .15f, 0, yard.CutLift, .032f);
            record("cut_start");
            for (int i = 0; i < 7; i++)
            {
                float lift = i < 4 ? yard.CutLift : Mathf.Lerp(yard.CutLift, yard.TravelLift, (i - 3) / 3f);
                float tilt = i < 4 ? .032f : Mathf.Lerp(.032f, yard.CarryTilt, (i - 3) / 3f);
                step(100, .10f, 0, lift, tilt);
                record("cut_" + i);
            }
            step(180, 0, 0, yard.TravelLift, yard.CarryTilt);
            step(250, -.12f, 0, yard.TravelLift, yard.CarryTilt);
            record("exit_with_load");
            step(550, -.13f, 0, yard.TravelLift, yard.CarryTilt);
            step(450, 0, 0, yard.HighLift, yard.CarryTilt);
            record("loaded_raised");
            step(600, 0, 0, yard.HighLift, .037f);
            record("loaded_dump_high");
            step(520, 0, 0, -.048f, .037f);
            record("loaded_dump_middle");
            step(520, 0, 0, .007f, .037f);
            record("loaded_dump_low");
            step(700, 0, 0, yard.HighLift, yard.DumpTilt);
            record("loaded_dump_extended_probe");
            vehicle.Hold();
            var path = Environment.GetEnvironmentVariable("LOADER_WORK_RESULT") ?? "/tmp/loader_work_probe.json";
            File.WriteAllText(path, Newtonsoft.Json.JsonConvert.SerializeObject(data, Newtonsoft.Json.Formatting.Indented));
            SessionState.EraseString("LoaderWork.Batch");
            EditorApplication.Exit(0);
        }
    }
}
