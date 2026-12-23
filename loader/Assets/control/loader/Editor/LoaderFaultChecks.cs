using System;
using System.IO;
using AGXUnity;
using UnityEditor;
using UnityEditor.SceneManagement;
using UnityEngine;

namespace LoaderWork.Editor
{
    [InitializeOnLoad]
    public static class LoaderFaultChecks
    {
        static LoaderFaultChecks() => EditorApplication.playModeStateChanged += OnPlay;

        [Serializable]
        sealed class Evidence
        {
            public bool passed, fullBinWait, pauseWhileDriving, resumedDriving;
            public float startOfHold, stoppedSpeed, holdDisplacement;
            public string fault = "";
        }

        public static void Run()
        {
            EditorSceneManager.OpenScene(LoaderWorkSetup.ScenePath);
            SessionState.SetBool("LoaderWork.Checks", true);
            EditorApplication.isPlaying = true;
        }

        static void OnPlay(PlayModeStateChange state)
        {
            if (state != PlayModeStateChange.EnteredPlayMode || !SessionState.GetBool("LoaderWork.Checks", false))
                return;
            SessionState.EraseBool("LoaderWork.Checks");
            EditorApplication.delayCall += () => Test(true);
        }

        public static string RunCurrentPlay() => Test(false);

        static string Test(bool exit)
        {
            var mission = UnityEngine.Object.FindObjectOfType<LoaderMission>();
            mission.Initialize();
            var simulation = Simulation.Instance;
            simulation.AutoSteppingMode = Simulation.AutoSteppingModes.Disabled;
            var result = new Evidence();
            float capacity = mission.Yard.BoxCapacityKg;
            mission.Yard.BoxCapacityKg = 0;
            for (int i = 0; i < 420; i++) simulation.DoStep();
            result.fullBinWait = mission.Phase == "Reserve" && !mission.HasReservation &&
                mission.Completed == 0 && mission.Yard.Vehicle.IsBraked;
            mission.Yard.BoxCapacityKg = capacity;
            for (int i = 0; i < 1000 && Mathf.Abs(mission.Yard.Vehicle.Speed) < .10f; i++)
                simulation.DoStep();
            bool driving = mission.Phase == "Approach" && mission.Yard.Vehicle.Speed >= .10f;
            result.startOfHold = (float)simulation.Native.getTimeStamp();
            Vector2 before = mission.Pose.Point;
            mission.SetPaused(true);
            for (int i = 0; i < 125; i++) simulation.DoStep();
            result.stoppedSpeed = Mathf.Abs(mission.Yard.Vehicle.Speed);
            result.holdDisplacement = Vector2.Distance(before, mission.Pose.Point);
            result.pauseWhileDriving = driving && mission.Phase == "Approach" && mission.HasReservation &&
                mission.Yard.Vehicle.IsBraked && result.stoppedSpeed < .02f && result.holdDisplacement < .05f;
            mission.SetPaused(false);
            for (int i = 0; i < 150; i++) simulation.DoStep();
            result.resumedDriving = mission.HasReservation && mission.Yard.Vehicle.Speed > .10f && mission.Phase == "Approach";
            result.fault = mission.Fault;
            result.passed = result.fullBinWait && result.pauseWhileDriving && result.resumedDriving &&
                mission.ObstacleContacts == 0 && result.fault == "";
            string path = Environment.GetEnvironmentVariable("LOADER_WORK_RESULT") ?? "/tmp/loader_work_faults.json";
            File.WriteAllText(path, JsonUtility.ToJson(result, true));
            mission.SetPaused(true);
            if (exit) EditorApplication.Exit(result.passed ? 0 : 1);
            return path;
        }
    }
}
