using System;
using System.Linq;
using UnityEditor;
using UnityEditor.SceneManagement;
using UnityEngine;

namespace TruckControl.Editor
{
    /// <summary>Starts the saved AGX validation scene in an isolated, headless Editor.</summary>
    public static class TruckBatchEntry
    {
        public static void Run()
        {
            EditorSceneManager.OpenScene("Assets/control/truck/Validation/TruckCooperationValidation.unity");
            TruckControlSetup.RepairSceneAssets();
            TruckControlSetup.ConfigureDryValidationMaterial();
            var bridge = UnityEngine.Object.FindObjectOfType<TruckUnityBridge>();
            if (bridge == null) throw new InvalidOperationException("Configure the validation scene first.");
            bridge.ManualStepping = true;
            bridge.ValidationFixtureEnabled = true;
            Time.fixedDeltaTime = 0.01f;
            AGXUnity.Simulation.Instance.TimeStep = 0.01f;
            Application.runInBackground = true;
            Application.targetFrameRate = 1000;
            QualitySettings.vSyncCount = 0;
            EditorApplication.isPlaying = true;
        }
    }
}
