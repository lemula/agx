using System;
using System.IO;
using AGXUnity;
using LoaderWork;
using UnityEditor;
using UnityEditor.SceneManagement;
using UnityEngine;
using UnityEngine.SceneManagement;
using Object = UnityEngine.Object;

namespace LoaderLpv
{
    [InitializeOnLoad]
    public static class LpvExperiment
    {
        const string Key = "LoaderLpv.Run";
        const string YardPath = "Assets/control/loader/Validation/LoaderWorkValidation.unity";
        const string SitePath = "Assets/Scenes/Excavator_Recovered.unity";

        static LpvExperiment() => EditorApplication.playModeStateChanged += ModeChanged;

        [MenuItem("Tools/LPV-MPC/1 Run site round trip")]
        public static void Site() => Begin("recovered", SitePath);

        [MenuItem("Tools/LPV-MPC/2 Run loaded yard cycle")]
        public static void Yard() => Begin("yard", YardPath);

        static void Begin(string route, string path)
        {
            if (EditorApplication.isPlayingOrWillChangePlaymode) throw new InvalidOperationException("Stop Play first.");
            if (!File.Exists(LpvSolver.Python)) throw new FileNotFoundException("See LPV_MPC/README.md", LpvSolver.Python);
            if (SceneManager.GetActiveScene().path != path || SceneManager.sceneCount > 1)
            {
                if (!Application.isBatchMode && !EditorSceneManager.SaveCurrentModifiedScenesIfUserWantsTo()) return;
                EditorSceneManager.OpenScene(path);
            }
            SessionState.SetString(Key, route);
            EditorApplication.isPlaying = true;
        }

        [RuntimeInitializeOnLoadMethod(RuntimeInitializeLoadType.AfterSceneLoad)]
        static void Install()
        {
            var route = SessionState.GetString(Key, "");
            if (route == "") return;
            SessionState.EraseString(Key);
            try
            {
                var mission = Object.FindObjectOfType<LoaderMission>();
                if (route == "yard")
                {
                    if (mission == null) throw new InvalidOperationException("Missing LoaderMission.");
                    mission.enabled = false;
                    var ros = mission.GetComponent<LoaderRosEndpoint>();
                    if (ros != null) ros.enabled = false;
                }
                else
                {
                    // The site has three display cameras. Use one overhead view for this Play session.
                    var camera = GameObject.Find("Main Camera").GetComponent<Camera>();
                    foreach (var other in Object.FindObjectsOfType<Camera>())
                        if (other != camera && other.targetTexture == null) other.enabled = false;
                    foreach (var listener in Object.FindObjectsOfType<AudioListener>())
                        if (listener.gameObject != camera.gameObject) listener.enabled = false;
                    camera.enabled = true;
                    camera.rect = new Rect(0, 0, 1, 1);
                    camera.transform.position = new Vector3(1.7f, 8.2f, -9.25f);
                    camera.transform.rotation = Quaternion.Euler(90, 90, 0);
                    camera.orthographic = true;
                    camera.orthographicSize = 3.25f;
                    var bridge = Object.FindObjectOfType<TruckControl.TruckUnityBridge>();
                    if (bridge != null) bridge.enabled = false;
                    var panel = Object.FindObjectOfType<TruckControl.TruckOperatorPanel>();
                    if (panel != null) panel.enabled = false;
                }
                new GameObject("LPV-MPC").AddComponent<LpvRun>().Configure(route, mission);
            }
            catch (System.Exception e)
            {
                Debug.LogException(e);
                if (Application.isBatchMode) EditorApplication.Exit(1);
                else EditorApplication.isPlaying = false;
            }
        }

        static void ModeChanged(PlayModeStateChange state)
        {
            if (state == PlayModeStateChange.EnteredEditMode) SessionState.EraseString(Key);
            if (state != PlayModeStateChange.EnteredPlayMode || !Application.isBatchMode) return;
            EditorApplication.delayCall += () =>
            {
                var run = Object.FindObjectOfType<LpvRun>();
                if (run == null) return;
                var sim = Simulation.Instance;
                sim.AutoSteppingMode = Simulation.AutoSteppingModes.Disabled;
                EditorApplication.CallbackFunction pump = null;
                pump = () =>
                {
                    try
                    {
                        for (int i = 0; i < 50 && !run.Done; i++) sim.DoStep();
                        if (!run.Done) return;
                        EditorApplication.update -= pump;
                        EditorApplication.Exit(run.Success ? 0 : 1);
                    }
                    catch (System.Exception e)
                    {
                        Debug.LogException(e);
                        EditorApplication.update -= pump;
                        EditorApplication.Exit(1);
                    }
                };
                EditorApplication.update += pump;
            };
        }
    }
}
