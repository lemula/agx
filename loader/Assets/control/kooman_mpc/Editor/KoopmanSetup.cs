using System;
using UnityEditor;
using UnityEditor.SceneManagement;
using UnityEngine;
using AGXUnity;
using Object=UnityEngine.Object;

namespace DL300Koopman
{
    [InitializeOnLoad]
    public static class KoopmanSetup
    {
        internal const string ScenePath="Assets/control/kooman_mpc/DL300_VCycle.unity";
        static KoopmanSetup() => EditorApplication.playModeStateChanged+=OnPlay;
        [MenuItem("Tools/Koopman MPC/Open DL300 V-cycle")]
        public static void Open()
        {
            if (!EditorApplication.isPlayingOrWillChangePlaymode && EditorSceneManager.SaveCurrentModifiedScenesIfUserWantsTo())
                EditorSceneManager.OpenScene(ScenePath);
        }

        // Build in an isolated project from the existing DL300 scene, with no LPV runtime.
        static void Build()
        {
            var scene=EditorSceneManager.OpenScene("Assets/control/LPV_MPC/Official/DL300_Paper.unity");
            var old=Object.FindObjectOfType<LoaderLpv.Dl300Trial>();
            var run=new GameObject("DL300 | Koopman MPC").AddComponent<KoopmanCycle>();
            run.Loader=old.Loader;
            run.Truck=old.Truck;
            run.Pile=old.Pile;
            run.Reference=old.Trace;
            run.Reference.transform.SetParent(run.transform,true);
            run.Reference.name="Active front axle plan";
            run.Reference.widthMultiplier=.12f;
            run.Loader.transform.position=new Vector3(-1.25f-.599f,.01f,1.27f);
            run.Pile.position=new Vector3(13.4f,0,-7.6f)+new Vector3(1,0,-1).normalized*7.0f;
            var direction=Quaternion.Euler(0,40,0);
            var bed=new Vector3(5.5f,.01f,5.3f)+direction*Vector3.forward*2.9f;
            run.Truck.SetPositionAndRotation(bed-direction*new Vector3(-3.46f,0,.99f),direction*run.Truck.rotation);
            PrefabUtility.RecordPrefabInstancePropertyModifications(run.Truck);
            PrefabUtility.RecordPrefabInstancePropertyModifications(run.Loader.transform);
            Object.DestroyImmediate(old.Cargo.gameObject);
            Object.DestroyImmediate(old.gameObject);
            var cam=Camera.main;
            cam.transform.position=new Vector3(7,37,-13);
            cam.transform.LookAt(new Vector3(7,0,-3));
            cam.orthographicSize=16;
            if (!EditorSceneManager.SaveScene(scene,ScenePath)) throw new InvalidOperationException("Scene not saved");
        }

        public static void Verify()
        {
            if(!Application.isBatchMode) throw new InvalidOperationException("Batch only");
            if(Environment.GetEnvironmentVariable("KOOPMAN_BUILD")=="1") Build();
            EditorSceneManager.OpenScene(ScenePath);
            string mode=Environment.GetEnvironmentVariable("KOOPMAN_MODE");
            if(!string.IsNullOrEmpty(mode))
                Object.FindObjectOfType<KoopmanCycle>().Mode=(KoopmanCycle.Predictor)Enum.Parse(typeof(KoopmanCycle.Predictor),mode);
            EditorApplication.isPlaying=true;
        }

        static void OnPlay(PlayModeStateChange state)
        {
            if(!Application.isBatchMode || state!=PlayModeStateChange.EnteredPlayMode
               || !string.IsNullOrEmpty(Environment.GetEnvironmentVariable("KOOPMAN_COLLECT"))) return;
            EditorApplication.delayCall+=()=>{
                var run=Object.FindObjectOfType<KoopmanCycle>();
                if(!run) return;
                var sim=Simulation.Instance;
                sim.AutoSteppingMode=Simulation.AutoSteppingModes.Disabled;
                EditorApplication.CallbackFunction pump=null;
                pump=()=>{
                    try {
                        for(int i=0;i<50&&!run.Done;i++) sim.DoStep();
                        if(!run.Done) return;
                        EditorApplication.update-=pump;
                        EditorApplication.Exit(run.Passed?0:1);
                    } catch(System.Exception ex) {
                        Debug.LogException(ex);
                        EditorApplication.update-=pump;
                        EditorApplication.Exit(1);
                    }
                };
                EditorApplication.update+=pump;
            };
        }
    }
}
