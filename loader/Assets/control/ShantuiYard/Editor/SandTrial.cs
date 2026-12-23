using System;
using System.IO;
using System.Linq;
using AGXUnity;
using AGXUnity.Model;
using AGXUnity.Rendering;
using LoaderLpv;
using UnityEngine;
using UnityEditor;
using UnityEditor.SceneManagement;
using Object = UnityEngine.Object;

namespace ShantuiYard.Editor
{
    [InitializeOnLoad]
    public static partial class SandTrial
    {
        const string Root = "Assets/control/ShantuiYard/";
        const string ScenePath = Root + "Scenes/ShantuiDrySand.unity";
        const string VehiclePath = "Assets/import/shantui_loader/Shantui_Electric.prefab";
        const string Running = "ShantuiYard.Batch";
        static SandTrial() => EditorApplication.playModeStateChanged += OnState;

        [MenuItem("Tools/Shantui Yard/Open dry sand trial")]
        public static void Open()
        {
            if (!EditorApplication.isPlaying && EditorSceneManager.SaveCurrentModifiedScenesIfUserWantsTo())
                EditorSceneManager.OpenScene(ScenePath);
        }

        static T Asset<T>(string name, Func<T> create) where T:Object
        {
            string path=Root+"Materials/"+name+".asset";
            var a=AssetDatabase.LoadAssetAtPath<T>(path);
            if (!a) { a=create(); AssetDatabase.CreateAsset(a,path); }
            EditorUtility.SetDirty(a);
            return a;
        }
        static Material Paint(string name, Color tone)
        {
            var p=Asset(name,()=>new Material(Shader.Find("Standard")));
            p.color=tone;
            p.SetFloat("_Glossiness",.18f);
            p.enableInstancing=true;
            return p;
        }

        static ContactMaterial Pair(string name,ShapeMaterial a,ShapeMaterial b,float mu)
        {
            var c=Asset(name,()=>ScriptAsset.Create<ContactMaterial>());
            c.Material1=a;
            c.Material2=b;
            c.Restitution=0;
            c.FrictionCoefficients=Vector2.one*mu;
            return c;
        }

        static void MakeTerrain(SandMission job)
        {
            var td=Asset("Sand bed",()=>new TerrainData());
            td.heightmapResolution=257;
            td.size=new Vector3(25.6f,4f,25.6f);
            var h=new float[257,257];
            for(int z=0;z<257;z++) for(int x=0;x<257;x++) {
                float u=(x-128)*.1f,v=(z-128)*.1f;
                float inset=Mathf.Min(4.6f-Mathf.Abs(u),Mathf.Min(v-2.2f,11.6f-v));
                h[z,x]=Mathf.Clamp(.66f*inset,0,2.25f)/td.size.y;
            }
            td.SetHeights(0,0,h);
            SurfaceLayers(td);
            var bed=Terrain.CreateTerrainGameObject(td);
            bed.name="S02 | Dry sand";
            bed.transform.position=new Vector3(-12.8f,0,-12.8f);
            job.Surface=bed.GetComponent<TerrainCollider>();
            job.Sand=bed.AddComponent<DeformableTerrain>();
            job.Sand.MaximumDepth=0f;
            job.Sand.Material=Asset("Surface",()=>ScriptAsset.Create<ShapeMaterial>());
            job.Sand.ParticleMaterial=Asset("Grains",()=>ScriptAsset.Create<ShapeMaterial>());
            var dry=Asset("Dry sand",()=>ScriptAsset.Create<DeformableTerrainMaterial>());
            dry.SetPresetNameAndUpdateValues("sand_1");
            dry.Cohesion=dry.ParticleCohesion=dry.ParticleTerrainCohesion=0;
            job.Sand.DefaultTerrainMaterial=dry;
            string grainPath=Root+"Materials/Grain.prefab";
            var grain=AssetDatabase.LoadAssetAtPath<GameObject>(grainPath);
            if(!grain) {
                var sphere=GameObject.CreatePrimitive(PrimitiveType.Sphere);
                Object.DestroyImmediate(sphere.GetComponent<Collider>());
                sphere.GetComponent<MeshRenderer>().sharedMaterial=Paint("Sand paint",new Color(.78f,.564f,.298f));
                grain=PrefabUtility.SaveAsPrefabAsset(sphere,grainPath);
                Object.DestroyImmediate(sphere);
            }
            bed.AddComponent<DeformableTerrainParticleRenderer>().GranuleInstance=grain;
        }

        static void Machine(SandMission job)
        {
            var root=(GameObject)PrefabUtility.InstantiatePrefab(AssetDatabase.LoadAssetAtPath<GameObject>(VehiclePath));
            job.Drive=root.GetComponent<ShantuiElectricDrive>();
            var bucket=root.GetComponentsInChildren<RigidBody>().Single(b=>b.name=="铲斗");
            var sh=job.Shovel=bucket.gameObject.AddComponent<DeformableTerrainShovel>();
            Vector3 Local(Vector3 p)=>bucket.transform.InverseTransformPoint(root.transform.TransformPoint(p));
            Line Edge(Vector3 p,Vector3 q)=>Line.Create(bucket.gameObject,Local(p),Local(q));
            sh.CuttingEdge=Edge(new Vector3(-1.15f,-.115f,3.59f),new Vector3(1.05f,-.115f,3.623f));
            sh.TopEdge=Edge(new Vector3(-1.15f,.69f,3.013f),new Vector3(1.05f,.69f,3.046f));
            var lip=new Vector3(-.05f,-.115f,3.6065f);
            sh.ToothDirection=Edge(lip,lip+new Vector3(-.01482f,.09f,1)*.24f);
            sh.HasTeeth=true;
            sh.Settings=Asset("Shantui cutting edge",()=>ScriptAsset.Create<DeformableTerrainShovelSettings>());
            sh.Settings.NumberOfTeeth=6;
            sh.Settings.ToothLength=.24f;
            job.LipBottom=Local(new Vector3(-.05f,-.225f,3.02f));
            var tires=Asset("Rubber",()=>ScriptAsset.Create<ShapeMaterial>());
            foreach(var cyl in root.GetComponentsInChildren<AGXUnity.Collide.Cylinder>()) {
                if(cyl.name!="Rolling surface") continue;
                cyl.Material=tires;
                PrefabUtility.RecordPrefabInstancePropertyModifications(cyl);
            }
            var steel=Asset("Bucket steel",()=>ScriptAsset.Create<ShapeMaterial>());
            foreach(var shape in bucket.GetComponentsInChildren<AGXUnity.Collide.Shape>()) {
                shape.Material=steel;
                PrefabUtility.RecordPrefabInstancePropertyModifications(shape);
            }
            job.Contacts=new[]{
                Pair("Wheel ground",tires,job.Sand.Material,1f),Pair("Wheel grains",tires,job.Sand.ParticleMaterial,.8f),
                Pair("Lip sand",steel,job.Sand.Material,.45f),Pair("Lip grains",steel,job.Sand.ParticleMaterial,.42f)
            };
            root.transform.SetPositionAndRotation(new Vector3(.05f,.59f,-4.1f),Quaternion.identity);
            PrefabUtility.RecordPrefabInstancePropertyModifications(root.transform);
        }

        [MenuItem("Tools/Shantui Yard/Rebuild dry sand trial")]
        public static void Build()
        {
            if(EditorApplication.isPlaying || !Application.isBatchMode && !EditorSceneManager.SaveCurrentModifiedScenesIfUserWantsTo()) return;
            var scene=EditorSceneManager.NewScene(NewSceneSetup.EmptyScene,NewSceneMode.Single);
            var job=new GameObject("S02 | Shantui scoop trial").AddComponent<SandMission>();
            Simulation.Instance.TimeStep=.01f;
            MakeTerrain(job);
            Machine(job);
            MakeBay();
            var cam=new GameObject("Main Camera").AddComponent<Camera>();
            cam.tag="MainCamera";
            cam.transform.position=new Vector3(11.1f,5.45f,-4.3f);
            cam.transform.LookAt(new Vector3(0,1,-.8f));
            cam.fieldOfView=43;
            var sun=new GameObject("Sun").AddComponent<Light>();
            sun.type=LightType.Directional;
            sun.transform.rotation=Quaternion.Euler(54,-42,0);
            sun.intensity=1.05f;
            RenderSettings.sun=sun;
            sun.shadowStrength=.74f;
            sun.shadows=LightShadows.Soft;
            RenderSettings.ambientMode=UnityEngine.Rendering.AmbientMode.Flat;
            RenderSettings.ambientLight=new Color(.65f,.68f,.72f);
            AssetDatabase.SaveAssets();
            if(!EditorSceneManager.SaveScene(scene,ScenePath)) throw new IOException(ScenePath);
        }

        public static void Run()
        {
            if(!Application.isBatchMode) throw new InvalidOperationException("Use the Open menu interactively.");
            if(!File.Exists(ScenePath)||Environment.GetEnvironmentVariable("SHANTUI_BUILD")=="1") Build();
            EditorSceneManager.OpenScene(ScenePath);
            // A temporary flat copy tests scan rejection without editing the saved terrain.
            if(Environment.GetEnvironmentVariable("SHANTUI_EMPTY")=="1") {
                var job=Object.FindObjectOfType<SandMission>();
                var surface=job.Surface;
                var temp=Object.Instantiate(surface.terrainData);
                int n=temp.heightmapResolution;
                temp.SetHeights(0,0,new float[n,n]);
                surface.terrainData=temp;
                surface.GetComponent<Terrain>().terrainData=temp;
            }
            SessionState.SetBool(Running,true);
            Application.runInBackground=true;
            EditorApplication.isPlaying=true;
        }
        static void OnState(PlayModeStateChange state)
        {
            if(state!=PlayModeStateChange.EnteredPlayMode || !SessionState.GetBool(Running,false)) return;
            SessionState.EraseBool(Running);
            EditorApplication.delayCall+=()=>{
                var job=Object.FindObjectOfType<SandMission>();
                var sim=Simulation.Instance;
                sim.AutoSteppingMode=Simulation.AutoSteppingModes.Disabled;
                int steps=0;
                var capture=Environment.GetEnvironmentVariable("SHANTUI_CAPTURE")=="1" ? new TrialCapture() : null;
                EditorApplication.CallbackFunction tick=null;
                tick=()=>{
                    try {
                        for(int i=0;i<64 && !job.Done;i++) { sim.DoStep(); steps++; capture?.Sample(job); }
                        if(!job.Done && steps<30000) return;
                        EditorApplication.update-=tick;
                        EditorApplication.Exit(job.Success ? 0:1);
                    } catch(System.Exception ex) {
                        Debug.LogException(ex);
                        EditorApplication.update-=tick;
                        EditorApplication.Exit(2);
                    }
                };
                EditorApplication.update+=tick;
            };
        }
    }
}
