using System;
using System.Linq;
using AGXUnity;
using AGXUnity.Model;
using UnityEditor;
using UnityEditor.SceneManagement;
using UnityEngine;
using Object = UnityEngine.Object;

namespace LoaderLpv
{
    [InitializeOnLoad]
    public static class OfficialSetup
    {
        const string Folder = "Assets/control/LPV_MPC/Official/";
        const string Path = Folder + "DL300_Paper.unity";
        static OfficialSetup() => EditorApplication.playModeStateChanged += OnPlay;

        [MenuItem("Tools/LPV-MPC/3 Open DL300 paper scene")]
        public static void Open()
        {
            if (!EditorApplication.isPlayingOrWillChangePlaymode && EditorSceneManager.SaveCurrentModifiedScenesIfUserWantsTo())
                EditorSceneManager.OpenScene(Path);
        }

        static GameObject Machine(string asset, Vector3 position, float yaw)
        {
            var go = (GameObject)PrefabUtility.InstantiatePrefab(AssetDatabase.LoadAssetAtPath<GameObject>("Assets/import/"+asset+".prefab"));
            go.transform.position = position;
            go.transform.rotation = Quaternion.Euler(0,yaw,0)*go.transform.rotation;
            PrefabUtility.RecordPrefabInstancePropertyModifications(go.transform);
            return go;
        }

        static void Disable(Behaviour b)
        {
            b.enabled = false;
            PrefabUtility.RecordPrefabInstancePropertyModifications(b);
        }

        static Material Paint(string name, Color color)
        {
            string path = Folder + name + ".mat";
            var m = AssetDatabase.LoadAssetAtPath<Material>(path);
            if (!m)
            {
                m = new Material(Shader.Find("Standard"));
                AssetDatabase.CreateAsset(m,path);
            }
            m.color = color;
            m.SetFloat("_Glossiness",.08f);
            EditorUtility.SetDirty(m);
            return m;
        }

        // Closed static stockpile, shared by the rendered surface and AGX trimesh.
        static Transform Stockpile()
        {
            var root = new GameObject("Aggregate");
            root.transform.position = new Vector3(16.8f,0,0);
            const int n=52, rings=22;
            var vertices = new Vector3[n*rings+2];
            var faces = new System.Collections.Generic.List<int>();
            vertices[0] = new Vector3(0,3.15f,0);
            int bottom = vertices.Length-1;
            vertices[bottom] = Vector3.down*.08f;
            for(int j=1;j<=rings;j++)
                for(int i=0;i<n;i++)
                {
                    int a = (j-1)*n+i+1, b=(j-1)*n+(i+1)%n+1;
                    float t = j/(float)rings, u = i*2*Mathf.PI/n;
                    float r = 4*t*(.97f+.025f*Mathf.Sin(5*u+2*t));
                    float x = r*Mathf.Sin(u), z=r*Mathf.Cos(u);
                    float y = 3.15f*(1-Mathf.Pow(t,1.36f)) + .29f*(Mathf.PerlinNoise(x*1.7f+10,z*1.7f+9)-.5f);
                    vertices[a] = new Vector3(x,j==rings ? -.04f : y,z);
                    if(j==1) faces.AddRange(new[]{0,a,b});
                    else faces.AddRange(new[]{a-n,a,b,a-n,b,b-n});
                    if(j==rings) faces.AddRange(new[]{bottom,b,a});
                }
            string path = Folder+"Stockpile.asset";
            var mesh = AssetDatabase.LoadAssetAtPath<UnityEngine.Mesh>(path);
            if (!mesh) {
                mesh = new UnityEngine.Mesh { name="Stockpile" };
                AssetDatabase.CreateAsset(mesh,path);
            }
            mesh.Clear();
            mesh.vertices=vertices;
            mesh.triangles=faces.ToArray();
            mesh.RecalculateNormals();
            mesh.RecalculateBounds();
            EditorUtility.SetDirty(mesh);
            root.AddComponent<MeshFilter>().sharedMesh=mesh;
            root.AddComponent<MeshRenderer>().sharedMaterial=Paint("Aggregate",new Color(.61f,.43f,.28f));
            root.AddComponent<AGXUnity.Collide.Mesh>().SetSourceObject(mesh);
            return root.transform;
        }

        static void Paths(Dl300Trial trial)
        {
            var path = Folder+"Trajectory.mat";
            var mat=AssetDatabase.LoadAssetAtPath<Material>(path);
            if (!mat) {
                mat=new Material(Shader.Find("Sprites/Default"));
                AssetDatabase.CreateAsset(mat,path);
            }
            LineRenderer Line(string name, Color color, float width) {
                var line=new GameObject(name).AddComponent<LineRenderer>();
                line.transform.SetParent(trial.transform,false);
                line.sharedMaterial=mat;
                line.startColor=line.endColor=color;
                line.widthMultiplier=width;
                line.numCapVertices=5;
                line.positionCount=0;
                return line;
            }
            var segments=Newtonsoft.Json.Linq.JObject.Parse(System.IO.File.ReadAllText(
                "Assets/control/LPV_MPC/Routes/official.json"))["segments"];
            int index=0;
            foreach(var segment in segments) {
                var line=Line("Reference "+(++index),Color.white,.115f);
                var points=segment["x"].Select(x=>new Vector3((float)x[0],.025f,(float)x[1])).ToArray();
                line.positionCount=points.Length;
                line.SetPositions(points);
            }
            // Survey markings are render-only. They never enter the AGX contact set.
            void Mark(string name,Color c,float x,float z,float dx,float dz) {
                var line=Line(name,c,.068f);
                line.positionCount=2;
                line.SetPositions(new[]{new Vector3(x,.012f,z),new Vector3(x+dx,.012f,z+dz)});
            }
            var yellow=new Color(1,.76f,.19f);
            foreach (int sign in new[]{-1,1}) {
                Mark("Parking bay",yellow,-4.55f,12.46f+sign*1.84f,9.18f,0);
                Mark("Parking stop",yellow,-4.55f,12.46f+sign*1.84f,0,-sign*.76f);
                Mark("Pile approach",yellow,12.3f,sign*2.25f,-1.8f,0);
                Mark("Pile corner",yellow,12.3f,sign*2.25f,0,-sign*.62f);
            }
            foreach(var point in new[]{new Vector2(6.4f,0),new Vector2(-1,6.4f),new Vector2(-5.48f,-1.31f)}) {
                var ring=Line("Station",Color.white,.058f);
                ring.loop=true;
                ring.positionCount=40;
                for(int i=0;i<40;i++) {
                    float angle=i*Mathf.PI/20;
                    ring.SetPosition(i,new Vector3(point.x+.33f*Mathf.Cos(angle),.03f,point.y+.33f*Mathf.Sin(angle)));
                }
            }
            trial.Trace=Line("Rear axle",new Color(0,.89f,1),.068f);
        }

        static void Build()
        {
            var scene = EditorSceneManager.NewScene(NewSceneSetup.EmptyScene, NewSceneMode.Single);
            Simulation.Instance.TimeStep = .01f;
            var trial = new GameObject("DL300 | Tracking experiment").AddComponent<Dl300Trial>();
            var loader = Machine("AGX_loader/Wheel Loader DL300",new Vector3(8.9255f,.01f,1.771f),180);
            trial.Loader = loader.GetComponent<WheelLoader>();
            Disable(loader.GetComponent<WheelLoaderInputController>());
            Disable(loader.GetComponent<WheelLoaderBucketTiltController>());
            foreach(var shovel in loader.GetComponentsInChildren<DeformableTerrainShovel>()) Disable(shovel);
            var truck = Machine("AGX_truck/BedTruck",new Vector3(2.46f,.01f,11.47f),0);
            trial.Truck = truck.transform;
            Disable(truck.GetComponent<BedTruckController>());
            foreach(var b in truck.GetComponentsInChildren<Behaviour>())
                if (b is MovableTerrain || b is DeformableTerrainFailureVolume) {
                    b.gameObject.SetActive(false);
                    PrefabUtility.RecordPrefabInstancePropertyModifications(b.gameObject);
                }
            // The imported floor is normally replaced by BedTerrain. Restore it for discrete rocks.
            var bed = truck.GetComponentsInChildren<RigidBody>().First(b=>b.name=="Bed");
            var plate = bed.GetComponentsInChildren<AGXUnity.Collide.Box>().Single(b=>b.name=="Solid_Box (4)");
            plate.CollisionsEnabled = true;
            PrefabUtility.RecordPrefabInstancePropertyModifications(plate);
            trial.Bed = bed.transform;
            var chassis = truck.GetComponentsInChildren<RigidBody>().First(b=>b.name=="Truck_Body");
            chassis.MotionControl = agx.RigidBody.MotionControl.STATIC;
            PrefabUtility.RecordPrefabInstancePropertyModifications(chassis);
            var floor = new GameObject("Hardstand");
            floor.transform.position = new Vector3(3,-.25f,4);
            floor.AddComponent<AGXUnity.Collide.Box>().HalfExtents = new Vector3(28,.25f,23);
            var slab = GameObject.CreatePrimitive(PrimitiveType.Cube);
            Object.DestroyImmediate(slab.GetComponent<Collider>());
            slab.transform.SetParent(floor.transform,false);
            slab.transform.localScale = new Vector3(56,.5f,46);
            slab.GetComponent<Renderer>().sharedMaterial = Paint("Hardstand",new Color(.42f,.45f,.47f));
            trial.Pile = Stockpile();
            Paths(trial);
            var cargo = new GameObject("Payload").transform;
            var stone = Paint("Stone",new Color(.35f,.25f,.15f));
            for (int i=0;i<8;i++) {
                var rock = new GameObject("Rock "+i);
                rock.transform.SetParent(cargo,false);
                rock.transform.position = new Vector3(11.30f,4.21f,.50f+(i-3.5f)*.33f);
                var view = GameObject.CreatePrimitive(PrimitiveType.Sphere);
                Object.DestroyImmediate(view.GetComponent<Collider>());
                view.transform.SetParent(rock.transform,false);
                view.transform.localScale = Vector3.one*.30f;
                view.GetComponent<Renderer>().sharedMaterial = stone;
                rock.AddComponent<AGXUnity.Collide.Sphere>().Radius = .15f;
                rock.AddComponent<RigidBody>();
            }
            trial.Cargo = cargo;
            var cam = new GameObject("Main Camera").AddComponent<Camera>();
            cam.tag = "MainCamera";
            cam.gameObject.AddComponent<AudioListener>();
            cam.transform.position = new Vector3(5.5f,34,-14);
            cam.transform.LookAt(new Vector3(5.5f,0,4));
            cam.orthographic = true;
            cam.orthographicSize = 22f;
            var light = new GameObject("Sun").AddComponent<Light>();
            light.type = LightType.Directional;
            light.transform.rotation = Quaternion.Euler(53,-36,0);
            light.shadows = LightShadows.Soft;
            light.intensity = 1.15f;
            RenderSettings.ambientMode = UnityEngine.Rendering.AmbientMode.Flat;
            RenderSettings.ambientLight = new Color(.69f,.71f,.76f);
            AssetDatabase.SaveAssets();
            if (!EditorSceneManager.SaveScene(scene,Path)) throw new InvalidOperationException("Save failed.");
        }

        // Generate only in an isolated project. Normal validation uses the saved scene.
        public static void Run()
        {
            if (!Application.isBatchMode) throw new InvalidOperationException("Batch only");
            if (Environment.GetEnvironmentVariable("LPV_BUILD") == "1") Build();
            EditorSceneManager.OpenScene(Path);
            EditorApplication.isPlaying = true;
        }

        static void OnPlay(PlayModeStateChange state)
        {
            if (!Application.isBatchMode || state != PlayModeStateChange.EnteredPlayMode) return;
            EditorApplication.delayCall += () => {
                var run = Object.FindObjectOfType<Dl300Trial>();
                if (!run) return;
                var sim = Simulation.Instance;
                sim.AutoSteppingMode = Simulation.AutoSteppingModes.Disabled;
                EditorApplication.CallbackFunction pump = null;
                pump = () => {
                    try {
                        for (int i=0;i<100 && !run.Done;i++) sim.DoStep();
                        if (!run.Done) return;
                        EditorApplication.update -= pump;
                        EditorApplication.Exit(run.Success ? 0 : 1);
                    }
                    catch (System.Exception ex) {
                        Debug.LogException(ex);
                        EditorApplication.update -= pump;
                        EditorApplication.Exit(1);
                    }
                };
                EditorApplication.update += pump;
            };
        }
    }
}
